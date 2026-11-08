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

from prix import ringprobe
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import replicated_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.provider import _eval_ring_op
from prix.provider import _int64_matmul
from prix.provider import get_default_provider
from prix.random import count_wraps
from prix.sharding import infer_triple_devices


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


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _beaver_mul_combine_ed(c_share, ed, a_share, b_share, is_rank0: bool):
    eps = ed[0]
    delta = ed[1]
    b_eff = (b_share + delta) if is_rank0 else b_share
    return c_share + eps * b_eff + a_share * delta


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _beaver_mul_combine(c_share, eps, delta, a_share, b_share, is_rank0: bool):
    b_eff = (b_share + delta) if is_rank0 else b_share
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


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _beaver_matmul_combine_ed(c_share, ed, a_share, b_share, is_rank0: bool):
    eps = ed[0]
    delta = ed[1]
    b_eff = (b_share + delta) if is_rank0 else b_share
    lhs = jnp.stack([eps, a_share], axis=0)
    rhs = jnp.stack([b_eff, delta], axis=0)
    prods = _int64_matmul(lhs, rhs)
    return c_share + prods[0] + prods[1]


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _beaver_matmul_combine(
    c_share, eps, delta, a_share, b_share, is_rank0: bool
):
    b_eff = (b_share + delta) if is_rank0 else b_share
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


@jax.jit
def _linear_matmul_combine(c_share, eps, y_share):
    if eps.ndim > y_share.ndim:
        pad = (1,) * (eps.ndim - y_share.ndim)
        y_share = y_share.reshape(pad + y_share.shape)
    elif y_share.ndim > eps.ndim:
        pad = (1,) * (y_share.ndim - eps.ndim)
        eps = eps.reshape(pad + eps.shape)
    return c_share + _int64_matmul(eps, y_share)


def _prov_mod():
    import prix.provider as prov

    return prov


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
    provider = get_default_provider()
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
            not getattr(provider, "MASKED_WEIGHTS", False)
            or getattr(y, "_wview", None) is not None
        ):
            w_plain = getattr(y, "_plain_encoded", None)
            if w_plain is not None and isinstance(
                dev_b, jax.sharding.NamedSharding
            ):
                w_plain = to_jax(w_plain, device=dev_b, dtype=DATATYPE)
            a, c = provider.generate_linear_triple(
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
        and hasattr(provider, "generate_mul_triple_and_pre")
        and not provider.tracing
        and len(provider.tuple_cache) == 0
        and not getattr(cfg.mpc, "active_security", False)
    ):
        ed_share, a_sh, b_sh, c_sh = provider.generate_mul_triple_and_pre(
            x_sh, y_sh
        )
        ed = comm.get().all_reduce(ed_share, op="sum")
        out_share = _beaver_mul_combine_ed(c_sh, ed, a_sh, b_sh, is_rank0)
        return Array.from_shares(out_share, precision=0, device=dev_c)

    a, b, c = provider.generate_additive_triple(
        x.size(), y.size(), op, *args, device=(dev_a, dev_b, dev_c), **kwargs
    )

    if getattr(cfg.mpc, "active_security", False):
        from prix.security import verify_beaver_sacrifice

        f, g, h = provider.generate_additive_triple(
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


@functools.partial(jax.jit, static_argnames=("is_rank0",))
def _square_combine_jit(r_share, r2_share, eps, is_rank0: bool):
    res = r2_share + jnp.int64(2) * r_share * eps
    if is_rank0:
        res = res + eps * eps
    return res


def _square(x):
    from prix.array import Array

    provider = get_default_provider()
    is_rank0 = comm.get().get_rank() == 0
    if (
        use_fused_kernels()
        and hasattr(provider, "square_and_pre")
        and not provider.tracing
        and len(provider.tuple_cache) == 0
    ):
        eps_share, r_sh, r2_sh = provider.square_and_pre(x.share)
        epsilon = comm.get().all_reduce(eps_share, op="sum")
        out_share = _square_combine_jit(r_sh, r2_sh, epsilon, is_rank0)
        return Array.from_shares(out_share, precision=0, device=x.device)

    r, r2 = provider.square(x.size(), device=x.device)
    eps_share = _sub_jit(x.share, r.share)
    epsilon = comm.get().all_reduce(eps_share, op="sum")
    r2.share = _square_combine_jit(r.share, r2.share, epsilon, is_rank0)
    return r2


@jax.jit
def _wraps_pre_jit(x_share, r_share, theta_r_share):
    z_share = x_share + r_share
    beta_xr = ((x_share > 0) & (r_share > 0) & (z_share < 0)).astype(
        DATATYPE
    ) - ((x_share < 0) & (r_share < 0) & (z_share > 0)).astype(DATATYPE)
    return z_share, beta_xr - theta_r_share


@jax.jit
def _wraps_post_2pc_jit(theta_x_share, z0, z1):
    z_sum = z0 + z1
    theta_z = ((z0 > 0) & (z1 > 0) & (z_sum < 0)).astype(DATATYPE) - (
        (z0 < 0) & (z1 < 0) & (z_sum > 0)
    ).astype(DATATYPE)
    return theta_x_share + theta_z


@jax.jit
def _truncate_post_jit(x_share, wrap_share, y_arr, corr_factor):
    return jax.lax.div(x_share, y_arr) - wrap_share * corr_factor


@jax.jit
def _truncate_post_rank0_2pc_jit(
    x_share, theta_x_share, z0, z1, y_arr, corr_factor
):
    z_sum = z0 + z1
    theta_z = ((z0 > 0) & (z1 > 0) & (z_sum < 0)).astype(DATATYPE) - (
        (z0 < 0) & (z1 < 0) & (z_sum > 0)
    ).astype(DATATYPE)
    return jax.lax.div(x_share, y_arr) - (theta_x_share + theta_z) * corr_factor


def _wraps(x):
    from prix.array import Array

    provider = get_default_provider()
    r, theta_r = provider.wrap_rng(x.size(), device=x.device)
    z_share, theta_x_share = _wraps_pre_jit(x.share, r.share, theta_r.share)
    theta_z = comm.get().gather(z_share, 0)

    if x.rank == 0:
        if len(theta_z) == 2:
            theta_x_share = _wraps_post_2pc_jit(
                theta_x_share, theta_z[0], theta_z[1]
            )
        else:
            theta_x_share = theta_x_share + count_wraps(theta_z)
    return Array.from_shares(theta_x_share, precision=0, device=x.device)


def _truncate(x, y):
    if isinstance(y, (int, float, np.number)):
        y_int = int(y)
        y_arr = jnp.int64(y_int)
        corr = 4 * ((1 << 62) // y_int)
        corr_factor = jnp.int64(((corr + (1 << 63)) % (1 << 64)) - (1 << 63))
    else:
        y_arr = jnp.asarray(y, dtype=DATATYPE)
        corr_factor = jnp.int64(4) * (jnp.int64(1 << 62) // y_arr)
    if comm.get().get_world_size() == 2:
        provider = get_default_provider()
        r, theta_r = provider.wrap_rng(x.size(), device=x.device)
        z_share, theta_x_share = _wraps_pre_jit(x.share, r.share, theta_r.share)
        theta_z = comm.get().gather(z_share, 0)
        if x.rank == 0:
            x.share = _truncate_post_rank0_2pc_jit(
                x.share,
                theta_x_share,
                theta_z[0],
                theta_z[1],
                y_arr,
                corr_factor,
            )
        else:
            x.share = _truncate_post_jit(
                x.share, theta_x_share, y_arr, corr_factor
            )
        return x

    wrap_count = _wraps(x)
    x.share = _truncate_post_jit(x.share, wrap_count.share, y_arr, corr_factor)
    return x


@jax.jit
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
    a_p = jnp.where(
        is_rank0, x_share + (jnp.int64(1) << (ring_bits - 1)), x_share
    )
    rpp = (jnp.int64(1) << m) * r_share + rp_share
    return (jnp.int64(1) << (k - ring_bits - 1)) * (
        a_p + (jnp.int64(1) << ring_bits) * b_share + rpp
    )


@jax.jit
def _egk_post_reveal(
    c, r_share, b_share, ring_bits: int, m: int, is_rank0: bool
):
    k = 64
    two_to_l = jnp.int64(1) << ring_bits
    c_p = c >> (k - ring_bits - 1)
    c_pl = (c_p >> ring_bits) & jnp.int64(1)
    v_share = b_share * (jnp.int64(1) - jnp.int64(2) * c_pl)
    v_share = jnp.where(is_rank0, v_share + c_pl, v_share)
    base = (jnp.int64(1) << (ring_bits - m)) * v_share - r_share
    pub_offset = -(jnp.int64(1) << (ring_bits - m - 1)) + (
        (c_p % two_to_l) >> m
    )
    return jnp.where(is_rank0, base + pub_offset, base)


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


def _cmp_method():
    """Returns `mpc.cmp`: "gmw" (A2B + carry circuit) or "onehot"."""
    m = str(getattr(cfg.mpc, "cmp", "onehot") or "onehot").strip().lower()
    if m not in ("gmw", "onehot"):
        raise ValueError(f"mpc.cmp must be 'gmw' or 'onehot', got {m!r}")
    return m


def _onehot_active() -> bool:
    """Return True if one-hot comparisons are active on >=2 parties."""
    return (
        comm.get().get_world_size() >= 2
        and not comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
        and _cmp_method() == "onehot"
    )


def _onehot_setup(x, kind, nbits=None, widen=False):
    """Resolve layout and shape for one-hot operations."""
    from prix import onehot_cmp

    if comm.get().get_world_size() < 2:
        raise ValueError("mpc.cmp: onehot needs at least 2 computing parties")
    cfg_bits = int(getattr(cfg.mpc, "cmp_bits", 48))
    if nbits is None:
        nbits = cfg_bits
    elif widen:
        nbits = int(nbits)
    else:
        nbits = max(2, min(int(nbits), cfg_bits))
    chunk_bits = int(getattr(cfg.mpc, "cmp_chunk_bits", 0))
    lay = onehot_cmp.resolve_v2_layout(kind, nbits, chunk_bits)
    shape = tuple(x.size())
    n = int(np.prod(shape)) if len(shape) > 0 else 1
    return lay, chunk_bits, shape, n


def _onehot_cmp(x, kind, nbits=None, widen=False):
    """Computes [x < 0] ("ltz") or [x == 0] ("eqz") with `prix.onehot_cmp`.

    Two rounds; exact for |x| < 2^(n - 1), n = `mpc.cmp_bits`. A smaller
    `nbits` narrows n for inputs known to be small. With `widen=True`, n is
    `nbits` even above `mpc.cmp_bits`, for a caller whose input range is
    fixed by the protocol rather than by the data.
    """
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, shape, n = _onehot_setup(x, kind, nbits=nbits, widen=widen)
    if n == 0:
        return Array.from_shares(
            jnp.zeros(shape, dtype=DATATYPE), precision=0, device=x.device
        )
    provider = get_default_provider()
    r, m, blk = provider.generate_onehot_cmp(
        n, kind, lay.nbits, chunk_bits, mode="cmp", device=x.device
    )
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = comm.get().all_reduce(x_flat + r.share)  # round 1: x + r
    c = to_jax(c, dtype=DATATYPE)
    cdf, g = onehot_cmp.split_v2_material(blk.share, lay)
    e = fss.reveal_packed_bits(onehot_cmp.cdf_masked_bits(c, cdf, m.share, lay))
    z = onehot_cmp.cdf_output_share(c, e, g, lay, comm.get().get_rank() == 0)
    return Array.from_shares(
        z.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def _onehot_relu(x, return_ltz: bool = False):
    """Evaluates 2-round fused ReLU with 0 Beaver multiplications."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, shape, n = _onehot_setup(x, "ltz")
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

    provider = get_default_provider()
    r, m, blk = provider.generate_onehot_cmp(
        n, "ltz", lay.nbits, chunk_bits, mode="relu", device=x.device
    )
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = comm.get().all_reduce(x_flat + r.share)  # round 1: x + r (8 B/elem)
    c = to_jax(c, dtype=DATATYPE)
    cdf, g, h = onehot_cmp.split_v2_material(
        blk.share, lay, include_fused_relu=True
    )
    e = fss.reveal_packed_bits(onehot_cmp.cdf_masked_bits(c, cdf, m.share, lay))
    z, relu_sh = onehot_cmp.cdf_relu_output_shares(
        c,
        e,
        g,
        h,
        r.share,
        lay,
        comm.get().get_rank() == 0,
        x_share=x_flat,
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
    """Evaluates 2-round multi-comparison (x < 0, |x| < width[, neg_part])."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, shape, n = _onehot_setup(x, "ltz")
    w_int = int(round(float(width) * (1 << x.precision)))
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

    provider = get_default_provider()
    mode = "ltz_abs_lt_neg" if return_neg_part else "ltz_abs_lt"
    r, m, blk = provider.generate_onehot_cmp(
        n, "ltz", lay.nbits, chunk_bits, mode=mode, device=x.device
    )
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = comm.get().all_reduce(x_flat + r.share)  # round 1: x + r
    c = to_jax(c, dtype=DATATYPE)
    cdf, rest = blk.share[:, : lay.total_words], blk.share[:, lay.total_words :]
    e_3 = fss.reveal_packed_bits(
        onehot_cmp.cdf_ltz_abs_lt_masked_bits(c, w_int, cdf, m.share, lay)
    )
    out = onehot_cmp.cdf_ltz_abs_lt_output_shares(
        c,
        w_int,
        e_3,
        rest,
        r.share,
        lay,
        comm.get().get_rank() == 0,
        with_neg=return_neg_part,
    )
    if return_neg_part:
        z0, check, neg_part = out
        ltz_arr = Array.from_shares(
            z0.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        check_arr = Array.from_shares(
            check.reshape(shape),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        neg_arr = Array.from_shares(
            neg_part.reshape(shape),
            precision=x.precision,
            device=x.device,
            ptype=Ptype.arithmetic,
        )
        return ltz_arr, check_arr, neg_arr
    z0, check = out
    ltz_arr = Array.from_shares(
        z0.reshape(shape), precision=0, device=x.device, ptype=Ptype.arithmetic
    )
    check_arr = Array.from_shares(
        check.reshape(shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )
    return ltz_arr, check_arr


def _onehot_lt_multi(
    x, thresholds, thresholds_are_raw: bool = False, nbits=None, widen=False
):
    """Evaluates `x < threshold` for multiple thresholds in 2 rounds."""
    ringprobe.record("cmp", x.share)
    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    lay, chunk_bits, shape, n = _onehot_setup(
        x, "ltz", nbits=nbits, widen=widen
    )
    if thresholds_are_raw:
        thr_ints = [int(t) for t in thresholds]
    else:
        thr_ints = [
            int(round(float(t) * (1 << x.precision))) for t in thresholds
        ]
    k_thresh = len(thr_ints)
    out_shape = (k_thresh, *shape)
    if n == 0 or k_thresh == 0:
        return Array.from_shares(
            jnp.zeros(out_shape, dtype=DATATYPE),
            precision=0,
            device=x.device,
            ptype=Ptype.arithmetic,
        )

    provider = get_default_provider()
    r, m, blk = provider.generate_onehot_cmp(
        n,
        "ltz",
        lay.nbits,
        chunk_bits,
        mode=f"multi_{k_thresh}",
        device=x.device,
    )
    x_flat = to_jax(x.share, dtype=DATATYPE).reshape(-1)
    c = comm.get().all_reduce(x_flat + r.share)  # round 1: single x + r opening
    c = to_jax(c, dtype=DATATYPE)
    c_list = [c - jnp.int64(t_i) for t_i in thr_ints]
    cdf = blk.share[:, : lay.total_words]
    g_concat = blk.share[:, lay.total_words :]
    e_stack = fss.reveal_packed_bits(
        onehot_cmp.cdf_multi_masked_bits(c_list, cdf, m.share, lay)
    )
    out_shares = onehot_cmp.cdf_multi_output_shares(
        c_list, e_stack, g_concat, lay, comm.get().get_rank() == 0
    )  # shape (k_thresh, n)
    return Array.from_shares(
        out_shares.reshape(out_shape),
        precision=0,
        device=x.device,
        ptype=Ptype.arithmetic,
    )


def _exact_truncmod_with_onehot_cmp(
    lut_in,
    m,
    cmp_in,
    cmp_mode,
    width=None,
    thresholds=None,
    thresholds_are_raw: bool = False,
):
    """Coalesce _exact_truncmod and onehot_cmp into 3 rounds."""
    if (
        not _onehot_active()
        or int(m) <= 0
        or int(cmp_in.share.size) == 0
        or int(lut_in.share.size) == 0
    ):
        from prix.approximations.dispatch import _exact_truncmod

        msb, lsb = _exact_truncmod(lut_in, m)
        if cmp_mode in ("ltz_abs_lt_neg", "ltz_abs_lt"):
            cmp_out = _onehot_ltz_and_abs_lt(
                cmp_in, width, return_neg_part=(cmp_mode == "ltz_abs_lt_neg")
            )
        else:
            cmp_out = _onehot_lt_multi(
                cmp_in, thresholds, thresholds_are_raw=thresholds_are_raw
            )
        return msb, lsb, cmp_out

    from prix import fss
    from prix import onehot_cmp
    from prix.array import Array
    from prix.array import Ptype

    ringprobe.record("trunc_egk", lut_in.share)
    ringprobe.record("cmp", cmp_in.share)

    provider = get_default_provider()
    is_rank0 = comm.get().get_rank() == 0
    m_i = int(m)

    # 1. Truncation pre-reveal on lut_in
    if (
        use_fused_kernels()
        and hasattr(provider, "egk_rng_and_pre")
        and not provider.tracing
        and len(provider.tuple_cache) == 0
    ):
        enc_c_share, r_trunc_sh, b_trunc_sh = provider.egk_rng_and_pre(
            lut_in.share, 62, m_i
        )
    else:
        r_t, r_tp, b_t = provider.egk_trunc_pr_rng(
            lut_in.size(), 62, m_i, device=lut_in.device
        )
        enc_c_share = _egk_pre_reveal(
            lut_in.share, r_t.share, r_tp.share, b_t.share, 62, m_i, is_rank0
        )
        r_trunc_sh, b_trunc_sh = r_t.share, b_t.share

    # 2. Comparison randomness on cmp_in
    lay_cmp, chunk_cmp, shape_cmp, n_cmp = _onehot_setup(cmp_in, "ltz")
    if cmp_mode in ("ltz_abs_lt_neg", "ltz_abs_lt"):
        w_int = int(round(float(width) * (1 << cmp_in.precision)))
        r_cmp, m_cmp, blk_cmp = provider.generate_onehot_cmp(
            n_cmp,
            "ltz",
            lay_cmp.nbits,
            chunk_cmp,
            mode=cmp_mode,
            device=cmp_in.device,
        )
    else:
        thr_ints = [
            int(t)
            if thresholds_are_raw
            else int(round(float(t) * (1 << cmp_in.precision)))
            for t in thresholds
        ]
        k_thresh = len(thr_ints)
        r_cmp, m_cmp, blk_cmp = provider.generate_onehot_cmp(
            n_cmp,
            "ltz",
            lay_cmp.nbits,
            chunk_cmp,
            mode=f"multi_{k_thresh}",
            device=cmp_in.device,
        )

    # 3. Remainder sign-check randomness on lut_in (m_i + 1 bits)
    lay_rem, chunk_rem, shape_lut, n_lut = _onehot_setup(
        lut_in, "ltz", nbits=m_i + 1
    )
    r_rem, m_rem, blk_rem = provider.generate_onehot_cmp(
        n_lut,
        "ltz",
        lay_rem.nbits,
        chunk_rem,
        mode="cmp",
        device=lut_in.device,
    )

    # Round 1: launch both async all_reduce collectives before waiting
    cmp_flat = to_jax(cmp_in.share, dtype=DATATYPE).reshape(-1)
    h_trunc = comm.get().all_reduce(enc_c_share, op="sum", async_op=True)
    h_cmp1 = comm.get().all_reduce(
        cmp_flat + r_cmp.share, op="sum", async_op=True
    )
    c_trunc = h_trunc.wait()
    c_cmp = to_jax(h_cmp1.wait(), dtype=DATATYPE)

    # Local Phase 1
    q_share = _egk_post_reveal(
        c_trunc, r_trunc_sh, b_trunc_sh, 62, m_i, is_rank0
    )
    if ringprobe.ENABLED:
        ringprobe.record_trunc_outcome(
            ringprobe.trunc_tag("trunc_egk"),
            lut_in.share,
            q_share,
            m_i,
            bits=True,
            l=62,
        )
    rem_share = lut_in.share - q_share * jnp.int64(1 << m_i)
    ringprobe.record("cmp", rem_share)
    cdf_cmp = blk_cmp.share[:, : lay_cmp.total_words]
    rest_cmp = blk_cmp.share[:, lay_cmp.total_words :]
    if cmp_mode in ("ltz_abs_lt_neg", "ltz_abs_lt"):
        cmp_bits = onehot_cmp.cdf_ltz_abs_lt_masked_bits(
            c_cmp, w_int, cdf_cmp, m_cmp.share, lay_cmp
        )
    else:
        c_list = [c_cmp - jnp.int64(t_i) for t_i in thr_ints]
        cmp_bits = onehot_cmp.cdf_multi_masked_bits(
            c_list, cdf_cmp, m_cmp.share, lay_cmp
        )

    # Round 2: launch both async collectives before waiting
    rem_flat = to_jax(rem_share, dtype=DATATYPE).reshape(-1)
    h_cmp2 = fss.reveal_packed_bits(cmp_bits, async_op=True)
    h_rem1 = comm.get().all_reduce(
        rem_flat + r_rem.share, op="sum", async_op=True
    )
    e_cmp = h_cmp2.wait()
    c_rem = to_jax(h_rem1.wait(), dtype=DATATYPE)

    # Local Phase 2
    if cmp_mode == "ltz_abs_lt_neg":
        z0, check, neg_part = onehot_cmp.cdf_ltz_abs_lt_output_shares(
            c_cmp,
            w_int,
            e_cmp,
            rest_cmp,
            r_cmp.share,
            lay_cmp,
            is_rank0,
            with_neg=True,
        )
        cmp_out = (
            Array.from_shares(
                z0.reshape(shape_cmp),
                precision=0,
                device=cmp_in.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check.reshape(shape_cmp),
                precision=0,
                device=cmp_in.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                neg_part.reshape(shape_cmp),
                precision=cmp_in.precision,
                device=cmp_in.device,
                ptype=Ptype.arithmetic,
            ),
        )
    elif cmp_mode == "ltz_abs_lt":
        z0, check = onehot_cmp.cdf_ltz_abs_lt_output_shares(
            c_cmp,
            w_int,
            e_cmp,
            rest_cmp,
            r_cmp.share,
            lay_cmp,
            is_rank0,
            with_neg=False,
        )
        cmp_out = (
            Array.from_shares(
                z0.reshape(shape_cmp),
                precision=0,
                device=cmp_in.device,
                ptype=Ptype.arithmetic,
            ),
            Array.from_shares(
                check.reshape(shape_cmp),
                precision=0,
                device=cmp_in.device,
                ptype=Ptype.arithmetic,
            ),
        )
    else:
        out_sh = onehot_cmp.cdf_multi_output_shares(
            c_list, e_cmp, rest_cmp, lay_cmp, is_rank0
        )
        cmp_out = Array.from_shares(
            out_sh.reshape((k_thresh, *shape_cmp)),
            precision=0,
            device=cmp_in.device,
            ptype=Ptype.arithmetic,
        )

    cdf_rem, g_rem = onehot_cmp.split_v2_material(blk_rem.share, lay_rem)
    rem_bits = onehot_cmp.cdf_masked_bits(c_rem, cdf_rem, m_rem.share, lay_rem)

    # Round 3: 1 collective
    e_rem = fss.reveal_packed_bits(rem_bits)
    neg_flat = onehot_cmp.cdf_output_share(
        c_rem, e_rem, g_rem, lay_rem, is_rank0
    )
    neg_share = neg_flat.reshape(shape_lut)
    msb_share = q_share - neg_share
    lsb_share = rem_share + neg_share * jnp.int64(1 << m_i)
    msb = Array.from_shares(
        msb_share,
        precision=lut_in.precision,
        device=lut_in.device,
        ptype=Ptype.arithmetic,
    )
    lsb = Array.from_shares(
        lsb_share,
        precision=lut_in.precision,
        device=lut_in.device,
        ptype=Ptype.arithmetic,
    )
    return msb, lsb, cmp_out


def _secure_int_div(x, y):
    """Compute `[x / y]` for a public nonzero integer with truncation."""
    y_np = np.asarray(y, dtype=np.int64)
    if np.any(y_np == 0):
        raise ZeroDivisionError("Array.div by a public zero")
    neg = y_np < 0
    d = np.abs(y_np)
    res = x.clone()
    if d.ndim == 0 and int(d) & (int(d) - 1) == 0:
        m = int(d).bit_length() - 1
        if m > 0:
            res = res.egk_trunc_pr(62, m)
    else:
        f = int(cfg.encoder.precision_bits)
        k = f + 4 + int(np.ceil(np.log2(float(d.max()))))
        r = np.round(np.ldexp(1.0, k) / d.astype(np.float64)).astype(np.int64)
        res.share = res.share * jnp.asarray(r, dtype=DATATYPE)
        res = res.egk_trunc_pr(62, k)
    if np.any(neg):
        res.share = jnp.where(jnp.asarray(neg), -res.share, res.share)
    return res


def _egk_trunc_pr(x, ring_bits, m, impl_fn=None):
    """Apply secure 1-round truncation by `m` bits."""
    fn = _egk_trunc_pr_impl if impl_fn is None else impl_fn
    y = fn(x, ring_bits, m)
    if ringprobe.ENABLED:
        sig = (
            getattr(cfg.encoder, "trunc_pr", "egk") == "sigma_ars"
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


def _egk_trunc_pr_impl(x, ring_bits, m):
    from prix.array import Array

    if comm.fss_active(getattr(cfg.encoder, "trunc_pr", "egk") == "sigma_ars"):
        from prix import fss

        return fss.sigma_ars_trunc(x, m)
    ringprobe.record("trunc_egk", x.share)
    provider = get_default_provider()
    is_rank0 = comm.get().get_rank() == 0
    if (
        use_fused_kernels()
        and hasattr(provider, "egk_rng_and_pre")
        and not provider.tracing
        and len(provider.tuple_cache) == 0
    ):
        enc_c_share, r_sh, b_sh = provider.egk_rng_and_pre(
            x.share, ring_bits, m
        )
        c = comm.get().all_reduce(enc_c_share, op="sum")
        y_share = _egk_post_reveal(
            c, r_sh, b_sh, int(ring_bits), int(m), is_rank0
        )
        return Array.from_shares(
            y_share, precision=x.precision, device=x.device
        )

    tensor_size = x.size()
    r, r_p, b = provider.egk_trunc_pr_rng(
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


def _rows_dot(gathered, lut):
    """Row-wise dot of `gathered` (n, size) with one or K stacked tables.

    `lut` is (size,) or (K, size); with K tables the n rows are K equal
    blocks and block k uses table k.
    """
    if lut.ndim == 1:
        return jnp.sum(gathered * lut, axis=1)
    k = lut.shape[0]
    g = gathered.reshape((k, -1, gathered.shape[-1]))
    return jnp.sum(g * lut[:, None, :], axis=2).reshape(-1)


@jax.jit
def _lut_gather_dot(one_hot_share, z_revealed, lut):
    size = lut.shape[-1]
    shift_amount = z_revealed % size
    arange = jnp.arange(size, dtype=DATATYPE)
    indices = (arange[None, :] - shift_amount[:, None]) % size
    gathered = jnp.take_along_axis(one_hot_share, indices, axis=1)
    return _rows_dot(gathered, lut)


@jax.jit
def _bior_lut_gather_dot(one_hot_share, z_revealed, luts):
    """`luts` is (2, size), or (K, 2, size) for K stacked windows."""
    size = luts.shape[-1]
    shift_amount = z_revealed % size
    arange = jnp.arange(size, dtype=DATATYPE)
    indices = (arange[None, :] - shift_amount[:, None]) % size
    gathered = jnp.take_along_axis(one_hot_share, indices, axis=1)
    return _rows_dot(gathered, luts[..., 0, :]), _rows_dot(
        gathered, luts[..., 1, :]
    )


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
    provider = get_default_provider()
    shape = x.size()
    x_flat = x.flatten()

    r, one_hot_r = provider.generate_one_hot(
        x_flat.size(), size, device=x.device
    )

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

    provider = get_default_provider()
    luts = to_jax(luts, device=replicated_device(x.device), dtype=DATATYPE)
    _check_stacked_tables(x, luts, 2)
    size = luts.shape[-1]
    shape = x.size()
    x_flat = x.flatten()
    bias = int(bias)
    defer = bool(getattr(cfg.encoder, "bior_defer_shift", False))
    l0, l1 = luts[..., 0, :], luts[..., 1, :]
    if defer:
        from prix.fss.wave import _bior_scale_bits

        f = int(cfg.encoder.precision_bits)
        s_out = _bior_scale_bits(bias) if bias > 0 else 0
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

    r, one_hot_r = provider.generate_one_hot(
        x_flat.size(), size, device=x.device
    )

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
            result = lut.egk_trunc_pr(62, bias)
            result = result.reshape(shape)
            result.precision = x.precision
    return result


def _evaluate_embed(x, embed_share, embed_obj=None):
    """Evaluate an embedding lookup using secret-shared indices x."""
    from prix.array import Array
    from prix.array import IgnoreEncodings

    provider = get_default_provider()
    size = embed_share.shape[0]
    shape = x.size() + (embed_share.shape[1],)
    x_flat = x.flatten()

    embed = Array.from_shares(embed_share, precision=0, device=x.device)
    if embed_obj is not None and getattr(embed_obj, "_is_parameter", False):
        embed._is_parameter = True
        embed._plain_encoded = getattr(embed_obj, "_plain_encoded", None)
        embed._wview = getattr(embed_obj, "_wview", None)
        embed._w_src = getattr(embed_obj, "_w_src", 0)
    r, one_hot_r = provider.generate_one_hot(
        x_flat.size(), size, device=x.device
    )

    with IgnoreEncodings([x_flat, r]):
        z = x_flat - r
        shift_amount = z.reveal() % size

    if shift_amount.ndim > 0 and shift_amount.size > 0:
        arange = jnp.arange(size, dtype=DATATYPE)
        indices = (arange[None, :] - shift_amount[:, None]) % size
        one_hot_r = one_hot_r.gather(1, indices)
        lookup = one_hot_r.matmul(embed)
    else:
        one_hot_r = one_hot_r.roll(int(shift_amount.item()))
        lookup = one_hot_r.matmul(embed)
    return lookup.reshape(shape)


def _shuffle(x):
    provider = get_default_provider()
    permutation, inv_permutation = provider.generate_permutation(
        x.size(0), device=x.device
    )
    return x[permutation], inv_permutation


def _unshuffle(x, inv_permutation):
    return x[inv_permutation]

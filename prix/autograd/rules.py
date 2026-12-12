#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Backward rules for `prix.autograd`.

Three kinds of entries:
  RULES      name -> rule with `forward(ctx, fn, *args, **kwargs)` (runs the
             original method `fn` under no_grad and may save values in
             `ctx.saved`) and `backward(ctx, g)`, which returns
             `(input Array, gradient)` pairs.
  OVERRIDES  name -> `override(fn, *args, **kwargs)`: when an input requires
             grad, the method is computed as a composite of differentiable
             operations instead (e.g. conv2d as im2col + matmul, max as argmax
             one-hot * x), so its gradient follows from theirs. Returning
             NotImplemented falls back to RULES.
  UNSUPPORTED / INPLACE   raise when an input requires grad.

Gradients are built from PriX operations, so each mode computes them with its
own approximations; e.g. GeLU'(x) = Phi(x) + x phi(x) uses the mode's erf and
exp, and ReLU in Beaver modes reuses the forward comparison (relu = x*(x >= 0)).
"""

import math

import jax.numpy as jnp
import numpy as np

from prix.config import cfg

RULES = {}
OVERRIDES = {}
NEW_METHODS = {}
UNSUPPORTED = {
    "evaluate_lut",
    "evaluate_bior_lut",
    "take",
    "trace",
    "cos",
    "sin",
    "cossin",
    "__setitem__",
}
INPLACE = {
    "add_",
    "sub_",
    "mul_",
    "div_",
    "neg_",
    "square_",
    "copy_",
    "__iadd__",
    "__isub__",
    "__imul__",
    "__itruediv__",
}


class _Rule:
    def __init__(self, backward, forward=None):
        self.backward = backward
        self._forward = forward

    def forward(self, ctx, fn, *args, **kwargs):
        if self._forward is not None:
            return self._forward(ctx, fn, *args, **kwargs)
        return fn(*args, **kwargs)


def rule(*names, forward=None):
    """Register a backward rule (and optional forward hook) for `names`."""

    def deco(bwd):
        for n in names:
            RULES[n] = _Rule(bwd, forward)
        return bwd

    return deco


def override(*names):
    """Register a composite differentiable override for `names`."""

    def deco(fn):
        for n in names:
            OVERRIDES[n] = fn
        return fn

    return deco


def _is_array(x):
    from prix.array import Array

    return isinstance(x, Array)


def _shape(x):
    if _is_array(x):
        return tuple(x.share.shape)
    return tuple(np.shape(x))


def _unbroadcast(g, shape):
    """Sum `g` over axes that broadcasting added or expanded from `shape`."""
    shape = tuple(shape)
    gs = _shape(g)
    if gs == shape:
        return g
    lead = len(gs) - len(shape)
    axes = list(range(lead))
    for i, s in enumerate(shape):
        if s == 1 and gs[lead + i] != 1:
            axes.append(lead + i)
    if axes:
        g = g.sum(dim=tuple(axes), keepdim=True)
    if lead:
        g = g.reshape(shape)
    elif _shape(g) != shape:
        g = g.reshape(shape)
    return g


def _from_share(like, share):
    from prix.array import Array

    return Array.from_shares(
        share, precision=like.precision, device=like.device
    )


def _zeros_share(shape):
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode
    from prix.encoder import DATATYPE

    if is_symbolic_mode():
        return _MetaShare(tuple(shape), np.int64)
    return jnp.zeros(tuple(shape), dtype=DATATYPE)


# ----------------------------------------------------------------------------
# Arithmetic
# ----------------------------------------------------------------------------


@rule("add")
def _add_bwd(ctx, g):
    x, y = ctx.args[0], ctx.args[1]
    out = [(x, _unbroadcast(g, _shape(x)))]
    if _is_array(y):
        out.append((y, _unbroadcast(g, _shape(y))))
    return out


@rule("sub")
def _sub_bwd(ctx, g):
    x, y = ctx.args[0], ctx.args[1]
    out = [(x, _unbroadcast(g, _shape(x)))]
    if _is_array(y):
        out.append((y, _unbroadcast(-g, _shape(y))))
    return out


@rule("__rsub__")
def _rsub_bwd(ctx, g):  # other - x with public other
    x = ctx.args[0]
    return [(x, _unbroadcast(-g, _shape(x)))]


@rule("neg")
def _neg_bwd(ctx, g):
    return [(ctx.args[0], -g)]


@rule("clone")
def _identity_bwd(ctx, g):
    return [(ctx.args[0], g)]


def _mul_public(g, y):
    if isinstance(y, (int, np.integer)):
        return g * int(y)
    return g * y


@rule("mul", "__rmul__")
def _mul_bwd(ctx, g):
    x, y = ctx.args[0], ctx.args[1]
    if _is_array(y):
        out = []
        if x.requires_grad:
            out.append((x, _unbroadcast(g * y, _shape(x))))
        if y.requires_grad:
            out.append((y, _unbroadcast(g * x, _shape(y))))
        return out
    return [(x, _unbroadcast(_mul_public(g, y), _shape(x)))]


@override("div")
def _div_override(fn, x, y):
    if _is_array(y):
        return x * y.reciprocal()
    return NotImplemented


@rule("div")
def _div_bwd(ctx, g):  # public divisor
    x, y = ctx.args[0], ctx.args[1]
    return [(x, _unbroadcast(g.div(y), _shape(x)))]


@rule("square")
def _square_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, (g * x) * 2)]


@rule("trunc_pr")
def _trunc_pr_bwd(ctx, g):  # x / 2^m
    x, m = (
        ctx.args[0],
        int(ctx.args[2] if len(ctx.args) > 2 else ctx.kwargs["m"]),
    )
    return [(x, g.trunc_pr(62, m))]


def _swap_last(a):
    if _is_array(a):
        return a.transpose(-2, -1)
    return jnp.swapaxes(jnp.asarray(a), -2, -1)


@override("matmul", "__matmul__")
def _matmul_override(fn, x, y, scale=None):
    if scale is not None:
        return x.matmul(y) * scale
    # 1-D operands: promote to 2-D for the 2-D rule, then drop added axes.
    if x.dim() >= 2 and np.ndim(y.share if _is_array(y) else y) >= 2:
        return NotImplemented
    xd = x.dim()
    yd = y.dim() if _is_array(y) else np.ndim(y)
    x2 = x.unsqueeze(0) if xd == 1 else x
    y2 = (
        (
            y.unsqueeze(-1)
            if _is_array(y)
            else jnp.expand_dims(jnp.asarray(y), -1)
        )
        if yd == 1
        else y
    )
    out = x2.matmul(y2)
    if xd == 1:
        out = out.squeeze(-2)
    if yd == 1:
        out = out.squeeze(-1)
    return out


@rule("matmul", "__matmul__")
def _matmul_bwd(ctx, g):
    x, y = ctx.args[0], ctx.args[1]
    shared_wid = getattr(y, "_shared_weight_id", None)
    out = []
    if x.requires_grad:
        yt = _swap_last(y)
        if shared_wid is not None and _is_array(yt):
            yt._shared_weight_id = shared_wid
        out.append((x, _unbroadcast(g.matmul(yt), _shape(x))))
    if _is_array(y) and y.requires_grad:
        y_sh = _shape(y)
        x_sh = _shape(x)
        g_sh = _shape(g)
        if (
            len(y_sh) == 2
            and len(x_sh) > 2
            and len(g_sh) == len(x_sh)
            and x_sh[:-2] == g_sh[:-2]
        ):
            n_rows = int(np.prod(x_sh[:-1]))
            lhs = _swap_last(x.reshape(n_rows, x_sh[-1]))
            rhs = g.reshape(n_rows, g_sh[-1])
        else:
            lhs = _swap_last(x)
            rhs = g
        dw = None
        if shared_wid is not None:
            from prix.distributed.pipeline import staggered_dw_matmul

            dw = staggered_dw_matmul(lhs, rhs)
        if dw is None:
            dw = lhs.matmul(rhs)
        out.append((y, _unbroadcast(dw, y_sh)))
    return out


@override("__rmatmul__")
def _rmatmul_override(fn, x, other):
    if _is_array(other):
        return other.matmul(x)
    if x.dim() >= 2 and np.ndim(other) >= 2:
        return NotImplemented
    od, xd = np.ndim(other), x.dim()
    o2 = jnp.expand_dims(jnp.asarray(other), 0) if od == 1 else other
    x2 = x.unsqueeze(-1) if xd == 1 else x
    out = x2.__rmatmul__(o2)
    if od == 1:
        out = out.squeeze(-2)
    if xd == 1:
        out = out.squeeze(-1)
    return out


@rule("__rmatmul__")
def _rmatmul_bwd(ctx, g):  # public other @ x
    x, other = ctx.args[0], ctx.args[1]
    return [(x, _unbroadcast(g.__rmatmul__(_swap_last(other)), _shape(x)))]


@rule("dot")
def _dot_bwd(ctx, g):
    x, y = ctx.args[0], ctx.args[1]
    w = ctx.args[2] if len(ctx.args) > 2 else ctx.kwargs.get("weights")
    if w is not None:
        raise NotImplementedError(
            "autograd for dot(weights=...) is not supported"
        )
    out = []
    if x.requires_grad:
        out.append((x, _unbroadcast(g * y, _shape(x))))
    if _is_array(y) and y.requires_grad:
        out.append((y, _unbroadcast(g * x, _shape(y))))
    return out


# ----------------------------------------------------------------------------
# Reductions and shape operations (local, no communication)
# ----------------------------------------------------------------------------


def _norm_dims(dim, ndim):
    if dim is None:
        return tuple(range(ndim))
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    return tuple(sorted(d % ndim for d in dims))


def _reduce_args(ctx):
    a, k = ctx.args, ctx.kwargs
    dim = a[1] if len(a) > 1 else k.get("dim", k.get("axis"))
    keepdim = (
        a[2]
        if len(a) > 2
        else (
            k.get("keepdims")
            if k.get("keepdims") is not None
            else k.get("keepdim", False)
        )
    )
    return dim, bool(keepdim)


def _expand_back(g, x_shape, dim, keepdim, device=None):
    import jax

    dims = _norm_dims(dim, len(x_shape))
    if not keepdim and dim is not None:
        for d in dims:
            g = g.unsqueeze(d)
    elif dim is None and not keepdim:
        g = g.reshape((1,) * len(x_shape)) if len(x_shape) else g
    out = g.expand(x_shape) if len(x_shape) else g
    if (
        isinstance(device, jax.sharding.NamedSharding)
        and getattr(out, "device", None) != device
    ):
        from prix.distributed.sharding import shard_array

        out = shard_array(out, device)
    return out


@rule("sum")
def _sum_bwd(ctx, g):
    x = ctx.args[0]
    dim, keepdim = _reduce_args(ctx)
    return [(x, _expand_back(g, _shape(x), dim, keepdim, device=x.device))]


@rule("mean")
def _mean_bwd(ctx, g):
    x = ctx.args[0]
    dim, keepdim = _reduce_args(ctx)
    n = (
        int(np.prod([_shape(x)[d] for d in _norm_dims(dim, len(_shape(x)))]))
        if _shape(x)
        else 1
    )
    gx = _expand_back(g, _shape(x), dim, keepdim, device=x.device)
    return [(x, gx.div(n) if n > 1 else gx)]


@rule("cumsum")
def _cumsum_bwd(ctx, g):
    x = ctx.args[0]
    dim = ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs.get("dim", 0)
    return [(x, g.flip(dim).cumsum(dim).flip(dim))]


@rule("reshape", "view", "flatten", "squeeze", "unsqueeze")
def _reshape_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, g.reshape(_shape(x)))]


@rule("transpose")
def _transpose_bwd(ctx, g):
    x, a, k = ctx.args[0], ctx.args, ctx.kwargs
    d0 = a[1] if len(a) > 1 else k.get("dim0", 0)
    d1 = a[2] if len(a) > 2 else k.get("dim1", 1)
    if isinstance(d0, (tuple, list)):
        inv = tuple(int(i) for i in np.argsort([d % x.dim() for d in d0]))
        return [(x, g.permute(inv))]
    return [(x, g.transpose(d0, d1))]


@rule("t")
def _t_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, g.t() if x.dim() == 2 else g)]


@rule("permute")
def _permute_bwd(ctx, g):
    x = ctx.args[0]
    dims = ctx.args[1:]
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
        dims = tuple(dims[0])
    inv = tuple(int(i) for i in np.argsort([d % x.dim() for d in dims]))
    return [(x, g.permute(inv))]


@rule("expand")
def _expand_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, _unbroadcast(g, _shape(x)))]


@rule("repeat")
def _repeat_bwd(ctx, g):
    x = ctx.args[0]
    sizes = ctx.args[1:]
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = tuple(sizes[0])
    xs = _shape(x)
    xs_p = (1,) * (len(sizes) - len(xs)) + xs
    inter = []
    for r, s in zip(sizes, xs_p, strict=True):
        inter += [int(r), int(s)]
    gx = g.reshape(tuple(inter)).sum(dim=tuple(range(0, len(inter), 2)))
    return [(x, gx.reshape(xs))]


@rule("roll")
def _roll_bwd(ctx, g):
    x = ctx.args[0]
    shifts = ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs["shifts"]
    dims = ctx.args[2] if len(ctx.args) > 2 else ctx.kwargs.get("dims")
    neg = (
        tuple(-int(s) for s in shifts)
        if isinstance(shifts, (tuple, list))
        else -int(shifts)
    )
    return [(x, g.roll(neg, dims))]


@rule("flip")
def _flip_bwd(ctx, g):
    x = ctx.args[0]
    dims = ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs["dims"]
    return [(x, g.flip(dims))]


@rule("narrow")
def _narrow_bwd(ctx, g):
    x, dim, start, length = (list(ctx.args) + [None] * 4)[:4]
    dim = ctx.kwargs.get("dim", dim)
    start = ctx.kwargs.get("start", start)
    idx = [slice(None)] * x.dim()
    idx[dim] = slice(
        int(start), int(start) + int(ctx.kwargs.get("length", length))
    )
    return [
        (x, _from_share(g, _zeros_share(_shape(x)).at[tuple(idx)].set(g.share)))
    ]


def _norm_index(index):
    if isinstance(index, tuple):
        return tuple(
            jnp.asarray(i) if isinstance(i, list) else i for i in index
        )
    if isinstance(index, list):
        return jnp.asarray(index)
    return index


@rule("__getitem__")
def _getitem_bwd(ctx, g):
    x, index = ctx.args[0], _norm_index(ctx.args[1])
    return [(x, _from_share(g, _zeros_share(_shape(x)).at[index].add(g.share)))]


def _embed_forward(
    ctx,
    fn,
    x,
    embed,
    method=None,
    *,
    _encoded_table=None,
    _encoded_kbits=None,
):
    if _is_array(x) and x.requires_grad:
        raise NotImplementedError(
            "Array.evaluate_embed does not support gradients with respect to "
            "indices"
        )
    from prix.protocols import _evaluate_embed

    need_grad = _is_array(embed) and embed.requires_grad
    if not need_grad:
        return _evaluate_embed(
            x,
            embed,
            method=method,
            return_one_hot=False,
            encoded_table=_encoded_table,
            encoded_kbits=_encoded_kbits,
        )
    out, oh = _evaluate_embed(
        x,
        embed,
        method=method,
        return_one_hot=True,
        encoded_table=_encoded_table,
        encoded_kbits=_encoded_kbits,
    )
    ctx.saved["oh"] = oh
    return out


@rule("evaluate_embed", forward=_embed_forward)
def _embed_bwd(ctx, g):
    embed = ctx.args[1]
    if not (_is_array(embed) and embed.requires_grad):
        return []
    if g.nelement() == 0:
        return [(embed, _from_share(embed, _zeros_share(_shape(embed))))]
    oh = ctx.saved["oh"]
    d = embed.size(1)
    return [(embed, oh.t().matmul(g.reshape(-1, d)))]


@rule("index_select")
def _index_select_bwd(ctx, g):
    x, dim, index = ctx.args[0], ctx.args[1], ctx.args[2]
    idx = jnp.asarray(index, dtype=jnp.int64).reshape(-1)
    full = [slice(None)] * x.dim()
    full[dim % x.dim()] = idx
    return [
        (
            x,
            _from_share(
                g, _zeros_share(_shape(x)).at[tuple(full)].add(g.share)
            ),
        )
    ]


@rule("gather")
def _gather_bwd(ctx, g):
    x, dim, index = ctx.args[0], ctx.args[1], ctx.args[2]
    if _is_array(index):
        raise TypeError(
            "Array.gather backward does not support secret-shared indices"
        )
    idx = jnp.asarray(index, dtype=jnp.int64)
    dim = dim % x.dim()
    grids = jnp.meshgrid(*[jnp.arange(n) for n in idx.shape], indexing="ij")
    full = tuple(idx if a == dim else grids[a] for a in range(x.dim()))
    return [(x, _from_share(g, _zeros_share(_shape(x)).at[full].add(g.share)))]


@rule("pad")
def _pad_bwd(ctx, g):
    x, pad = ctx.args[0], ctx.args[1]
    value = ctx.args[2] if len(ctx.args) > 2 else ctx.kwargs.get("value", 0)
    if isinstance(pad[0], (tuple, list)):
        pad_width = list(pad)
    else:
        pad_width = [(0, 0)] * x.dim()
        for i in range(0, len(pad), 2):
            pad_width[x.dim() - 1 - (i // 2)] = (pad[i], pad[i + 1])
    gs = _shape(g)
    idx = tuple(slice(lo, gs[a] - hi) for a, (lo, hi) in enumerate(pad_width))
    gx = _from_share(g, g.share[idx])
    out = [(x, gx)]
    if _is_array(value) and value.requires_grad:
        out.append((value, g.sum() - gx.sum()))
    return out


def _cat_forward(ctx, fn, tensors, dim=0, axis=None):
    ctx.saved["sizes"] = [
        t.size(dim if axis is None else axis) for t in tensors
    ]
    return fn(tensors, dim=dim, axis=axis)


@rule("cat", forward=_cat_forward)
def _cat_bwd(ctx, g):
    tensors = ctx.args[0] if ctx.args else ctx.kwargs["tensors"]
    dim = (
        ctx.kwargs.get("axis")
        if ctx.kwargs.get("axis") is not None
        else (ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs.get("dim", 0))
    )
    out, start = [], 0
    for t, n in zip(tensors, ctx.saved["sizes"], strict=True):
        if t.nelement() > 0:
            out.append((t, g.narrow(dim, start, n)))
            start += n
    return out


@rule("stack")
def _stack_bwd(ctx, g):
    tensors = ctx.args[0] if ctx.args else ctx.kwargs["tensors"]
    dim = (
        ctx.kwargs.get("axis")
        if ctx.kwargs.get("axis") is not None
        else (ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs.get("dim", 0))
    )
    d = dim % g.dim()
    return [(t, g.narrow(d, i, 1).squeeze(d)) for i, t in enumerate(tensors)]


@override("split")
def _split_override(fn, x, split_size, dim=0):
    n = x.size(dim)
    if isinstance(split_size, int):
        if split_size <= 0:
            return (x.clone(),)
        sizes = [min(split_size, n - s) for s in range(0, n, split_size)]
    else:
        sizes = [int(s) for s in split_size]
    out, start = [], 0
    for s in sizes:
        out.append(x.narrow(dim, start, s))
        start += s
    return tuple(out)


# ----------------------------------------------------------------------------
# Nonlinear functions (rules use the saved output where possible)
# ----------------------------------------------------------------------------


@rule("exp")
def _exp_bwd(ctx, g):
    return [(ctx.args[0], g * ctx.out)]


@rule("log")
def _log_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, g * x.reciprocal())]


@rule("reciprocal")
def _reciprocal_bwd(ctx, g):
    return [(ctx.args[0], -(g * ctx.out.square()))]


@rule("sqrt")
def _sqrt_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, (g * x.inv_sqrt()) * 0.5)]


@rule("inv_sqrt")
def _inv_sqrt_bwd(ctx, g):  # d/dx (s * x^(-1/2)) = -(s * x^(-3/2)) / 2
    y = ctx.out
    s = float(ctx.kwargs.get("_out_scale", 1.0))
    coef = -0.5 if s == 1.0 else -0.5 / (s * s)
    return [(ctx.args[0], ((g * y) * y.square()) * coef)]


@rule("sigmoid")
def _sigmoid_bwd(ctx, g):
    y = ctx.out
    return [(ctx.args[0], g * (y - y.square()))]


@rule("tanh")
def _tanh_bwd(ctx, g):
    y = ctx.out
    return [(ctx.args[0], g - g * y.square())]


def _exp_neg(t):
    """Compute exp(-t) for t >= 0, clamping at 256 under limit exp.

    Under CrypTen's limit exp, the base turns negative below -2^iterations, and
    exp(-256) is 0 anyway.
    """
    ecfg = getattr(cfg.functions, "exp", None)
    if ecfg is not None and getattr(ecfg, "method", None) == "limit":
        t = t - (t - 256.0).relu()
    return (-t).exp()


@rule("erf")
def _erf_bwd(ctx, g):
    x = ctx.args[0]
    return [(x, (g * _exp_neg(x.square())) * (2.0 / math.sqrt(math.pi)))]


@rule("gelu")
def _gelu_bwd(ctx, g):  # Phi(x) + x phi(x)
    x = ctx.args[0]
    cdf = ((x * (1.0 / math.sqrt(2.0))).erf() + 1.0) * 0.5
    pdf = _exp_neg(x.square() * 0.5) * (1.0 / math.sqrt(2.0 * math.pi))
    return [(x, g * (cdf + x * pdf))]


@rule("silu")
def _silu_bwd(ctx, g):  # s (1 + x (1 - s))
    x = ctx.args[0]
    s = x.sigmoid()
    return [(x, g * (s * ((x - x * s) + 1.0)))]


def _beaver_relu():
    return getattr(cfg.mpc, "protocol", "beaver") != "fss"


@override("relu")
def _relu_override(fn, x):
    if (
        _beaver_relu()
    ):  # same protocol as Array.relu: x * (x >= 0), mask reused by backward
        return x * x.ge(0)
    return NotImplemented


@rule("relu")
def _relu_bwd(ctx, g):  # FSS ReLU: one extra comparison for the mask
    x = ctx.args[0]
    return [(x, g * x.ge(0))]


def _softmax_dim(ctx):
    return ctx.args[1] if len(ctx.args) > 1 else ctx.kwargs.get("dim", -1)


@rule("softmax")
def _softmax_bwd(ctx, g):
    y, dim = ctx.out, _softmax_dim(ctx)
    gy = g * y
    return [(ctx.args[0], gy - y * gy.sum(dim=dim, keepdim=True))]


@rule("log_softmax")
def _log_softmax_bwd(ctx, g):
    dim = _softmax_dim(ctx)
    ls = ctx.out
    # Clamp <= 0 before exp: LUT all_neg exp returns ~0 on positive overshoot.
    y = (ls - ls.relu()).exp()
    return [(ctx.args[0], g - y * g.sum(dim=dim, keepdim=True))]


@override("max")
def _max_override(
    fn,
    x,
    dim=None,
    keepdim=False,
    one_hot=True,
    return_argmax=True,
    _cmp_nbits=None,
):
    if dim is None:
        return (x * x.argmax(one_hot=True)).sum()
    a = x.argmax(dim=dim, keepdim=True, one_hot=True)
    m = (x * a).sum(dim=dim, keepdim=keepdim)
    if not return_argmax:
        return m
    if one_hot:
        return m, a
    from prix.approximations import _one_hot_to_index

    return m, _one_hot_to_index(a, dim, keepdim, x.device)


# ----------------------------------------------------------------------------
# Convolution and pooling via im2col (unfold is gather; transpose is scatter)
# ----------------------------------------------------------------------------


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _unfold_index(H, W, k, s, p, d):
    oh = (H + 2 * p[0] - d[0] * (k[0] - 1) - 1) // s[0] + 1
    ow = (W + 2 * p[1] - d[1] * (k[1] - 1) - 1) // s[1] + 1
    ii = (jnp.arange(oh) * s[0])[:, None, None, None] + (
        jnp.arange(k[0]) * d[0]
    )[None, None, :, None]
    jj = (jnp.arange(ow) * s[1])[None, :, None, None] + (
        jnp.arange(k[1]) * d[1]
    )[None, None, None, :]
    R = jnp.broadcast_to(ii, (oh, ow, k[0], k[1])).reshape(oh, ow, k[0] * k[1])
    C = jnp.broadcast_to(jj, (oh, ow, k[0], k[1])).reshape(oh, ow, k[0] * k[1])
    return R, C, oh, ow


def _unfold2d(x, kernel_size, stride=1, padding=0, dilation=1, pad_value=0.0):
    """Extract (N, C, oh, ow, kh*kw) patches with scatter-add backward."""
    from prix.diagnostics.cost_model import _MetaShare
    from prix.encoder import encode

    k, s, p, d = (
        _pair(kernel_size),
        _pair(stride),
        _pair(padding),
        _pair(dilation),
    )
    share = x.share
    R, C, oh, ow = _unfold_index(share.shape[-2], share.shape[-1], k, s, p, d)
    out = x.clone()
    if isinstance(share, _MetaShare):
        xp_shape = (
            share.shape[0],
            share.shape[1],
            share.shape[2] + 2 * p[0],
            share.shape[3] + 2 * p[1],
        )
        out.share = _MetaShare(
            (share.shape[0], share.shape[1], oh, ow, k[0] * k[1]), share.dtype
        )
    else:
        pv = 0
        if pad_value and x.rank == 0:
            pv = int(encode(pad_value, precision=x.precision).item())
        xp = jnp.pad(
            share,
            [(0, 0), (0, 0), (p[0], p[0]), (p[1], p[1])],
            constant_values=pv,
        )
        xp_shape = tuple(xp.shape)
        out.share = xp[:, :, R, C]
    if x.requires_grad and _grad_on():
        from prix.autograd import engine as autograd

        ctx = autograd.Context((x,), {})
        ctx.inputs = (x,)
        ctx.saved.update(
            shape=xp_shape,
            R=R,
            C=C,
            p=p,
            H=share.shape[-2],
            W=share.shape[-1],
        )
        autograd._mark(out, autograd.Node("unfold2d", _unfold_bwd, ctx))
    return out


def _unfold_bwd(ctx, g):
    from prix.diagnostics.cost_model import _MetaShare

    sv = ctx.saved
    if isinstance(g.share, _MetaShare):
        crop = _MetaShare(
            (sv["shape"][0], sv["shape"][1], sv["H"], sv["W"]), g.share.dtype
        )
        return [(ctx.inputs[0], _from_share(g, crop))]
    full = _zeros_share(sv["shape"]).at[:, :, sv["R"], sv["C"]].add(g.share)
    p = sv["p"]
    crop = full[:, :, p[0] : p[0] + sv["H"], p[1] : p[1] + sv["W"]]
    return [(ctx.inputs[0], _from_share(g, crop))]


def _grad_on():
    from prix import autograd

    return autograd.is_grad_enabled()


def _conv_kwargs(args, kwargs):
    names = ("stride", "padding", "dilation", "groups")
    vals = dict(zip(names, (1, 0, 1, 1), strict=True))
    vals.update(dict(zip(names, args, strict=False)))
    vals.update({k: v for k, v in kwargs.items() if k in names})
    return vals


@override("conv2d")
def _conv2d_override(fn, x, kernel, *args, **kwargs):
    kw = _conv_kwargs(args, kwargs)
    if kw["groups"] != 1:
        raise NotImplementedError(
            "autograd for grouped conv2d is not supported"
        )
    squeeze = x.dim() == 3
    xi = x.unsqueeze(0) if squeeze else x
    cout, cin, kh, kw_ = _shape(kernel)
    patches = _unfold2d(
        xi, (kh, kw_), kw["stride"], kw["padding"], kw["dilation"]
    )
    N, C, oh, ow, K = _shape(patches)
    cols = patches.permute(0, 2, 3, 1, 4).reshape(N * oh * ow, C * K)
    wmat = (
        kernel.reshape(cout, cin * kh * kw_)
        if _is_array(kernel)
        else jnp.reshape(jnp.asarray(kernel), (cout, -1))
    )
    out = (
        cols.matmul(_swap_last(wmat))
        .reshape(N, oh, ow, cout)
        .permute(0, 3, 1, 2)
    )
    return out.squeeze(0) if squeeze else out


@override("conv1d")
def _conv1d_override(fn, x, kernel, *args, **kwargs):
    kw = _conv_kwargs(args, kwargs)
    x2 = x.unsqueeze(-2)
    k2 = (
        kernel.unsqueeze(-2)
        if _is_array(kernel)
        else jnp.expand_dims(jnp.asarray(kernel), -2)
    )

    def one(v):
        return (1, v) if isinstance(v, int) else (1, v[0])

    def zero(v):
        return (0, v) if isinstance(v, int) else (0, v[0])

    out = x2.conv2d(
        k2,
        stride=one(kw["stride"]),
        padding=zero(kw["padding"]),
        dilation=one(kw["dilation"]),
        groups=kw["groups"],
    )
    return out.squeeze(-2)


@override("avg_pool2d")
def _avg_pool2d_override(
    fn, x, kernel_size, stride=None, padding=0, ceil_mode=False
):
    if ceil_mode:
        return NotImplemented
    squeeze = x.dim() == 3
    xi = x.unsqueeze(0) if squeeze else x
    k = _pair(kernel_size)
    out = _unfold2d(xi, k, k if stride is None else stride, padding).mean(
        dim=-1
    )
    return out.squeeze(0) if squeeze else out


@override("max_pool2d")
def _max_pool2d_override(
    fn,
    x,
    kernel_size,
    padding=0,
    stride=None,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
):
    if ceil_mode:
        return NotImplemented
    squeeze = x.dim() == 3
    xi = x.unsqueeze(0) if squeeze else x
    k = _pair(kernel_size)
    from prix import comparisons

    cmp_bound = comparisons.cmp_bit_bound()
    pad_shift = min(
        24 + max(0, min(int(x.precision), 30)),
        max(0, cmp_bound - 2),
    )
    big = float(2 ** (pad_shift - int(x.precision)))
    patches = _unfold2d(
        xi,
        k,
        k if stride is None else stride,
        padding,
        dilation,
        pad_value=-big,
    )
    m, a = patches.max(dim=-1, one_hot=True)
    if squeeze:
        m = m.squeeze(0)
        a = a.squeeze(0)
    if return_indices:
        return m, a.reshape(_shape(m) + k)
    return m


# ----------------------------------------------------------------------------
# New Array methods: fused losses
# ----------------------------------------------------------------------------


def _xent_forward(ctx, fn, x, target, dim=-1):
    ls = x.log_softmax(dim=dim)
    # Only compute and save softmax for backward when gradients are active.
    if fn is not None:
        # log-softmax is <= 0, but its approximation can come out slightly
        # positive at the top class, where exp (tabulated for x <= 0 in LUT
        # modes) would return ~0: clamp at 0 first.
        ctx.saved["sm"] = (ls - ls.relu()).exp()
        ctx.saved["ls"] = ls
    n = int(np.prod(_shape(x))) // _shape(x)[dim] if x.dim() > 1 else 1
    ctx.saved["n"] = n
    return -(ls * target).sum().div(n) if n > 1 else -(ls * target).sum()


def cross_entropy(self, target, dim=-1):
    """Mean cross-entropy of logits `self` against one-hot / soft `target`."""
    ctx = type("C", (), {"saved": {}})()
    return _xent_forward(ctx, None, self, target, dim)


@rule("cross_entropy", forward=_xent_forward)
def _xent_bwd(ctx, g):  # (softmax(x) - target) / n
    x, target = ctx.args[0], ctx.args[1]
    n = ctx.saved["n"]
    out = []
    if x.requires_grad:
        d = ctx.saved["sm"] - target
        if n > 1:
            d = d.div(n)
        out.append((x, d * g))
    if _is_array(target) and target.requires_grad:
        gt = -ctx.saved["ls"]
        if n > 1:
            gt = gt.div(n)
        out.append((target, _unbroadcast(gt * g, _shape(target))))
    return out


def _bce_logits_forward(ctx, fn, x, target):
    s = x.sigmoid()
    ctx.saved["s"] = s
    n = x.nelement()
    # log(1 + e^x) - t * x, using
    # softplus(x) = x + softplus(-x) = -log(sigmoid(-x))
    loss = (-((1 - s).log()) - target * x).sum()
    return loss.div(n) if n > 1 else loss


def binary_cross_entropy_with_logits(self, target):
    """Mean binary cross-entropy of logits `self` against targets in [0, 1]."""
    ctx = type("C", (), {"saved": {}})()
    return _bce_logits_forward(ctx, None, self, target)


@rule("binary_cross_entropy_with_logits", forward=_bce_logits_forward)
def _bce_logits_bwd(ctx, g):  # (sigmoid(x) - t) / n
    x, target = ctx.args[0], ctx.args[1]
    n = x.nelement()
    out = []
    if x.requires_grad:
        d = ctx.saved["s"] - target
        out.append((x, (d.div(n) if n > 1 else d) * g))
    if _is_array(target) and target.requires_grad:
        gt = -x
        out.append(
            (
                target,
                _unbroadcast((gt.div(n) if n > 1 else gt) * g, _shape(target)),
            )
        )
    return out


NEW_METHODS["cross_entropy"] = cross_entropy
NEW_METHODS["binary_cross_entropy_with_logits"] = (
    binary_cross_entropy_with_logits
)

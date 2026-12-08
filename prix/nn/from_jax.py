#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`prix.nn.from_jax`: run a JAX model privately.

    apply = lambda params, x: flax_module.apply(params, x)
    model = prix.nn.from_jax(apply, params, example_x).make_private(src=0)
    y = model(prix.array(x, src=1))

The function is traced once with `jax.make_jaxpr` on the example inputs,
which gives the model as a list of JAX primitives (independent of the library
that built it). Every leaf of `params` becomes a parameter of the returned
`prix.nn.Module` (secret-shared by `.make_private()`, trainable after
`.train()`); arrays the function closes over are treated as weights too, unless
`private_consts=False`. Each primitive is then evaluated with the matching PriX
operation:

  - arithmetic: add, sub, mul, div, neg, integer_pow, square, max / min (ReLU
    patterns), dot_general (any contraction and batch dimensions),
    conv_general_dilated (any layout);
  - nonlinear: exp, log, logistic, tanh, erf, erfc, rsqrt, sqrt, comparisons,
    select_n;
  - reductions: reduce_sum, reduce_max, reduce_min (secure max), cumsum,
    argmax-free softmax;
  - structure: reshape, transpose, broadcast_in_dim, squeeze, expand_dims,
    concatenate, slice, pad, rev, gather / dynamic_slice with public indices,
    convert_element_type, stop_gradient;
  - calls: jit / pjit / closed_call / custom_jvp_call / custom_vjp_call are
    evaluated recursively; jax.nn.relu / silu / sigmoid / gelu are recognised by
    name and use PriX's own approximations.

Computations on public values only (shapes, index arithmetic, constants) run
as ordinary JAX. Unsupported primitives raise NotImplementedError naming the
primitive, so a model is either converted faithfully or not at all. Shapes are
fixed by the example inputs.

Written-out softmax (`jax.nn.softmax`) and exact GeLU are recognised and
evaluated as PriX's own softmax / GeLU. Masking constants (-inf, finfo.min,
...) are replaced by the mode's safe mask value. Limits: a bare `exp` of
positive inputs follows each mode's `exp` (the LUT presets tabulate x <= 0
only), `jax.nn.gelu(approximate=True)` is evaluated as exact GeLU (they differ
by <= 3e-4), and SHAFT's ODE softmax only honours masks passed through
`prix.Array.softmax(mask=...)`, which traced `where`-masks are not.
"""

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.nn import base as nn_base

__all__ = ["from_jax"]


def _private(x):
    return isinstance(x, prix.Array)


_MASK_THRESHOLD = -1e3


def _public_value(c):
    """Convert public constants to fixed-point-safe values.

    Non-finite or huge negatives (masking idioms such as -inf, finfo.min,
    big_neg) become the mode's safe mask value; other huge magnitudes are
    rejected rather than silently wrapping the ring.
    """
    if isinstance(c, (int, float, np.number, np.ndarray)) or hasattr(
        c, "dtype"
    ):
        arr = np.asarray(c)
        if np.issubdtype(arr.dtype, np.floating) and (
            np.any(arr < _MASK_THRESHOLD) or not np.all(np.isfinite(arr))
        ):
            from prix.nn.attention import causal_mask_value

            if np.any(arr == np.inf) or np.any(arr > 2.0**30):
                raise NotImplementedError(
                    "public constant too large for fixed-point encoding"
                )
            return jnp.where(
                jnp.asarray(arr) < _MASK_THRESHOLD,
                causal_mask_value(),
                jnp.asarray(arr),
            )
    return c


def _swap_left(a, b):
    """Put secret operand first for commutative ops so Array ops are used."""
    return (b, a) if (not _private(a) and _private(b)) else (a, b)


def _add(a, b):
    a, b = _swap_left(a, b)
    return a + _public_value(b) if not _private(b) else a + b


def _mul(a, b):
    a, b = _swap_left(a, b)
    return a * b


def _sub(a, b):
    if _private(a):
        return a - (_public_value(b) if not _private(b) else b)
    return (-b) + _public_value(a)


def _div(a, b):
    if _private(b):
        return _mul(a, b.reciprocal())
    return a / b


def _max(a, b):
    """Compute max(a, b); for public scalar c, uses c + relu(x - c)."""
    if not _private(a) and not _private(b):
        return jnp.maximum(a, b)
    x, c = (a, b) if _private(a) else (b, a)
    if not _private(c):
        cv = np.asarray(c)
        if cv.size == 1 and np.isneginf(cv).all():
            return x
        if cv.size == 1 and float(cv) == 0.0:
            return x.relu()
        return (x - c).relu() + c
    return (a - b).relu() + b


def _min(a, b):
    return -_max(
        -a if _private(a) else -jnp.asarray(a),
        -b if _private(b) else -jnp.asarray(b),
    )


def _cmp(name):
    def f(a, b):
        if not _private(a) and not _private(b):
            return getattr(
                jnp,
                {
                    "gt": "greater",
                    "lt": "less",
                    "ge": "greater_equal",
                    "le": "less_equal",
                    "eq": "equal",
                    "ne": "not_equal",
                }[name],
            )(a, b)
        if _private(a):
            return getattr(a, name)(b)
        flip = {
            "gt": "lt",
            "lt": "gt",
            "ge": "le",
            "le": "ge",
            "eq": "eq",
            "ne": "ne",
        }[name]
        return getattr(b, flip)(a)

    return f


def _select_n(pred, *cases):
    if len(cases) != 2:
        raise NotImplementedError("select_n with more than two cases")
    f, t = cases
    if not _private(pred):
        p = jnp.asarray(pred)
        if not _private(f) and not _private(t):
            return jnp.where(p, t, f)
        pf = p.astype(jnp.float32)
        if not _private(f):
            f = _public_value(f)
        if not _private(t):
            t = _public_value(t)
        return _add(_mul(t, pf), _mul(f, 1.0 - pf))
    return _add(f, _mul(pred, _sub(t, f)))  # secret predicate (0/1 Array)


def _dot_general(lhs, rhs, dimension_numbers, **_):
    (lc, rc), (lb, rb) = dimension_numbers
    lnd, rnd = len(lhs.shape), len(rhs.shape)
    lf = [d for d in range(lnd) if d not in lc and d not in lb]
    rf = [d for d in range(rnd) if d not in rc and d not in rb]

    def perm(x, order):
        if list(order) == list(range(len(order))):
            return x
        return x.permute(*order) if _private(x) else jnp.transpose(x, order)

    def rs(x, shape):
        return x.reshape(*shape) if _private(x) else jnp.reshape(x, shape)

    ls, rsh = lhs.shape, rhs.shape
    B = int(np.prod([ls[d] for d in lb])) if lb else 1
    Mf = int(np.prod([ls[d] for d in lf])) if lf else 1
    K = int(np.prod([ls[d] for d in lc])) if lc else 1
    Nf = int(np.prod([rsh[d] for d in rf])) if rf else 1
    a = rs(perm(lhs, list(lb) + lf + list(lc)), (B, Mf, K))
    b = rs(perm(rhs, list(rb) + list(rc) + rf), (B, K, Nf))
    if _private(a):
        out = a.matmul(b)
    elif _private(b):
        out = b.__rmatmul__(a)
    else:
        out = jnp.matmul(a, b)
    shape = (
        tuple(ls[d] for d in lb)
        + tuple(ls[d] for d in lf)
        + tuple(rsh[d] for d in rf)
    )
    return rs(out, shape)


def _reduce(kind):
    def f(x, axes, **_):
        if not _private(x):
            return {"sum": jnp.sum, "max": jnp.max, "min": jnp.min}[kind](
                x, axis=tuple(axes)
            )
        if kind == "sum":
            return x.sum(dim=tuple(axes))
        out = x if kind == "max" else -x
        for ax in sorted(axes, reverse=True):
            out = out.max(dim=ax)[0]
        return out if kind == "max" else -out

    return f


def _broadcast_in_dim(x, shape, broadcast_dimensions, **_):
    if not _private(x):
        return jax.lax.broadcast_in_dim(x, shape, broadcast_dimensions)
    expanded = [1] * len(shape)
    for i, d in enumerate(broadcast_dimensions):
        expanded[d] = x.shape[i]
    y = x.reshape(*expanded) if tuple(expanded) != tuple(x.shape) else x
    return y.expand(*shape) if tuple(shape) != tuple(expanded) else y


def _reshape(x, new_sizes, dimensions=None, **_):
    if dimensions is not None:
        raise NotImplementedError("reshape with dimensions")
    return x.reshape(*new_sizes) if _private(x) else jnp.reshape(x, new_sizes)


def _slice(x, start_indices, limit_indices, strides=None, **_):
    idx = tuple(
        slice(s, lim, st)
        for s, lim, st in zip(
            start_indices,
            limit_indices,
            strides or [1] * len(start_indices),
            strict=True,
        )
    )
    return x[idx]


def _concatenate(*xs, dimension, **_):
    if any(_private(x) for x in xs):
        ref = next(x for x in xs if _private(x))
        xs = [
            x
            if _private(x)
            else prix.Array(
                jnp.asarray(x, jnp.float32), src=0, device=ref.device
            )
            for x in xs
        ]
        return prix.cat(list(xs), dim=dimension)
    return jnp.concatenate(xs, axis=dimension)


def _share_bind(prim, x, *rest, **params):
    """Apply index-only primitives (gather, dynamic_slice, rev, pad)."""
    out = x.clone()
    if "fill_value" in params:
        params = dict(params, fill_value=0)
    if prim.name == "pad":
        pv = np.asarray(rest[0])
        if float(pv) != 0.0:
            raise NotImplementedError(
                "pad with a nonzero value on a secret array"
            )
        rest = (jnp.zeros((), out.share.dtype),)
    out.share = prim.bind(x.share, *[jnp.asarray(r) for r in rest], **params)
    return out


def _conv(
    lhs,
    rhs,
    window_strides,
    padding,
    lhs_dilation,
    rhs_dilation,
    dimension_numbers,
    feature_group_count=1,
    batch_group_count=1,
    **_,
):
    if any(d != 1 for d in lhs_dilation) or batch_group_count != 1:
        raise NotImplementedError(
            "conv_general_dilated with lhs_dilation / batch_group_count"
        )
    dn = dimension_numbers
    nsp = len(dn.lhs_spec) - 2
    if nsp not in (1, 2):
        raise NotImplementedError(f"{nsp}-D convolution")
    x = (
        lhs.permute(*dn.lhs_spec)
        if _private(lhs)
        else jnp.transpose(lhs, dn.lhs_spec)
    )
    w = (
        rhs.permute(*dn.rhs_spec)
        if _private(rhs)
        else jnp.transpose(rhs, dn.rhs_spec)
    )
    pads = [tuple(p) for p in padding]
    sym = all(lo == hi for lo, hi in pads)
    if not sym:
        flat = [v for lo_hi in reversed(pads) for v in lo_hi]
        x = x.pad(flat) if _private(x) else jnp.pad(x, [(0, 0), (0, 0)] + pads)
        pads = [(0, 0)] * nsp
    kw = dict(
        stride=tuple(window_strides) if nsp == 2 else window_strides[0],
        padding=tuple(p[0] for p in pads) if nsp == 2 else pads[0][0],
        dilation=tuple(rhs_dilation) if nsp == 2 else rhs_dilation[0],
        groups=feature_group_count,
    )
    if not _private(x):
        raise NotImplementedError(
            "convolution of a public input with secret weights"
        )
    out = x.conv2d(w, **kw) if nsp == 2 else x.conv1d(w, **kw)
    inv = list(np.argsort(dn.out_spec))
    return out.permute(*inv) if inv != list(range(len(inv))) else out


def _convert(x, new_dtype=None, **_):
    if _private(x):
        return x
    return jnp.asarray(x).astype(new_dtype) if new_dtype is not None else x


def _integer_pow(x, y, **_):
    if not _private(x):
        return x**y
    return x.square() if y == 2 else x.pow(int(y))


_UNARY = {
    "neg": lambda x: -x,
    "exp": lambda x: x.exp(),
    "log": lambda x: x.log(),
    "logistic": lambda x: x.sigmoid(),
    "tanh": lambda x: x.tanh(),
    "erf": lambda x: x.erf(),
    "erfc": lambda x: 1.0 - x.erf(),
    "rsqrt": lambda x: x.inv_sqrt(),
    "sqrt": lambda x: x.sqrt(),
    "square": lambda x: x.square(),
    "abs": lambda x: x.abs(),
    "sign": lambda x: x.sign(),
}

# jit / custom_jvp names of jax.nn functions evaluated with PriX approximations
_NAMED = {
    "relu": lambda x: x.relu(),
    "silu": lambda x: x.silu(),
    "swish": lambda x: x.silu(),
    "sigmoid": lambda x: x.sigmoid(),
    "gelu": lambda x: x.gelu(),
}


def _call_name(eqn):
    name = eqn.params.get("name")
    if name:
        return str(name)
    sub = eqn.params.get("call_jaxpr") or eqn.params.get("fun_jaxpr")
    dbg = getattr(getattr(sub, "jaxpr", sub), "debug_info", None)
    src = getattr(dbg, "func_src_info", None) or ""
    return src.split(" ")[0] if src else ""


def _sub_jaxpr(eqn):
    for k in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if k in eqn.params:
            return eqn.params[k]
    return None


def _lit(v):
    return type(v).__name__ == "Literal"


def _is_const(v, value, tol=1e-6):
    return _lit(v) and np.size(v.val) == 1 and abs(float(v.val) - value) < tol


def _gelu_patterns(jaxpr):
    """Find exact GeLU written out by `jax.nn.gelu(approximate=False)`.

    Matches:
        0.5 h * erfc(-h * 1/sqrt(2))  or  0.5 h * (1 + erf(h * 1/sqrt(2)))

    Returns `{index of final mul: (h var, indices of subsumed eqns)}` so the
    whole expression is evaluated as one PriX GeLU instead of erf.
    """
    prod, uses = {}, {}
    for i, e in enumerate(jaxpr.eqns):
        for v in e.outvars:
            prod[v] = i
        for v in e.invars:
            if not _lit(v):
                uses[v] = uses.get(v, 0) + 1
    for v in jaxpr.outvars:
        if not _lit(v):
            uses[v] = uses.get(v, 0) + 1
    r2 = 1.0 / np.sqrt(2.0)

    def eq(v, name):
        if _lit(v) or v not in prod:
            return None
        e = jaxpr.eqns[prod[v]]
        return e if e.primitive.name == name else None

    def scaled(v, c):  # v = mul(x, c) or mul(c, x): returns x
        e = eq(v, "mul")
        if e is None:
            return None
        a, b = e.invars
        if _is_const(b, c, 1e-4):
            return a
        if _is_const(a, c, 1e-4):
            return b
        return None

    found = {}
    for i, e in enumerate(jaxpr.eqns):
        if e.primitive.name != "mul":
            continue
        for half, other in (e.invars, e.invars[::-1]):
            h = scaled(half, 0.5)
            if h is None:
                continue
            inner = []
            ec = eq(other, "erfc")
            if ec is not None:  # erfc(-h / sqrt 2)
                z = ec.invars[0]
                n = scaled(z, r2)
                en = eq(n, "neg") if n is not None else None
                if en is not None and en.invars[0] is h:
                    inner = [prod[other], prod[z], prod[n]]
                else:
                    zz = scaled(z, -r2)
                    if zz is h:
                        inner = [prod[other], prod[z]]
            ea = eq(other, "add")
            if not inner and ea is not None:  # 1 + erf(h / sqrt 2)
                a, b = ea.invars
                er = (
                    eq(b if _is_const(a, 1.0) else a, "erf")
                    if (_is_const(a, 1.0) or _is_const(b, 1.0))
                    else None
                )
                if er is not None and scaled(er.invars[0], r2) is h:
                    inner = [
                        prod[other],
                        prod[er.outvars[0]],
                        prod[er.invars[0]],
                    ]
            if inner:
                inner.append(prod[half])
                # Skip subsumed eqns only if nothing else uses their outputs.
                skip = [
                    j
                    for j in inner
                    if all(uses.get(v, 0) <= 1 for v in jaxpr.eqns[j].outvars)
                ]
                found[i] = (h, skip)
                break
    return found


def _softmax_patterns(jaxpr):
    """Find `jax.nn.softmax` written out as primitives.

    Matches:
        e = exp(x - stop_gradient(broadcast(max(-inf?, reduce_max(x, axis)))))
        e / broadcast(reduce_sum(e, axis))

    Evaluates as PriX's softmax (range-widened reciprocal, mode-specific
    method) instead of a generic max / exp / reciprocal. Returns
    `{div index: (x var, axis, skipped indices)}`.
    """
    prod, consumers = {}, {}
    for i, e in enumerate(jaxpr.eqns):
        for v in e.outvars:
            prod[v] = i
        for v in e.invars:
            if not _lit(v):
                consumers.setdefault(v, set()).add(i)
    outs = {v for v in jaxpr.outvars if not _lit(v)}

    def src(v, *names):
        """Follow v back through unary primitives; return (var, visited)."""
        seen = []
        while (
            not _lit(v)
            and v in prod
            and jaxpr.eqns[prod[v]].primitive.name in names
        ):
            seen.append(prod[v])
            e = jaxpr.eqns[prod[v]]
            if (
                e.primitive.name == "max"
            ):  # max(-inf, m): pick the non-literal side
                v = next(u for u in e.invars if not _lit(u))
            else:
                v = e.invars[0]
        return v, seen

    found = {}
    for i, e in enumerate(jaxpr.eqns):
        if e.primitive.name != "div" or any(_lit(v) for v in e.invars):
            continue
        num, den = e.invars
        if num not in prod or jaxpr.eqns[prod[num]].primitive.name != "exp":
            continue
        i_exp = prod[num]
        d = jaxpr.eqns[i_exp].invars[0]
        if d not in prod or jaxpr.eqns[prod[d]].primitive.name != "sub":
            continue
        i_sub = prod[d]
        x, mshift = jaxpr.eqns[i_sub].invars
        m, chain = src(mshift, "stop_gradient", "broadcast_in_dim", "max")
        if (
            _lit(m)
            or m not in prod
            or jaxpr.eqns[prod[m]].primitive.name != "reduce_max"
        ):
            continue
        i_max = prod[m]
        if jaxpr.eqns[i_max].invars[0] is not x:
            continue
        axes = tuple(jaxpr.eqns[i_max].params["axes"])
        ssum, chain2 = src(den, "broadcast_in_dim")
        if (
            _lit(ssum)
            or ssum not in prod
            or jaxpr.eqns[prod[ssum]].primitive.name != "reduce_sum"
        ):
            continue
        i_sum = prod[ssum]
        if (
            jaxpr.eqns[i_sum].invars[0] is not num
            or tuple(jaxpr.eqns[i_sum].params["axes"]) != axes
            or len(axes) != 1
        ):
            continue
        inner = {i_exp, i_sub, i_max, i_sum, *chain, *chain2}
        ok = all(
            v not in outs and consumers.get(v, set()) <= inner | {i}
            for j in inner
            for v in jaxpr.eqns[j].outvars
        )
        if ok:
            found[i] = (x, axes[0], sorted(inner))
    return found


def _eval_jaxpr(jaxpr, consts, args):
    env = {}
    fused = {
        i: (h, lambda v: v.gelu(), s)
        for i, (h, s) in _gelu_patterns(jaxpr).items()
    }
    fused.update(
        {
            i: (x, (lambda v, a=ax: v.softmax(dim=a)), s)
            for i, (x, ax, s) in _softmax_patterns(jaxpr).items()
        }
    )
    skip = {j: h for h, _, s in fused.values() for j in s}

    def read(v):
        if type(v).__name__ == "Literal":
            return v.val
        return env[v]

    for v, c in zip(jaxpr.constvars, consts, strict=True):
        env[v] = c
    for v, a in zip(jaxpr.invars, args, strict=True):
        env[v] = a
    for i, eqn in enumerate(jaxpr.eqns):
        if i in fused and _private(env.get(fused[i][0])):
            env[eqn.outvars[0]] = fused[i][1](env[fused[i][0]])
            continue
        if i in skip and _private(env.get(skip[i])):
            continue  # part of a GeLU / softmax evaluated as a whole
        ins = [read(v) for v in eqn.invars]
        outs = _eval_eqn(eqn, ins)
        if not eqn.primitive.multiple_results:
            outs = [outs]
        for v, o in zip(eqn.outvars, outs, strict=True):
            env[v] = o
    return [read(v) for v in jaxpr.outvars]


def _eval_eqn(eqn, ins):
    prim, name, params = eqn.primitive, eqn.primitive.name, dict(eqn.params)
    if not any(_private(x) for x in ins):  # public computation: run it as JAX
        return prim.bind(
            *[jnp.asarray(x) if isinstance(x, np.ndarray) else x for x in ins],
            **params,
        )
    if name in (
        "jit",
        "pjit",
        "closed_call",
        "core_call",
        "custom_jvp_call",
        "custom_vjp_call",
        "custom_vjp_call_jaxpr",
        "remat",
        "checkpoint",
    ):
        cname = _call_name(eqn)
        if cname in _NAMED and len(ins) == 1 and _private(ins[0]):
            out = _NAMED[cname](ins[0])
            return [out] if prim.multiple_results else out
        sub = _sub_jaxpr(eqn)
        if sub is None:
            raise NotImplementedError(
                f"call primitive {name} without a sub-jaxpr"
            )
        inner = getattr(sub, "jaxpr", sub)
        consts = getattr(sub, "consts", [])
        n_consts = (
            params.get("num_consts", 0) if name.startswith("custom_vjp") else 0
        )
        outs = _eval_jaxpr(
            inner,
            consts,
            ins[n_consts:]
            if n_consts and len(inner.invars) < len(ins)
            else ins,
        )
        return outs if prim.multiple_results else outs[0]
    if name == "add" or name == "add_any":
        return _add(*ins)
    if name == "sub":
        return _sub(*ins)
    if name == "mul":
        return _mul(*ins)
    if name == "div":
        return _div(*ins)
    if name == "max":
        return _max(*ins)
    if name == "min":
        return _min(*ins)
    if name in ("gt", "lt", "ge", "le", "eq", "ne"):
        return _cmp(name)(*ins)
    if name in _UNARY:
        return _UNARY[name](ins[0])
    if name == "integer_pow":
        return _integer_pow(ins[0], **params)
    if name == "dot_general":
        return _dot_general(*ins, **params)
    if name in ("reduce_sum", "reduce_max", "reduce_min"):
        return _reduce(name.split("_")[1])(ins[0], **params)
    if name == "cumsum":
        if params.get("reverse"):
            return (
                ins[0]
                .flip(params["axis"])
                .cumsum(params["axis"])
                .flip(params["axis"])
            )
        return ins[0].cumsum(params["axis"])
    if name == "broadcast_in_dim":
        return _broadcast_in_dim(ins[0], **params)
    if name == "reshape":
        return _reshape(ins[0], **params)
    if name == "transpose":
        return ins[0].permute(*params["permutation"])
    if name == "squeeze":
        x = ins[0]
        shape = tuple(
            s
            for i, s in enumerate(x.shape)
            if i not in [d % x.dim() for d in params["dimensions"]]
        )
        return x.reshape(*shape)
    if name == "expand_dims":
        x = ins[0]
        for d in sorted(params["dimensions"]):
            x = x.unsqueeze(d)
        return x
    if name == "concatenate":
        return _concatenate(*ins, **params)
    if name == "slice":
        return _slice(ins[0], **params)
    if name == "select_n":
        return _select_n(*ins)
    if name in ("convert_element_type", "reduce_precision"):
        return _convert(ins[0], **params)
    if name == "stop_gradient":
        if prim.multiple_results:
            return [a.detach() if _private(a) else a for a in ins]
        return ins[0].detach() if _private(ins[0]) else ins[0]
    if name in ("copy", "copy_p", "optimization_barrier"):
        return ins if prim.multiple_results else ins[0]
    if name == "conv_general_dilated":
        return _conv(*ins, **params)
    if name in ("gather", "dynamic_slice", "rev", "pad"):
        if not _private(ins[0]) or any(_private(x) for x in ins[1:]):
            raise NotImplementedError(f"{name} with secret indices")
        return _share_bind(prim, *ins, **params)
    raise NotImplementedError(
        f"JAX primitive '{name}' is not supported by prix.nn.from_jax"
    )


class JaxGraphModule(nn_base.Module):
    """A PriX module that evaluates a traced JAX function (see `from_jax`)."""

    def __init__(
        self,
        closed,
        param_leaves,
        n_params,
        consts,
        private_consts,
        in_tree,
        out_tree,
    ):
        super().__init__()
        object.__setattr__(self, "_jaxpr", closed.jaxpr)
        object.__setattr__(self, "_n_params", n_params)
        object.__setattr__(self, "_in_tree", in_tree)
        object.__setattr__(self, "_out_tree", out_tree)
        for i, leaf in enumerate(param_leaves):
            self.register_parameter(f"p{i}", jnp.asarray(leaf, jnp.float32))
        const_kinds = []
        for i, c in enumerate(consts):
            arr = np.asarray(c)
            if (
                private_consts
                and np.issubdtype(arr.dtype, np.floating)
                and arr.ndim > 0
            ):
                self.register_parameter(f"c{i}", jnp.asarray(arr, jnp.float32))
                const_kinds.append(("param", f"c{i}"))
            else:
                const_kinds.append(("public", c))
        object.__setattr__(self, "_const_kinds", const_kinds)

    def forward(self, *inputs):
        params = [self._parameters[f"p{i}"] for i in range(self._n_params)]
        consts = [
            self._parameters[v] if k == "param" else v
            for k, v in self._const_kinds
        ]
        flat_in = jax.tree_util.tree_leaves(
            inputs, is_leaf=lambda x: _private(x)
        )
        outs = _eval_jaxpr(self._jaxpr, consts, params + list(flat_in))
        return jax.tree_util.tree_unflatten(self._out_tree, outs)


def from_jax(fn, params, *example_inputs, private_consts=True):
    """Convert `fn(params, *inputs)` into a PriX module.

    Accepts any JAX function (Flax `module.apply`, an Equinox model call, a
    Haiku `apply`, plain JAX) whose parameters are the leaves of `params`.
    Call `.make_private(src=...)` on the result, then apply it to `prix.Array`s
    shaped like `example_inputs`.
    """
    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(
        params, *example_inputs
    )
    param_leaves, _ = jax.tree_util.tree_flatten(params)
    _, in_tree = jax.tree_util.tree_flatten(example_inputs)
    out_tree = jax.tree_util.tree_structure(out_shape)
    if len(closed.jaxpr.invars) != len(param_leaves) + in_tree.num_leaves:
        raise ValueError("unexpected number of traced inputs")
    return JaxGraphModule(
        closed,
        param_leaves,
        len(param_leaves),
        closed.consts,
        private_consts,
        in_tree,
        out_tree,
    )

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reverse-mode automatic differentiation on secret-shared `prix.Array`s.

    x = prix.array(data, src=0)
    w = prix.array(weights, src=1, requires_grad=True)
    loss = (x @ w).relu().sum()
    loss.backward()
    w.grad            # secret-shared gradient

When an operation receives an input with `requires_grad=True` (and grad mode
is on, see `prix.no_grad`), its output records a node on a tape;
`Array.backward()` walks the tape in reverse and accumulates gradients into
the `.grad` of leaf Arrays. Backward rules in `prix.autograd.rules` are written
with ordinary PriX operations, so gradients are computed under whatever MPC
mode is active.

Importing this module installs thin wrappers around the differentiable `Array`
methods. When no input requires a gradient the wrapper only checks the arguments
and calls the original method, so inference is unchanged.
"""

import contextlib
import functools
import threading

__all__ = [
    "no_grad",
    "enable_grad",
    "set_grad_enabled",
    "is_grad_enabled",
    "value_and_grad",
    "grad",
    "install",
]

_MODE = threading.local()  # per party (parties may be threads)

# Set once any Array is marked `requires_grad`; until then (e.g. pure inference)
# the wrappers skip every per-call check.
_ANY_REQUIRES_GRAD = False


def _get_requires_grad(self):
    return self.__dict__.get("_requires_grad", False)


def _set_requires_grad(self, value):
    global _ANY_REQUIRES_GRAD
    value = bool(value)
    self.__dict__["_requires_grad"] = value
    if value:
        _ANY_REQUIRES_GRAD = True


def reset_grad_state():
    """Reset module-level gradient tracking state (called by `prix.uninit`)."""
    global _ANY_REQUIRES_GRAD
    _ANY_REQUIRES_GRAD = False
    _MODE.enabled = True


def is_grad_enabled():
    """Return True if gradient tape recording is currently enabled."""
    return getattr(_MODE, "enabled", True)


def set_grad_enabled(mode):
    """Enable or disable gradient tape recording for the current thread."""
    _MODE.enabled = bool(mode)


@contextlib.contextmanager
def no_grad():
    """Disables tape recording inside the block."""
    prev = is_grad_enabled()
    _MODE.enabled = False
    try:
        yield
    finally:
        _MODE.enabled = prev


@contextlib.contextmanager
def enable_grad():
    """Enables tape recording inside the block (e.g. within `no_grad`)."""
    prev = is_grad_enabled()
    _MODE.enabled = True
    try:
        yield
    finally:
        _MODE.enabled = prev


class Context:
    """Per-node storage for a backward rule."""

    __slots__ = ("args", "kwargs", "out", "inputs", "saved")

    def __init__(self, args, kwargs):
        self.args, self.kwargs, self.out, self.inputs, self.saved = (
            args,
            kwargs,
            None,
            (),
            {},
        )


class Node:
    __slots__ = ("backward", "ctx", "name")

    def __init__(self, name, backward, ctx):
        self.name, self.backward, self.ctx = name, backward, ctx


def _arrays_in(args, kwargs):
    from prix.array import Array

    out = []
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, Array):
            out.append(a)
        elif isinstance(a, (list, tuple)):
            out.extend(e for e in a if isinstance(e, Array))
    return out


def _needs_grad(args, kwargs):
    if not is_grad_enabled():
        return False
    from prix.array import Array

    for a in args:
        if isinstance(a, Array):
            if a.requires_grad:
                return True
        elif isinstance(a, (list, tuple)):
            for e in a:
                if isinstance(e, Array) and e.requires_grad:
                    return True
    for a in kwargs.values():
        if isinstance(a, Array) and a.requires_grad:
            return True
    return False


def _mark(out, node):
    from prix.array import Array

    if isinstance(out, Array):
        out._node = node
        out.requires_grad = True
    return out


def _record(name, rule, fn, args, kwargs):
    ctx = Context(args, kwargs)
    with no_grad():
        out = rule.forward(ctx, fn, *args, **kwargs)
    ctx.out = out
    ctx.inputs = tuple(a for a in _arrays_in(args, kwargs) if a.requires_grad)
    return _mark(out, Node(name, rule.backward, ctx))


def _wrap(name, fn):
    from prix.autograd import rules as gradients

    rule = gradients.RULES.get(name)
    override = gradients.OVERRIDES.get(name)
    guarded = name in gradients.UNSUPPORTED
    inplace = name in gradients.INPLACE

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if not _ANY_REQUIRES_GRAD or not _needs_grad(args, kwargs):
            return fn(*args, **kwargs)
        if inplace:
            raise RuntimeError(
                f"in-place Array.{name} on an Array that requires grad would "
                "break autograd; use the out-of-place version or "
                "prix.no_grad()"
            )
        if guarded:
            raise NotImplementedError(
                f"Array.{name} does not support autograd yet"
            )
        if override is not None:
            res = override(fn, *args, **kwargs)
            if res is not NotImplemented:
                return res
        return _record(name, rule, fn, args, kwargs)

    return wrapped


def _backward(self, grad=None):
    """Accumulate d(self)/d(leaf) * grad into leaf `.grad` tensors."""
    import jax
    import jax.numpy as jnp

    from prix.array import Array
    from prix.distributed.sharding import shard_array

    if not self.requires_grad:
        raise RuntimeError("backward() on an Array that does not require grad")
    if grad is None:
        grad = Array(
            jnp.ones(self.share.shape, dtype=jnp.float32),
            src=0,
            device=self.device,
        )

    # Topological order (root first) over the tape.
    order, seen, stack = [], set(), [(self, False)]
    while stack:
        arr, done = stack.pop()
        if done:
            order.append(arr)
            continue
        if id(arr) in seen:
            continue
        seen.add(id(arr))
        stack.append((arr, True))
        node = arr._node
        if node is not None:
            for inp in node.ctx.inputs:
                if id(inp) not in seen:
                    stack.append((inp, False))
    order.reverse()

    grads = {id(self): grad}
    with no_grad():
        for arr in order:
            g = grads.pop(id(arr), None)
            if g is None:
                continue
            node = arr._node
            if node is None:
                if arr.requires_grad:
                    arr.grad = g if arr.grad is None else arr.grad + g
                continue
            for inp, gi in node.backward(node.ctx, g):
                if gi is None or not getattr(inp, "requires_grad", False):
                    continue
                if (
                    isinstance(
                        getattr(inp, "device", None),
                        jax.sharding.NamedSharding,
                    )
                    and getattr(gi, "device", None) != inp.device
                ):
                    gi = shard_array(gi, inp.device)
                k = id(inp)
                grads[k] = gi if k not in grads else grads[k] + gi
            arr._node = None  # free the tape as we go (no retain_graph)


def _detach(self):
    with no_grad():
        out = self.clone()
    out._node = None
    out.requires_grad = False
    return out


def _requires_grad_(self, requires_grad=True):
    self.requires_grad = bool(requires_grad)
    return self


_INSTALLED = {"done": False}


def install():
    """Install autograd wrappers on `prix.Array` (idempotent on import)."""
    if _INSTALLED["done"]:
        return
    from prix.array import Array
    from prix.autograd import rules as gradients

    Array.requires_grad = property(_get_requires_grad, _set_requires_grad)
    Array.grad = None
    Array._node = None

    names = (
        set(gradients.RULES)
        | set(gradients.OVERRIDES)
        | gradients.UNSUPPORTED
        | gradients.INPLACE
    )
    for name in sorted(names):
        raw = Array.__dict__.get(name)
        if raw is None:
            continue
        is_static = isinstance(raw, staticmethod)
        fn = raw.__func__ if is_static else raw
        wrapped = _wrap(name, fn)
        # Rebind every alias of the same function (e.g. __add__ = __radd__).
        for alias, val in list(Array.__dict__.items()):
            val_fn = val.__func__ if isinstance(val, staticmethod) else val
            if val_fn is fn:
                setattr(
                    Array,
                    alias,
                    staticmethod(wrapped)
                    if isinstance(val, staticmethod)
                    else wrapped,
                )
    # `prix.cat` / `prix.stack` call Array.cat / Array.stack, now wrapped.

    Array.backward = _backward
    Array.detach = _detach
    Array.requires_grad_ = _requires_grad_
    for name, fn in gradients.NEW_METHODS.items():
        setattr(Array, name, _wrap(name, fn) if name in gradients.RULES else fn)
    _INSTALLED["done"] = True


def value_and_grad(fn, argnums=0):
    """Return a wrapper computing `(loss, grads)` for `fn(*args, **kwargs)`."""
    from prix.array import Array

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        multi = isinstance(argnums, (tuple, list))
        idxs = tuple(argnums) if multi else (int(argnums),)
        targets = []
        prev_req = []
        for idx in idxs:
            arg = args[idx]
            if isinstance(arg, (list, tuple)):
                for a in arg:
                    if isinstance(a, Array):
                        prev_req.append((a, a.requires_grad))
                        a.requires_grad = True
                        targets.append(a)
            elif isinstance(arg, Array):
                prev_req.append((arg, arg.requires_grad))
                arg.requires_grad = True
                targets.append(arg)
        for a in targets:
            a.grad = None
        with enable_grad():
            val = fn(*args, **kwargs)
            val.backward()
        for a, r in prev_req:
            a.requires_grad = r

        def _extract(idx):
            arg = args[idx]
            if isinstance(arg, (list, tuple)):
                return type(arg)(
                    a.grad if isinstance(a, Array) else None for a in arg
                )
            return arg.grad if isinstance(arg, Array) else None

        grads = (
            tuple(_extract(idx) for idx in idxs) if multi else _extract(idxs[0])
        )
        return val, grads

    return wrapped


def grad(fn, argnums=0):
    """Return a wrapper computing `grads` for `fn(*args, **kwargs)`."""
    vg = value_and_grad(fn, argnums=argnums)

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        _, grads = vg(*args, **kwargs)
        return grads

    return wrapped

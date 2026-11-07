#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Optimizers for secret-shared parameters (`prix.optim.SGD`, `Adam`).

    opt = prix.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for x, y in batches:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

Parameters are updated in place, so optimizer state stays attached to them.
Fixed-point note: squared gradients of ~1e-3 fall below the 16-bit resolution
(~1.5e-5), so Adam's second moment can underflow; Adam therefore defaults to
eps = 1e-2 and divides by sqrt(v_hat + eps^2) (one inv_sqrt). SGD with momentum
is the robust choice.
"""

import prix

__all__ = ["Optimizer", "SGD", "Adam"]


def _assign_(param, value):
    from prix.nn.module import _assign_ as assign

    assign(param, value)


def _inv_sqrt_small(x):
    """Compute 1/sqrt(x) for small Adam arguments (v_hat + eps^2 >= eps^2).

    Below each mode's inv_sqrt domain the argument is scaled up by a public
    4^k and selected with a comparison: 1/sqrt(x) = 2^k / sqrt(4^k x).
    """
    from prix.config import cfg

    method = cfg.functions.inv_sqrt.method
    if method == "fission":  # exact (plaintext evaluator)
        return x.inv_sqrt()
    # (threshold, log2 s): NR is valid on ~[0.15, 150]; LUT tables on [~0.1, 16)
    tiers = (
        [(0.15, 8), (6e-4, 12)]
        if method == "NR"
        else [(2.0**-2, 6), (2.0**-6, 10)]
    )
    y = x.inv_sqrt()
    for thr, b in tiers:
        scaled = (x * float(2**b)).inv_sqrt() * float(2 ** (b / 2))
        y = y + (x < thr) * (scaled - y)
    return y


class Optimizer:
    """Base class for optimizers over private parameters."""

    def __init__(self, params, defaults):
        self.params = [p for p in params if isinstance(p, prix.Array)]
        if not self.params:
            raise ValueError(
                "optimizer got no private parameters "
                "(call model.make_private() first)"
            )
        for p in self.params:
            p.requires_grad = True
        self.defaults = dict(defaults)
        self.state = {}

    def zero_grad(self):
        """Clear gradients on all tracked parameters."""
        for p in self.params:
            p.grad = None

    def _state(self, p):
        return self.state.setdefault(id(p), {})

    def _apply_grads(self, grads):
        if grads is not None:
            for p, g in zip(self.params, grads, strict=True):
                if g is not None:
                    p.grad = g

    def step(self, grads=None):
        """Perform a single optimization step."""
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and weight decay."""

    def __init__(
        self,
        params,
        lr,
        momentum=0.0,
        dampening=0.0,
        weight_decay=0.0,
        nesterov=False,
    ):
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError(
                "Nesterov momentum requires momentum > 0 and dampening = 0"
            )
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                dampening=dampening,
                weight_decay=weight_decay,
                nesterov=nesterov,
            ),
        )

    def step(self, grads=None):
        """Update parameters using SGD with optional momentum."""
        self._apply_grads(grads)
        d = self.defaults
        with prix.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad
                if d["weight_decay"]:
                    g = g + p * float(d["weight_decay"])
                if d["momentum"]:
                    st = self._state(p)
                    if "buf" not in st:
                        st["buf"] = g
                    else:
                        st["buf"] = st["buf"] * float(
                            d["momentum"]
                        ) + g * float(1 - d["dampening"])
                    g = (
                        g + st["buf"] * float(d["momentum"])
                        if d["nesterov"]
                        else st["buf"]
                    )
                _assign_(p, p - g * float(d["lr"]))


class Adam(Optimizer):
    """Adam optimizer; `eps` defaults to 1e-2 for fixed-point stability."""

    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-2, weight_decay=0.0
    ):
        super().__init__(
            params,
            dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay),
        )

    def step(self, grads=None):
        """Update parameters using Adam."""
        self._apply_grads(grads)
        d = self.defaults
        b1, b2 = d["betas"]
        with prix.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad
                if d["weight_decay"]:
                    g = g + p * float(d["weight_decay"])
                st = self._state(p)
                t = st.get("t", 0) + 1
                st["t"] = t
                m = (
                    g * float(1 - b1)
                    if "m" not in st
                    else st["m"] * float(b1) + g * float(1 - b1)
                )
                v = (
                    g.square() * float(1 - b2)
                    if "v" not in st
                    else st["v"] * float(b2) + g.square() * float(1 - b2)
                )
                st["m"], st["v"] = m, v
                m_hat = m * float(1.0 / (1 - b1**t))
                v_hat = v * float(1.0 / (1 - b2**t))
                upd = m_hat * _inv_sqrt_small(v_hat + float(d["eps"]) ** 2)
                _assign_(p, p - upd * float(d["lr"]))

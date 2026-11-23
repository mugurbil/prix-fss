#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Loss modules for private training in PriX."""

import jax
import jax.numpy as jnp

import prix
from prix.nn.base import Module


class _Loss(Module):
    def __call__(self, x, target):
        return self.forward(x, target)


class CrossEntropyLoss(_Loss):
    """Mean cross-entropy of logits against one-hot (or soft) targets."""

    def forward(self, x, target):
        """Computes mean cross-entropy loss."""
        if isinstance(x, prix.Array):
            return x.cross_entropy(target)
        return -jnp.sum(jax.nn.log_softmax(x, axis=-1) * target) / (
            x.size // x.shape[-1]
        )


class MSELoss(_Loss):
    """Mean squared error loss."""

    def forward(self, x, target):
        """Computes mean squared error between `x` and `target`."""
        d = x - target
        return (
            d.square().mean() if isinstance(d, prix.Array) else jnp.mean(d * d)
        )


class L1Loss(_Loss):
    """Mean absolute error (L1) loss."""

    def forward(self, x, target):
        """Computes mean L1 error between `x` and `target`."""
        d = x - target
        return (
            d.abs().mean()
            if isinstance(d, prix.Array)
            else jnp.mean(jnp.abs(d))
        )


class BCELoss(_Loss):
    """Mean binary cross-entropy of probabilities in (0, 1)."""

    def forward(self, x, target):
        """Computes mean binary cross-entropy loss."""
        if isinstance(
            x, prix.Array
        ):  # probabilities: log on (0, 1), scaled into each mode's domain
            return -(
                target * x.log(input_in_01=True)
                + (1 - target) * (1 - x).log(input_in_01=True)
            ).mean()
        return -jnp.mean(target * jnp.log(x) + (1 - target) * jnp.log(1 - x))


class BCEWithLogitsLoss(_Loss):
    """Mean binary cross-entropy with logits."""

    def forward(self, x, target):
        """Computes mean binary cross-entropy loss from logits."""
        if isinstance(x, prix.Array):
            return x.binary_cross_entropy_with_logits(target)
        return jnp.mean(jax.nn.softplus(x) - target * x)

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Convolution, pooling, and Flatten layers for PriX."""

import math

import jax
import jax.numpy as jnp

import prix
from prix.nn.base import Module
from prix.nn.base import _next_init_key


class Conv1d(Module):
    """1D convolution module."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()
        k = (
            kernel_size[0]
            if isinstance(kernel_size, (tuple, list))
            else int(kernel_size)
        )
        bound = 1.0 / math.sqrt(max(1, in_channels * k))
        w = jax.random.uniform(
            _next_init_key(),
            (out_channels, in_channels // groups, k),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w)
        if bias:
            b = jax.random.uniform(
                _next_init_key(),
                (out_channels,),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
            self.register_parameter("bias", b)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        """Applies 1D convolution to `x`."""
        out = x.conv1d(
            self.weight,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        if "bias" in self._parameters and self.bias is not None:
            out = out.add(self.bias.unsqueeze(-1))
        return out


class Conv2d(Module):
    """2D convolution module."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()
        k = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        bound = 1.0 / math.sqrt(max(1, in_channels * k[0] * k[1]))
        w = jax.random.uniform(
            _next_init_key(),
            (out_channels, in_channels // groups, k[0], k[1]),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w)
        if bias:
            b = jax.random.uniform(
                _next_init_key(),
                (out_channels,),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
            self.register_parameter("bias", b)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x):
        """Applies 2D convolution to `x`."""
        out = x.conv2d(
            self.weight,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        if "bias" in self._parameters and self.bias is not None:
            out = out.add(self.bias.unsqueeze(-1).unsqueeze(-1))
        return out


class AvgPool2d(Module):
    """2D average pooling module."""

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.ceil_mode = ceil_mode

    def forward(self, x):
        """Applies 2D average pooling to `x`."""
        return x.avg_pool2d(
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )


class MaxPool2d(Module):
    """2D max pooling module."""

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.ceil_mode = ceil_mode

    def forward(self, x):
        """Applies 2D max pooling to `x`."""
        return x.max_pool2d(
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )


class AdaptiveAvgPool2d(Module):
    """2D adaptive average pooling module."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        """Applies 2D adaptive average pooling to `x`."""
        return x.adaptive_avg_pool2d(self.output_size)


class AdaptiveMaxPool2d(Module):
    """2D adaptive max pooling module."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        """Applies 2D adaptive max pooling to `x`."""
        return x.adaptive_max_pool2d(self.output_size)


class Flatten(Module):
    """Flattens a contiguous range of dimensions."""

    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.start_dim, self.end_dim = start_dim, end_dim

    def forward(self, x):
        """Flattens `x` from `start_dim` to `end_dim`."""
        if isinstance(x, prix.Array):
            return x.flatten(self.start_dim, self.end_dim)
        shape = x.shape
        e = self.end_dim % len(shape)
        return jnp.reshape(x, shape[: self.start_dim] + (-1,) + shape[e + 1 :])

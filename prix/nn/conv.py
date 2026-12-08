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
        if isinstance(x, prix.Array):
            out = x.conv1d(
                self.weight,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )
            if "bias" in self._parameters and self.bias is not None:
                b = (
                    self.bias.unsqueeze(-1)
                    if isinstance(self.bias, prix.Array)
                    else self.bias[:, None]
                )
                out = out.add(b)
            return out
        if isinstance(self.weight, prix.Array):
            raise TypeError(
                "Cannot pass plaintext input to a private Conv1d; "
                "secret-share the input or call make_public()"
            )
        x_arr = jnp.asarray(x)
        w_arr = jnp.asarray(self.weight)
        dtype = jnp.result_type(x_arr, w_arr)
        x_arr = x_arr.astype(dtype)
        w_arr = w_arr.astype(dtype)
        squeeze = x_arr.ndim == 2
        if squeeze:
            x_arr = x_arr[None, ...]
        st = (
            (self.stride,)
            if isinstance(self.stride, int)
            else tuple(self.stride)
        )
        pad = (
            ((self.padding, self.padding),)
            if isinstance(self.padding, int)
            else tuple((p, p) for p in self.padding)
        )
        dil = (
            (self.dilation,)
            if isinstance(self.dilation, int)
            else tuple(self.dilation)
        )
        out = jax.lax.conv_general_dilated(
            x_arr,
            w_arr,
            window_strides=st,
            padding=pad,
            rhs_dilation=dil,
            feature_group_count=int(self.groups),
            dimension_numbers=("NCW", "OIW", "NCW"),
        )
        if "bias" in self._parameters and self.bias is not None:
            if isinstance(self.bias, prix.Array):
                raise TypeError(
                    "Cannot pass plaintext input to a Conv1d with private "
                    "bias; secret-share the input or call make_public()"
                )
            out = out + jnp.asarray(self.bias, dtype=dtype)[None, :, None]
        return out[0] if squeeze else out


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
        if isinstance(x, prix.Array):
            out = x.conv2d(
                self.weight,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )
            if "bias" in self._parameters and self.bias is not None:
                b = (
                    self.bias.unsqueeze(-1).unsqueeze(-1)
                    if isinstance(self.bias, prix.Array)
                    else self.bias[:, None, None]
                )
                out = out.add(b)
            return out
        if isinstance(self.weight, prix.Array):
            raise TypeError(
                "Cannot pass plaintext input to a private Conv2d; "
                "secret-share the input or call make_public()"
            )
        x_arr = jnp.asarray(x)
        w_arr = jnp.asarray(self.weight)
        dtype = jnp.result_type(x_arr, w_arr)
        x_arr = x_arr.astype(dtype)
        w_arr = w_arr.astype(dtype)
        squeeze = x_arr.ndim == 3
        if squeeze:
            x_arr = x_arr[None, ...]
        st = (
            (self.stride, self.stride)
            if isinstance(self.stride, int)
            else tuple(self.stride)
        )
        pad = (
            ((self.padding, self.padding), (self.padding, self.padding))
            if isinstance(self.padding, int)
            else tuple((p, p) for p in self.padding)
        )
        dil = (
            (self.dilation, self.dilation)
            if isinstance(self.dilation, int)
            else tuple(self.dilation)
        )
        out = jax.lax.conv_general_dilated(
            x_arr,
            w_arr,
            window_strides=st,
            padding=pad,
            rhs_dilation=dil,
            feature_group_count=int(self.groups),
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
        if "bias" in self._parameters and self.bias is not None:
            if isinstance(self.bias, prix.Array):
                raise TypeError(
                    "Cannot pass plaintext input to a Conv2d with private "
                    "bias; secret-share the input or call make_public()"
                )
            out = out + jnp.asarray(self.bias, dtype=dtype)[None, :, None, None]
        return out[0] if squeeze else out


def _plain_pool2d(x, kernel_size, stride, padding, ceil_mode, op):
    k = (
        (kernel_size, kernel_size)
        if isinstance(kernel_size, int)
        else tuple(kernel_size)
    )
    st = (
        k
        if stride is None
        else ((stride, stride) if isinstance(stride, int) else tuple(stride))
    )
    pad = (padding, padding) if isinstance(padding, int) else tuple(padding)
    x_arr = jnp.asarray(x)
    squeeze = x_arr.ndim == 3
    if squeeze:
        x_arr = x_arr[None, ...]
    n, c, h, w = x_arr.shape
    if ceil_mode:
        oh = math.ceil((h + 2 * pad[0] - k[0]) / st[0]) + 1
        ow = math.ceil((w + 2 * pad[1] - k[1]) / st[1]) + 1
        if (oh - 1) * st[0] >= h + pad[0]:
            oh -= 1
        if (ow - 1) * st[1] >= w + pad[1]:
            ow -= 1
        ph_hi = max(pad[0], (oh - 1) * st[0] + k[0] - h - pad[0])
        pw_hi = max(pad[1], (ow - 1) * st[1] + k[1] - w - pad[1])
    else:
        ph_hi, pw_hi = pad[0], pad[1]
    pad_spec = [(0, 0), (0, 0), (pad[0], ph_hi), (pad[1], pw_hi)]
    if op == "max":
        out = jax.lax.reduce_window(
            x_arr,
            -jnp.inf,
            jax.lax.max,
            (1, 1, k[0], k[1]),
            (1, 1, st[0], st[1]),
            pad_spec,
        )
    else:
        out = jax.lax.reduce_window(
            x_arr,
            0.0,
            jax.lax.add,
            (1, 1, k[0], k[1]),
            (1, 1, st[0], st[1]),
            pad_spec,
        ) / float(k[0] * k[1])
    return out[0] if squeeze else out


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
        if isinstance(x, prix.Array):
            return x.avg_pool2d(
                self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                ceil_mode=self.ceil_mode,
            )
        return _plain_pool2d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            "avg",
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
        if isinstance(x, prix.Array):
            return x.max_pool2d(
                self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                ceil_mode=self.ceil_mode,
            )
        return _plain_pool2d(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            "max",
        )


class AdaptiveAvgPool2d(Module):
    """2D adaptive average pooling module."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        """Applies 2D adaptive average pooling to `x`."""
        if isinstance(x, prix.Array):
            return x.adaptive_avg_pool2d(self.output_size)
        from prix.approximations.reductions import _resolve_adaptive_size

        x_arr = jnp.asarray(x)
        out_h, out_w = _resolve_adaptive_size(
            x_arr.shape[-2:], self.output_size
        )
        in_h, in_w = x_arr.shape[-2], x_arr.shape[-1]
        if (in_h, in_w) == (out_h, out_w):
            return x_arr
        sh, sw = in_h // out_h, in_w // out_w
        kh, kw = in_h - (out_h - 1) * sh, in_w - (out_w - 1) * sw
        return AvgPool2d((kh, kw), stride=(sh, sw))(x_arr)


class AdaptiveMaxPool2d(Module):
    """2D adaptive max pooling module."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        """Applies 2D adaptive max pooling to `x`."""
        if isinstance(x, prix.Array):
            return x.adaptive_max_pool2d(self.output_size)
        from prix.approximations.reductions import _resolve_adaptive_size

        x_arr = jnp.asarray(x)
        out_h, out_w = _resolve_adaptive_size(
            x_arr.shape[-2:], self.output_size
        )
        in_h, in_w = x_arr.shape[-2], x_arr.shape[-1]
        if (in_h, in_w) == (out_h, out_w):
            return x_arr
        sh, sw = in_h // out_h, in_w // out_w
        kh, kw = in_h - (out_h - 1) * sh, in_w - (out_w - 1) * sw
        return MaxPool2d((kh, kw), stride=(sh, sw))(x_arr)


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

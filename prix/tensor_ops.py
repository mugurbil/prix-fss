#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tensor shape, indexing, slicing, concatenation, and reduction methods."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from prix.protocols import _dealer_mod


def _common_precision(tensors):
    """Returns `tensors` rescaled to their largest precision.

    Upscaling a share by a public 2^k is local and exact, as in `add`; an
    operand above base precision (e.g. a deferred-shift LUT output) would
    otherwise be relabelled with the first tensor's precision.
    """
    precs = {t.precision for t in tensors}
    if len(precs) <= 1:
        return list(tensors)
    p = max(precs)
    return [t if t.precision == p else t.clone().encode_(p) for t in tensors]


class TensorOpsMixin:
    """Mixin providing tensor shape, indexing, and reduction ops on Array."""

    def size(self, dim=None):
        """Return the shape tuple, or size along `dim`."""
        if dim is None:
            return self.share.shape
        return self.share.shape[dim]

    def dim(self):
        """Return the number of dimensions."""
        return self.share.ndim

    def nelement(self):
        """Return the total number of elements."""
        return self.share.size

    def numel(self):
        """Return the total number of elements."""
        return self.share.size

    def __len__(self):
        return len(self.share)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index = tuple(
                jnp.asarray(idx) if isinstance(idx, list) else idx
                for idx in index
            )
        elif isinstance(index, list):
            index = jnp.asarray(index)
        result = self.clone()
        result.share = self.share[index]
        if getattr(self, "_is_parameter", False):
            result._is_parameter = True
            result._w_src = getattr(self, "_w_src", 0)
            if getattr(self, "_plain_encoded", None) is not None:
                result._plain_encoded = self._plain_encoded[index]
            result._wview = _dealer_mod().extend_wview(
                getattr(self, "_wview", None), "index", index
            )
        return result

    def __setitem__(self, index, value):
        from prix.array import Array

        if not isinstance(value, Array):
            value = Array(
                value,
                src=0,
                precision=self.precision,
                device=self.device,
                ptype=self.ptype,
            )
        elif value.ptype != self.ptype:
            raise TypeError(
                f"Cannot assign {value.ptype} Array into {self.ptype} Array"
            )
        elif value.precision != self.precision:
            if value.precision < self.precision:
                value = value.clone()
                value.encode_(self.precision)
            else:
                value = value.trunc_pr(62, value.precision - self.precision)
                value.precision = self.precision
        self.share = self.share.at[index].set(value.share)
        self._is_parameter = False
        self._plain_encoded = None
        self._wview = None
        self._w_src = None

    def reshape(self, *shape):
        """Reshape this `Array` to `shape`."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        result = self.clone()
        result.share = self.share.reshape(shape)
        if getattr(self, "_is_parameter", False):
            result._is_parameter = True
            result._w_src = getattr(self, "_w_src", 0)
            if getattr(self, "_plain_encoded", None) is not None:
                result._plain_encoded = self._plain_encoded.reshape(shape)
            result._wview = _dealer_mod().extend_wview(
                getattr(self, "_wview", None), "reshape", result.share.shape
            )
        return result

    def view(self, *shape):
        """Alias for `reshape(*shape)`."""
        return self.reshape(*shape)

    def flatten(self, start_dim=0, end_dim=-1):
        """Flatten dimensions from `start_dim` to `end_dim`."""
        ndim = self.dim()
        if ndim == 0:
            return self.reshape((1,))
        if start_dim < 0:
            start_dim += ndim
        if end_dim < 0:
            end_dim += ndim
        new_shape = self.shape[:start_dim] + (-1,) + self.shape[end_dim + 1 :]
        return self.reshape(new_shape)

    def transpose(self, dim0=0, dim1=1):
        """Swap dimensions `dim0` and `dim1`."""
        if isinstance(dim0, (tuple, list)):
            return self.permute(*dim0)
        axes = list(range(self.dim()))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        result = self.clone()
        if hasattr(self.share, "transpose") and not isinstance(
            self.share, (jnp.ndarray, np.ndarray)
        ):
            result.share = self.share.transpose(axes)
        else:
            result.share = jnp.transpose(self.share, axes)
        if getattr(self, "_is_parameter", False):
            result._is_parameter = True
            result._w_src = getattr(self, "_w_src", 0)
            if getattr(self, "_plain_encoded", None) is not None:
                pe = self._plain_encoded
                result._plain_encoded = (
                    pe.transpose(axes)
                    if not isinstance(pe, (jnp.ndarray, np.ndarray))
                    else jnp.transpose(pe, axes)
                )
            result._wview = _dealer_mod().extend_wview(
                getattr(self, "_wview", None), "perm", axes
            )
        return result

    def t(self):
        """Transpose a 2D (or lower) `Array`."""
        assert self.dim() <= 2, "t() expects a tensor with <= 2 dimensions"
        if self.dim() < 2:
            return self.clone()
        return self.transpose(0, 1)

    def permute(self, *dims):
        """Permute dimensions according to `dims`."""
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            result.share = self.share.transpose(dims)
        else:
            result.share = jnp.transpose(self.share, dims)
        if getattr(self, "_is_parameter", False):
            result._is_parameter = True
            result._w_src = getattr(self, "_w_src", 0)
            if getattr(self, "_plain_encoded", None) is not None:
                pe = self._plain_encoded
                result._plain_encoded = (
                    pe.transpose(dims)
                    if not isinstance(pe, (jnp.ndarray, np.ndarray))
                    else jnp.transpose(pe, dims)
                )
            result._wview = _dealer_mod().extend_wview(
                getattr(self, "_wview", None), "perm", dims
            )
        return result

    def squeeze(self, dim=None):
        """Remove singleton dimensions."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            if dim is None or self.size(dim) == 1:
                result.share = self.share.squeeze(axis=dim)
            else:
                result.share = self.share
            return result
        if dim is None:
            result.share = jnp.squeeze(self.share)
        else:
            if self.size(dim) == 1:
                result.share = jnp.squeeze(self.share, axis=dim)
            else:
                result.share = self.share
        return result

    def unsqueeze(self, dim):
        """Insert a singleton dimension at `dim`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            sh = list(self.share.shape)
            d = dim if dim >= 0 else len(sh) + 1 + dim
            sh.insert(d, 1)
            result.share = _MetaShare(tuple(sh), self.share.dtype)
            return result
        result.share = jnp.expand_dims(self.share, axis=dim)
        return result

    def expand(self, *sizes):
        """Broadcast `self` to `sizes`."""
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        target_shape = list(sizes)
        offset = len(target_shape) - self.dim()
        for i in range(self.dim()):
            if target_shape[offset + i] == -1:
                target_shape[offset + i] = self.shape[i]
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            result.share = _MetaShare(tuple(target_shape), self.share.dtype)
            return result
        result.share = jnp.broadcast_to(self.share, tuple(target_shape))
        return result

    def repeat(self, *sizes):
        """Tile `self` along each dimension by `sizes`."""
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            sh = list(self.share.shape)
            reps = list(sizes)
            if len(reps) > len(sh):
                sh = [1] * (len(reps) - len(sh)) + sh
            elif len(sh) > len(reps):
                reps = [1] * (len(sh) - len(reps)) + reps
            result.share = _MetaShare(
                tuple(a * int(b) for a, b in zip(sh, reps, strict=True)),
                self.share.dtype,
            )
            return result
        result.share = jnp.tile(self.share, sizes)
        return result

    def roll(self, shifts, dims=None):
        """Roll elements along `dims` by `shifts`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            result.share = self.share.copy()
            return result
        result.share = jnp.roll(self.share, shift=shifts, axis=dims)
        return result

    def flip(self, dims):
        """Reverse elements along `dims`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            result.share = self.share.copy()
            return result
        result.share = jnp.flip(self.share, axis=dims)
        return result

    def narrow(self, dim, start, length):
        """Slice `self` along `dim` from `start` with length `length`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            sh = list(self.share.shape)
            sh[dim % self.dim()] = int(length)
            result.share = _MetaShare(tuple(sh), self.share.dtype)
            return result
        result.share = jax.lax.slice_in_dim(
            self.share, start, start + length, axis=dim
        )
        return result

    def unbind(self, dim=0):
        """Unbind `self` into a tuple of slices along `dim`."""
        n = self.size(dim)
        return tuple(self.narrow(dim, i, 1).squeeze(dim) for i in range(n))

    def split(self, split_size, dim=0):
        """Split `self` into chunks along `dim`."""
        n = self.size(dim)
        if isinstance(split_size, int):
            if split_size <= 0:
                return (self.clone(),)
            indices = list(range(split_size, n, split_size))
        else:
            indices = list(np.cumsum(split_size)[:-1])
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            d_idx = dim % self.dim()
            bounds = [0, *indices, n]
            results = []
            for a, b in zip(bounds[:-1], bounds[1:], strict=True):
                sh = list(self.share.shape)
                sh[d_idx] = max(0, int(b) - int(a))
                r = self.clone()
                r.share = _MetaShare(tuple(sh), self.share.dtype)
                results.append(r)
            return tuple(results)
        arrays = jnp.split(self.share, indices, axis=dim)
        results = []
        for arr in arrays:
            r = self.clone()
            r.share = arr
            results.append(r)
        return tuple(results)

    def chunk(self, chunks, dim=0):
        """Split `self` into `chunks` equal-sized parts along `dim`."""
        n = self.size(dim)
        if n == 0:
            return (self.clone(),)
        chunk_size = max(1, math.ceil(n / chunks))
        return self.split(chunk_size, dim=dim)

    def index_select(self, dim, index):
        """Select entries along `dim` at `index`."""
        idx = jnp.asarray(index, dtype=jnp.int32).reshape(-1)
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            sh = list(self.share.shape)
            sh[dim % self.dim()] = int(idx.shape[0])
            result.share = _MetaShare(tuple(sh), self.share.dtype)
            return result
        result.share = jnp.take(self.share, idx, axis=dim)
        return result

    def gather(self, dim, index):
        """Gather values along `dim` using public integer `index`."""
        from prix.array import Array

        if isinstance(index, Array):
            raise TypeError(
                "Array.gather does not support secret-shared indices; use "
                "Array.evaluate_embed for oblivious lookup"
            )
        idx = jnp.asarray(index, dtype=jnp.int32)
        result = self.clone()
        result.share = jnp.take_along_axis(self.share, idx, axis=dim)
        return result

    def take(self, index, dimension=None):
        """Take elements from `self` at `index`."""
        idx = jnp.asarray(index, dtype=jnp.int32)
        result = self.clone()
        if dimension is None or self.dim() == 0:
            result.share = jnp.take(self.share, idx)
        else:
            result.share = jnp.take(self.share, idx, axis=dimension)
        return result

    def pad(self, pad, mode="constant", value=0):
        """Pad `self` with `value` according to `pad`."""
        from prix.array import Array

        assert mode == "constant", (
            f"Padding with mode {mode} is currently unsupported"
        )
        result = self.clone()
        if isinstance(pad[0], (tuple, list)):
            pad_width = list(pad)
        else:
            pad_width = [(0, 0)] * self.dim()
            for i in range(0, len(pad), 2):
                dim_idx = self.dim() - 1 - (i // 2)
                pad_width[dim_idx] = (pad[i], pad[i + 1])

        if isinstance(value, (int, float, np.number)):
            if self.rank == 0:
                if isinstance(value, (int, np.integer)):
                    enc_val = int(value) * (1 << self.precision)
                else:
                    enc_val = int(round(float(value) * (1 << self.precision)))
            else:
                enc_val = 0
            result.share = jnp.pad(
                result.share,
                pad_width,
                mode="constant",
                constant_values=enc_val,
            )
        elif isinstance(value, Array):
            assert value.dim() == 0, (
                "Private values used for padding must be 0-dimensional"
            )
            if value.ptype != result.ptype:
                raise TypeError(
                    f"Cannot pad {result.ptype} Array with {value.ptype} Array"
                )
            from prix.array import Ptype

            pad_val = value
            if result.ptype == Ptype.arithmetic and (
                pad_val.precision != result.precision
            ):
                pad_val = pad_val.clone()
                if pad_val.precision < result.precision:
                    pad_val.encode_(result.precision)
                else:
                    pad_val = pad_val.trunc_pr(
                        62, pad_val.precision - result.precision
                    )
                    pad_val.precision = result.precision
            result.share = jnp.pad(
                result.share,
                pad_width,
                mode="constant",
                constant_values=pad_val.share,
            )
        else:
            raise TypeError(f"Cannot pad Array with {type(value)}")
        return result

    @staticmethod
    def cat(tensors, dim=0, axis=None):
        """Concatenate `tensors` along `dim` (or `axis`)."""
        if axis is not None:
            dim = axis
        assert isinstance(tensors, (list, tuple)) and len(tensors) > 0
        ptype0 = tensors[0].ptype
        if any(t.ptype != ptype0 for t in tensors[1:]):
            raise TypeError(
                "Array.cat requires all Arrays to have the same Ptype"
            )
        non_empty = [t for t in tensors if t.nelement() > 0]
        if not non_empty:
            return tensors[0].clone()
        non_empty = _common_precision(non_empty)
        result = non_empty[0].clone()
        if not isinstance(non_empty[0].share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            d_idx = dim % non_empty[0].dim()
            sh = list(non_empty[0].shape)
            sh[d_idx] = sum(int(t.shape[d_idx]) for t in non_empty)
            result.share = _MetaShare(tuple(sh), non_empty[0].share.dtype)
        else:
            result.share = jnp.concatenate(
                [t.share for t in non_empty], axis=dim
            )
        srcs = {getattr(t, "_w_src", 0) for t in non_empty}
        if (
            all(getattr(t, "_is_parameter", False) for t in non_empty)
            and len(srcs) == 1
        ):
            result._is_parameter = True
            result._w_src = srcs.pop()
            if all(
                getattr(t, "_plain_encoded", None) is not None
                for t in non_empty
            ):
                if not isinstance(
                    non_empty[0]._plain_encoded, (jnp.ndarray, np.ndarray)
                ):
                    from prix.diagnostics.cost_model import _MetaShare

                    result._plain_encoded = _MetaShare(result.shape, np.int64)
                else:
                    result._plain_encoded = jnp.concatenate(
                        [t._plain_encoded for t in non_empty], axis=dim
                    )
            result._wview = _dealer_mod().cat_wview(
                [getattr(t, "_wview", None) for t in non_empty], axis=dim
            )
        return result

    @staticmethod
    def stack(tensors, dim=0, axis=None):
        """Stack `tensors` along a new dimension `dim` (or `axis`)."""
        if axis is not None:
            dim = axis
        assert isinstance(tensors, (list, tuple)) and len(tensors) > 0
        ptype0 = tensors[0].ptype
        if any(t.ptype != ptype0 for t in tensors[1:]):
            raise TypeError(
                "Array.stack requires all Arrays to have the same Ptype"
            )
        tensors = _common_precision(tensors)
        result = tensors[0].clone()
        if not isinstance(tensors[0].share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            sh = list(tensors[0].shape)
            d_idx = dim if dim >= 0 else len(sh) + 1 + dim
            sh.insert(d_idx, len(tensors))
            result.share = _MetaShare(tuple(sh), tensors[0].share.dtype)
            return result
        result.share = jnp.stack([t.share for t in tensors], axis=dim)
        return result

    def sum(self, dim=None, keepdim=False, axis=None, keepdims=None):
        """Sum elements of `self` over `dim` (or `axis`)."""
        from prix.array import Ptype

        if axis is not None:
            dim = axis
        if keepdims is not None:
            keepdim = keepdims
        if self.ptype == Ptype.binary:
            if dim is None:
                x = self.flatten()
            else:
                x = self.transpose(0, dim)
            while x.size(0) > 1:
                extra = None
                if x.size(0) % 2 == 1:
                    extra = x[0]
                    x = x[1:]
                half = x.size(0) // 2
                x = x[:half] + x[half:]
                if extra is not None:
                    if not isinstance(x.share, (jnp.ndarray, np.ndarray)):
                        from prix.diagnostics.cost_model import _MetaShare

                        sh = list(x.shape)
                        sh[0] += 1
                        x.share = _MetaShare(tuple(sh), x.share.dtype)
                    else:
                        x.share = jnp.concatenate(
                            [x.share, jnp.expand_dims(extra.share, 0)], axis=0
                        )
            if dim is None:
                return x.squeeze()
            x = x.transpose(0, dim)
            return x if keepdim else x.squeeze(dim)

        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            result.share = self.share.sum(axis=dim, keepdims=keepdim)
            return result
        result.share = jnp.sum(self.share, axis=dim, keepdims=keepdim)
        return result

    def cumsum(self, dim=0):
        """Compute cumulative sum of `self` along `dim`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            result.share = self.share.copy()
            return result
        result.share = jnp.cumsum(self.share, axis=dim)
        return result

    def trace(self):
        """Return the sum along the diagonal of a 2D `Array`."""
        result = self.clone()
        if not isinstance(self.share, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            result.share = _MetaShare((), self.share.dtype)
            return result
        result.share = jnp.trace(self.share)
        return result

    def mean(self, dim=None, keepdim=False, axis=None, keepdims=None):
        """Compute the mean of `self` over `dim` (or `axis`)."""
        if axis is not None:
            dim = axis
        if keepdims is not None:
            keepdim = keepdims
        result = self.sum(dim=dim, keepdim=keepdim)
        if self.dim() == 0:
            return result
        divisor = self.nelement() // max(1, result.nelement())
        return result.div(divisor)

    def var(self, dim=None, unbiased=False, keepdim=False):
        """Compute the variance of `self` over `dim`."""
        if dim is None:
            m = self.mean()
            result = (self - m).square().sum()
        else:
            m = self.mean(dim=dim, keepdim=True)
            result = (self - m).square().sum(dim=dim, keepdim=keepdim)
        divisor = self.nelement() // max(1, result.nelement())
        if unbiased:
            divisor -= 1
        if divisor in (0, 1):
            return result
        return result.div(divisor)

    def prod(self, dim=None, keepdim=False):
        """Compute the product of elements along `dim`."""
        from prix.array import Array

        if dim is None:
            return self.flatten().prod(dim=0)
        result = self.clone()
        while result.size(dim) > 1:
            size = result.size(dim)
            x, y, remainder = result.split(
                [size // 2, size // 2, size % 2], dim=dim
            )
            result = x.mul(y)
            result = Array.cat([result, remainder], dim=dim)
        if not keepdim:
            result = result.squeeze(dim)
        return result

    def dot(self, y, weights=None):
        """Compute the dot product of `self` and `y`."""
        result = self * weights if weights is not None else self.clone()
        return result.mul(y).sum()

    def ger(self, y):
        """Compute the outer product of two 1D `Array`s."""
        assert self.dim() == 1 and y.dim() == 1, (
            "Outer product must be on 1D tensors"
        )
        return self.view((-1, 1)).matmul(y.view((1, -1)))

    def avg_pool2d(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        """Apply 2D average pooling to `self`."""
        if ceil_mode:
            raise NotImplementedError(
                "ceil_mode is not supported for avg_pool2d"
            )
        k = (
            (kernel_size, kernel_size)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        s = (
            k
            if stride is None
            else (
                (stride, stride) if isinstance(stride, int) else tuple(stride)
            )
        )
        p = (padding, padding) if isinstance(padding, int) else tuple(padding)

        x = self.share
        if not isinstance(x, (jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            h_out = (x.shape[-2] + 2 * p[0] - k[0]) // s[0] + 1
            w_out = (x.shape[-1] + 2 * p[1] - k[1]) // s[1] + 1
            result = self.clone()
            result.share = _MetaShare(x.shape[:-2] + (h_out, w_out), x.dtype)
            return result.div(k[0] * k[1])
        added_batch = False
        if x.ndim == 3:
            x = jnp.expand_dims(x, 0)
            added_batch = True

        window_shape = (1, 1, k[0], k[1])
        window_strides = (1, 1, s[0], s[1])
        pad_spec = [(0, 0), (0, 0), (p[0], p[0]), (p[1], p[1])]
        summed = jax.lax.reduce_window(
            x,
            init_value=jnp.int64(0),
            computation=jax.lax.add,
            window_dimensions=window_shape,
            window_strides=window_strides,
            padding=pad_spec,
        )
        if added_batch:
            summed = jnp.squeeze(summed, 0)

        result = self.clone()
        result.share = summed
        pool_size = k[0] * k[1]
        return result.div(pool_size)

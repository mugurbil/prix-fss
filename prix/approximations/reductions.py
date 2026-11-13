#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Comparisons, reductions, top-k, sampling, and 2D pooling for PriX."""

import builtins
import math

import jax.numpy as jnp

import prix
import prix.communicator as comm
from prix.config import cfg


def ge(self, y):
    """Returns self >= y."""
    return 1 - self.lt(y)


def gt(self, y):
    """Returns self > y."""
    return (-self + y)._ltz()


def le(self, y):
    """Returns self <= y."""
    return 1 - self.gt(y)


def lt(self, y):
    """Returns self < y."""
    return (self - y)._ltz()


def eq(self, y):
    """Returns self == y."""
    if comm.get().get_world_size() == 2:
        return (self - y)._eqz_2pc()
    return 1 - self.ne(y)


def ne(self, y):
    """Returns self != y."""
    if comm.get().get_world_size() == 2:
        return 1 - self.eq(y)
    difference = self - y
    difference = type(difference).stack([difference, -difference])
    return difference._ltz().sum(0)


def sign(self):
    """Computes the sign value of a tensor (0 is considered positive: +1)."""
    return 1 - 2 * self._ltz()


def abs(self):
    """Computes the absolute value of a tensor."""
    if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
        return 2 * self.relu() - self
    return self * self.sign()


def where(self, condition, y):
    """Selects elements from self or y based on condition."""
    if isinstance(condition, prix.Array):
        y_masked = (1 - condition) * y
        return self * condition + y_masked
    else:
        cond_arr = jnp.asarray(condition, dtype=jnp.float32)
        y_masked = y * (1.0 - cond_arr)
        return self * cond_arr + y_masked


def argmax(self, dim=None, keepdim=False, one_hot=True):
    """Return indices of the maximum value along `dim`."""
    method = cfg.functions.max.method

    if self.dim() == 0:
        return (
            self.new(jnp.ones((), dtype=jnp.float32))
            if one_hot
            else self.new(jnp.zeros((), dtype=jnp.float32))
        )

    result = _argmax_helper(self, dim, one_hot, method, _return_max=False)
    if not one_hot:
        result = _one_hot_to_index(result, dim, keepdim, self.device)
    return result


def argmin(self, dim=None, keepdim=False, one_hot=True):
    """Return indices of the minimum value along `dim`."""
    return (-self).argmax(dim=dim, keepdim=keepdim, one_hot=one_hot)


def max(self, dim=None, keepdim=False, one_hot=True, return_argmax=True):
    """Returns the maximum value of all elements in the input tensor."""
    method = cfg.functions.max.method
    if dim is None:
        if method in [
            "tree",
            "radix4_tree",
            "log_reduction",
            "double_log_reduction",
        ]:
            max_result = _max_helper_all_tree_reductions(self, method=method)
        else:
            with cfg.temp_override({"functions.max.method": method}):
                argmax_result = self.argmax(one_hot=True)
            max_result = self.mul(argmax_result).sum()
        return max_result
    else:
        if not return_argmax and method in [
            "tree",
            "radix4_tree",
            "log_reduction",
            "double_log_reduction",
            "accelerated_cascade",
        ]:
            max_result = _max_helper_all_tree_reductions(
                self, dim=dim, method=method
            )
            if keepdim:
                max_result = (
                    max_result.unsqueeze(dim)
                    if max_result.dim() < self.dim()
                    else max_result
                )
            return max_result
        argmax_result, max_result = _argmax_helper(
            self, dim=dim, one_hot=True, method=method, _return_max=True
        )
        if max_result is None:
            max_result = (self * argmax_result).sum(dim=dim, keepdim=keepdim)
        if keepdim:
            max_result = (
                max_result.unsqueeze(dim)
                if max_result.dim() < self.dim()
                else max_result
            )
        if one_hot:
            return max_result, argmax_result
        else:
            return (
                max_result,
                _one_hot_to_index(argmax_result, dim, keepdim, self.device),
            )


def min(self, dim=None, keepdim=False, one_hot=True):
    """Returns the minimum value of all elements in the input tensor."""
    result = (-self).max(dim=dim, keepdim=keepdim, one_hot=one_hot)
    if dim is None:
        return -result
    else:
        return -result[0], result[1]


def _argmax_helper_pairwise(enc_tensor, dim=None):
    dim = -1 if dim is None else dim
    row_length = enc_tensor.size(dim) if enc_tensor.size(dim) > 1 else 2

    a = enc_tensor.expand(row_length - 1, *enc_tensor.size())
    b = prix.stack(
        [enc_tensor.roll(i + 1, dims=dim) for i in range(row_length - 1)]
    )

    if row_length - 1 < 64 * 2:
        pairwise_comparisons = a.ge(b)
        result = pairwise_comparisons.prod(0)
    else:
        pairwise_comparisons = a.ge(b)
        result = pairwise_comparisons.sum(0).ge(row_length - 1)
    return result, None


def _compute_pairwise_comparisons_for_steps(input_tensor, dim, steps):
    use_fss = comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
    if use_fss:
        from prix import fss
    enc_tensor_reduced = input_tensor.clone()
    for _ in range(steps):
        m = enc_tensor_reduced.size(dim)
        if m <= 1:
            break
        x, y, remainder = enc_tensor_reduced.split(
            [m // 2, m // 2, m % 2], dim=dim
        )
        if use_fss:
            pairwise_max = fss.fss_max_pairwise(x, y)
        else:
            pairwise_max = prix.where(x >= y, x, y)
        enc_tensor_reduced = prix.cat([pairwise_max, remainder], dim=dim)
    return enc_tensor_reduced


def _max_helper_tree_reduction(enc_tensor, dim=None):
    if enc_tensor.dim() == 0:
        return enc_tensor
    inp, dim_used = enc_tensor, dim
    if dim is None:
        dim_used = 0
        inp = enc_tensor.flatten()
    n = inp.size(dim_used)
    steps = int(math.ceil(math.log2(builtins.max(n, 1))))
    enc_tensor_reduced = _compute_pairwise_comparisons_for_steps(
        inp, dim_used, steps
    )
    return enc_tensor_reduced.squeeze(dim_used)


def _max_helper_radix4_tree_reduction(enc_tensor, dim=None):
    use_fss = comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss")
    if not use_fss:
        return _max_helper_tree_reduction(enc_tensor, dim)
    if enc_tensor.dim() == 0:
        return enc_tensor
    from prix import fss

    cur = enc_tensor.flatten() if dim is None else enc_tensor.clone()
    dim_used = 0 if dim is None else (dim + cur.dim() if dim < 0 else dim)
    while cur.size(dim_used) > 1:
        m = cur.size(dim_used)
        if m == 2:
            x0, x1 = cur.split([1, 1], dim=dim_used)
            cur = fss.fss_max_pairwise(x0, x1)
            break
        q, r = divmod(m, 4)
        if r == 0:
            x0, x1, x2, x3 = cur.split([q, q, q, q], dim=dim_used)
            cur = fss.fss_max_radix4(x0, x1, x2, x3)
        elif r == 1:
            x0, x1, x2, x3, rem = cur.split([q, q, q, q, 1], dim=dim_used)
            cur = prix.cat(
                [fss.fss_max_radix4(x0, x1, x2, x3), rem], dim=dim_used
            )
        elif r == 2:
            if q > 0:
                x0, x1, x2, x3, u0, u1 = cur.split(
                    [q, q, q, q, 1, 1], dim=dim_used
                )
                cur = fss.fss_max_radix4(
                    prix.cat([x0, u0], dim=dim_used),
                    prix.cat([x1, u1], dim=dim_used),
                    prix.cat([x2, u0], dim=dim_used),
                    prix.cat([x3, u0], dim=dim_used),
                )
            else:
                x0, x1 = cur.split([1, 1], dim=dim_used)
                cur = fss.fss_max_pairwise(x0, x1)
        else:  # r == 3
            if q > 0:
                x0, x1, x2, x3, u0, u1, u2 = cur.split(
                    [q, q, q, q, 1, 1, 1], dim=dim_used
                )
                cur = fss.fss_max_radix4(
                    prix.cat([x0, u0], dim=dim_used),
                    prix.cat([x1, u1], dim=dim_used),
                    prix.cat([x2, u2], dim=dim_used),
                    prix.cat([x3, u0], dim=dim_used),
                )
            else:
                u0, u1, u2 = cur.split([1, 1, 1], dim=dim_used)
                cur = fss.fss_max_radix4(u0, u1, u2, u0)
    return cur.squeeze(dim_used)


def _max_helper_log_reduction(enc_tensor, dim=None):
    if enc_tensor.dim() == 0:
        return enc_tensor
    inp, dim_used = enc_tensor, dim
    if dim is None:
        dim_used = 0
        inp = enc_tensor.flatten()
    n = inp.size(dim_used)
    steps = int(math.log(builtins.max(n, 1)))
    enc_tensor_reduced = _compute_pairwise_comparisons_for_steps(
        inp, dim_used, steps
    )
    with cfg.temp_override({"functions.max.method": "pairwise"}):
        enc_max_vec, _ = enc_tensor_reduced.max(dim=dim_used)
    return enc_max_vec


def _max_helper_double_log_recursive(enc_tensor, dim):
    n = enc_tensor.size(dim)
    sqrt_n = int(math.sqrt(n))
    count_sqrt_n = n // sqrt_n
    if n == 1:
        return enc_tensor
    else:
        size_arr = [sqrt_n * count_sqrt_n, n % sqrt_n]
        split_enc_tensor, remainder = enc_tensor.split(size_arr, dim=dim)

        updated_enc_tensor_size = [
            sqrt_n,
            enc_tensor.size(dim + 1) * count_sqrt_n,
        ]
        size_arr = [enc_tensor.size(i) for i in range(enc_tensor.dim())]
        size_arr[dim], size_arr[dim + 1] = updated_enc_tensor_size
        split_enc_tensor = split_enc_tensor.reshape(size_arr)

        split_enc_max = _max_helper_double_log_recursive(split_enc_tensor, dim)

        size_arr[dim], size_arr[dim + 1] = [
            count_sqrt_n,
            enc_tensor.size(dim + 1),
        ]
        enc_max_tensor = split_enc_max.reshape(size_arr)
        full_max_tensor = prix.cat([enc_max_tensor, remainder], dim=dim)

        with cfg.temp_override({"functions.max.method": "pairwise"}):
            enc_max, _ = full_max_tensor.max(dim=dim, keepdim=True)
        return enc_max


def _max_helper_double_log_reduction(enc_tensor, dim=None):
    if enc_tensor.dim() == 0:
        return enc_tensor
    inp, dim_used, size_arr = enc_tensor, dim, ()
    if dim is None:
        dim_used = 0
        inp = enc_tensor.flatten()
    dim_used = dim_used + inp.dim() if dim_used < 0 else dim_used
    if inp.dim() > 1:
        size_arr = [inp.size(i) for i in range(inp.dim()) if i != dim_used]
    inp = inp.unsqueeze(dim_used + 1)
    enc_max_val = _max_helper_double_log_recursive(inp, dim_used)
    enc_max_val = enc_max_val.squeeze(dim_used + 1)
    enc_max_val = enc_max_val.reshape(size_arr)
    return enc_max_val


def _max_helper_accelerated_cascade(enc_tensor, dim=None):
    if enc_tensor.dim() == 0:
        return enc_tensor
    inp, dim_used = enc_tensor, dim
    if dim is None:
        dim_used = 0
        inp = enc_tensor.flatten()
    n = inp.size(dim_used)
    if n < 3:
        with cfg.temp_override({"functions.max.method": "pairwise"}):
            enc_max, _ = inp.max(dim=dim_used)
            return enc_max
    steps = (
        int(
            math.log(
                builtins.max(math.log(builtins.max(math.log(n), 1.01)), 1.01)
            )
        )
        + 1
    )
    enc_tensor_reduced = _compute_pairwise_comparisons_for_steps(
        inp, dim_used, steps
    )
    return _max_helper_double_log_reduction(enc_tensor_reduced, dim=dim_used)


def _max_helper_all_tree_reductions(
    enc_tensor, dim=None, method="log_reduction"
):
    if method == "tree":
        return _max_helper_tree_reduction(enc_tensor, dim)
    elif method == "radix4_tree":
        return _max_helper_radix4_tree_reduction(enc_tensor, dim)
    elif method == "log_reduction":
        return _max_helper_log_reduction(enc_tensor, dim)
    elif method == "double_log_reduction":
        return _max_helper_double_log_reduction(enc_tensor, dim)
    elif method == "accelerated_cascade":
        return _max_helper_accelerated_cascade(enc_tensor, dim)
    else:
        raise RuntimeError(f"Unknown max method: {method}")


def _argmax_helper_all_tree_reductions(
    enc_tensor, dim=None, method="log_reduction"
):
    enc_max_vec = _max_helper_all_tree_reductions(
        enc_tensor, dim=dim, method=method
    )
    enc_max_vec_orig = (
        enc_max_vec.unsqueeze(dim) if dim is not None else enc_max_vec
    )
    enc_one_hot_vec = enc_tensor.eq(enc_max_vec_orig)
    return enc_one_hot_vec, enc_max_vec


def _argmax_helper(
    enc_tensor, dim=None, one_hot=True, method="pairwise", _return_max=False
):
    if enc_tensor.dim() == 0:
        result = (
            enc_tensor.new(jnp.ones((), dtype=jnp.float32))
            if one_hot
            else enc_tensor.new(jnp.zeros((), dtype=jnp.float32))
        )
        if _return_max:
            return result, None
        return result

    updated_enc_tensor = enc_tensor.flatten() if dim is None else enc_tensor

    if method == "pairwise":
        result_args, result_val = _argmax_helper_pairwise(
            updated_enc_tensor, dim
        )
    elif method in [
        "tree",
        "radix4_tree",
        "log_reduction",
        "double_log_reduction",
        "accelerated_cascade",
    ]:
        result_args, result_val = _argmax_helper_all_tree_reductions(
            updated_enc_tensor, dim, method
        )
    else:
        raise RuntimeError(f"Unknown argmax method: {method}")

    result_args = result_args.weighted_index(dim)
    result_args = (
        result_args.view(enc_tensor.size()) if dim is None else result_args
    )

    if _return_max:
        return result_args, result_val
    return result_args


def _one_hot_to_index(tensor, dim, keepdim, device=None):
    if dim is None:
        result = tensor.flatten()
        indices = jnp.arange(tensor.nelement(), dtype=jnp.int64)
        result = result * indices
        return result.sum()
    else:
        size = [1] * tensor.dim()
        size[dim] = tensor.size(dim)
        indices = jnp.arange(tensor.size(dim), dtype=jnp.int64).reshape(size)
        result = tensor * indices
        return result.sum(dim, keepdim=keepdim)


def dropout(self, p=0.5, training=True, inplace=False):
    """Randomly zero elements of the input tensor with probability `p`."""
    if p == 0.0:
        return self if inplace else self.clone()
    elif p == 1.0:
        return self - self

    assert 0.0 < p < 1.0, "dropout probability has to be between 0 and 1"
    if not training:
        return self if inplace else self.clone()

    rand_tensor = prix.rand(self.size(), device=self.device)
    dropout_tensor = rand_tensor > p
    if inplace:
        result_tensor = self.div_(1 - p)
        return result_tensor.mul_(dropout_tensor)
    else:
        result_tensor = self.div(1 - p)
        return result_tensor.mul(dropout_tensor)


def topk_mask(self, k, dim=-1, method="pairwise"):
    """Return a secret 0/1 mask with `k` ones marking the `k` largest values."""
    n = self.size(dim)
    k = int(k)
    if not 0 < k <= n:
        raise ValueError(f"topk_mask needs 0 < k <= {n}, got {k}")
    nd = self.dim()
    d = dim % nd
    x = self if d == nd - 1 else self.transpose(d, nd - 1)
    if k == n:
        mask = x.new(jnp.ones(x.shape, dtype=jnp.float32), precision=0)
    elif method == "pairwise":
        diff = x.unsqueeze(-2) - x.unsqueeze(-1)
        diff.share = diff.share * 2
        if diff.rank == 0:
            idx = jnp.arange(n)
            diff.share = diff.share + (idx[None, :] < idx[:, None]).astype(
                diff.share.dtype
            )
        beats = (-diff)._ltz()
        rank = beats.sum(dim=-1)
        mask = (rank - k)._ltz()
    elif method == "argmax":
        big = float(2**12)
        work, mask = x, None
        for _ in range(k):
            a = work.argmax(dim=-1, one_hot=True)
            mask = a if mask is None else mask + a
            work = work - a * big
    else:
        raise ValueError(
            f"unknown topk_mask method {method!r} (use 'pairwise' or 'argmax')"
        )
    return mask if d == nd - 1 else mask.transpose(d, nd - 1)


def weighted_index(self, dim=None):
    """Returns a tensor with entries that are one-hot along dimension `dim`."""
    if dim is None:
        return self.flatten().weighted_index(dim=0).view(self.size())

    dim_pos = dim + self.dim() if dim < 0 else dim
    x = self.cumsum(dim_pos)
    max_weight = x.index_select(dim_pos, jnp.asarray([x.size(dim_pos) - 1]))
    r = prix.rand(max_weight.size(), device=self.device) * max_weight

    gt_val = x.gt(r)
    shifted = gt_val.roll(1, dims=dim_pos)
    idx = [slice(None)] * shifted.dim()
    idx[dim_pos] = 0
    shifted.share = shifted.share.at[tuple(idx)].set(0)

    return gt_val - shifted


def weighted_sample(self, dim=None):
    """Samples a single value across dimension `dim` with weights in `self`."""
    indices = self.weighted_index(dim)
    sample = self.mul(indices).sum(dim)
    return sample, indices


def bernoulli(self):
    """Return a tensor in {0, 1} sampled with probability `self`."""
    return self > prix.rand(self.size(), device=self.device)


def randn(*sizes, device=None):
    """Return a private Array of normal variates via Box-Muller."""
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = tuple(sizes[0])
    u = prix.rand(*sizes, device=device).flatten()
    odd_numel = u.numel() % 2 == 1
    if odd_numel:
        u = prix.cat([u, prix.rand((1,), device=device)])

    n = u.numel() // 2
    u1 = u[:n]
    u2 = u[n:]

    r2 = -2 * u1.log(input_in_01=True)
    r = r2.sqrt()
    cos_val, sin_val = u2.sub(0.5).mul(6.28318531).cossin()

    x = r.mul(sin_val)
    y = r.mul(cos_val)
    z = prix.cat([x, y])

    if odd_numel:
        z = z[1:]

    return z.view(*sizes)


def _pooling_output_shape(
    input_size, kernel_size, pad_l, pad_r, stride, dilation, ceil_mode
):
    numerator = input_size + pad_l + pad_r - dilation * (kernel_size - 1) - 1
    if ceil_mode:
        numerator += stride - 1
    output_size = numerator // stride + 1
    if ceil_mode and (output_size - 1) * stride >= input_size + pad_l:
        output_size -= 1
    return output_size


def _torch_pad_2d(arr, padding_4d, pad_value=0):
    pad_l, pad_r, pad_t, pad_b = padding_4d
    pad_widths = [(0, 0)] * (arr.ndim - 2) + [(pad_t, pad_b), (pad_l, pad_r)]
    return jnp.pad(arr, pad_widths, mode="constant", constant_values=pad_value)


def _pool2d_reshape(
    inp,
    kernel_size,
    padding=None,
    stride=None,
    dilation=1,
    ceil_mode=False,
    pad_value=0,
):
    k = (
        (kernel_size, kernel_size)
        if isinstance(kernel_size, int)
        else tuple(kernel_size)
    )
    s = (
        k
        if stride is None
        else ((stride, stride) if isinstance(stride, int) else tuple(stride))
    )
    d = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)

    if padding is not None:
        padding = (
            (padding, padding) if isinstance(padding, int) else tuple(padding)
        )
        padding_4d = (padding[1], padding[1], padding[0], padding[0])
    else:
        padding_4d = (0, 0, 0, 0)

    n = inp.shape[:-2]
    h = _pooling_output_shape(
        inp.shape[-2], k[0], padding_4d[2], padding_4d[3], s[0], d[0], ceil_mode
    )
    w = _pooling_output_shape(
        inp.shape[-1], k[1], padding_4d[0], padding_4d[1], s[1], d[1], ceil_mode
    )
    out_size = tuple(n + (h, w))

    pad_val = pad_value if comm.get().get_rank() == 0 else 0
    inp = _torch_pad_2d(inp, padding_4d, pad_value=pad_val)
    if ceil_mode:
        update_pad = [0, 0, 0, 0]
        update_pad[3] = builtins.max(
            0, h * s[0] + (k[0] - 1) * d[0] - inp.shape[-2]
        )
        update_pad[1] = builtins.max(
            0, w * s[1] + (k[1] - 1) * d[1] - inp.shape[-1]
        )
        inp = _torch_pad_2d(inp, tuple(update_pad), pad_value=pad_val)

    kernel_indices = jnp.arange(0, k[1] * d[1], d[1], dtype=jnp.int64)
    kernel_indices = jnp.concatenate(
        [
            kernel_indices + i * inp.shape[-1]
            for i in range(0, k[0] * d[0], d[0])
        ]
    )
    kernel_indices = jnp.stack([kernel_indices + i * s[1] for i in range(w)])

    offset = inp.shape[-1]
    kernel_indices = jnp.concatenate(
        [kernel_indices + i * s[0] * offset for i in range(h)]
    )

    for dim in range(2, inp.ndim):
        offset *= inp.shape[-dim]
        kernel_indices = jnp.stack(
            [kernel_indices + i * offset for i in range(inp.shape[-dim - 1])]
        )

    output = jnp.take(inp, kernel_indices)
    return output, out_size


def max_pool2d(
    self,
    kernel_size,
    padding=0,
    stride=None,
    dilation=1,
    ceil_mode=False,
    return_indices=False,
):
    """Applies a 2D max pooling over an input signal."""
    max_input = self.clone()
    pad_shift = 24 + builtins.max(0, builtins.min(int(self.precision), 30))
    max_input.share, output_size = _pool2d_reshape(
        self.share,
        kernel_size,
        padding=padding,
        stride=stride,
        dilation=dilation,
        ceil_mode=ceil_mode,
        pad_value=-(1 << pad_shift),
    )
    max_vals, argmax_vals = max_input.max(dim=-1, one_hot=True)
    max_vals = max_vals.view(output_size)
    if return_indices:
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        argmax_vals = argmax_vals.view(output_size + tuple(kernel_size))
        return max_vals, argmax_vals
    return max_vals


def adaptive_avg_pool2d(self, output_size):
    """Applies a 2D adaptive average pooling over an input signal."""
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    if output_size is None or output_size[0] is None:
        output_size = self.shape[-2:]
    if self.shape[-2:] == tuple(output_size):
        return self.clone()

    in_h, in_w = self.shape[-2], self.shape[-1]
    out_h, out_w = output_size
    stride_h = in_h // out_h
    stride_w = in_w // out_w
    kernel_h = in_h - (out_h - 1) * stride_h
    kernel_w = in_w - (out_w - 1) * stride_w
    return self.avg_pool2d((kernel_h, kernel_w), stride=(stride_h, stride_w))


def adaptive_max_pool2d(self, output_size, return_indices=False):
    """Applies a 2D adaptive max pooling over an input signal."""
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    if output_size is None or output_size[0] is None:
        output_size = self.shape[-2:]
    if self.shape[-2:] == tuple(output_size):
        if return_indices:
            return self.clone(), self.new(
                jnp.ones(self.shape + tuple(output_size))
            )
        return self.clone()

    in_h, in_w = self.shape[-2], self.shape[-1]
    out_h, out_w = output_size
    stride_h = in_h // out_h
    stride_w = in_w // out_w
    kernel_h = in_h - (out_h - 1) * stride_h
    kernel_w = in_w - (out_w - 1) * stride_w
    return self.max_pool2d(
        (kernel_h, kernel_w),
        stride=(stride_h, stride_w),
        return_indices=return_indices,
    )

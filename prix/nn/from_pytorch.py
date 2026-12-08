#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""`prix.nn.from_pytorch`: convert a PyTorch module into a PriX module.

    import torch, prix
    net = torch.nn.Sequential(
        torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
    )
    model = prix.nn.from_pytorch(net).make_private(src=0)

The module's `forward` is traced with `torch.fx`; every graph node is mapped to
the matching PriX layer or Array operation and the weights are copied.
Supported: the common layers (Linear, Conv1d/2d, BatchNorm1d/2d, LayerNorm,
RMSNorm, Embedding, MultiheadAttention with batch_first=True, activations,
softmax / log-softmax, dropout, pooling, Flatten) and the usual tensor
functions and methods (arithmetic, matmul, reshape / view / flatten / transpose
/ permute, cat / stack, sum / mean, ...). Anything else raises
NotImplementedError naming the node, so a model is either converted faithfully
or not at all. Requires `torch` (`pip install torch`).
"""

import operator

import jax.numpy as jnp
import numpy as np

import prix
from prix.nn import activations as _nn_act
from prix.nn import attention as _nn_attn
from prix.nn import base as _nn_base
from prix.nn import conv as _nn_conv
from prix.nn import linear as _nn_linear
from prix.nn import norm as _nn_norm

__all__ = ["from_pytorch", "from_torch_export"]


def _np(t):
    return jnp.asarray(t.detach().cpu().numpy().astype(np.float32))


def _set(mod, name, tensor):
    if tensor is None:
        if name in mod._parameters:
            del mod._parameters[name]
        return
    mod.set_parameter(name, _np(tensor))


class _TorchMHA(_nn_base.Module):
    """Convert `torch.nn.MultiheadAttention(batch_first=True)` to PriX.

    Returns `(output, None)`.
    """

    def __init__(self, m):
        super().__init__()
        d = m.embed_dim
        self.mha = _nn_attn.MultiheadAttention(
            d, m.num_heads, bias=m.in_proj_bias is not None
        )
        if m.in_proj_weight is None:
            raise NotImplementedError(
                "MultiheadAttention with separate q/k/v dims is not supported"
            )
        w, b = m.in_proj_weight, m.in_proj_bias
        for i, proj in enumerate(
            (self.mha.q_proj, self.mha.k_proj, self.mha.v_proj)
        ):
            _set(proj, "weight", w[i * d : (i + 1) * d])
            _set(proj, "bias", None if b is None else b[i * d : (i + 1) * d])
        _set(self.mha.out_proj, "weight", m.out_proj.weight)
        _set(self.mha.out_proj, "bias", m.out_proj.bias)

    def forward(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        **kw,
    ):
        if key_padding_mask is not None:
            raise NotImplementedError("key_padding_mask is not supported")
        mask = None if attn_mask is None else _public(attn_mask)
        return self.mha(query, key, value, attn_mask=mask), None


def _public(t):
    try:
        import torch

        if isinstance(t, torch.Tensor):
            if t.dtype == torch.bool:  # torch: True = not allowed to attend
                return jnp.where(
                    jnp.asarray(t.cpu().numpy()), -1e9, 0.0
                ).astype(jnp.float32)
            # -inf / finfo.min masks: keep them finite;
            # prix.nn.MultiheadAttention turns entries below -1e3 into
            # softmax's mask argument instead of encoding them.
            return jnp.maximum(_np(t), -1e9)
    except ImportError:
        pass
    return t


def _convert_module(m):
    import torch.nn as tnn

    t = type(m)
    if t is tnn.Linear:
        out = _nn_linear.Linear(
            m.in_features, m.out_features, bias=m.bias is not None
        )
        _set(out, "weight", m.weight)
        _set(out, "bias", m.bias)
        return out
    if t in (tnn.Conv1d, tnn.Conv2d):
        if isinstance(m.padding, str):
            raise NotImplementedError(
                f"{t.__name__} with padding={m.padding!r} is not supported"
            )
        cls = _nn_conv.Conv1d if t is tnn.Conv1d else _nn_conv.Conv2d
        k = m.kernel_size[0] if t is tnn.Conv1d else tuple(m.kernel_size)

        def conv(v):
            return v[0] if t is tnn.Conv1d else tuple(v)

        out = cls(
            m.in_channels,
            m.out_channels,
            k,
            stride=conv(m.stride),
            padding=conv(m.padding),
            dilation=conv(m.dilation),
            groups=m.groups,
            bias=m.bias is not None,
        )
        _set(out, "weight", m.weight)
        _set(out, "bias", m.bias)
        return out
    if t in (tnn.BatchNorm1d, tnn.BatchNorm2d):
        cls = (
            _nn_norm.BatchNorm1d
            if t is tnn.BatchNorm1d
            else _nn_norm.BatchNorm2d
        )
        out = cls(
            m.num_features,
            eps=m.eps,
            momentum=m.momentum if m.momentum is not None else 0.1,
            affine=m.affine,
            track_running_stats=m.track_running_stats,
        )
        if m.affine:
            _set(out, "weight", m.weight)
            _set(out, "bias", m.bias)
        if m.track_running_stats:
            out.set_buffer("running_mean", _np(m.running_mean))
            out.set_buffer("running_var", _np(m.running_var))
        out.training = m.training
        return out
    if t is tnn.LayerNorm:
        if len(m.normalized_shape) != 1:
            raise NotImplementedError(
                "LayerNorm over more than the last dimension is not supported"
            )
        out = _nn_norm.LayerNorm(
            m.normalized_shape[0], eps=m.eps, bias=m.bias is not None
        )
        if m.weight is not None:
            _set(out, "weight", m.weight)
        if m.bias is not None:
            _set(out, "bias", m.bias)
        return out
    if getattr(tnn, "RMSNorm", None) is not None and t is tnn.RMSNorm:
        out = _nn_norm.RMSNorm(
            m.normalized_shape[0], m.eps if m.eps is not None else 1e-6
        )
        if m.weight is not None:
            _set(out, "weight", m.weight)
        return out
    if t is tnn.Embedding:
        out = _nn_linear.Embedding(m.num_embeddings, m.embedding_dim)
        _set(out, "weight", m.weight)
        return out
    if t is tnn.MultiheadAttention:
        if not m.batch_first:
            raise NotImplementedError(
                "MultiheadAttention needs batch_first=True"
            )
        return _TorchMHA(m)
    simple = {
        tnn.ReLU: lambda: _nn_act.ReLU(),
        tnn.GELU: lambda: (
            _nn_act.GELU()
            if m.approximate == "none"
            else _unsupported(m, "approximate='tanh'")
        ),
        tnn.SiLU: lambda: _nn_act.SiLU(),
        tnn.Sigmoid: lambda: _nn_act.Sigmoid(),
        tnn.Tanh: lambda: _nn_act.Tanh(),
        tnn.Identity: lambda: _nn_base.Identity(),
        tnn.Softmax: lambda: _nn_act.Softmax(
            m.dim if m.dim is not None else -1
        ),
        tnn.LogSoftmax: lambda: _nn_act.LogSoftmax(
            m.dim if m.dim is not None else -1
        ),
        tnn.Dropout: lambda: _nn_act.Dropout(m.p),
        tnn.Flatten: lambda: _nn_conv.Flatten(m.start_dim, m.end_dim),
        tnn.Hardtanh: lambda: _nn_act.Hardtanh(m.min_val, m.max_val),
        tnn.ReLU6: lambda: _nn_act.ReLU6(),
        tnn.MaxPool2d: lambda: (
            _unsupported(m, f"dilation={m.dilation}")
            if (m.dilation != 1 and m.dilation != (1, 1))
            else _nn_conv.MaxPool2d(
                m.kernel_size,
                stride=m.stride,
                padding=m.padding,
                ceil_mode=m.ceil_mode,
            )
        ),
        tnn.AvgPool2d: lambda: _nn_conv.AvgPool2d(
            m.kernel_size,
            stride=m.stride,
            padding=m.padding,
            ceil_mode=m.ceil_mode,
        ),
        tnn.AdaptiveAvgPool2d: lambda: _nn_conv.AdaptiveAvgPool2d(
            m.output_size
        ),
    }
    if t in simple:
        return simple[t]()
    raise NotImplementedError(
        f"torch module {t.__name__} is not supported by prix.nn.from_pytorch"
    )


def _unsupported(m, what):
    raise NotImplementedError(f"{type(m).__name__}({what}) is not supported")


def _function_table():
    import torch
    import torch.nn.functional as pt_fn

    def linear(x, w, b=None):
        y = x.matmul(
            w.t() if isinstance(w, prix.Array) else jnp.swapaxes(w, -1, -2)
        )
        return y if b is None else y + b

    def softmax(x, dim=None, **kw):
        return x.softmax(dim=-1 if dim is None else dim)

    def log_softmax(x, dim=None, **kw):
        return x.log_softmax(dim=-1 if dim is None else dim)

    def gelu(x, approximate="none"):
        if approximate != "none":
            raise NotImplementedError(
                "gelu(approximate='tanh') is not supported"
            )
        return x.gelu()

    def dropout(x, p=0.5, training=True, inplace=False):
        return x.dropout(p, training=training)

    def reduce(name):
        def f(x, dim=None, keepdim=False, **kw):
            return getattr(x, name)(dim=dim, keepdim=keepdim)

        return f

    def flatten(x, start_dim=0, end_dim=-1):
        return x.flatten(start_dim, end_dim)

    return {
        torch.add: lambda a, b, alpha=1: a + (b * alpha if alpha != 1 else b),
        torch.sub: lambda a, b, alpha=1: a - (b * alpha if alpha != 1 else b),
        torch.mul: operator.mul,
        torch.div: operator.truediv,
        torch.matmul: operator.matmul,
        torch.bmm: operator.matmul,
        torch.neg: operator.neg,
        torch.relu: lambda x: x.relu(),
        pt_fn.relu: lambda x, inplace=False: x.relu(),
        pt_fn.gelu: gelu,
        pt_fn.silu: lambda x, inplace=False: x.silu(),
        torch.sigmoid: lambda x: x.sigmoid(),
        pt_fn.sigmoid: lambda x: x.sigmoid(),
        torch.tanh: lambda x: x.tanh(),
        pt_fn.tanh: lambda x: x.tanh(),
        torch.exp: lambda x: x.exp(),
        torch.sqrt: lambda x: x.sqrt(),
        torch.rsqrt: lambda x: x.inv_sqrt(),
        pt_fn.softmax: softmax,
        torch.softmax: softmax,
        pt_fn.log_softmax: log_softmax,
        torch.log_softmax: log_softmax,
        pt_fn.linear: linear,
        pt_fn.dropout: dropout,
        pt_fn.scaled_dot_product_attention: _aten_sdpa,
        torch.flatten: flatten,
        torch.reshape: lambda x, shape: x.reshape(tuple(shape)),
        torch.transpose: lambda x, d0, d1: x.transpose(d0, d1),
        torch.permute: lambda x, dims: x.permute(*dims),
        torch.cat: lambda ts, dim=0: prix.cat(list(ts), dim=dim),
        torch.concat: lambda ts, dim=0: prix.cat(list(ts), dim=dim),
        torch.stack: lambda ts, dim=0: prix.stack(list(ts), dim=dim),
        torch.sum: reduce("sum"),
        torch.mean: reduce("mean"),
        torch.unsqueeze: lambda x, dim: x.unsqueeze(dim),
        torch.squeeze: lambda x, dim=None: x.squeeze(dim),
    }


_METHODS = {
    "view": lambda x, *s: x.reshape(
        *(s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s)
    ),
    "reshape": lambda x, *s: x.reshape(
        *(s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s)
    ),
    "flatten": lambda x, start_dim=0, end_dim=-1: x.flatten(start_dim, end_dim),
    "transpose": lambda x, d0, d1: x.transpose(d0, d1),
    "permute": lambda x, *d: x.permute(
        *(d[0] if len(d) == 1 and isinstance(d[0], (tuple, list)) else d)
    ),
    "t": lambda x: x.t(),
    "contiguous": lambda x, **kw: x,
    "clone": lambda x, **kw: x.clone(),
    "unsqueeze": lambda x, dim: x.unsqueeze(dim),
    "squeeze": lambda x, dim=None: x.squeeze(dim),
    "expand": lambda x, *s: x.expand(*s),
    "size": lambda x, dim=None: (
        x.size(dim) if dim is not None else tuple(x.size())
    ),
    "dim": lambda x: x.dim(),
    "sum": lambda x, dim=None, keepdim=False: x.sum(dim=dim, keepdim=keepdim),
    "mean": lambda x, dim=None, keepdim=False: x.mean(dim=dim, keepdim=keepdim),
    "softmax": lambda x, dim=-1: x.softmax(dim=dim),
    "log_softmax": lambda x, dim=-1: x.log_softmax(dim=dim),
    "relu": lambda x: x.relu(),
    "sigmoid": lambda x: x.sigmoid(),
    "tanh": lambda x: x.tanh(),
    "exp": lambda x: x.exp(),
    "matmul": lambda x, y: x.matmul(y),
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": lambda x, y: x / y,
    "chunk": lambda x, chunks, dim=0: (
        x.chunk(chunks, dim=dim)
        if isinstance(x, prix.Array)
        else tuple(
            jnp.split(
                x,
                list(
                    range(
                        (int(x.shape[int(dim)]) + int(chunks) - 1)
                        // int(chunks),
                        int(x.shape[int(dim)]),
                        (int(x.shape[int(dim)]) + int(chunks) - 1)
                        // int(chunks),
                    )
                ),
                axis=int(dim),
            )
        )
    ),
    "split": lambda x, size, dim=0: (
        x.split(size, dim=dim)
        if isinstance(x, prix.Array)
        else tuple(
            jnp.split(
                x,
                list(range(int(size), int(x.shape[int(dim)]), int(size)))
                if isinstance(size, int)
                else np.cumsum(size)[:-1].tolist(),
                axis=int(dim),
            )
        )
    ),
}


class PyTorchGraphModule(_nn_base.Module):
    """A PriX module evaluating a traced torch.fx graph."""

    def __init__(self, graph, submodules, attrs, functions):
        super().__init__()
        object.__setattr__(self, "_graph_nodes", list(graph.nodes))
        object.__setattr__(self, "_fn_table", functions)
        object.__setattr__(self, "_names", {})
        for i, (path, sub) in enumerate(submodules.items()):
            key = f"m{i}_" + path.replace(".", "_")
            self._names[path] = key
            self.add_module(key, sub)
        for i, (path, tensor) in enumerate(attrs.items()):
            key = f"p{i}_" + path.replace(".", "_")
            self._names[path] = key
            self.register_parameter(key, _np(tensor))

    def forward(self, *inputs):
        env = {}
        it = iter(inputs)

        def load(a):
            if isinstance(a, (tuple, list)):
                return type(a)(load(v) for v in a)
            if isinstance(a, dict):
                return {k: load(v) for k, v in a.items()}
            if hasattr(a, "op") and hasattr(a, "target") and hasattr(a, "name"):
                return env[a.name]
            return _public(a)

        for node in self._graph_nodes:
            args, kwargs = load(node.args), load(node.kwargs)
            if node.op == "placeholder":
                env[node.name] = next(it)
            elif node.op == "get_attr":
                env[node.name] = getattr(self, self._names[node.target])
            elif node.op == "call_module":
                env[node.name] = getattr(self, self._names[node.target])(
                    *args, **kwargs
                )
            elif node.op == "call_function":
                fn = self._fn_table.get(node.target)
                if (
                    fn is None
                    and getattr(node.target, "__module__", None) == "_operator"
                ):
                    fn = node.target
                if fn is None:
                    raise NotImplementedError(
                        f"node {node.name}: function {node.target} "
                        "is not supported"
                    )
                env[node.name] = fn(*args, **kwargs)
            elif node.op == "call_method":
                fn = _METHODS.get(node.target)
                if fn is None:
                    raise NotImplementedError(
                        f"node {node.name}: method .{node.target}() "
                        "is not supported"
                    )
                env[node.name] = fn(*args, **kwargs)
            elif node.op == "output":
                return args[0]
        raise RuntimeError("graph has no output node")


def _aten_sdpa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    """Evaluate `aten.scaled_dot_product_attention` on PriX or JAX tensors."""
    import math

    import jax

    is_priv = isinstance(query, prix.Array)
    if enable_gqa and key.shape[-3] != query.shape[-3]:
        rep = query.shape[-3] // key.shape[-3]
        if is_priv:
            b, h_kv, s, d = key.shape
            key = (
                key[:, :, None, :, :]
                .expand(b, h_kv, rep, s, d)
                .reshape(b, h_kv * rep, s, d)
            )
            value = (
                value[:, :, None, :, :]
                .expand(b, h_kv, rep, s, d)
                .reshape(b, h_kv * rep, s, d)
            )
        else:
            key = jnp.repeat(key, rep, axis=-3)
            value = jnp.repeat(value, rep, axis=-3)

    d_h = int(query.shape[-1])
    sc = (1.0 / math.sqrt(d_h)) if scale is None else float(scale)
    kt = key.transpose(-2, -1) if is_priv else jnp.swapaxes(key, -2, -1)
    scores = query.matmul(kt, scale=sc) if is_priv else (query @ kt) * sc

    q_len, k_len = int(query.shape[-2]), int(key.shape[-2])
    if is_causal:
        keep = jnp.tril(jnp.ones((q_len, k_len), dtype=bool))
        if is_priv:
            probs = scores.softmax(dim=-1, mask=keep)
        else:
            probs = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)
    elif attn_mask is not None:
        m_arr = None
        try:
            import torch

            if isinstance(attn_mask, torch.Tensor):
                if attn_mask.dtype == torch.bool:
                    m_arr = jnp.asarray(attn_mask.cpu().numpy(), dtype=bool)
                else:
                    m_arr = jnp.asarray(_np(attn_mask), dtype=jnp.float32)
        except ImportError:
            pass
        if m_arr is None:
            m_arr = jnp.asarray(attn_mask)
        if m_arr.dtype == jnp.bool_:
            if is_priv:
                probs = scores.softmax(dim=-1, mask=m_arr)
            else:
                probs = jax.nn.softmax(
                    jnp.where(m_arr, scores, -jnp.inf), axis=-1
                )
        else:
            am = jnp.asarray(m_arr, dtype=jnp.float32)
            if is_priv:
                keep = am > -1e3
                scores = scores + jnp.where(keep, am, 0.0)
                probs = scores.softmax(dim=-1, mask=keep)
            else:
                probs = jax.nn.softmax(scores + am, axis=-1)
    else:
        probs = (
            scores.softmax(dim=-1)
            if is_priv
            else jax.nn.softmax(scores, axis=-1)
        )
    return probs.matmul(value) if is_priv else (probs @ value)


def _aten_rms_norm(x, normalized_shape, weight=None, eps=None):
    eps_v = 1e-6 if eps is None else float(eps)
    if isinstance(x, prix.Array):
        from prix.approximations import _prescale_bits
        from prix.approximations import _rms_normalize
        from prix.approximations import norm_prescale

        s = _prescale_bits(None)
        xs = norm_prescale(x, s)
        w = (
            weight
            if weight is not None
            else jnp.ones(tuple(normalized_shape), dtype=jnp.float32)
        )
        return _rms_normalize(xs, w, eps_v, s)
    import jax

    out = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps_v)
    return out * weight if weight is not None else out


def _aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if isinstance(x, prix.Array):
        from prix.approximations import layernorm

        w = (
            weight
            if weight is not None
            else jnp.ones(tuple(normalized_shape), dtype=jnp.float32)
        )
        return layernorm(x, w, bias, eps=float(eps))
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    out = (x - mean) / jnp.sqrt(var + float(eps))
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def _aten_linear(x, weight, bias=None):
    wt = (
        weight.t()
        if isinstance(weight, prix.Array)
        else jnp.swapaxes(weight, -2, -1)
    )
    out = x.matmul(wt) if isinstance(x, prix.Array) else (x @ wt)
    if bias is not None:
        out = out + bias
    return out


def _aten_embedding(
    weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False
):
    if isinstance(indices, prix.Array):
        return indices.evaluate_embed(weight)
    idx = jnp.asarray(indices, dtype=jnp.int64)
    if isinstance(weight, prix.Array):
        return weight.index_select(0, idx.reshape(-1)).reshape(
            (*idx.shape, weight.shape[-1])
        )
    return jnp.take(weight, idx, axis=0)


def _aten_softmax(x, dim=-1, half_to_float=False):
    import jax

    return (
        x.softmax(dim=int(dim))
        if isinstance(x, prix.Array)
        else jax.nn.softmax(x, axis=int(dim))
    )


def _aten_log_softmax(x, dim=-1, half_to_float=False):
    import jax

    return (
        x.log_softmax(dim=int(dim))
        if isinstance(x, prix.Array)
        else jax.nn.log_softmax(x, axis=int(dim))
    )


def _aten_op_table():
    """Map canonical PyTorch 2.x ATen op names to PriX/JAX handlers."""
    import jax

    def _u(meth, jfn):
        return lambda x: (
            getattr(x, meth)() if isinstance(x, prix.Array) else jfn(x)
        )

    def _sum(x, dim=None, keepdim=False, dtype=None):
        if isinstance(x, prix.Array):
            return x.sum(dim=dim, keepdim=bool(keepdim))
        ax = (
            None
            if dim is None
            else tuple(dim)
            if isinstance(dim, (list, tuple))
            else int(dim)
        )
        return jnp.sum(x, axis=ax, keepdims=bool(keepdim))

    def _mean(x, dim=None, keepdim=False, dtype=None):
        if isinstance(x, prix.Array):
            return x.mean(dim=dim, keepdim=bool(keepdim))
        ax = (
            None
            if dim is None
            else tuple(dim)
            if isinstance(dim, (list, tuple))
            else int(dim)
        )
        return jnp.mean(x, axis=ax, keepdims=bool(keepdim))

    def _slice(x, dim=0, start=None, end=None, step=1):
        ndim = x.dim() if isinstance(x, prix.Array) else x.ndim
        d = int(dim) % ndim
        idx = [slice(None)] * ndim
        s = None if start is None else int(start)
        e = None if (end is None or int(end) >= (1 << 60)) else int(end)
        idx[d] = slice(s, e, int(step))
        return x[tuple(idx)]

    def _select(x, dim, index):
        ndim = x.dim() if isinstance(x, prix.Array) else x.ndim
        d = int(dim) % ndim
        idx = [slice(None)] * ndim
        idx[d] = int(index)
        return x[tuple(idx)]

    def _wrap_private_list(tensors):
        ref = next(t for t in tensors if isinstance(t, prix.Array))
        return [
            t
            if isinstance(t, prix.Array)
            else prix.Array(
                jnp.asarray(t, dtype=jnp.float32), src=0, device=ref.device
            )
            for t in tensors
        ]

    def _cat(tensors, dim=0):
        if any(isinstance(t, prix.Array) for t in tensors):
            return prix.cat(_wrap_private_list(tensors), dim=int(dim))
        return jnp.concatenate(list(tensors), axis=int(dim))

    def _stack(tensors, dim=0):
        if any(isinstance(t, prix.Array) for t in tensors):
            return prix.stack(_wrap_private_list(tensors), dim=int(dim))
        return jnp.stack(list(tensors), axis=int(dim))

    def _view(x, shape):
        sh = tuple(int(d) for d in shape)
        return (
            x.reshape(*sh) if isinstance(x, prix.Array) else jnp.reshape(x, sh)
        )

    def _transpose(x, d0, d1):
        return (
            x.transpose(int(d0), int(d1))
            if isinstance(x, prix.Array)
            else jnp.swapaxes(x, int(d0), int(d1))
        )

    def _permute(x, dims):
        ds = tuple(int(d) for d in dims)
        return (
            x.permute(*ds)
            if isinstance(x, prix.Array)
            else jnp.transpose(x, ds)
        )

    def _unsqueeze(x, dim):
        return (
            x.unsqueeze(int(dim))
            if isinstance(x, prix.Array)
            else jnp.expand_dims(x, axis=int(dim))
        )

    def _squeeze(x, dim=None):
        if dim is None:
            return x.squeeze() if isinstance(x, prix.Array) else jnp.squeeze(x)
        return (
            x.squeeze(int(dim))
            if isinstance(x, prix.Array)
            else jnp.squeeze(x, axis=int(dim))
        )

    def _expand(x, sizes, implicit=False):
        offset = len(sizes) - len(x.shape)
        sh = tuple(
            int(s) if int(s) != -1 else int(x.shape[i - offset])
            for i, s in enumerate(sizes)
        )
        return (
            x.expand(*sh)
            if isinstance(x, prix.Array)
            else jnp.broadcast_to(x, sh)
        )

    def _chunk(x, chunks, dim=0):
        n = int(x.shape[int(dim)])
        c = int(chunks)
        if n == 0:
            return (x,)
        sz = (n + c - 1) // c
        if isinstance(x, prix.Array):
            return x.split(sz, dim=int(dim))
        return tuple(jnp.split(x, list(range(sz, n, sz)), axis=int(dim)))

    def _split(x, split_size, dim=0):
        if isinstance(x, prix.Array):
            return x.split(split_size, dim=int(dim))
        if isinstance(split_size, (int, np.integer)):
            step = int(split_size)
            n = int(x.shape[int(dim)])
            return tuple(
                jnp.split(x, list(range(step, n, step)), axis=int(dim))
            )
        offs = np.cumsum(split_size)[:-1].tolist()
        return tuple(jnp.split(x, offs, axis=int(dim)))

    def _gelu(x, approximate="none"):
        return (
            x.gelu()
            if isinstance(x, prix.Array)
            else jax.nn.gelu(x, approximate=(approximate == "tanh"))
        )

    def _hardtanh(x, min_val=-1.0, max_val=1.0):
        return (
            x.hardtanh(float(min_val), float(max_val))
            if isinstance(x, prix.Array)
            else jnp.clip(x, float(min_val), float(max_val))
        )

    def _pow(x, exponent):
        if float(exponent) == 2.0:
            return x.square() if isinstance(x, prix.Array) else (x * x)
        if float(exponent) == 0.5:
            return x.sqrt() if isinstance(x, prix.Array) else jnp.sqrt(x)
        if float(exponent) == -0.5:
            return (
                x.inv_sqrt() if isinstance(x, prix.Array) else jax.lax.rsqrt(x)
            )
        return x**exponent

    def _convolution(
        x,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    ):
        if transposed:
            raise NotImplementedError("transposed convolution is not supported")
        if len(stride) == 1:
            out = (
                x.conv1d(
                    weight,
                    stride=int(stride[0]),
                    padding=int(padding[0]),
                    dilation=int(dilation[0]),
                    groups=int(groups),
                )
                if isinstance(x, prix.Array)
                else jax.lax.conv_general_dilated(
                    x,
                    weight,
                    window_strides=(int(stride[0]),),
                    padding=[(int(padding[0]), int(padding[0]))],
                    rhs_dilation=(int(dilation[0]),),
                    feature_group_count=int(groups),
                )
            )
            if bias is not None:
                out = out + bias.reshape(1, -1, 1)
            return out
        out = (
            x.conv2d(
                weight,
                stride=tuple(int(s) for s in stride),
                padding=tuple(int(p) for p in padding),
                dilation=tuple(int(d) for d in dilation),
                groups=int(groups),
            )
            if isinstance(x, prix.Array)
            else jax.lax.conv_general_dilated(
                x,
                weight,
                window_strides=tuple(int(s) for s in stride),
                padding=[(int(p), int(p)) for p in padding],
                rhs_dilation=tuple(int(d) for d in dilation),
                feature_group_count=int(groups),
            )
        )
        if bias is not None:
            out = out + bias.reshape(1, -1, 1, 1)
        return out

    return {
        "aten.linear": _aten_linear,
        "aten.mm": lambda a, b: (
            a.matmul(b) if isinstance(a, prix.Array) else (a @ b)
        ),
        "aten.bmm": lambda a, b: (
            a.matmul(b) if isinstance(a, prix.Array) else (a @ b)
        ),
        "aten.matmul": lambda a, b: (
            a.matmul(b) if isinstance(a, prix.Array) else (a @ b)
        ),
        "aten.addmm": lambda bias, a, b, beta=1, alpha=1: (
            (a.matmul(b) if isinstance(a, prix.Array) else (a @ b)) * alpha
            + bias * beta
        ),
        "aten.add": lambda a, b, alpha=1: a + (b * alpha if alpha != 1 else b),
        "aten.sub": lambda a, b, alpha=1: a - (b * alpha if alpha != 1 else b),
        "aten.mul": lambda a, b: a * b,
        "aten.div": lambda a, b, rounding_mode=None: a / b,
        "aten.neg": lambda a: -a,
        "aten.pow": _pow,
        "aten.sqrt": _u("sqrt", jnp.sqrt),
        "aten.rsqrt": _u("inv_sqrt", jax.lax.rsqrt),
        "aten.reciprocal": _u("reciprocal", lambda x: 1.0 / x),
        "aten.exp": _u("exp", jnp.exp),
        "aten.log": _u("log", jnp.log),
        "aten.sin": _u("sin", jnp.sin),
        "aten.cos": _u("cos", jnp.cos),
        "aten.relu": _u("relu", jax.nn.relu),
        "aten.relu_": _u("relu", jax.nn.relu),
        "aten.gelu": _gelu,
        "aten.silu": _u("silu", jax.nn.silu),
        "aten.silu_": _u("silu", jax.nn.silu),
        "aten.sigmoid": _u("sigmoid", jax.nn.sigmoid),
        "aten.tanh": _u("tanh", jnp.tanh),
        "aten.hardtanh": _hardtanh,
        "aten.softmax": _aten_softmax,
        "aten._softmax": _aten_softmax,
        "aten.log_softmax": _aten_log_softmax,
        "aten._log_softmax": _aten_log_softmax,
        "aten.layer_norm": _aten_layer_norm,
        "aten.native_layer_norm": lambda x, sh, w=None, b=None, eps=1e-5: (
            _aten_layer_norm(x, sh, w, b, eps),
            None,
            None,
        ),
        "aten.rms_norm": _aten_rms_norm,
        "aten.scaled_dot_product_attention": _aten_sdpa,
        "aten.embedding": _aten_embedding,
        "aten.convolution": _convolution,
        "aten.dropout": lambda x, p=0.5, train=False: x,
        "aten.native_dropout": lambda x, p=0.5, train=False: (x, None),
        "aten.view": _view,
        "aten.reshape": _view,
        "aten._unsafe_view": _view,
        "aten.t": lambda x: (
            x.t() if isinstance(x, prix.Array) else jnp.swapaxes(x, -2, -1)
        ),
        "aten.transpose": _transpose,
        "aten.permute": _permute,
        "aten.contiguous": lambda x, memory_format=None: x,
        "aten.clone": lambda x, memory_format=None: (
            x.clone() if isinstance(x, prix.Array) else x
        ),
        "aten.unsqueeze": _unsqueeze,
        "aten.squeeze": _squeeze,
        "aten.expand": _expand,
        "aten.slice": _slice,
        "aten.select": _select,
        "aten.chunk": _chunk,
        "aten.split": _split,
        "aten.split_with_sizes": _split,
        "aten.cat": _cat,
        "aten.stack": _stack,
        "aten.sum": _sum,
        "aten.mean": _mean,
        "aten.detach": lambda x: x,
        "aten.alias": lambda x: x,
        "aten.to": lambda x, *a, **kw: x,
        "aten._to_copy": lambda x, *a, **kw: x,
    }


def _aten_base_name(target) -> str | None:
    """Normalize `torch.ops.aten.linear.default` -> `'aten.linear'`."""
    name = str(target)
    if name.startswith("aten."):
        parts = name.split(".")
        if len(parts) >= 2:
            return f"{parts[0]}.{parts[1]}"
    return None


class _NodeRef:
    """Lightweight reference to a prior node value in an exported graph."""

    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = str(name)


def _freeze_arg(a):
    """Strip PyTorch FX Node/FakeTensor objects into pure-Python IR specs."""
    if isinstance(a, (tuple, list)):
        return type(a)(_freeze_arg(v) for v in a)
    if isinstance(a, dict):
        return {k: _freeze_arg(v) for k, v in a.items()}
    if hasattr(a, "op") and hasattr(a, "target") and hasattr(a, "name"):
        return _NodeRef(a.name)
    return _public(a)


class ExportedPyTorchModule(_nn_base.Module):
    """A PriX module evaluating a `torch.export.ExportedProgram` ATen graph.

    Compiles the exported FX graph into pure-Python instructions on init so
    no PyTorch `Node` or `FakeTensor` metadata is retained (fully compatible
    with `copy.deepcopy`, `prix.simulate`, and multi-process `prix.run`).
    """

    def __init__(self, exported_program):
        super().__init__()
        from torch.export.graph_signature import InputKind

        ep = exported_program
        aten_table = _aten_op_table()
        param_map = {}
        buf_map = {}
        user_inputs = []
        state = ep.state_dict
        consts = ep.constants

        for idx, spec in enumerate(ep.graph_signature.input_specs):
            arg_name = spec.arg.name
            if spec.kind == InputKind.USER_INPUT:
                user_inputs.append(arg_name)
            elif spec.kind == InputKind.PARAMETER:
                p_key = f"p{idx}_" + spec.target.replace(".", "_")
                self.register_parameter(p_key, _np(state[spec.target]))
                param_map[arg_name] = p_key
            elif spec.kind == InputKind.BUFFER:
                b_key = f"b{idx}_" + spec.target.replace(".", "_")
                self.register_buffer(b_key, _np(state[spec.target]))
                buf_map[arg_name] = b_key
            elif spec.kind == InputKind.CONSTANT_TENSOR:
                c_key = f"c{idx}_" + spec.target.replace(".", "_")
                self.register_buffer(c_key, _np(consts[spec.target]))
                buf_map[arg_name] = c_key

        instructions = []
        for node in ep.graph.nodes:
            if node.op == "placeholder":
                continue
            f_args = _freeze_arg(node.args)
            f_kwargs = _freeze_arg(node.kwargs)
            if node.op == "call_function":
                if node.target is operator.getitem:
                    instructions.append(
                        ("getitem", node.name, None, f_args, f_kwargs)
                    )
                elif getattr(node.target, "__module__", None) == "_operator":
                    instructions.append(
                        (
                            "operator",
                            node.name,
                            node.target.__name__,
                            f_args,
                            f_kwargs,
                        )
                    )
                else:
                    base = _aten_base_name(node.target)
                    if base is None or base not in aten_table:
                        raise NotImplementedError(
                            f"torch.export node {node.name}: ATen op "
                            f"{node.target} is not supported"
                        )
                    instructions.append(
                        ("aten", node.name, base, f_args, f_kwargs)
                    )
            elif node.op == "output":
                instructions.append(
                    ("output", node.name, None, f_args, f_kwargs)
                )

        object.__setattr__(self, "_instructions", instructions)
        object.__setattr__(self, "_param_map", param_map)
        object.__setattr__(self, "_buf_map", buf_map)
        object.__setattr__(self, "_user_inputs", user_inputs)

    def forward(self, *inputs):
        env = {}
        if len(inputs) != len(self._user_inputs):
            raise TypeError(
                f"Expected {len(self._user_inputs)} input(s), got {len(inputs)}"
            )
        for name, val in zip(self._user_inputs, inputs, strict=True):
            env[name] = val
        for arg_name, p_key in self._param_map.items():
            env[arg_name] = self._parameters[p_key]
        for arg_name, b_key in self._buf_map.items():
            env[arg_name] = self._buffers[b_key]

        aten_table = _aten_op_table()

        def load(a):
            if isinstance(a, _NodeRef):
                return env[a.name]
            if isinstance(a, (tuple, list)):
                return type(a)(load(v) for v in a)
            if isinstance(a, dict):
                return {k: load(v) for k, v in a.items()}
            return a

        for kind, name, key, raw_args, raw_kwargs in self._instructions:
            args, kwargs = load(raw_args), load(raw_kwargs)
            if kind == "getitem":
                env[name] = args[0][args[1]]
            elif kind == "operator":
                env[name] = getattr(operator, key)(*args, **kwargs)
            elif kind == "aten":
                env[name] = aten_table[key](*args, **kwargs)
            elif kind == "output":
                out = args[0]
                if isinstance(out, (tuple, list)) and len(out) == 1:
                    return out[0]
                return out
        raise RuntimeError("exported graph has no output node")


def from_torch_export(torch_module, example_inputs, *, dynamic_shapes=None):
    """Convert a PyTorch 2.x module via `torch.export` into a PriX Module.

    Supports modern architectures that `torch.fx.symbolic_trace` cannot trace
    (e.g., `F.scaled_dot_product_attention`, `nn.RMSNorm`, GQA, RoPE slicing,
    and dynamic tensor methods). Call `.make_private(src=...)` on the result.
    """
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "prix.nn.from_torch_export needs PyTorch 2.x: pip install torch"
        ) from e

    if not hasattr(torch, "export"):
        raise RuntimeError(
            "prix.nn.from_torch_export requires PyTorch >= 2.1 "
            "(missing torch.export)"
        )
    inp_tuple = (
        tuple(example_inputs)
        if isinstance(example_inputs, (tuple, list))
        else (example_inputs,)
    )
    was_training = bool(torch_module.training)
    try:
        mod_eval = torch_module.eval()
        ep = torch.export.export(
            mod_eval, inp_tuple, dynamic_shapes=dynamic_shapes
        )
    finally:
        torch_module.train(was_training)
    out = ExportedPyTorchModule(ep)
    out.train(was_training)
    return out


def from_pytorch(torch_module, dummy_input=None, *, backend="auto"):
    """Convert `torch_module` into a PriX module via `torch.fx`/`export`.

    `backend`:
      - `"auto"` (default): tries `torch.fx.Tracer`, and if tracing fails while
        `dummy_input` is provided, automatically falls back to
        `from_torch_export(torch_module, dummy_input)`.
      - `"fx"`: always use `torch.fx.Tracer`.
      - `"export"`: always use `from_torch_export` (requires `dummy_input`).
    """
    try:
        import torch
        import torch.fx
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "prix.nn.from_pytorch needs PyTorch: pip install torch"
        ) from e

    if backend not in ("auto", "fx", "export"):
        raise ValueError(
            f"backend must be 'auto', 'fx', or 'export', got {backend!r}"
        )
    if backend == "export":
        if dummy_input is None:
            raise ValueError("backend='export' requires `dummy_input`")
        return from_torch_export(torch_module, dummy_input)

    if dummy_input is not None:
        with torch.no_grad():
            torch_module(
                *(
                    dummy_input
                    if isinstance(dummy_input, (tuple, list))
                    else (dummy_input,)
                )
            )

    class _Tracer(torch.fx.Tracer):
        def is_leaf_module(
            self, m, qualname
        ):  # keep MultiheadAttention etc. as single nodes
            return isinstance(
                m, torch.nn.MultiheadAttention
            ) or super().is_leaf_module(m, qualname)

    try:
        graph = _Tracer().trace(torch_module)
        fn_table = _function_table()
        for node in graph.nodes:
            if node.op == "call_function":
                if (
                    node.target not in fn_table
                    and getattr(node.target, "__module__", None) != "_operator"
                ):
                    raise NotImplementedError(
                        f"node {node.name}: function {node.target} "
                        "is not supported"
                    )
            elif node.op == "call_method" and node.target not in _METHODS:
                raise NotImplementedError(
                    f"node {node.name}: method .{node.target}() "
                    "is not supported"
                )
        submodules, attrs = {}, {}
        for node in graph.nodes:
            if node.op == "call_module" and node.target not in submodules:
                submodules[node.target] = _convert_module(
                    torch_module.get_submodule(node.target)
                )
            elif node.op == "get_attr" and node.target not in attrs:
                obj = torch_module
                for part in node.target.split("."):
                    obj = getattr(obj, part)
                if not isinstance(obj, torch.Tensor):
                    raise NotImplementedError(
                        f"get_attr {node.target} is not a tensor"
                    )
                attrs[node.target] = obj
    except Exception:
        if (
            backend == "auto"
            and dummy_input is not None
            and hasattr(torch, "export")
        ):
            return from_torch_export(torch_module, dummy_input)
        raise
    out = PyTorchGraphModule(graph, submodules, attrs, fn_table)
    out.train(torch_module.training)
    return out

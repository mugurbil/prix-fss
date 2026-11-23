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

__all__ = ["from_pytorch"]


def _np(t):
    return jnp.asarray(t.detach().cpu().numpy().astype(np.float32))


def _set(mod, name, tensor):
    if tensor is None:
        if name in mod._parameters:
            del mod._parameters[name]
        return
    mod.set_parameter(name, _np(tensor))


def _first(v):
    return v[0] if isinstance(v, (tuple, list)) else v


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
        tnn.MaxPool2d: lambda: _nn_conv.MaxPool2d(
            m.kernel_size, stride=m.stride, padding=m.padding
        ),
        tnn.AvgPool2d: lambda: _nn_conv.AvgPool2d(
            m.kernel_size, stride=m.stride, padding=m.padding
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
    "chunk": lambda x, chunks, dim=0: x.chunk(chunks, dim=dim),
    "split": lambda x, size, dim=0: x.split(size, dim=dim),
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


def from_pytorch(torch_module, dummy_input=None):
    """Convert `torch_module` (traced with torch.fx) into a PriX module.

    `dummy_input` is optional (kept for CrypTen API compatibility); when given,
    the PyTorch module is run on it once to make sure it executes. Call
    `.make_private(src=...)` on the result.
    """
    try:
        import torch
        import torch.fx
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "prix.nn.from_pytorch needs PyTorch: pip install torch"
        ) from e

    torch_module = (
        torch_module.eval() if not torch_module.training else torch_module
    )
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

    graph = _Tracer().trace(torch_module)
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
    out = PyTorchGraphModule(graph, submodules, attrs, _function_table())
    out.train(torch_module.training)
    return out

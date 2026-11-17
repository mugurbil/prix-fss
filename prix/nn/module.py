#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Neural network modules, layers, and loss functions for PriX."""

from collections import OrderedDict
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.encoder import resolve_device

_PARAM_KEY = None


def _next_init_key():
    global _PARAM_KEY
    if _PARAM_KEY is None:
        _PARAM_KEY = jax.random.PRNGKey(0)
    _PARAM_KEY, subkey = jax.random.split(_PARAM_KEY)
    return subkey


class Module:
    """Base Module class for PriX neural network layers and models.

    Supports `.make_private()` and `.make_public()` to move between plaintext
    JAX arrays and secret-shared `prix.Array`s.
    """

    _version = 1
    SUPPORTS_PLAINTEXT_INPUTS = False

    def __init__(self):
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_requires_grad", {})
        object.__setattr__(self, "private", False)
        object.__setattr__(self, "training", True)

    def __repr__(self):
        kind = "private" if self.private else "public"
        return f"{type(self).__name__} {kind} module"

    def forward(self, *args, **kwargs):
        """Computes the forward pass of the module."""
        raise NotImplementedError("forward not implemented")

    def __call__(self, *args, **kwargs):
        """Invokes `forward(*args, **kwargs)`."""
        return self.forward(*args, **kwargs)

    def train(self, mode=True):
        """Sets the module and its children to training (or eval) mode."""
        self.training = mode
        for name, param in self._parameters.items():
            self._requires_grad[name] = mode
            if hasattr(param, "__dict__"):
                param.requires_grad = mode
        for module in self.children():
            module.train(mode=mode)
        return self

    def eval(self):
        """Sets the module and its children to evaluation mode."""
        return self.train(False)

    def children(self):
        """Yields immediate child modules."""
        for _, module in self.named_children():
            yield module

    def named_children(self):
        """Yields `(name, module)` pairs for immediate child modules."""
        memo = set()
        for name, module in self._modules.items():
            if module is not None and module not in memo:
                memo.add(module)
                yield name, module

    def register_module(self, name, module):
        """Registers a child module under `name`."""
        self._modules[name] = module

    def add_module(self, name, module):
        """Adds a new child module under `name`, raising if it exists."""
        assert name not in self._modules, f"Module {name} already exists."
        self.register_module(name, module)

    def modules(self):
        """Yields all modules in the hierarchy, including `self`."""
        for _, module in self.named_modules():
            yield module

    def named_modules(self, memo=None, prefix=""):
        """Yields `(prefix, module)` pairs for all modules in the hierarchy."""
        if memo is None:
            memo = set()
        if self not in memo:
            memo.add(self)
            yield prefix, self
            for name, module in self.named_children():
                if module is None:
                    continue
                submodule_prefix = prefix + ("." if prefix else "") + name
                yield from module.named_modules(memo, submodule_prefix)

    def register_parameter(self, name, param, requires_grad=True):
        """Registers a parameter tensor under `name`."""
        if name in self._parameters or name in self.__dict__:
            raise ValueError(f"Parameter or field {name} already exists.")
        self._requires_grad[name] = requires_grad
        if hasattr(param, "__dict__"):
            param.requires_grad = requires_grad
        self._parameters[name] = param

    def set_parameter(self, name, param):
        """Replaces an existing parameter `name` with `param`."""
        if name not in self._parameters:
            raise ValueError(f"Parameter {name} does not exist.")
        self._parameters[name] = param

    def set_parameter_from_shares(self, name, share, **kwargs):
        """Sets parameter `name` from secret shares in a private model."""
        assert self.private, (
            "can only set parameters from shares in private models"
        )
        if name not in self._parameters:
            raise ValueError(f"Parameter {name} does not exist.")
        self._parameters[name] = prix.Array.from_shares(share, **kwargs)

    def parameters(self, recurse=True):
        """Yields module parameters (recursively by default)."""
        for _, param in self.named_parameters(recurse=recurse):
            yield param

    def zero_grad(self):
        """Clears `.grad` of every private parameter."""
        for param in self.parameters():
            if isinstance(param, prix.Array):
                param.grad = None

    def update_parameters(self, learning_rate, grad_threshold=None):
        """Applies a plain SGD step `p -= learning_rate * p.grad`.

        Updates every private parameter with a gradient (see `prix.optim` for
        momentum, weight decay, and Adam).
        """
        assert self.private, (
            "update_parameters expects a private model (call .make_private())"
        )
        with prix.no_grad():
            for param in self.parameters():
                if isinstance(param, prix.Array) and param.grad is not None:
                    g = param.grad
                    if grad_threshold is not None:
                        g = g.hardtanh(-grad_threshold, grad_threshold)
                    _assign_(param, param - g * float(learning_rate))

    def named_parameters(self, recurse=True, prefix=None):
        """Yields `(name, param)` pairs (recursively by default)."""
        for name, param in self._parameters.items():
            param_name = name if prefix is None else prefix + "." + name
            yield param_name, param
        if recurse:
            for module_name, module in self.named_children():
                pre = (
                    module_name
                    if prefix is None
                    else prefix + "." + module_name
                )
                yield from module.named_parameters(recurse=recurse, prefix=pre)

    def register_buffer(self, name, buffer):
        """Registers a non-trainable buffer tensor under `name`."""
        if name in self._buffers or name in self.__dict__:
            raise ValueError(f"Buffer or field {name} already exists.")
        if hasattr(buffer, "__dict__"):
            buffer.requires_grad = False
        self._buffers[name] = buffer

    def set_buffer(self, name, buffer):
        """Replaces an existing buffer `name` with `buffer`."""
        if name not in self._buffers:
            raise ValueError(f"Buffer {name} does not exist.")
        self._buffers[name] = buffer

    def buffers(self, recurse=True):
        """Yields module buffers (recursively by default)."""
        for _, buffer in self.named_buffers(recurse=recurse):
            yield buffer

    def named_buffers(self, recurse=True, prefix=None):
        """Yields `(name, buffer)` pairs (recursively by default)."""
        for name, buffer in self._buffers.items():
            buffer_name = name if prefix is None else prefix + "." + name
            yield buffer_name, buffer
        if recurse:
            for module_name, module in self.named_children():
                pre = (
                    module_name
                    if prefix is None
                    else prefix + "." + module_name
                )
                yield from module.named_buffers(recurse=recurse, prefix=pre)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Returns a dictionary containing the module's state."""
        if destination is None:
            destination = OrderedDict()
            destination._metadata = {"version": Module._version}
        for name, param in self.named_parameters(recurse=False):
            if param is not None:
                destination[prefix + name] = param
        for name, buffer in self.named_buffers(recurse=False):
            if buffer is not None:
                destination[prefix + name] = buffer
        for name, module in self.named_children():
            if module is not None:
                module.state_dict(
                    destination, prefix + name + ".", keep_vars=keep_vars
                )
        return destination

    def load_state_dict(self, state_dict, strict=True):
        """Loads parameters and buffers from `state_dict`."""
        state_dict = state_dict.copy()

        def load(module, prefix=""):
            local_params = {
                k: v
                for k, v in module.named_parameters(recurse=False)
                if v is not None
            }
            local_buffers = {
                k: v
                for k, v in module.named_buffers(recurse=False)
                if v is not None
            }
            for name, param in local_params.items():
                key = prefix + name
                if key in state_dict:
                    val = state_dict[key]
                    if isinstance(param, prix.Array) and isinstance(
                        val, prix.Array
                    ):
                        param.copy_(val)
                    else:
                        module.set_parameter(name, val)
                elif strict:
                    raise ValueError(f"Key {key} not found in state_dict.")
            for name, _buf in local_buffers.items():
                key = prefix + name
                if key in state_dict:
                    module.set_buffer(name, state_dict[key])
            for name, child in module.named_children():
                if child is not None:
                    load(child, prefix + name + ".")

        load(self)
        return self

    def to(self, *args, **kwargs):
        """Moves parameters, buffers, and child modules to the target device."""
        device = args[0] if args else kwargs.get("device", None)
        if device is not None and device not in ("arithmetic", "binary"):
            self._device = device
        for name, param in list(self._parameters.items()):
            if hasattr(param, "to"):
                self.set_parameter(name, param.to(*args, **kwargs))
            elif device is not None and isinstance(
                param, (jnp.ndarray, np.ndarray)
            ):
                self.set_parameter(
                    name,
                    jax.device_put(jnp.asarray(param), resolve_device(device)),
                )
        for name, buffer in list(self._buffers.items()):
            if hasattr(buffer, "to"):
                self.set_buffer(name, buffer.to(*args, **kwargs))
            elif device is not None and isinstance(
                buffer, (jnp.ndarray, np.ndarray)
            ):
                self.set_buffer(
                    name,
                    jax.device_put(jnp.asarray(buffer), resolve_device(device)),
                )
        for module in self.children():
            module.to(*args, **kwargs)
        return self

    def cpu(self):
        """Moves the module to CPU."""
        return self.to("cpu")

    def cuda(self, device=None):
        """Moves the module to CUDA (or the specified device)."""
        return self.to("cuda" if device is None else device)

    def _apply(self, fn):
        for module in self.children():
            module._apply(fn)
        fn(self)
        return self

    def make_private(self, mode=True, src=0):
        """Secret-shares (or opens) parameters, buffers, and child modules."""
        if mode != self.private:
            self.private = mode
            dev = getattr(self, "_device", None)
            for name, param in list(self._parameters.items()):
                if mode:
                    if not isinstance(param, prix.Array):
                        param_dev = dev
                        if param_dev is None and isinstance(param, jax.Array):
                            sh = getattr(param, "sharding", None)
                            if (
                                isinstance(sh, jax.sharding.NamedSharding)
                                or len(param.devices()) > 1
                            ):
                                param_dev = sh
                        enc_param = prix.array(param, src=src, device=param_dev)
                        enc_param._is_parameter = True
                        enc_param._w_src = int(
                            src
                        )  # public: who holds the plaintext weight
                        prix.dealer.register_weight(enc_param)
                        if (
                            param is not None
                            and prix.comm.get().get_rank() == src
                        ):
                            enc_param._plain_encoded = prix.encoder.encode(
                                param,
                                precision=enc_param.precision,
                                device=param_dev,
                            )
                        self.set_parameter(name, enc_param)
                else:
                    if isinstance(param, prix.Array):
                        self.set_parameter(name, param.reconstruct())

            for name, buffer in list(self._buffers.items()):
                if mode:
                    if isinstance(buffer, (jnp.ndarray, np.ndarray)):
                        buf_dev = dev
                        if buf_dev is None and isinstance(buffer, jax.Array):
                            sh = getattr(buffer, "sharding", None)
                            if (
                                isinstance(sh, jax.sharding.NamedSharding)
                                or len(buffer.devices()) > 1
                            ):
                                buf_dev = sh
                        self.set_buffer(
                            name, prix.array(buffer, src=src, device=buf_dev)
                        )
                else:
                    if isinstance(buffer, prix.Array):
                        self.set_buffer(name, buffer.reconstruct())

            for module in self.children():
                module.make_private(mode=mode, src=src)
        return self

    def make_public(self):
        """Opens all parameters, buffers, and child modules to plaintext."""
        return self.make_private(mode=False)

    def __getattr__(self, name):
        if (
            "_parameters" in self.__dict__
            and name in self.__dict__["_parameters"]
        ):
            return self.__dict__["_parameters"][name]
        if "_modules" in self.__dict__ and name in self.__dict__["_modules"]:
            return self.__dict__["_modules"][name]
        if "_buffers" in self.__dict__ and name in self.__dict__["_buffers"]:
            return self.__dict__["_buffers"][name]
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __setattr__(self, name, value):
        def remove_from(*dicts):
            for d in dicts:
                if name in d:
                    del d[name]

        modules = self.__dict__.get("_modules")
        if isinstance(value, Module):
            if modules is None:
                raise AttributeError(
                    "cannot assign module before Module.__init__() call"
                )
            remove_from(self.__dict__, self._parameters, self._buffers)
            modules[name] = value
        elif modules is not None and name in modules:
            if value is not None:
                raise TypeError(
                    f"cannot assign '{type(value)}' as child module '{name}'"
                )
            modules[name] = value
        else:
            for key in ("_parameters", "_modules", "_buffers"):
                if key in self.__dict__ and name in self.__dict__[key]:
                    self.__dict__[key][name] = value
                    return
            object.__setattr__(self, name, value)


class Container(Module):
    """Base container module."""

    pass


class Sequential(Container):
    """Sequential container of modules."""

    def __init__(self, *module_list):
        super().__init__()
        if len(module_list) == 1 and isinstance(module_list[0], OrderedDict):
            for key, module in module_list[0].items():
                self.add_module(str(key), module)
        elif len(module_list) == 1 and isinstance(module_list[0], list):
            for idx, module in enumerate(module_list[0]):
                self.add_module(str(idx), module)
        else:
            for idx, module in enumerate(module_list):
                self.add_module(str(idx), module)

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, idx):
        return list(self._modules.values())[idx]

    def forward(self, x):
        """Applies each module in sequence to `x`."""
        for module in self._modules.values():
            x = module(x)
        return x


class ModuleList(Module):
    """Holds submodules in a list."""

    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def _get_abs_string_index(self, idx):
        if not (-len(self) <= idx < len(self)):
            raise IndexError(f"index {idx} is out of range")
        if idx < 0:
            idx += len(self)
        return str(idx)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return self.__class__(list(self._modules.values())[idx])
        return self._modules[self._get_abs_string_index(idx)]

    def __setitem__(self, idx, module):
        abs_idx = self._get_abs_string_index(idx)
        return setattr(self, str(abs_idx), module)

    def __delitem__(self, idx):
        if isinstance(idx, slice):
            for k in range(len(self._modules))[idx]:
                del self._modules[str(k)]
        else:
            del self._modules[self._get_abs_string_index(idx)]
        str_indices = [str(i) for i in range(len(self._modules))]
        self._modules = OrderedDict(
            list(zip(str_indices, self._modules.values(), strict=True))
        )

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __iadd__(self, modules):
        return self.extend(modules)

    def append(self, module):
        """Appends a module to the end of the list."""
        self.add_module(str(len(self)), module)
        return self

    def extend(self, modules):
        """Appends modules from an iterable to the end of the list."""
        offset = len(self)
        for i, module in enumerate(modules):
            self.add_module(str(offset + i), module)
        return self


class ModuleDict(Module):
    """Holds submodules in an ordered dictionary."""

    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            self.update(modules)

    def __getitem__(self, key):
        return self._modules[key]

    def __setitem__(self, key, module):
        self.add_module(key, module)

    def __delitem__(self, key):
        del self._modules[key]

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)

    def __contains__(self, key):
        return key in self._modules

    def clear(self):
        """Removes all modules from the dictionary."""
        self._modules.clear()

    def pop(self, key):
        """Removes and returns the module at `key`."""
        v = self[key]
        del self[key]
        return v

    def keys(self):
        """Returns a view of the module keys."""
        return self._modules.keys()

    def items(self):
        """Returns a view of `(key, module)` pairs."""
        return self._modules.items()

    def values(self):
        """Returns a view of the child modules."""
        return self._modules.values()

    def update(self, modules):
        """Updates the dictionary with modules from a mapping or iterable."""
        if isinstance(modules, (dict, OrderedDict, ModuleDict)):
            for k, v in modules.items():
                self[k] = v
        else:
            for k, v in modules:
                self[k] = v


def _assign_(param, value):
    """Updates a private parameter in place, preserving its identity."""
    param.share = value.share
    param.precision = value.precision
    # The weights changed: static-weight preprocessing (`_is_parameter`, the
    # plaintext copy held by the model owner) no longer applies.
    param._is_parameter = False
    param._plain_encoded = None
    param._wview = None


class Parameter(Module):
    """Module holding a parameter tensor."""

    def __init__(self, param, trainable=True):
        super().__init__()
        if not isinstance(param, prix.Array):
            param = jnp.asarray(param, dtype=jnp.float32)
        if trainable:
            self.register_parameter("data", param)
        else:
            self.register_buffer("data", param)
        self.private = isinstance(param, prix.Array)

    def forward(self, x=None):
        """Returns the underlying parameter tensor."""
        return self.data


class Identity(Module):
    """Identity module returning its input unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        """Returns `x` unchanged."""
        return x


class Linear(Module):
    """Applies a linear transformation: y = x @ weight.T + bias."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(max(1, in_features))
        w = jax.random.uniform(
            _next_init_key(),
            (out_features, in_features),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w)
        if bias:
            b = jax.random.uniform(
                _next_init_key(),
                (out_features,),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
            self.register_parameter("bias", b)

    def forward(self, x):
        """Applies the linear transformation to `x`."""
        from prix.array import Array
        from prix.config import cfg

        if cfg.mpc.get("he_linear", False):
            if isinstance(x, Array):
                from prix.he.bfv import evaluate_he_linear_layer

                # The model's actual (current) weights; only the server (rank
                # 1, src of .make_private(src=1)) reads their plaintext
                # encoding inside the HE protocol.
                b = (
                    self.bias
                    if ("bias" in self._parameters and self.bias is not None)
                    else None
                )
                return evaluate_he_linear_layer(x, self.weight, b)
        bias = (
            self.bias
            if ("bias" in self._parameters and self.bias is not None)
            else None
        )
        if (
            isinstance(x, list)
            and x
            and isinstance(x[0], Array)
            and isinstance(self.weight, Array)
        ):
            from prix.pipeline import PipelinedLinearExecutor

            return PipelinedLinearExecutor.execute(x, self.weight, bias)
        if isinstance(x, Array) and isinstance(self.weight, Array):
            from prix.pipeline import execute_with_pipeline
            from prix.pipeline import get_active_pipeline

            pipe = get_active_pipeline()
            if pipe is not None and pipe.num_microbatches > 1 and x.ndim > 0:
                d = pipe.active_dim % x.ndim
                if x.shape[d] >= pipe.num_microbatches:
                    return execute_with_pipeline(pipe, x, self.weight, bias)
        w_t = (
            self.weight.t()
            if hasattr(self.weight, "t")
            else jnp.swapaxes(self.weight, -1, -2)
        )
        output = x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)
        if bias is not None:
            output = (
                output.add(bias) if hasattr(output, "add") else (output + bias)
            )
        return output


class MatMul(Module):
    """Matrix multiplication module."""

    def __init__(self, weight=None):
        super().__init__()
        if weight is not None:
            self.register_parameter("weight", weight)

    def forward(self, x):
        """Computes matrix multiplication of `x` and `weight` (or pair `x`)."""
        if "weight" in self._parameters:
            return x.matmul(self.weight)
        assert isinstance(x, (list, tuple)) and len(x) == 2
        return x[0].matmul(x[1])


class MultiheadAttention(Module):
    """Multi-head scaled dot-product attention over `(batch, seq, embed_dim)`.

    Mirrors the core of ``torch.nn.MultiheadAttention`` with
    ``batch_first=True``, with two differences: ``forward`` returns only the
    attention output (attention weights are not returned), and ``attn_mask``
    must be a public additive mask broadcastable to
    (batch, num_heads, query_len, key_len). Dropout is not supported (inference
    only).
    """

    def __init__(
        self, embed_dim, num_heads, dropout=0.0, bias=True, batch_first=True
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        if not batch_first:
            raise NotImplementedError(
                "only batch_first=True (batch, seq, embed_dim) inputs are "
                "supported"
            )
        if dropout:
            raise NotImplementedError("attention dropout is not supported")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)

    def _split_heads(self, x):
        b, t, _ = x.shape
        shape = (b, t, self.num_heads, self.head_dim)
        if isinstance(x, prix.Array):
            return x.reshape(*shape).transpose(1, 2)
        return jnp.swapaxes(jnp.reshape(x, shape), 1, 2)

    def forward(self, query, key=None, value=None, attn_mask=None):
        """Computes multi-head attention over `(query, key, value)`."""
        from prix.nn.flash_attention import coalesced_linear

        same_qkv = (key is None or key is query) and (
            value is None or value is query or value is key
        )
        key = query if key is None else key
        value = key if value is None else value
        b, t, _ = query.shape
        if same_qkv:
            q_lin, k_lin, v_lin = coalesced_linear(
                query, (self.q_proj, self.k_proj, self.v_proj)
            )
        else:
            q_lin = self.q_proj(query)
            k_lin = self.k_proj(key)
            v_lin = self.v_proj(value)
        q = self._split_heads(q_lin)
        k = self._split_heads(k_lin)
        v = self._split_heads(v_lin)
        scale = self.head_dim**-0.5
        if isinstance(q, prix.Array):
            scores = q.matmul(k.transpose(-2, -1), scale=scale)
            keep = None
            if attn_mask is not None:
                # Additive float mask: very negative entries (-inf, finfo.min,
                # -1e4, ...) mean "masked" and go to softmax's mask argument;
                # the finite rest is added.
                am = jnp.asarray(attn_mask, dtype=jnp.float32)
                keep = am > -1e3
                scores = scores + jnp.where(keep, am, 0.0)
            ctx = scores.softmax(dim=-1, mask=keep).matmul(v)
            ctx = ctx.transpose(1, 2).reshape(b, t, self.embed_dim)
        else:
            scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * scale
            if attn_mask is not None:
                scores = scores + attn_mask
            ctx = jnp.matmul(jax.nn.softmax(scores, axis=-1), v)
            ctx = jnp.reshape(jnp.swapaxes(ctx, 1, 2), (b, t, self.embed_dim))
        return self.out_proj(ctx)


class Embedding(Module):
    """Embedding table supporting 2-party FSS DPF and arithmetic lookups.

    Supports both public (`emb = nn.Embedding(V, D)`, 1 online round on secret
    indices) and secret-shared (`emb.make_private()`, 2 online rounds with
    static-weight linear correlations) embedding tables.
    """

    _MAX_CACHED_PUBLIC_ELEMS = 1 << 26  # cache int64 table up to 512 MiB

    def __init__(self, vocab_size, embed_dim, method=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.method = method
        object.__setattr__(self, "_enc_cache", None)
        w = (
            jax.random.normal(
                _next_init_key(), (vocab_size, embed_dim), dtype=jnp.float32
            )
            * 0.02
        )
        self.register_parameter("weight", w)

    def _encoded_public_weight(self, x_device):
        w = self.weight
        if (
            not isinstance(w, jax.Array)
            or isinstance(w, jax.core.Tracer)
            or w.size > self._MAX_CACHED_PUBLIC_ELEMS
        ):
            return None
        prec = int(prix.cfg.encoder.precision_bits)
        rep_dev = prix.encoder.replicated_device(x_device)
        cache = self.__dict__.get("_enc_cache")
        if (
            cache is not None
            and cache[0] is w
            and cache[1] == prec
            and cache[2] == rep_dev
        ):
            return cache[3]
        enc = prix.encoder.encode(w, precision=prec, device=rep_dev)
        object.__setattr__(self, "_enc_cache", (w, prec, rep_dev, enc))
        return enc

    def forward(self, x):
        """Looks up embeddings for indices `x`."""
        if isinstance(x, prix.Array):
            enc_w = (
                None
                if isinstance(self.weight, prix.Array)
                else self._encoded_public_weight(x.device)
            )
            return x.evaluate_embed(
                self.weight, method=self.method, _encoded_table=enc_w
            )
        return self.weight[jnp.asarray(x, dtype=jnp.int64)]


# Set by calibrate_norm_prescale: module -> max |input| seen in plaintext
_NORM_OBSERVER = None


def _observe_norm_input(module, x):
    if _NORM_OBSERVER is not None:
        m = float(jnp.max(jnp.abs(x)))
        ms = float(
            jnp.max(
                jnp.mean(
                    jnp.square(
                        x
                        - (
                            jnp.mean(x, -1, keepdims=True)
                            if isinstance(module, LayerNorm)
                            else 0.0
                        )
                    ),
                    -1,
                )
            )
        )
        old = _NORM_OBSERVER.get(module, (0.0, 0.0))
        _NORM_OBSERVER[module] = (max(old[0], m), max(old[1], ms))


def _inv_sqrt_var_bits():
    """Returns log2 of the largest mean square the active inv_sqrt handles.

    One bit below the top of the table (or, for Newton-Raphson with CrypTen's
    initial guess, of its accurate range, about 0.15 to 150), so prescaled
    variances stay inside the domain. Methods that cover every positive input
    use 15.
    """
    from prix.config import cfg

    icfg = cfg.functions.inv_sqrt
    method = icfg.method
    if method in ("haar", "bior", "spline_lut", "spline", "fusefss"):
        return int(icfg.lut_max_bits) - 1
    if method in ("haar_scaled", "bior_scaled", "spline_lut_scaled"):
        min_scale = min(int(e) for e in icfg.range_scales)
        return int(icfg.lut_max_bits) - min_scale - 1
    if method == "tailored_haar":
        return int(icfg.tailored_1_lut_max_bits) - 1
    if method == "NR":
        return 7
    return 15


def calibrate_norm_prescale(
    model, *inputs, precision_bits=None, safe_bits=13, var_bits=None
):
    """Calibrates LayerNorm / RMSNorm prescaling on plaintext inputs.

    Runs `model(*inputs)` on plaintext inputs, records for every norm module
    the largest |input| and the largest per-row mean square (variance for
    LayerNorm), and sets each module's `prescale_bits` to the smallest s with:
      - max|x| / 2^s < 2^safe_bits (squares stay below the TruncPr bound: at
        f = 16 the bound allows |x| < 2^14.5; 13 leaves a 2.8x margin), and
      - max mean-square / 4^s < 2^var_bits (inside the active inv_sqrt
        method's domain; `None` reads it from `cfg.functions.inv_sqrt`: 15
        for `default`'s table up to 2^16, 0 for `curl`'s [0, 2), 7 for the
        Newton-Raphson `inv_sqrt` of `crypten`, `shaft` and `poly`).
    One s per module: rows much smaller than the largest lose s bits of
    precision (a row with std 1 keeps ~16 - s fractional bits), so calibrate on
    representative inputs. Returns `{module path: (max |x|, prescale_bits)}`.
    Run it before `model.make_private()`.
    """
    global _NORM_OBSERVER
    from prix.config import cfg

    f = int(
        precision_bits
        if precision_bits is not None
        else cfg.encoder.precision_bits
    )
    limit_bits = safe_bits - (
        f - 16
    )  # the bound on |x| / 2^s scales as 2^(30.5 - f)
    if var_bits is None:
        var_bits = _inv_sqrt_var_bits()
    _NORM_OBSERVER = {}
    try:
        model(*inputs)
        seen = dict(_NORM_OBSERVER)
    finally:
        _NORM_OBSERVER = None
    report = {}
    for path, mod in model.named_modules():
        if mod in seen:
            mx, ms = seen[mod]
            d_mod = (
                int(mod.shape[-1])
                if hasattr(mod, "shape") and mod.shape
                else int(mod.weight.shape[-1])
            )
            m_d = math.ceil(math.log2(max(1, d_mod)))
            eff_var_bits = min(var_bits, (59 - 2 * f) - m_d)
            bits_abs = math.ceil(math.log2(mx)) - limit_bits if mx > 0 else 0
            bits_var = (
                math.ceil((math.log2(ms) - eff_var_bits) / 2) if ms > 0 else 0
            )
            bits = max(0, bits_abs, bits_var)
            mod.prescale_bits = bits
            report[path] = (mx, bits)
    return report


# Set by calibrate_activation_range: function name -> max |input| seen in
# plaintext.
_ACT_OBSERVER = None
# Activation function -> its config node.
_ACT_NODES = {
    "gelu": "gelu",
    "silu": "silu",
    "sigmoid": "sigmoid_tanh",
    "tanh": "sigmoid_tanh",
}


def observe_activation_input(fn_name, x):
    """Records a plaintext activation input for `calibrate_activation_range`.

    Model code that evaluates its own plaintext GeLU, SiLU, sigmoid or tanh
    calls this with the function name so the calibration sees its inputs.
    """
    if _ACT_OBSERVER is not None:
        m = float(jnp.max(jnp.abs(x))) if x.size else 0.0
        _ACT_OBSERVER[fn_name] = max(_ACT_OBSERVER.get(fn_name, 0.0), m)


def _activation_bound(fn_name, precision_bits):
    """Returns the bound `|x| < B` of `fn_name`'s active gate, or `None`."""
    from prix.config import cfg

    fcfg = getattr(cfg.functions, _ACT_NODES[fn_name])
    if fcfg.method == "spline":
        from prix.fss import spline as gates
    elif fcfg.method == "fusefss":
        from prix.fss import fusefss as gates
    else:
        return None
    return gates.valid_upper_bound(fcfg, int(precision_bits))


def calibrate_activation_range(
    model, *inputs, precision_bits=None, margin_bits=1, strict=True
):
    """Checks plaintext activation inputs against the active gates' domains.

    The `spline` and `fusefss` activation gates are exact for
    `|x| < 2^input_bits` and return wrong values outside, unchecked at run
    time. This runs `model(*inputs)` on plaintext inputs, records the largest
    |input| of every GeLU, SiLU, sigmoid and tanh evaluated through `prix.nn`,
    and compares it with the bound of the method configured for that
    function, keeping `margin_bits` of headroom (`max |x| * 2^margin_bits`
    must stay below the bound).

    Returns `{function: (max |x|, bound, ok)}`; `bound` is `None` and `ok` is
    `True` for a method without a bounded masked-input domain. With `strict`,
    raises `ValueError` naming the functions that fail; widen
    `functions.<fn>.spline_input_bits` (one DCF level per bit) or switch that
    function's method. The check is as good as the calibration inputs:
    inputs unlike them can still leave the domain. Run it before
    `model.make_private()`.
    """
    global _ACT_OBSERVER
    from prix.config import cfg

    f = int(
        precision_bits
        if precision_bits is not None
        else cfg.encoder.precision_bits
    )
    _ACT_OBSERVER = {}
    try:
        model(*inputs)
        seen = dict(_ACT_OBSERVER)
    finally:
        _ACT_OBSERVER = None
    report = {}
    for fn_name, mx in sorted(seen.items()):
        bound = _activation_bound(fn_name, f)
        ok = bound is None or mx * 2.0 ** int(margin_bits) < bound
        report[fn_name] = (mx, bound, ok)
    bad = [k for k, v in report.items() if not v[2]]
    if strict and bad:
        raise ValueError(
            "activation inputs leave the configured gate domain "
            f"(with {int(margin_bits)} margin bit(s)): "
            + ", ".join(
                f"{k}: max |x| = {report[k][0]:.4g}, bound {report[k][1]:.4g}"
                for k in bad
            )
            + ". Widen functions.<fn>.spline_input_bits or change the method."
        )
    return report


class LayerNorm(Module):
    """Layer normalization over the last dimension(s)."""

    def __init__(self, shape, eps=1e-5, bias=True, prescale_bits=None):
        super().__init__()
        shape_tuple = (shape,) if isinstance(shape, int) else tuple(shape)
        self.shape = shape_tuple
        self.eps = eps
        self.prescale_bits = (
            prescale_bits  # None -> cfg.functions.layernorm.prescale_bits
        )
        self.register_parameter(
            "weight", jnp.ones(shape_tuple, dtype=jnp.float32)
        )
        if bias:
            self.register_parameter(
                "bias", jnp.zeros(shape_tuple, dtype=jnp.float32)
            )

    def forward(self, x):
        """Applies layer normalization over the last dimension(s)."""
        b = self.bias if "bias" in self._parameters else None
        if isinstance(x, prix.Array):
            from prix.approximations import layernorm

            return layernorm(
                x,
                self.weight,
                b,
                eps=self.eps,
                prescale_bits=self.prescale_bits,
            )
        _observe_norm_input(self, x)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.var(x, axis=-1, keepdims=True)
        out = (x - mean) / jnp.sqrt(var + self.eps) * self.weight
        if b is not None:
            out = out + b
        return out


class RMSNorm(Module):
    """Root Mean Square Layer Normalization (used in Llama)."""

    def __init__(self, dim_or_eps, eps_or_size=1e-5):
        super().__init__()
        if isinstance(dim_or_eps, float) and isinstance(eps_or_size, int):
            self.eps = dim_or_eps
            dim = eps_or_size
        else:
            dim = dim_or_eps
            self.eps = eps_or_size
        shape_tuple = (dim,) if isinstance(dim, int) else tuple(dim)
        self.register_parameter(
            "weight", jnp.ones(shape_tuple, dtype=jnp.float32)
        )
        # None -> cfg.functions.layernorm.prescale_bits (see LayerNorm)
        self.prescale_bits = None

    def forward(self, x):
        """Applies root mean square normalization over the last dimension."""
        if isinstance(x, prix.Array):
            from prix.approximations import _prescale_bits
            from prix.approximations import _rms_normalize
            from prix.approximations import norm_prescale

            s = _prescale_bits(self.prescale_bits)
            xs = norm_prescale(
                x, s
            )  # x / 2^s: same result, 4^s times smaller squares
            return _rms_normalize(xs, self.weight, self.eps, s)
        _observe_norm_input(self, x)
        return (
            x
            * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + self.eps)
        ) * self.weight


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


class ReLU(Module):
    """Rectified Linear Unit activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies ReLU activation to `x`."""
        return x.relu() if isinstance(x, prix.Array) else jax.nn.relu(x)


class GELU(Module):
    """Gaussian Error Linear Unit activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies GELU activation to `x`."""
        if isinstance(x, prix.Array):
            return x.gelu()
        observe_activation_input("gelu", x)
        return jax.nn.gelu(x, approximate=False)


class SiLU(Module):
    """Sigmoid Linear Unit (Swish) activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies SiLU activation to `x`."""
        if isinstance(x, prix.Array):
            return x.silu()
        observe_activation_input("silu", x)
        return jax.nn.silu(x)


SILU = SiLU


class Tanh(Module):
    """Hyperbolic tangent activation."""

    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        """Applies hyperbolic tangent activation to `x`."""
        if isinstance(x, prix.Array):
            return x.tanh()
        observe_activation_input("tanh", x)
        return jnp.tanh(x)


class Hardtanh(Module):
    """Hardtanh activation clamping values to `[min_val, max_val]`."""

    def __init__(self, min_val=-1.0, max_val=1.0, inplace=False):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        """Clamps `x` to `[min_val, max_val]`."""
        if isinstance(x, prix.Array):
            return x.hardtanh(self.min_val, self.max_val)
        return jnp.clip(x, self.min_val, self.max_val)


class ReLU6(Hardtanh):
    """ReLU6 activation clamping values to `[0, 6]`."""

    def __init__(self, inplace=False):
        super().__init__(min_val=0.0, max_val=6.0, inplace=False)


class Sigmoid(Module):
    """Logistic sigmoid activation."""

    def forward(self, x):
        """Applies sigmoid activation to `x`."""
        if isinstance(x, prix.Array):
            return x.sigmoid()
        observe_activation_input("sigmoid", x)
        return jax.nn.sigmoid(x)


class Softmax(Module):
    """Softmax activation along `dim`."""

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """Applies softmax along `dim`."""
        return (
            x.softmax(self.dim)
            if isinstance(x, prix.Array)
            else jax.nn.softmax(x, axis=self.dim)
        )


class LogSoftmax(Module):
    """Log-softmax activation along `dim`."""

    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """Applies log-softmax along `dim`."""
        return (
            x.log_softmax(self.dim)
            if isinstance(x, prix.Array)
            else jax.nn.log_softmax(x, axis=self.dim)
        )


class Dropout(Module):
    """Dropout regularization module."""

    def __init__(self, p=0.5, inplace=False):
        super().__init__()
        self.p = p
        self.inplace = inplace

    def forward(self, x):
        """Applies dropout to `x` during training."""
        return x.dropout(self.p, training=self.training, inplace=self.inplace)


Dropout2d = Dropout
Dropout3d = Dropout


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


class _BatchNorm(Module):
    """Batch normalization with running statistics."""

    _reduce_dims = None

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
        track_running_stats=True,
    ):
        super().__init__()
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.track_running_stats = track_running_stats
        if affine:
            self.register_parameter(
                "weight", jnp.ones((num_features,), dtype=jnp.float32)
            )
            self.register_parameter(
                "bias", jnp.zeros((num_features,), dtype=jnp.float32)
            )
        self.register_buffer(
            "running_mean", jnp.zeros((num_features,), dtype=jnp.float32)
        )
        self.register_buffer(
            "running_var", jnp.ones((num_features,), dtype=jnp.float32)
        )

    def _dims(self, x):
        return (0,) + tuple(range(2, len(x.shape)))

    def _bshape(self, x):
        return (1, self.num_features) + (1,) * (len(x.shape) - 2)

    def forward(self, x):
        dims, bshape = self._dims(x), self._bshape(x)
        w = self.weight if "weight" in self._parameters else None
        b = self.bias if "bias" in self._parameters else None
        if isinstance(x, prix.Array):
            use_batch = self.training or not self.track_running_stats
            if use_batch:
                mean = x.mean(dim=dims, keepdim=True)
                d = x - mean
                var = d.square().mean(dim=dims, keepdim=True)
                if self.track_running_stats and self.training:
                    with prix.no_grad():
                        m = float(self.momentum)
                        rm, rv = self.running_mean, self.running_var
                        new_m = mean.reshape(self.num_features) * m + rm * (
                            1 - m
                        )
                        new_v = var.reshape(self.num_features) * m + rv * (
                            1 - m
                        )
                        self.set_buffer("running_mean", new_m.detach())
                        self.set_buffer("running_var", new_v.detach())
            else:
                d = x - self.running_mean.reshape(bshape)
                var = self.running_var.reshape(bshape)
            out = d * (var + self.eps).inv_sqrt()
            if w is not None:
                out = out * w.reshape(bshape) + b.reshape(bshape)
            return out
        if self.training or not self.track_running_stats:
            mean = jnp.mean(x, axis=dims, keepdims=True)
            var = jnp.var(x, axis=dims, keepdims=True)
        else:
            mean = jnp.reshape(self.running_mean, bshape)
            var = jnp.reshape(self.running_var, bshape)
        out = (x - mean) / jnp.sqrt(var + self.eps)
        if w is not None:
            out = out * jnp.reshape(w, bshape) + jnp.reshape(b, bshape)
        return out


class BatchNorm1d(_BatchNorm):
    """1D batch normalization module."""

    pass


class BatchNorm2d(_BatchNorm):
    """2D batch normalization module."""

    pass


# ----------------------------------------------------------------------------
# Losses (mean reduction). Targets are secret or public; classification targets
# are one-hot.
# ----------------------------------------------------------------------------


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


# ----------------------------------------------------------------------------
# Multi-head latent attention and mixture of experts (DeepSeek-V3 / Kimi K2 /
# Moonlight)
# ----------------------------------------------------------------------------


def causal_mask_value():
    """Returns the public additive value for masked attention logits.

    Uses -1024 (exp(-1024) = 0, and small enough for 48-bit FSS comparisons),
    except with CrypTen's `limit` exp, (1 + x/2^n)^(2^n), whose base turns
    negative below x = -2^n: there it is -2^(n-1) (-128 at n = 8, still
    exp(-128) ~ 0).
    """
    from prix.config import cfg

    exp_cfg = getattr(cfg.functions, "exp", None)
    if exp_cfg is not None and getattr(exp_cfg, "method", None) == "limit":
        return -float(2 ** (int(getattr(exp_cfg, "iterations", 8)) - 1))
    return -1024.0


def _is_private(x):
    return isinstance(x, prix.Array)


def _rs(x, *shape):
    return x.reshape(*shape) if _is_private(x) else jnp.reshape(x, shape)


def _tp(x, a, b):
    return x.transpose(a, b) if _is_private(x) else jnp.swapaxes(x, a, b)


def _cat(xs, dim):
    return (
        prix.cat(xs, dim=dim)
        if _is_private(xs[0])
        else jnp.concatenate(xs, axis=dim)
    )


def rope_inv_freq(dim, theta):
    """Default RoPE inverse frequencies theta^(-2i/dim)."""
    return 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))


class MLAttention(Module):
    """Causal multi-head latent attention (DeepSeek-V2/V3, Kimi K2, Moonlight).

    Follows `transformers.DeepseekV3Attention` (parameter names included, so
    checkpoints load directly):

        q        = x W_q                  or  RMSNorm(x W_qa) W_qb (q_lora_rank)
        [c, k_r] = x W_kva; [k_n, v] = RMSNorm(c) W_kvb          (kv_lora_rank)
        q = [q_n, RoPE(q_r)],  k = [k_n, RoPE(k_r)] (one rotary key per token)
        out = softmax(q k^T * scale + causal) v W_o

    RoPE uses DeepSeek's interleaved pair layout (`rope_interleave=True`) by
    default. `inv_freq` overrides the rotary frequencies (e.g. YaRN, computed
    by the caller) and `softmax_scale` the attention scale (YaRN folds
    mscale^2 into it). Works on plaintext JAX arrays and on `prix.Array`.
    """

    def __init__(
        self,
        dim,
        n_heads,
        kv_lora_rank,
        qk_nope_dim,
        qk_rope_dim,
        v_dim,
        q_lora_rank=None,
        rope_theta=10000.0,
        rope_interleave=True,
        inv_freq=None,
        softmax_scale=None,
        norm_eps=1e-6,
        max_len=4096,
    ):
        super().__init__()
        self.n_heads, self.kv_lora_rank = n_heads, kv_lora_rank
        self.qk_nope_dim, self.qk_rope_dim, self.v_dim = (
            qk_nope_dim,
            qk_rope_dim,
            v_dim,
        )
        self.q_lora_rank, self.rope_interleave = q_lora_rank, rope_interleave
        qk = qk_nope_dim + qk_rope_dim
        if q_lora_rank is None:
            self.q_proj = Linear(dim, n_heads * qk, bias=False)
        else:
            self.q_a_proj = Linear(dim, q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNorm(q_lora_rank, norm_eps)
            self.q_b_proj = Linear(q_lora_rank, n_heads * qk, bias=False)
        self.kv_a_proj_with_mqa = Linear(
            dim, kv_lora_rank + qk_rope_dim, bias=False
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, norm_eps)
        self.kv_b_proj = Linear(
            kv_lora_rank, n_heads * (qk_nope_dim + v_dim), bias=False
        )
        self.o_proj = Linear(n_heads * v_dim, dim, bias=False)
        self.scale = (
            float(softmax_scale) if softmax_scale is not None else qk**-0.5
        )
        inv = np.asarray(
            inv_freq
            if inv_freq is not None
            else rope_inv_freq(qk_rope_dim, rope_theta),
            np.float64,
        )
        ang = np.outer(np.arange(max_len, dtype=np.float64), inv)
        object.__setattr__(self, "_cos", jnp.asarray(np.cos(ang), jnp.float32))
        object.__setattr__(self, "_sin", jnp.asarray(np.sin(ang), jnp.float32))

    def _rope(self, x):
        """Applies RoPE on `(b, h, t, d)`.

        Interleaved pairs become the half-split layout (a public permutation).
        """
        t, d = x.shape[-2], x.shape[-1]
        if self.rope_interleave:
            perm = np.concatenate([np.arange(0, d, 2), np.arange(1, d, 2)])
            x = x[..., perm]
        c, s = self._cos[:t], self._sin[:t]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return _cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def forward(self, x):
        """Computes causal multi-head latent attention on `x`."""
        b, t, _ = x.shape
        h, dn, dr, dv = (
            self.n_heads,
            self.qk_nope_dim,
            self.qk_rope_dim,
            self.v_dim,
        )
        q = (
            self.q_proj(x)
            if self.q_lora_rank is None
            else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        )
        q = _tp(_rs(q, b, t, h, dn + dr), 1, 2)  # (b, h, t, dn + dr)
        q_n, q_r = q[..., :dn], self._rope(q[..., dn:])
        ckv = self.kv_a_proj_with_mqa(x)  # (b, t, r + dr)
        c, k_r = ckv[..., : self.kv_lora_rank], ckv[..., self.kv_lora_rank :]
        k_r = self._rope(_rs(k_r, b, 1, t, dr))  # (b, 1, t, dr)
        kv = _tp(
            _rs(self.kv_b_proj(self.kv_a_layernorm(c)), b, t, h, dn + dv), 1, 2
        )
        k_n, v = kv[..., :dn], kv[..., dn:]
        # q k^T = q_n k_n^T + q_r k_r^T (the rotary key is shared by all heads:
        # broadcast over h)
        scores = q_n @ _tp(k_n, 2, 3) + q_r @ _tp(k_r, 2, 3)
        keep = jnp.tril(jnp.ones((t, t), dtype=bool))
        scores = scores * self.scale
        if _is_private(scores):
            p = scores.softmax(dim=-1, mask=keep)
        else:
            p = jax.nn.softmax(jnp.where(keep, scores, -jnp.inf), axis=-1)
        out = _rs(_tp(p @ v, 1, 2), b, t, h * dv)
        return self.o_proj(out)


def _plain_topk_mask(s, k):
    n = s.shape[-1]
    idx = jnp.arange(n)
    beats = (s[..., None, :] > s[..., :, None]) | (
        (s[..., None, :] == s[..., :, None]) & (idx[None, :] < idx[:, None])
    )
    return (jnp.sum(beats, axis=-1) < k).astype(s.dtype)


class MoE(Module):
    """DeepSeek-V3-style mixture of experts (Kimi K2, Moonlight).

    Uses a sigmoid router with an expert-bias correction for the choice,
    top-k routing, normalized and scaled gates, SwiGLU experts, plus
    always-on shared experts:

        s = sigmoid(x W_r^T);  m = topk_mask(s + bias, k)
        g = m s / sum(m s) * routed_scale
        y = sum_e g_e * Expert_e(x) + Shared(x)

    `routing="oblivious"` (default) keeps the routing secret: m is a secret
    mask and every expert is evaluated on every token, weighted by its secret
    gate, so nothing about the choice leaks; this costs n_experts / top_k
    times the expert work of a sparse MoE. `routing="revealed"` opens m and
    evaluates only the chosen experts: much cheaper, but it reveals which
    experts each token uses, i.e. information about the input. It is an
    insecure baseline, for cost comparisons only.

    Expert weights are stacked: w_gate, w_up (E, d, f) and w_down (E, f, d)
    in x @ W layout. `expert_chunk` evaluates experts in groups of that size
    (less memory); `expert_loader(lo, hi)`, if set, returns
    (w_gate, w_up, w_down) for experts lo:hi on demand (e.g. lazily read and
    secret-shared from a checkpoint), so the full expert set never has to be
    resident.
    """

    def __init__(
        self,
        dim,
        n_experts,
        top_k,
        ffn_dim,
        n_shared=0,
        shared_ffn_dim=None,
        routed_scale=1.0,
        norm_topk=True,
        routing="oblivious",
        topk_method="pairwise",
        expert_chunk=None,
        expert_loader=None,
    ):
        super().__init__()
        if routing not in ("oblivious", "revealed"):
            raise ValueError("routing must be 'oblivious' or 'revealed'")
        self.dim, self.n_experts, self.top_k, self.ffn_dim = (
            dim,
            n_experts,
            top_k,
            ffn_dim,
        )
        self.routed_scale, self.norm_topk = float(routed_scale), norm_topk
        self.routing, self.topk_method = routing, topk_method
        self.expert_chunk, self.expert_loader = expert_chunk, expert_loader
        self.gate = Linear(dim, n_experts, bias=False)
        self.register_parameter(
            "e_score_correction_bias",
            jnp.zeros((n_experts,), dtype=jnp.float32),
        )
        if expert_loader is None:
            scale = 1.0 / math.sqrt(dim)
            for name, shape in (
                ("w_gate", (n_experts, dim, ffn_dim)),
                ("w_up", (n_experts, dim, ffn_dim)),
                ("w_down", (n_experts, ffn_dim, dim)),
            ):
                self.register_parameter(
                    name,
                    jax.random.uniform(
                        _next_init_key(), shape, jnp.float32, -scale, scale
                    ),
                )
        self.n_shared = n_shared
        if n_shared:
            sf = shared_ffn_dim or n_shared * ffn_dim
            self.shared_gate = Linear(dim, sf, bias=False)
            self.shared_up = Linear(dim, sf, bias=False)
            self.shared_down = Linear(sf, dim, bias=False)
        # Plaintext of the routing mask when routing='revealed' (for inspection)
        self.last_mask = None

    # -- routing ---------------------------------------------------------------
    def route(self, x2):
        """Routes tokens `(N, d)` to `(mask (N, E), gates (N, E))`."""
        logits = self.gate(x2)
        if _is_private(x2):
            s = logits.sigmoid()
            m = (s + self.e_score_correction_bias).topk_mask(
                self.top_k, dim=-1, method=self.topk_method
            )
            g = s * m
            if self.norm_topk:
                g = g * _reciprocal_upto(
                    g.sum(dim=-1, keepdim=True), float(self.top_k)
                )
        else:
            observe_activation_input("sigmoid", logits)
            s = jax.nn.sigmoid(logits)
            m = _plain_topk_mask(s + self.e_score_correction_bias, self.top_k)
            g = s * m
            if self.norm_topk:
                g = g / (jnp.sum(g, axis=-1, keepdims=True) + 1e-20)
        return m, g * self.routed_scale

    # -- experts ---------------------------------------------------------------
    def _weights(self, lo, hi):
        if self.expert_loader is not None:
            return self.expert_loader(lo, hi)
        return self.w_gate[lo:hi], self.w_up[lo:hi], self.w_down[lo:hi]

    @staticmethod
    def _silu(x):
        if _is_private(x):
            return x.silu()
        observe_activation_input("silu", x)
        return jax.nn.silu(x)

    def _experts_dense(self, x2, g):
        """sum_e g_e Expert_e(x) over all experts (oblivious)."""
        n = x2.shape[0]
        chunk = self.expert_chunk or self.n_experts
        gT = _tp(g, 0, 1)  # (E, N)
        y = None
        for lo in range(0, self.n_experts, chunk):
            hi = min(lo + chunk, self.n_experts)
            wg, wu, wd = self._weights(lo, hi)
            hcur = self._silu(x2 @ wg) * (x2 @ wu)  # (e, N, f)
            hcur = hcur * _rs(gT[lo:hi], hi - lo, n, 1)  # gate before down-proj
            part = (
                (hcur @ wd).sum(dim=0)
                if _is_private(hcur)
                else jnp.sum(hcur @ wd, axis=0)
            )
            y = part if y is None else y + part
        return y

    def _experts_revealed(self, x2, m, g):
        """Insecure baseline: opens routing mask and runs chosen experts."""
        _warn_revealed()
        m_plain = np.asarray(m.reconstruct() if _is_private(m) else m) > 0.5
        self.last_mask = m_plain
        y = None
        for e in range(self.n_experts):
            tok = np.nonzero(m_plain[:, e])[0]
            if tok.size == 0:
                continue
            wg, wu, wd = self._weights(e, e + 1)
            xe = x2[tok]
            he = self._silu(xe @ wg[0]) * (xe @ wu[0])
            ye = (he @ wd[0]) * _rs(g[tok, e], tok.size, 1)
            contrib = _scatter_rows(ye, tok, x2.shape[0])
            y = contrib if y is None else y + contrib
        return y if y is not None else x2 * 0.0

    def forward(self, x):
        """Applies mixture-of-experts layer to `x`."""
        shape = x.shape
        x2 = _rs(x, -1, shape[-1])
        m, g = self.route(x2)
        if self.routing == "revealed":
            y = self._experts_revealed(x2, m, g)
        else:
            y = self._experts_dense(x2, g)
        if self.n_shared:
            from prix.nn.flash_attention import coalesced_linear

            sh_gate, sh_up = coalesced_linear(
                x2, (self.shared_gate, self.shared_up)
            )
            y = y + self.shared_down(self._silu(sh_gate) * sh_up)
        return _rs(y, *shape)


def _reciprocal_upto(x, upper):
    """Computes `1/x` for `x` in `(0, upper]`.

    LUT reciprocals are accurate only for `x >~ 1` (and `pywt` bior2.2 LUTs
    ring below `1`), so scale `x` by `s = (2^lut_max_bits - 1) / upper` and
    evaluate the `>= 1` table (`1/x ~= s / max(s x, 1)`). For `spline` and
    `fusefss`, widen `lut_max_bits` when `upper` exceeds `2^lut_max_bits`.
    """
    from prix.config import cfg

    rc = cfg.functions.reciprocal
    if rc.method in ("spline", "fusefss") and float(upper) > float(
        2 ** int(rc.lut_max_bits)
    ):
        need_bits = int(math.ceil(math.log2(float(upper) + 1.0)))
        with cfg.temp_override(
            {"functions.reciprocal.lut_max_bits": need_bits}
        ):
            return x.reciprocal()
    if rc.method in ("haar", "bior", "spline_lut"):
        s = (float(2 ** int(rc.lut_max_bits)) - 1.0) / float(upper)
        if s > 1:
            return (x * s).reciprocal(at_least_one=True) * s
    return x.reciprocal()


_REVEALED_WARNED = []


def _warn_revealed():
    if not _REVEALED_WARNED:
        _REVEALED_WARNED.append(True)
        import warnings

        warnings.warn(
            "MoE(routing='revealed') opens each token's expert choice, which "
            "leaks information about the input; use it only as an insecure "
            "cost baseline.",
            stacklevel=3,
        )


def _scatter_rows(rows, idx, n):
    """Places `rows` `(len(idx), d)` at `idx` of an `(n, d)` zero matrix."""
    if _is_private(rows):
        out = rows.shallow_copy()
        out.share = (
            jnp.zeros((n,) + rows.share.shape[1:], rows.share.dtype)
            .at[jnp.asarray(idx)]
            .set(rows.share)
        )
        return out
    return (
        jnp.zeros((n,) + rows.shape[1:], rows.dtype)
        .at[jnp.asarray(idx)]
        .set(rows)
    )

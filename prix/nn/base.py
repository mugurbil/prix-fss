#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Base `Module`, containers, `Parameter`, and `Identity` for PriX."""

from collections import OrderedDict

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.encoder import resolve_device
from prix.runtime.tls import PartyLocal

_PARAM_KEY = None
_MODULE_HOOKS = PartyLocal()


def push_module_hook(hook):
    """Install a thread-local `Module.__call__` hook for diagnostics."""
    stack = getattr(_MODULE_HOOKS, "stack", None)
    if stack is None:
        stack = _MODULE_HOOKS.stack = []
    stack.append(hook)


def pop_module_hook(hook):
    """Remove a previously installed `Module.__call__` hook."""
    stack = getattr(_MODULE_HOOKS, "stack", None)
    if not stack:
        raise ValueError("module hook is not installed")
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is hook:
            del stack[i]
            return
    raise ValueError("module hook is not installed")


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

    def __init__(self):
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_requires_grad", {})
        object.__setattr__(self, "private", False)
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_mode_override", None)

    def set_mode(self, mode=None, *, overrides=None):
        """Pin this module (and its subtree) to a scoped MPC mode/overrides.

        When active, every call to this module enters
        `prix.override_mode(mode, overrides=overrides)` for the duration of
        its forward pass, enabling per-layer mixed-protocol models that work
        natively with `prix.run`, `prix.simulate`, `breakdown()`, and
        `estimate_cost()`.
        """
        object.__setattr__(self, "_mode_override", (mode, overrides))
        return self

    def clear_mode(self):
        """Remove any per-module MPC mode override set by `set_mode`."""
        object.__setattr__(self, "_mode_override", None)
        return self

    def __repr__(self):
        kind = "private" if self.private else "public"
        return f"{type(self).__name__} {kind} module"

    def forward(self, *args, **kwargs):
        """Computes the forward pass of the module."""
        raise NotImplementedError("forward not implemented")

    def __call__(self, *args, **kwargs):
        """Invokes `forward(*args, **kwargs)`."""
        mode_ov = getattr(self, "_mode_override", None)

        def _run():
            if (
                not kwargs
                and len(args) == 1
                and isinstance(args[0], prix.Array)
            ):
                from prix.autograd import engine as autograd
                from prix.distributed.pipeline import get_active_pipeline

                pipe = get_active_pipeline()
                if (
                    pipe is not None
                    and (
                        not autograd.is_grad_enabled()
                        or not autograd._ANY_REQUIRES_GRAD
                    )
                    and pipe._can_stagger(args[0], pipe.active_dim)
                ):
                    return pipe.run(self, args[0], dim=pipe.active_dim)
            stack = getattr(_MODULE_HOOKS, "stack", None)
            if not stack:
                return self.forward(*args, **kwargs)
            hooks = list(stack)

            def _invoke(idx):
                if idx >= len(hooks):
                    return self.forward(*args, **kwargs)
                return hooks[idx](self, args, kwargs, lambda: _invoke(idx + 1))

            return _invoke(0)

        if mode_ov is not None:
            mode, overrides = mode_ov
            with prix.override_mode(mode, overrides=overrides):
                return _run()
        return _run()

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
        device = args[0] if args else kwargs.get("device")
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
                            from prix.diagnostics.cost_model import _MetaShare
                            from prix.diagnostics.cost_model import (
                                is_symbolic_mode,
                            )

                            if is_symbolic_mode() or isinstance(
                                param, _MetaShare
                            ):
                                enc_param._plain_encoded = _MetaShare(
                                    param.shape, np.int64
                                )
                            elif bool(
                                getattr(
                                    prix.cfg.mpc, "offload_plain_weights", False
                                )
                            ):
                                enc_param._plain_encoded = prix.encoder.encode(
                                    np.asarray(param),
                                    precision=enc_param.precision,
                                    device=jax.devices("cpu")[0],
                                )
                            else:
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
        self.register_module(key, module)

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

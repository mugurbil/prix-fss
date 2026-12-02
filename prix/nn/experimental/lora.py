#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Private Low-Rank Adaptation for PriX (`LoRALinear`, `inject_lora`).

In Private LoRA serving and fine-tuning:
  - The pretrained foundation model weight
    $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ is public and
    frozen, so the base projection $\llbracket X \rrbracket W_0^T$ is a local
    public-matrix multiplication costing 0 Beaver triples and 0 bytes of weight
    communication.
  - The low-rank adapter matrices
    $\llbracket A \rrbracket \in \mathbb{Z}_{2^{64}}^{r \times d_{\text{in}}}$
    and
    $\llbracket B \rrbracket \in \mathbb{Z}_{2^{64}}^{d_{\text{out}} \times r}$
    ($r \ll d$) are secret-shared parameters.
  - During private fine-tuning (`prix.enable_grad()`), gradients and
    optimizer states are computed and updated exclusively for
    $(\llbracket A \rrbracket, \llbracket B \rrbracket)$.
"""

import math

import jax
import jax.numpy as jnp

import prix
from prix.nn.base import Module
from prix.nn.base import _next_init_key
from prix.nn.linear import Linear


class LoRALinear(Module):
    """Linear layer with a frozen public base weight and LoRA adapters.

    Uses `base_weight` and secret-shared low-rank adapter parameters `lora_A`
    `(rank, in_features)` and `lora_B` `(out_features, rank)`:

        y = x @ base_weight.T + base_bias
            + (alpha / rank) * ((x @ lora_A.T) @ lora_B.T)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        bias: bool = True,
        base_weight=None,
        base_bias=None,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        bound = 1.0 / math.sqrt(max(1, self.in_features))
        if base_weight is None:
            base_weight = jax.random.uniform(
                _next_init_key(),
                (self.out_features, self.in_features),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
        else:
            if isinstance(base_weight, prix.Array):
                raise TypeError(
                    "LoRALinear requires public base weights; call inject_lora "
                    "before make_private() instead of opening private weights"
                )
            base_weight = jnp.asarray(base_weight, dtype=jnp.float32)
        object.__setattr__(self, "base_weight", base_weight)

        if bias:
            if base_bias is None:
                base_bias = jax.random.uniform(
                    _next_init_key(),
                    (self.out_features,),
                    dtype=jnp.float32,
                    minval=-bound,
                    maxval=bound,
                )
            else:
                if isinstance(base_bias, prix.Array):
                    raise TypeError(
                        "LoRALinear requires public base bias; call "
                        "inject_lora before make_private()"
                    )
                base_bias = jnp.asarray(base_bias, dtype=jnp.float32)
            object.__setattr__(self, "base_bias", base_bias)
        else:
            object.__setattr__(self, "base_bias", None)

        # Standard LoRA initialization:
        # A ~ Uniform(-1/sqrt(d_in), 1/sqrt(d_in)), B = 0
        lora_a = jax.random.uniform(
            _next_init_key(),
            (self.rank, self.in_features),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        lora_b = jnp.zeros((self.out_features, self.rank), dtype=jnp.float32)
        self.register_parameter("lora_A", lora_a)
        self.register_parameter("lora_B", lora_b)

    @classmethod
    def from_linear(
        cls, linear_mod: Linear, rank: int = 8, alpha: float = 16.0
    ):
        """Construct a `LoRALinear` sharing weights of an `nn.Linear`."""
        has_bias = (
            "bias" in linear_mod._parameters and linear_mod.bias is not None
        )
        return cls(
            in_features=linear_mod.in_features,
            out_features=linear_mod.out_features,
            rank=rank,
            alpha=alpha,
            bias=has_bias,
            base_weight=linear_mod.weight,
            base_bias=linear_mod.bias if has_bias else None,
        )

    def forward(self, x):
        """Apply base linear projection plus scaled low-rank adaptation."""
        w0_t = jnp.swapaxes(self.base_weight, -1, -2)
        base_out = (
            x.matmul(w0_t) if hasattr(x, "matmul") else jnp.matmul(x, w0_t)
        )
        if self.base_bias is not None:
            base_out = base_out + self.base_bias

        a_t = (
            self.lora_A.t()
            if hasattr(self.lora_A, "t")
            else jnp.swapaxes(self.lora_A, -1, -2)
        )
        b_t = (
            self.lora_B.t()
            if hasattr(self.lora_B, "t")
            else jnp.swapaxes(self.lora_B, -1, -2)
        )
        if hasattr(x, "matmul"):
            from prix.distributed.pipeline import execute_with_pipeline
            from prix.distributed.pipeline import get_active_pipeline
            from prix.distributed.pipeline import in_staggered_lane

            in_lane = in_staggered_lane()
            pipe = None if in_lane else get_active_pipeline()
            if (
                pipe is not None
                and pipe.num_microbatches > 1
                and isinstance(x, prix.Array)
                and isinstance(self.lora_A, prix.Array)
                and isinstance(self.lora_B, prix.Array)
                and x.ndim > 0
                and x.shape[pipe.active_dim % x.ndim] >= pipe.num_microbatches
            ):
                h = execute_with_pipeline(pipe, x, self.lora_A, None)
                low_rank = (
                    execute_with_pipeline(pipe, h, self.lora_B, None)
                    * self.scaling
                )
            else:
                if in_lane:
                    if isinstance(a_t, prix.Array):
                        a_t._shared_weight_id = id(self.lora_A)
                    if isinstance(b_t, prix.Array):
                        b_t._shared_weight_id = id(self.lora_B)
                low_rank = x.matmul(a_t).matmul(b_t) * self.scaling
        else:
            low_rank = jnp.matmul(jnp.matmul(x, a_t), b_t) * self.scaling
        return base_out + low_rank


def inject_lora(
    model: Module, rank: int = 8, alpha: float = 16.0, target_names=None
):
    """Replace `nn.Linear` submodules in `model` with `LoRALinear`.

    If `target_names` is provided (e.g., `("q_proj", "v_proj")`), only replaces
    matching child names.
    """
    target_set = set(target_names) if target_names is not None else None

    def _replace(parent: Module):
        for name, child in list(parent._modules.items()):
            if isinstance(child, Linear) and not isinstance(child, LoRALinear):
                if target_set is None or name in target_set:
                    if child.private:
                        raise TypeError(
                            f"Cannot inject LoRA into private layer {name!r}: "
                            "call inject_lora() before model.make_private()"
                        )
                    lora_mod = LoRALinear.from_linear(
                        child, rank=rank, alpha=alpha
                    )
                    parent.register_module(name, lora_mod)
            else:
                _replace(child)

    _replace(model)
    return model


def lora_parameters(model: Module, requires_grad: bool = True):
    """Return `(lora_A, lora_B)` parameters across all `LoRALinear` modules.

    Optionally enables `requires_grad=True` on each adapter parameter for
    private fine-tuning.
    """
    params = []
    for _, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            for p_name in ("lora_A", "lora_B"):
                p = getattr(mod, p_name)
                if isinstance(p, prix.Array) and requires_grad:
                    p.requires_grad = True
                params.append(p)
    return params


__all__ = ["LoRALinear", "inject_lora", "lora_parameters"]

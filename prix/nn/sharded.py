#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Intra-party Tensor-Parallel, Head-Parallel, and Expert-Parallel modules.

Each MPC party partitions weights and intermediate shares across its local
accelerator mesh (`prix.distributed.sharding.init_device_mesh`), using
Megatron-LM style
column/row parallelism:
  - `ColumnParallelLinear`: shards `weight` as `P('tp', None)` (`weight.T` is
    `P(None, 'tp')`), producing `P(..., 'tp')` output shares with zero
    cross-device communication.
  - `RowParallelLinear`: shards `weight` as `P(None, 'tp')` (`weight.T` is
    `P('tp', None)`), multiplying `P(..., 'tp')` input shares and reducing
    across `'tp'` via XLA GSPMD `psum`.
  - `ParallelMultiheadAttention`: shards Q, K, V projections and attention
    heads across `'tp'`, evaluating `Q @ K^T`, `softmax`, and `P @ V`
    independently per head shard before a single `RowParallelLinear` output
    projection.
  - `ParallelFFN`: Megatron-LM MLP (`ColumnParallelLinear -> activation ->
    RowParallelLinear`), evaluating non-linear activations (`gelu`, `silu`,
    `relu`) in parallel across `'tp'`.
  - `ShardedMoE`: shards expert weight stacks `(E, D, F)` along the expert axis
    `P('tp', None, None)`.
"""

import jax

import prix
from prix.distributed.sharding import _resolve_mesh
from prix.distributed.sharding import col_sharded
from prix.distributed.sharding import expert_sharded
from prix.distributed.sharding import head_sharded
from prix.distributed.sharding import replicated
from prix.distributed.sharding import row_sharded
from prix.distributed.sharding import shard_array
from prix.nn.activations import observe_activation_input
from prix.nn.attention import MultiheadAttention
from prix.nn.base import Module
from prix.nn.linear import Linear
from prix.nn.moe import MoE


def _is_on_mesh(x):
    if isinstance(x, prix.Array):
        return isinstance(x.sharding, jax.sharding.NamedSharding)
    if isinstance(x, jax.Array):
        return isinstance(
            getattr(x, "sharding", None), jax.sharding.NamedSharding
        )
    return False


class ColumnParallelLinear(Linear):
    """Linear layer sharded along `out_features`.

    `weight` has shape `(out_features, in_features)` with sharding
    `P('tp', None)`, so `weight.T` has sharding `P(None, 'tp')`.

    When `gather_output=False` (default), the output remains sharded along its
    last dimension `P(..., 'tp')` so a subsequent elementwise activation or
    `RowParallelLinear` requires zero intra-party communication before the
    activation.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        gather_output=False,
        mesh=None,
    ):
        with jax.default_device(jax.devices("cpu")[0]):
            super().__init__(in_features, out_features, bias=bias)
        self.gather_output = bool(gather_output)
        self._mesh = mesh
        self.shard_parameters(mesh)

    @property
    def mesh(self):
        """Return the active device mesh."""
        return _resolve_mesh(self._mesh)

    def shard_parameters(self, mesh=None):
        """Shard parameters across `mesh`."""
        if mesh is not None:
            self._mesh = mesh
        m = self.mesh
        self.set_parameter(
            "weight", shard_array(self.weight, row_sharded(m, axis=0, ndim=2))
        )
        if "bias" in self._parameters and self.bias is not None:
            self.set_parameter(
                "bias", shard_array(self.bias, col_sharded(m, ndim=1))
            )
        return self

    def make_private(self, mode=True, src=0):
        """Secret-share parameters and re-apply sharding."""
        if mode and not self.private:
            self.shard_parameters()
        out = super().make_private(mode=mode, src=src)
        if mode:
            self.shard_parameters()
        return out

    def forward(self, x):
        """Apply column-parallel linear projection."""
        m = self.mesh
        if not _is_on_mesh(x):
            x = shard_array(x, replicated(m))
        out = super().forward(x)
        if self.gather_output:
            out = shard_array(out, replicated(m))
        return out


class RowParallelLinear(Linear):
    """Linear layer sharded along `in_features`.

    `weight` has shape `(out_features, in_features)` with sharding
    `P(None, 'tp')`, so `weight.T` has sharding `P('tp', None)`.

    Expects input `x` sharded along its last dimension `P(..., 'tp')` (or
    shards `x` automatically). XLA GSPMD performs the local matmul and sums
    partial results across `'tp'`, returning a replicated `P()` output tensor
    after adding the replicated bias.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        input_is_parallel=True,
        mesh=None,
    ):
        with jax.default_device(jax.devices("cpu")[0]):
            super().__init__(in_features, out_features, bias=bias)
        self.input_is_parallel = bool(input_is_parallel)
        self._mesh = mesh
        self.shard_parameters(mesh)

    @property
    def mesh(self):
        """Return the active device mesh."""
        return _resolve_mesh(self._mesh)

    def shard_parameters(self, mesh=None):
        """Shard parameters across `mesh`."""
        if mesh is not None:
            self._mesh = mesh
        m = self.mesh
        self.set_parameter(
            "weight", shard_array(self.weight, col_sharded(m, ndim=2))
        )
        if "bias" in self._parameters and self.bias is not None:
            self.set_parameter("bias", shard_array(self.bias, replicated(m)))
        return self

    def make_private(self, mode=True, src=0):
        """Secret-share parameters and re-apply sharding."""
        if mode and not self.private:
            self.shard_parameters()
        out = super().make_private(mode=mode, src=src)
        if mode:
            self.shard_parameters()
        return out

    def forward(self, x):
        """Apply row-parallel linear projection."""
        m = self.mesh
        sh = getattr(x, "sharding", None)
        has_tp_last = (
            isinstance(sh, jax.sharding.NamedSharding)
            and len(sh.spec) == x.ndim
            and sh.spec[-1] == "tp"
        )
        if not has_tp_last:
            if (
                isinstance(sh, jax.sharding.NamedSharding)
                and len(sh.spec) >= 1
                and sh.spec[0] == "dp"
                and x.ndim >= 2
            ):
                b_prefix = ("dp",) + (None,) * max(0, x.ndim - 2)
                target_in = jax.sharding.NamedSharding(
                    m, jax.sharding.PartitionSpec(*b_prefix, "tp")
                )
            else:
                target_in = col_sharded(m, ndim=x.ndim)
            x = shard_array(x, target_in)
        return super().forward(x)


class ParallelMultiheadAttention(MultiheadAttention):
    """Head-parallel multi-head attention over `(batch, seq, embed_dim)` inputs.

    `q_proj`, `k_proj`, `v_proj` are `ColumnParallelLinear` layers producing
    `P(None, None, 'tp')` projections, which reshape/transpose into
    `P(None, 'tp', None, None)` (`head_sharded`) with zero cross-device
    communication. Each accelerator evaluates `Q @ K^T`, `softmax`, and `P @ V`
    independently on its `num_heads // tp_degree` heads, followed by
    `RowParallelLinear` for `out_proj`.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.0,
        bias=True,
        batch_first=True,
        num_kv_heads=None,
        head_dim=None,
        mesh=None,
    ):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        self._mesh = mesh
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = ColumnParallelLinear(
            embed_dim, q_dim, bias=bias, gather_output=False, mesh=mesh
        )
        self.k_proj = ColumnParallelLinear(
            embed_dim, kv_dim, bias=bias, gather_output=False, mesh=mesh
        )
        self.v_proj = ColumnParallelLinear(
            embed_dim, kv_dim, bias=bias, gather_output=False, mesh=mesh
        )
        self.out_proj = RowParallelLinear(
            q_dim, embed_dim, bias=bias, input_is_parallel=True, mesh=mesh
        )

    @property
    def mesh(self):
        """Return the active device mesh."""
        return _resolve_mesh(self._mesh)

    def shard_parameters(self, mesh=None):
        """Shard projection parameters across `mesh`."""
        if mesh is not None:
            self._mesh = mesh
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            proj.shard_parameters(self._mesh)
        return self

    def _split_heads(self, x, num_heads=None):
        out = super()._split_heads(x, num_heads=num_heads)
        return shard_array(out, head_sharded(self.mesh))

    def _repeat_kv(self, x):
        out = super()._repeat_kv(x)
        if self.num_kv_groups > 1:
            return shard_array(out, head_sharded(self.mesh))
        return out


class ParallelFFN(Module):
    """Tensor-parallel feed-forward block.

    Implements `ColumnParallelLinear -> activation -> RowParallelLinear`,
    supporting standard 2-layer MLPs (`swiglu=False`) and gated SwiGLU/GeGLU
    MLPs (`swiglu=True`).

    The intermediate activation (`gelu`, `silu`, `relu`) runs on the
    column-sharded tensor `P(..., 'tp')`, partitioning LUT/FSS evaluation evenly
    across all accelerators in the party's mesh.
    """

    def __init__(
        self,
        embed_dim,
        ffn_dim,
        activation="gelu",
        bias=True,
        swiglu=False,
        mesh=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        self.activation = str(activation).lower()
        self.swiglu = bool(swiglu)
        self._mesh = mesh
        if self.swiglu:
            self.gate_proj = ColumnParallelLinear(
                embed_dim, ffn_dim, bias=bias, gather_output=False, mesh=mesh
            )
            self.up_proj = ColumnParallelLinear(
                embed_dim, ffn_dim, bias=bias, gather_output=False, mesh=mesh
            )
            self.down_proj = RowParallelLinear(
                ffn_dim, embed_dim, bias=bias, input_is_parallel=True, mesh=mesh
            )
        else:
            self.fc1 = ColumnParallelLinear(
                embed_dim, ffn_dim, bias=bias, gather_output=False, mesh=mesh
            )
            self.fc2 = RowParallelLinear(
                ffn_dim, embed_dim, bias=bias, input_is_parallel=True, mesh=mesh
            )

    @property
    def mesh(self):
        """Return the active device mesh."""
        return _resolve_mesh(self._mesh)

    def _act(self, h):
        is_priv = isinstance(h, prix.Array)
        if self.activation == "gelu":
            if is_priv:
                return h.gelu()
            observe_activation_input("gelu", h)
            return jax.nn.gelu(h, approximate=False)
        if self.activation in ("silu", "swish"):
            if is_priv:
                return h.silu()
            observe_activation_input("silu", h)
            return jax.nn.silu(h)
        if self.activation == "relu":
            return h.relu() if is_priv else jax.nn.relu(h)
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward(self, x):
        """Apply tensor-parallel feed-forward block."""
        if self.swiglu:
            return self.down_proj(
                self._act(self.gate_proj(x)) * self.up_proj(x)
            )
        return self.fc2(self._act(self.fc1(x)))


class ShardedMoE(MoE):
    """Expert-parallel Mixture-of-Experts (`MoE`) module.

    Partitions the `n_experts` expert weight stacks `w_gate`, `w_up`, `w_down`
    along axis 0 (`PartitionSpec('tp', None, None)`).
    """

    def __init__(self, *args, mesh=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._mesh = mesh
        self.shard_parameters(mesh)

    @property
    def mesh(self):
        """Return the active device mesh."""
        return _resolve_mesh(self._mesh)

    def shard_parameters(self, mesh=None):
        """Shard expert and router parameters across `mesh`."""
        if mesh is not None:
            self._mesh = mesh
        m = self.mesh
        self.gate.set_parameter(
            "weight", shard_array(self.gate.weight, replicated(m))
        )
        if "e_score_correction_bias" in self._parameters:
            self.set_parameter(
                "e_score_correction_bias",
                shard_array(self.e_score_correction_bias, replicated(m)),
            )
        for w_name in ("w_gate", "w_up", "w_down"):
            if w_name in self._parameters and getattr(self, w_name) is not None:
                self.set_parameter(
                    w_name,
                    shard_array(getattr(self, w_name), expert_sharded(m)),
                )
        if self.n_shared:
            self.shared_gate.set_parameter(
                "weight",
                shard_array(
                    self.shared_gate.weight, row_sharded(m, axis=0, ndim=2)
                ),
            )
            self.shared_up.set_parameter(
                "weight",
                shard_array(
                    self.shared_up.weight, row_sharded(m, axis=0, ndim=2)
                ),
            )
            self.shared_down.set_parameter(
                "weight",
                shard_array(self.shared_down.weight, col_sharded(m, ndim=2)),
            )
        return self

    def make_private(self, mode=True, src=0):
        """Secret-share parameters and re-apply sharding."""
        if mode and not self.private:
            self.shard_parameters()
        out = super().make_private(mode=mode, src=src)
        if mode:
            self.shard_parameters()
        return out

    def forward(self, x):
        """Apply expert-parallel MoE layer."""
        m = self.mesh
        if not _is_on_mesh(x):
            x = shard_array(x, replicated(m))
        return super().forward(x)


def shard_model_tp(model: Module, mesh=None):
    """Shard an existing `Module` hierarchy across `mesh`.

    Defaults to the active party mesh:
      - Any `ColumnParallelLinear`, `RowParallelLinear`,
        `ParallelMultiheadAttention`, or `ShardedMoE` submodule has its
        `.shard_parameters(mesh)` invoked.
      - Any standard `MultiheadAttention` has its `q_proj`, `k_proj`, `v_proj`
        sharded as column-parallel (`P('tp', None)`) and its `out_proj` sharded
        as row-parallel (`P(None, 'tp')`).
      - Any standard `MoE` has its expert stacks `w_gate`, `w_up`, `w_down`
        sharded along `'tp'`.
      - Remaining parameters and buffers are replicated across `mesh` (`P()`).
    """
    m = _resolve_mesh(mesh)

    def _visit(mod):
        if isinstance(
            mod,
            (
                ColumnParallelLinear,
                RowParallelLinear,
                ParallelMultiheadAttention,
                ShardedMoE,
            ),
        ):
            mod.shard_parameters(m)
            return
        if isinstance(mod, MultiheadAttention):
            for p in (mod.q_proj, mod.k_proj, mod.v_proj):
                p.set_parameter(
                    "weight",
                    shard_array(p.weight, row_sharded(m, axis=0, ndim=2)),
                )
                if "bias" in p._parameters and p.bias is not None:
                    p.set_parameter(
                        "bias", shard_array(p.bias, col_sharded(m, ndim=1))
                    )
            mod.out_proj.set_parameter(
                "weight",
                shard_array(mod.out_proj.weight, col_sharded(m, ndim=2)),
            )
            if (
                "bias" in mod.out_proj._parameters
                and mod.out_proj.bias is not None
            ):
                mod.out_proj.set_parameter(
                    "bias", shard_array(mod.out_proj.bias, replicated(m))
                )
            return
        if isinstance(mod, MoE):
            for w_name in ("w_gate", "w_up", "w_down"):
                if (
                    w_name in mod._parameters
                    and getattr(mod, w_name) is not None
                ):
                    mod.set_parameter(
                        w_name,
                        shard_array(getattr(mod, w_name), expert_sharded(m)),
                    )
        for name, param in list(mod._parameters.items()):
            if param is not None and not _is_on_mesh(param):
                mod.set_parameter(name, shard_array(param, replicated(m)))
        for name, buf in list(mod._buffers.items()):
            if buf is not None and not _is_on_mesh(buf):
                mod.set_buffer(name, shard_array(buf, replicated(m)))
        for child in mod.children():
            _visit(child)

    _visit(model)
    return model


__all__ = [
    "ColumnParallelLinear",
    "RowParallelLinear",
    "ParallelMultiheadAttention",
    "ParallelFFN",
    "ShardedMoE",
    "shard_model_tp",
]

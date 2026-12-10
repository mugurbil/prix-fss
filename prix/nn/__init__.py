#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Neural network modules and layers for PriX."""

from prix.nn import experimental
from prix.nn.activations import GELU
from prix.nn.activations import SILU
from prix.nn.activations import Dropout
from prix.nn.activations import Dropout2d
from prix.nn.activations import Dropout3d
from prix.nn.activations import Hardtanh
from prix.nn.activations import LogSoftmax
from prix.nn.activations import ReLU
from prix.nn.activations import ReLU6
from prix.nn.activations import Sigmoid
from prix.nn.activations import SiLU
from prix.nn.activations import Softmax
from prix.nn.activations import Tanh
from prix.nn.activations import calibrate_activation_range
from prix.nn.activations import observe_activation_input
from prix.nn.attention import MLAttention
from prix.nn.attention import MultiheadAttention
from prix.nn.attention import causal_mask_value
from prix.nn.attention import rope_inv_freq
from prix.nn.base import Container
from prix.nn.base import Identity
from prix.nn.base import Module
from prix.nn.base import ModuleDict
from prix.nn.base import ModuleList
from prix.nn.base import Parameter
from prix.nn.base import Sequential
from prix.nn.conv import AdaptiveAvgPool2d
from prix.nn.conv import AdaptiveMaxPool2d
from prix.nn.conv import AvgPool2d
from prix.nn.conv import Conv1d
from prix.nn.conv import Conv2d
from prix.nn.conv import Flatten
from prix.nn.conv import MaxPool2d
from prix.nn.from_jax import from_jax
from prix.nn.from_pytorch import from_pytorch
from prix.nn.from_pytorch import from_torch_export
from prix.nn.generation import CachedCausalAttention
from prix.nn.generation import CachedDecoderBlock
from prix.nn.generation import CachedDecoderLM
from prix.nn.generation import KVCache
from prix.nn.generation import MLAKVCache
from prix.nn.generation import generate_cached
from prix.nn.generation import speculative_decode
from prix.nn.linear import Embedding
from prix.nn.linear import Linear
from prix.nn.linear import MatMul
from prix.nn.linear import coalesced_linear
from prix.nn.losses import BCELoss
from prix.nn.losses import BCEWithLogitsLoss
from prix.nn.losses import CrossEntropyLoss
from prix.nn.losses import L1Loss
from prix.nn.losses import MSELoss
from prix.nn.moe import MoE
from prix.nn.norm import BatchNorm1d
from prix.nn.norm import BatchNorm2d
from prix.nn.norm import LayerNorm
from prix.nn.norm import RMSNorm
from prix.nn.norm import calibrate_norm_prescale
from prix.nn.norm import linear_residual_layernorm
from prix.nn.sharded import ColumnParallelLinear
from prix.nn.sharded import ParallelFFN
from prix.nn.sharded import ParallelMultiheadAttention
from prix.nn.sharded import RowParallelLinear
from prix.nn.sharded import ShardedMoE
from prix.nn.sharded import shard_model_tp

__all__ = [
    "AdaptiveAvgPool2d",
    "AdaptiveMaxPool2d",
    "AvgPool2d",
    "BCELoss",
    "BCEWithLogitsLoss",
    "BatchNorm1d",
    "BatchNorm2d",
    "CachedCausalAttention",
    "CachedDecoderBlock",
    "CachedDecoderLM",
    "ColumnParallelLinear",
    "Container",
    "Conv1d",
    "Conv2d",
    "CrossEntropyLoss",
    "Dropout",
    "Dropout2d",
    "Dropout3d",
    "Embedding",
    "Flatten",
    "GELU",
    "Hardtanh",
    "Identity",
    "KVCache",
    "L1Loss",
    "LayerNorm",
    "Linear",
    "LogSoftmax",
    "MLAKVCache",
    "MLAttention",
    "MSELoss",
    "MatMul",
    "MaxPool2d",
    "MoE",
    "Module",
    "ModuleDict",
    "ModuleList",
    "MultiheadAttention",
    "ParallelFFN",
    "ParallelMultiheadAttention",
    "Parameter",
    "RMSNorm",
    "ReLU",
    "ReLU6",
    "RowParallelLinear",
    "SILU",
    "Sequential",
    "ShardedMoE",
    "SiLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "calibrate_activation_range",
    "calibrate_norm_prescale",
    "causal_mask_value",
    "coalesced_linear",
    "experimental",
    "from_jax",
    "from_pytorch",
    "from_torch_export",
    "generate_cached",
    "linear_residual_layernorm",
    "observe_activation_input",
    "rope_inv_freq",
    "shard_model_tp",
    "speculative_decode",
]

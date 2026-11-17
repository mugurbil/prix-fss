#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Neural network modules and layers for PriX."""

from .flash_attention import FlashMultiheadAttention
from .flash_attention import coalesced_linear
from .flash_attention import tiled_online_softmax
from .from_jax import from_jax
from .from_pytorch import from_pytorch
from .generation import CachedCausalAttention
from .generation import CachedDecoderBlock
from .generation import CachedDecoderLM
from .generation import KVCache
from .generation import MLAKVCache
from .generation import generate_cached
from .generation import speculative_decode
from .lora import LoRALinear
from .lora import inject_lora
from .lora import lora_parameters
from .module import GELU
from .module import SILU
from .module import AdaptiveAvgPool2d
from .module import AdaptiveMaxPool2d
from .module import AvgPool2d
from .module import BatchNorm1d
from .module import BatchNorm2d
from .module import BCELoss
from .module import BCEWithLogitsLoss
from .module import Container
from .module import Conv1d
from .module import Conv2d
from .module import CrossEntropyLoss
from .module import Dropout
from .module import Dropout2d
from .module import Dropout3d
from .module import Embedding
from .module import Flatten
from .module import Hardtanh
from .module import Identity
from .module import L1Loss
from .module import LayerNorm
from .module import Linear
from .module import LogSoftmax
from .module import MatMul
from .module import MaxPool2d
from .module import MLAttention
from .module import Module
from .module import ModuleDict
from .module import ModuleList
from .module import MoE
from .module import MSELoss
from .module import MultiheadAttention
from .module import Parameter
from .module import ReLU
from .module import ReLU6
from .module import RMSNorm
from .module import Sequential
from .module import Sigmoid
from .module import SiLU
from .module import Softmax
from .module import Tanh
from .module import calibrate_activation_range
from .module import calibrate_norm_prescale
from .module import observe_activation_input
from .quantized import Int8Linear
from .quantized import quantize_per_channel_int8
from .sharded import ColumnParallelLinear
from .sharded import ParallelFFN
from .sharded import ParallelMultiheadAttention
from .sharded import RowParallelLinear
from .sharded import ShardedMoE
from .sharded import shard_model_tp

__all__ = [
    "FlashMultiheadAttention",
    "coalesced_linear",
    "tiled_online_softmax",
    "KVCache",
    "MLAKVCache",
    "CachedCausalAttention",
    "CachedDecoderBlock",
    "CachedDecoderLM",
    "generate_cached",
    "speculative_decode",
    "LoRALinear",
    "inject_lora",
    "lora_parameters",
    "Int8Linear",
    "quantize_per_channel_int8",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "ParallelMultiheadAttention",
    "ParallelFFN",
    "ShardedMoE",
    "shard_model_tp",
    "from_jax",
    "MoE",
    "MLAttention",
    "from_pytorch",
    "MSELoss",
    "L1Loss",
    "Flatten",
    "CrossEntropyLoss",
    "BCEWithLogitsLoss",
    "BCELoss",
    "BatchNorm2d",
    "BatchNorm1d",
    "AdaptiveAvgPool2d",
    "AdaptiveMaxPool2d",
    "AvgPool2d",
    "Container",
    "Conv1d",
    "Conv2d",
    "Dropout",
    "Dropout2d",
    "Dropout3d",
    "Embedding",
    "GELU",
    "Hardtanh",
    "Identity",
    "LayerNorm",
    "Linear",
    "LogSoftmax",
    "MatMul",
    "MaxPool2d",
    "MultiheadAttention",
    "Module",
    "ModuleDict",
    "ModuleList",
    "Parameter",
    "RMSNorm",
    "calibrate_activation_range",
    "calibrate_norm_prescale",
    "observe_activation_input",
    "ReLU",
    "ReLU6",
    "SILU",
    "Sequential",
    "SiLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
]

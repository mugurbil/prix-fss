#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Profiling, cost attribution, symbolic estimation, range audit, and sweeps."""

from prix.diagnostics.breakdown import BreakdownNode
from prix.diagnostics.breakdown import CostBreakdown
from prix.diagnostics.breakdown import breakdown
from prix.diagnostics.breakdown import cost_scope
from prix.diagnostics.cost_model import HARDWARE_PROFILES
from prix.diagnostics.cost_model import CostEstimate
from prix.diagnostics.cost_model import HardwareProfile
from prix.diagnostics.cost_model import MultiModeCostReport
from prix.diagnostics.cost_model import calibrate_hardware
from prix.diagnostics.cost_model import estimate_cost
from prix.diagnostics.cost_model import meta_array
from prix.diagnostics.cost_model import meta_init
from prix.diagnostics.diff import LayerDiff
from prix.diagnostics.diff import PlaintextDiffReport
from prix.diagnostics.diff import compare_plaintext
from prix.diagnostics.diff import diff_plaintext
from prix.diagnostics.generation_cost import GenerationCostEstimate
from prix.diagnostics.generation_cost import MultiModeGenerationCostReport
from prix.diagnostics.generation_cost import PhaseCost
from prix.diagnostics.generation_cost import estimate_generation_cost
from prix.diagnostics.optimizer import LayerChoice
from prix.diagnostics.optimizer import ProtocolPlan
from prix.diagnostics.optimizer import optimize_protocols
from prix.diagnostics.range_audit import CalibrationReport
from prix.diagnostics.range_audit import RangeAuditReport
from prix.diagnostics.range_audit import audit_model_ranges
from prix.diagnostics.range_audit import audit_ranges
from prix.diagnostics.range_audit import calibrate
from prix.diagnostics.sweep import SweepPoint
from prix.diagnostics.sweep import SweepReport
from prix.diagnostics.sweep import sweep
from prix.diagnostics.training import GradDiff
from prix.diagnostics.training import GradientDiffReport
from prix.diagnostics.training import MultiModeTrainingCostReport
from prix.diagnostics.training import TrainingCostEstimate
from prix.diagnostics.training import diff_gradients
from prix.diagnostics.training import estimate_training_cost


def __getattr__(name):
    import importlib

    if name in ("profiling", "ringprobe", "security"):
        return importlib.import_module(f"prix.diagnostics.{name}")
    raise AttributeError(f"module 'prix.diagnostics' has no attribute {name!r}")


__all__ = [
    "BreakdownNode",
    "CalibrationReport",
    "CostBreakdown",
    "CostEstimate",
    "GenerationCostEstimate",
    "GradDiff",
    "GradientDiffReport",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "LayerChoice",
    "LayerDiff",
    "MultiModeCostReport",
    "MultiModeGenerationCostReport",
    "MultiModeTrainingCostReport",
    "PhaseCost",
    "PlaintextDiffReport",
    "ProtocolPlan",
    "RangeAuditReport",
    "SweepPoint",
    "SweepReport",
    "TrainingCostEstimate",
    "audit_model_ranges",
    "audit_ranges",
    "breakdown",
    "calibrate",
    "calibrate_hardware",
    "compare_plaintext",
    "cost_scope",
    "diff_gradients",
    "diff_plaintext",
    "estimate_cost",
    "estimate_generation_cost",
    "estimate_training_cost",
    "generation_cost",
    "meta_array",
    "meta_init",
    "optimize_protocols",
    "optimizer",
    "profiling",
    "range_audit",
    "ringprobe",
    "security",
    "sweep",
    "training",
]

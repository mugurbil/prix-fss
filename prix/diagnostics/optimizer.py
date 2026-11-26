#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Automated per-layer mixed-protocol & mixed-precision search."""

import copy
import dataclasses
import json
import math

from prix.diagnostics.breakdown import _fmt_bytes
from prix.diagnostics.cost_model import estimate_cost
from prix.diagnostics.diff import diff_plaintext
from prix.nn import activations as _act
from prix.nn import norm as _norm

_DEFAULT_TARGET_TYPES = (
    _act.GELU,
    _act.SiLU,
    _act.Sigmoid,
    _act.Tanh,
    _act.Softmax,
    _act.LogSoftmax,
    _act.ReLU,
    _norm.LayerNorm,
    _norm.RMSNorm,
)


@dataclasses.dataclass
class LayerChoice:
    """Evaluated candidate protocol assignment for one submodule."""

    path: str
    module_type: str
    mode: str | None
    overrides: dict
    cost_saving: float
    single_layer_max_err: float
    accepted: bool = False

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict."""
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ProtocolPlan:
    """Mixed-protocol plan produced by `optimize_protocols()`."""

    base_mode: str
    objective: str
    assignments: dict[str, tuple[str | None, dict | None]]
    baseline_metric: float
    optimized_metric: float
    baseline_rounds: int
    optimized_rounds: int
    baseline_online_bytes: int
    optimized_online_bytes: int
    baseline_preproc_l128: float
    optimized_preproc_l128: float
    baseline_max_err: float
    optimized_max_err: float
    baseline_rel_l2_err: float
    optimized_rel_l2_err: float
    evaluated_choices: list[LayerChoice] = dataclasses.field(
        default_factory=list
    )
    applied: bool = False

    @property
    def improvement_ratio(self) -> float:
        """`baseline_metric / optimized_metric` (> 1.0 means cheaper/faster)."""
        if self.optimized_metric <= 0:
            return 1.0
        return float(self.baseline_metric) / float(self.optimized_metric)

    def apply(self, model):
        """Apply this mixed-protocol plan onto `model` via `Module.set_mode`."""
        by_path = dict(model.named_modules())
        for path, (mode, ov) in self.assignments.items():
            if path in by_path:
                by_path[path].set_mode(mode, overrides=ov)
        return model

    def summary(self, *, fmt="text") -> str:
        """Render a human-readable summary of the optimized protocol plan."""
        lines = [
            f"Mixed-Protocol Plan (base={self.base_mode}, "
            f"objective={self.objective}, "
            f"improvement={self.improvement_ratio:.2f}x)",
            f"  Baseline : {self.objective}={self.baseline_metric:.3f}, "
            f"rounds={self.baseline_rounds}, "
            f"online={_fmt_bytes(self.baseline_online_bytes)}, "
            f"preproc={_fmt_bytes(self.baseline_preproc_l128)}, "
            f"max_err={self.baseline_max_err:.3e}",
            f"  Optimized: {self.objective}={self.optimized_metric:.3f}, "
            f"rounds={self.optimized_rounds}, "
            f"online={_fmt_bytes(self.optimized_online_bytes)}, "
            f"preproc={_fmt_bytes(self.optimized_preproc_l128)}, "
            f"max_err={self.optimized_max_err:.3e}",
        ]
        if self.assignments:
            headers = ["Module", "Assigned Mode", "Overrides"]
            rows = [
                [
                    path,
                    str(mode or self.base_mode),
                    json.dumps(ov) if ov else "-",
                ]
                for path, (mode, ov) in sorted(self.assignments.items())
            ]
            if fmt == "markdown":
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| --- | --- | --- |")
                for r in rows:
                    lines.append("| " + " | ".join(r) + " |")
            else:
                w0 = max(len(headers[0]), *(len(r[0]) for r in rows))
                w1 = max(len(headers[1]), *(len(r[1]) for r in rows))
                lines.append(
                    f"{headers[0]:<{w0}}  {headers[1]:<{w1}}  {headers[2]}"
                )
                lines.append("-" * (w0 + w1 + 24))
                for r in rows:
                    lines.append(f"{r[0]:<{w0}}  {r[1]:<{w1}}  {r[2]}")
        else:
            lines.append(
                "  (no layer changes beat baseline within error budget)"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize plan to JSON-safe dictionary."""
        return {
            "base_mode": self.base_mode,
            "objective": self.objective,
            "improvement_ratio": self.improvement_ratio,
            "baseline_metric": self.baseline_metric,
            "optimized_metric": self.optimized_metric,
            "baseline_rounds": self.baseline_rounds,
            "optimized_rounds": self.optimized_rounds,
            "baseline_online_bytes": self.baseline_online_bytes,
            "optimized_online_bytes": self.optimized_online_bytes,
            "baseline_preproc_l128": self.baseline_preproc_l128,
            "optimized_preproc_l128": self.optimized_preproc_l128,
            "baseline_max_err": self.baseline_max_err,
            "optimized_max_err": self.optimized_max_err,
            "baseline_rel_l2_err": self.baseline_rel_l2_err,
            "optimized_rel_l2_err": self.optimized_rel_l2_err,
            "assignments": {
                p: {"mode": m, "overrides": ov}
                for p, (m, ov) in self.assignments.items()
            },
            "evaluated_choices": [c.to_dict() for c in self.evaluated_choices],
            "applied": self.applied,
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _extract_objective(est, objective: str) -> float:
    val = getattr(est, objective, None)
    if val is None:
        raise ValueError(
            f"Objective {objective!r} is None on CostEstimate "
            "(pass network= / hardware= for latency objectives)"
        )
    return float(val)


def _clone_with_assignments(model, assignments: dict):
    m = copy.deepcopy(model)
    by_path = dict(m.named_modules())
    for path, (mode, ov) in assignments.items():
        if path in by_path:
            by_path[path].set_mode(mode, overrides=ov)
    return m


def optimize_protocols(
    model,
    sample_input,
    *,
    base_mode: str = "spline",
    candidate_modes=("poly", "sigma", "shaft"),
    candidate_overrides=None,
    target_types=None,
    target_paths=None,
    objective: str = "preproc_bytes_l128",
    max_abs_err: float | None = None,
    max_rel_l2_err: float | None = None,
    network="wan",
    hardware=None,
    world_size: int = 2,
    apply: bool = False,
    seed: int = 0,
) -> ProtocolPlan:
    """Automatically search per-layer `Module.set_mode` mixed-protocol plans.

    Profiles every target submodule across `candidate_modes` and
    `candidate_overrides` using zero-compute `estimate_cost()` for exact cost
    savings and `diff_plaintext()` for output accuracy sensitivity, then
    greedily builds a joint mixed-protocol assignment that minimizes
    `objective` while respecting `max_abs_err` and/or `max_rel_l2_err`.

    Args:
      model: Public `prix.nn.Module`.
      sample_input: Representative plaintext calibration input array.
      base_mode: Default preset for unassigned layers (default `"spline"`).
      candidate_modes: Candidate preset names to try per target layer.
      candidate_overrides: Optional list of override dicts to try per layer.
      target_types: Tuple of `Module` subclasses eligible for switching
        (defaults to nonlinear activations and normalization layers).
      target_paths: Optional explicit list of module paths from
        `model.named_modules()`.
      objective: CostEstimate metric to minimize (e.g. `"preproc_bytes_l128"`,
        `"online_bytes"`, `"rounds"`, `"est_comm_ms"`, `"est_total_ms"`).
      max_abs_err: Maximum allowed output `max_abs_err` vs `float64` plaintext.
      max_rel_l2_err: Maximum allowed output `rel_l2_err` vs `float64`.
      network: Network profile for `estimate_cost` (default `"wan"`).
      hardware: Optional hardware profile for `est_total_ms`.
      world_size: Number of computing parties (default 2).
      apply: If True, installs winning `set_mode()` assignments onto `model`.
      seed: Deterministic simulation seed.
    """
    t_types = (
        tuple(target_types)
        if target_types is not None
        else _DEFAULT_TARGET_TYPES
    )
    candidates = [(m, None) for m in candidate_modes if m != base_mode]
    for ov in candidate_overrides or ():
        candidates.append((base_mode, dict(ov)))

    # Identify eligible submodules.
    targets = []
    for path, mod in model.named_modules():
        if not path:
            continue
        if target_paths is not None:
            if path in target_paths:
                targets.append((path, type(mod).__name__))
        elif isinstance(mod, t_types):
            targets.append((path, type(mod).__name__))

    # 1. Measure baseline cost and baseline accuracy.
    base_est = estimate_cost(
        model,
        sample_input.shape,
        mode=base_mode,
        world_size=world_size,
        network=network,
        hardware=hardware,
    )
    base_metric = _extract_objective(base_est, objective)
    base_diff = diff_plaintext(
        lambda: copy.deepcopy(model),
        lambda: sample_input,
        mode=base_mode,
        world_size=world_size,
        seed=seed,
    )
    base_max_e = float(base_diff.output_diff.max_abs_err)
    base_l2_e = float(base_diff.output_diff.rel_l2_err)

    # Default error budget when omitted: up to 3x baseline (min 0.05).
    eff_max_abs = (
        float(max_abs_err)
        if max_abs_err is not None
        else (
            None if max_rel_l2_err is not None else max(0.05, 3.0 * base_max_e)
        )
    )

    # 2. Screen every (layer, candidate) symbolically first, then measure
    #    single-layer accuracy sensitivity only for cost-improving options.
    scored: list[tuple[float, LayerChoice]] = []
    evaluated: list[LayerChoice] = []

    for path, mtype in targets:
        best_for_layer = None
        for cand_mode, cand_ov in candidates:
            trial_model = _clone_with_assignments(
                model, {path: (cand_mode, cand_ov)}
            )
            try:
                est = estimate_cost(
                    trial_model,
                    sample_input.shape,
                    mode=base_mode,
                    world_size=world_size,
                    network=network,
                    hardware=hardware,
                )
            except Exception:  # noqa: BLE001
                continue
            metric = _extract_objective(est, objective)
            saving = base_metric - metric
            if saving <= 0:
                continue
            d_rep = diff_plaintext(
                lambda _m=trial_model: copy.deepcopy(_m),
                lambda: sample_input,
                mode=base_mode,
                world_size=world_size,
                seed=seed,
            )
            err_max = float(d_rep.output_diff.max_abs_err)
            err_l2 = float(d_rep.output_diff.rel_l2_err)
            choice = LayerChoice(
                path=path,
                module_type=mtype,
                mode=cand_mode,
                overrides=dict(cand_ov or {}),
                cost_saving=saving,
                single_layer_max_err=err_max,
                accepted=False,
            )
            evaluated.append(choice)
            if not (math.isfinite(err_max) and math.isfinite(err_l2)):
                continue
            if eff_max_abs is not None and err_max > eff_max_abs:
                continue
            if max_rel_l2_err is not None and err_l2 > float(max_rel_l2_err):
                continue
            err_delta = max(1e-6, err_max - base_max_e)
            efficiency = saving / err_delta
            if best_for_layer is None or efficiency > best_for_layer[0]:
                best_for_layer = (efficiency, choice)
        if best_for_layer is not None:
            scored.append(best_for_layer)

    # 3. Greedily assemble joint mixed-protocol plan, verifying joint error.
    scored.sort(key=lambda pair: pair[0], reverse=True)
    accepted_map: dict[str, tuple[str | None, dict | None]] = {}
    cur_est = base_est
    cur_max_e = base_max_e
    cur_l2_e = base_l2_e

    for _, choice in scored:
        trial_map = dict(accepted_map)
        trial_map[choice.path] = (choice.mode, choice.overrides or None)
        trial_model = _clone_with_assignments(model, trial_map)
        d_rep = diff_plaintext(
            lambda _m=trial_model: copy.deepcopy(_m),
            lambda: sample_input,
            mode=base_mode,
            world_size=world_size,
            seed=seed,
        )
        j_max = float(d_rep.output_diff.max_abs_err)
        j_l2 = float(d_rep.output_diff.rel_l2_err)
        if not (math.isfinite(j_max) and math.isfinite(j_l2)):
            continue
        if eff_max_abs is not None and j_max > eff_max_abs:
            continue
        if max_rel_l2_err is not None and j_l2 > float(max_rel_l2_err):
            continue
        j_est = estimate_cost(
            trial_model,
            sample_input.shape,
            mode=base_mode,
            world_size=world_size,
            network=network,
            hardware=hardware,
        )
        if _extract_objective(j_est, objective) < _extract_objective(
            cur_est, objective
        ):
            accepted_map = trial_map
            choice.accepted = True
            cur_est = j_est
            cur_max_e = j_max
            cur_l2_e = j_l2

    plan = ProtocolPlan(
        base_mode=base_mode,
        objective=objective,
        assignments=accepted_map,
        baseline_metric=base_metric,
        optimized_metric=_extract_objective(cur_est, objective),
        baseline_rounds=base_est.rounds,
        optimized_rounds=cur_est.rounds,
        baseline_online_bytes=base_est.online_bytes,
        optimized_online_bytes=cur_est.online_bytes,
        baseline_preproc_l128=base_est.preproc_bytes_l128,
        optimized_preproc_l128=cur_est.preproc_bytes_l128,
        baseline_max_err=base_max_e,
        optimized_max_err=cur_max_e,
        baseline_rel_l2_err=base_l2_e,
        optimized_rel_l2_err=cur_l2_e,
        evaluated_choices=evaluated,
        applied=bool(apply),
    )
    if apply:
        plan.apply(model)
    return plan

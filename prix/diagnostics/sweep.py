#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Library-level Pareto sweep and paper-artifact runner (`sweep`).

Composes PriX's zero-compute symbolic cost estimator (`estimate_cost`), fast
in-process numerical evaluation (`prix.simulate` + `compare_plaintext`), and
optional validated wall-clock runs (`prix.run`) to turn a model + candidate
protocol configurations into a Pareto frontier, CSV/JSON artifact, and
publication-ready LaTeX table.
"""

import copy
import csv
import dataclasses
import io
import json
import math
import time

import prix
from prix.diagnostics.breakdown import _fmt_bytes
from prix.diagnostics.cost_model import HardwareProfile
from prix.diagnostics.cost_model import estimate_cost
from prix.diagnostics.diff import diff_plaintext

_MAXIMIZE_METRICS = frozenset({"cos_sim"})


@dataclasses.dataclass
class SweepPoint:
    """Evaluated configuration in a `SweepReport`."""

    label: str
    mode: str
    overrides: dict
    world_size: int
    network: object = None
    hardware: object = None
    rounds: int = 0
    online_bytes: int = 0
    preproc_bytes_l128: float = 0.0
    matmul_flops: int = 0
    fss_prg_blocks: int = 0
    est_comm_ms: float | None = None
    est_compute_ms: float | None = None
    est_total_ms: float | None = None
    bottleneck: str | None = None
    max_abs_err: float | None = None
    mae: float | None = None
    rel_l2_err: float | None = None
    cos_sim: float | None = None
    range_violations: int | None = None
    wall_ms: float | None = None
    security_profile: dict | None = None
    pareto_optimal: bool = False

    def metric(self, name: str):
        """Return numeric metric `name` on this sweep point."""
        if not hasattr(self, name):
            raise KeyError(f"Unknown SweepPoint metric {name!r}")
        return getattr(self, name)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary."""
        d = dataclasses.asdict(self)
        if isinstance(self.hardware, HardwareProfile):
            d["hardware"] = self.hardware.to_dict()
        return d


def _is_finite_metric(val) -> bool:
    return val is not None and math.isfinite(float(val))


def _is_pareto_dominated(
    cand: SweepPoint, others: list[SweepPoint], x: str, y: str
) -> bool:
    cx = cand.metric(x)
    cy = cand.metric(y)
    if not (_is_finite_metric(cx) and _is_finite_metric(cy)):
        return True
    sx = -1.0 if x in _MAXIMIZE_METRICS else 1.0
    sy = -1.0 if y in _MAXIMIZE_METRICS else 1.0
    vx, vy = sx * float(cx), sy * float(cy)
    for o in others:
        if o is cand:
            continue
        ox, oy = o.metric(x), o.metric(y)
        if not (_is_finite_metric(ox) and _is_finite_metric(oy)):
            continue
        ovx, ovy = sx * float(ox), sy * float(oy)
        if ovx <= vx and ovy <= vy and (ovx < vx or ovy < vy):
            return True
    return False


class SweepReport:
    """Results and Pareto frontier from `prix.diagnostics.sweep(...)`."""

    def __init__(
        self,
        points: list[SweepPoint],
        *,
        pareto_x="est_comm_ms",
        pareto_y="max_abs_err",
        network=None,
        hardware=None,
    ):
        self.points = list(points)
        self.pareto_x = pareto_x
        self.pareto_y = pareto_y
        self.network = network
        self.hardware = hardware
        self._mark_pareto(pareto_x, pareto_y)

    def _mark_pareto(self, x: str, y: str):
        for p in self.points:
            p.pareto_optimal = (
                _is_finite_metric(p.metric(x))
                and _is_finite_metric(p.metric(y))
                and not _is_pareto_dominated(p, self.points, x, y)
            )

    def pareto_frontier(
        self, x: str | None = None, y: str | None = None
    ) -> list[SweepPoint]:
        """Return non-dominated `SweepPoint`s sorted by `x` ascending."""
        kx = x or self.pareto_x
        ky = y or self.pareto_y
        front = [
            p
            for p in self.points
            if _is_finite_metric(p.metric(kx))
            and _is_finite_metric(p.metric(ky))
            and not _is_pareto_dominated(p, self.points, kx, ky)
        ]
        front.sort(key=lambda p: float(p.metric(kx)))
        return front

    def best(
        self,
        metric: str = "est_comm_ms",
        *,
        max_abs_err: float | None = None,
        max_rel_l2_err: float | None = None,
    ) -> SweepPoint | None:
        """Return the best `SweepPoint` by `metric` satisfying error bounds."""
        cands = []
        for p in self.points:
            if not _is_finite_metric(p.metric(metric)):
                continue
            if max_abs_err is not None and (
                not _is_finite_metric(p.max_abs_err)
                or float(p.max_abs_err) > float(max_abs_err)
            ):
                continue
            if max_rel_l2_err is not None and (
                not _is_finite_metric(p.rel_l2_err)
                or float(p.rel_l2_err) > float(max_rel_l2_err)
            ):
                continue
            cands.append(p)
        if not cands:
            return None
        rev = metric in _MAXIMIZE_METRICS
        return sorted(
            cands, key=lambda p: float(p.metric(metric)), reverse=rev
        )[0]

    def summary(self, *, fmt="text", pareto_only=False) -> str:
        """Render a text or Markdown summary table of sweep points."""
        pts = (
            [p for p in self.points if p.pareto_optimal]
            if pareto_only
            else self.points
        )
        has_comm = any(p.est_comm_ms is not None for p in pts)
        has_comp = any(p.est_compute_ms is not None for p in pts)
        has_err = any(p.max_abs_err is not None for p in pts)
        has_wall = any(p.wall_ms is not None for p in pts)

        headers = ["Config", "Rounds", "Online (1P)", "Preproc (L128)"]
        if has_comm:
            headers.append("Comm (ms)")
        if has_comp:
            headers.append("Compute (ms)")
        if has_comm and has_comp:
            headers.append("Total (ms)")
        if has_err:
            headers.extend(["MaxAbsErr", "RelL2"])
        if has_wall:
            headers.append("Wall (ms)")
        headers.append("Pareto")

        rows = []
        for p in pts:
            r = [
                p.label,
                str(p.rounds),
                _fmt_bytes(p.online_bytes),
                _fmt_bytes(p.preproc_bytes_l128),
            ]
            if has_comm:
                r.append(
                    f"{p.est_comm_ms:.2f}" if p.est_comm_ms is not None else "-"
                )
            if has_comp:
                r.append(
                    f"{p.est_compute_ms:.2f}"
                    if p.est_compute_ms is not None
                    else "-"
                )
            if has_comm and has_comp:
                r.append(
                    f"{p.est_total_ms:.2f}"
                    if p.est_total_ms is not None
                    else "-"
                )
            if has_err:
                r.append(
                    f"{p.max_abs_err:.2e}" if p.max_abs_err is not None else "-"
                )
                r.append(
                    f"{p.rel_l2_err:.2e}" if p.rel_l2_err is not None else "-"
                )
            if has_wall:
                r.append(f"{p.wall_ms:.1f}" if p.wall_ms is not None else "-")
            r.append("*" if p.pareto_optimal else "")
            rows.append(r)

        if fmt == "markdown":
            lines = [
                "| " + " | ".join(headers) + " |",
                "| "
                + " | ".join(["---"] + ["---:"] * (len(headers) - 1))
                + " |",
            ]
            for r in rows:
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)
        widths = [
            max(len(headers[i]), *(len(r[i]) for r in rows))
            if rows
            else len(headers[i])
            for i in range(len(headers))
        ]

        def _row(r):
            return f"{r[0]:<{widths[0]}}  " + "  ".join(
                f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
            )

        sep = "-" * len(_row(headers))
        return "\n".join([_row(headers), sep, *(_row(r) for r in rows)])

    def to_latex(self, *, pareto_only=False, caption=None, label=None) -> str:
        """Render a publication-ready `booktabs` LaTeX sweep table."""
        pts = (
            [p for p in self.points if p.pareto_optimal]
            if pareto_only
            else self.points
        )
        has_comm = any(p.est_comm_ms is not None for p in pts)
        has_comp = any(p.est_compute_ms is not None for p in pts)
        has_err = any(p.max_abs_err is not None for p in pts)

        hdrs = ["Config", "Rounds", "Online (1P)", "Preproc (L128)"]
        if has_comm:
            hdrs.append("Comm (ms)")
        if has_comp:
            hdrs.append("Compute (ms)")
        if has_err:
            hdrs.extend(["MaxErr", "RelL2"])
        cols = "l" + "r" * (len(hdrs) - 1)

        def _esc(s):
            return str(s).replace("_", r"\_")

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\begin{{tabular}}{{{cols}}}",
            r"\toprule",
            " & ".join(hdrs) + r" \\",
            r"\midrule",
        ]
        for p in pts:
            nm = _esc(p.label)
            if p.pareto_optimal and not pareto_only:
                nm = f"\\textbf{{{nm}}}"
            row = [
                nm,
                str(p.rounds),
                _fmt_bytes(p.online_bytes),
                _fmt_bytes(p.preproc_bytes_l128),
            ]
            if has_comm:
                row.append(
                    f"{p.est_comm_ms:.2f}" if p.est_comm_ms is not None else "-"
                )
            if has_comp:
                row.append(
                    f"{p.est_compute_ms:.2f}"
                    if p.est_compute_ms is not None
                    else "-"
                )
            if has_err:
                row.append(
                    f"{p.max_abs_err:.2e}" if p.max_abs_err is not None else "-"
                )
                row.append(
                    f"{p.rel_l2_err:.2e}" if p.rel_l2_err is not None else "-"
                )
            lines.append(" & ".join(row) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def to_csv(self, path=None) -> str:
        """Export sweep results as CSV text (optionally writing to `path`)."""
        fields = [
            "label",
            "mode",
            "world_size",
            "rounds",
            "online_bytes",
            "preproc_bytes_l128",
            "matmul_flops",
            "fss_prg_blocks",
            "est_comm_ms",
            "est_compute_ms",
            "est_total_ms",
            "bottleneck",
            "max_abs_err",
            "mae",
            "rel_l2_err",
            "cos_sim",
            "range_violations",
            "wall_ms",
            "pareto_optimal",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for p in self.points:
            d = p.to_dict()
            writer.writerow({k: d.get(k) for k in fields})
        text = buf.getvalue()
        if path is not None:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        return text

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict of all sweep points and frontier."""
        return {
            "pareto_x": self.pareto_x,
            "pareto_y": self.pareto_y,
            "network": self.network,
            "hardware": (
                self.hardware.to_dict()
                if isinstance(self.hardware, HardwareProfile)
                else self.hardware
            ),
            "points": [p.to_dict() for p in self.points],
            "pareto_labels": [p.label for p in self.points if p.pareto_optimal],
        }

    def to_json(self, indent=2) -> str:
        """Serialize sweep report to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _normalize_sweep_configs(configs):
    out = []
    for idx, entry in enumerate(configs):
        if isinstance(entry, str):
            out.append({"label": entry, "mode": entry, "overrides": {}})
        elif isinstance(entry, dict):
            mode = entry["mode"]
            ov = dict(entry.get("overrides") or {})
            label = entry.get("label") or (
                f"{mode}"
                if not ov
                else f"{mode}["
                + ",".join(f"{k.split('.')[-1]}={v}" for k, v in ov.items())
                + "]"
            )
            out.append(
                {"label": str(label), "mode": str(mode), "overrides": ov}
            )
        else:
            raise TypeError(
                f"sweep config entry {idx} must be a preset string or dict, "
                f"got {type(entry).__name__}"
            )
    return out


def _real_time_worker(model, sample_input, repeats):
    import prix.communicator as comm

    priv_model = copy.deepcopy(model).make_private(src=0)
    x = prix.array(sample_input, src=0)
    # Warmup pass compiles XLA kernels and absorbs one-time setup.
    priv_model(x).reconstruct()
    comm.get().barrier()
    t0 = time.perf_counter()
    for _ in range(int(repeats)):
        priv_model(x).reconstruct()
    dt_ms = (time.perf_counter() - t0) * 1e3 / max(1, int(repeats))
    if comm.get().get_rank() == 0:
        return dt_ms, prix.security_profile()
    return None


def sweep(
    model,
    sample_input,
    configs,
    *,
    world_size=2,
    network="wan",
    hardware=None,
    measure_accuracy=True,
    audit_ranges=False,
    pareto_x=None,
    pareto_y=None,
    measure_real_time=False,
    real_time_pareto_only=True,
    real_time_repeats=3,
    reference_dtype="float64",
    seed=0,
) -> SweepReport:
    """Run a multi-stage Pareto sweep across protocol presets and overrides.

    Stage 1 (Analytical, ms): evaluates every configuration via zero-compute
    `estimate_cost(..., network=network, hardware=hardware)`.
    Stage 2 (Accuracy, s): if `measure_accuracy=True`, runs `compare_plaintext`
    under `prix.simulate(..., seed=seed)` to measure output error vs
    `reference_dtype` plaintext (and optionally range violations).
    Stage 3 (Optional validated wall-clock): if `measure_real_time=True`, runs
    real multi-process `prix.run()` on Pareto-optimal points (or all points)
    and records wall-clock latency + `security_profile()` provenance.

    Args:
      model: Public `prix.nn.Module`.
      sample_input: Plaintext input tensor (or shape tuple when
        `measure_accuracy=False` and `measure_real_time=False`).
      configs: Sequence of preset names (e.g. `["spline", "sigma", "curl"]`)
        or dicts `{"label": ..., "mode": ..., "overrides": {...}}`.
      world_size: Number of computing parties (default 2).
      network: Network profile for `estimate_cost` (default `"wan"`).
      hardware: Optional hardware profile (`"cpu"`, `"gpu"`, `"tpu"`, `"auto"`,
        or `HardwareProfile`) for compute+comm roofline latency.
      measure_accuracy: Whether to measure plaintext-vs-MPC fidelity via
        `prix.simulate()` (default True).
      audit_ranges: Whether to also count domain/truncation violations via
        `audit_model_ranges` (default False).
      pareto_x: X-axis metric for Pareto frontier (defaults to `"est_total_ms"`
        if `hardware` is given, `"est_comm_ms"` if `network` is given, else
        `"rounds"`).
      pareto_y: Y-axis metric for Pareto frontier (defaults to `"max_abs_err"`
        if `measure_accuracy=True`, else `"preproc_bytes_l128"`).
      measure_real_time: If True, time Pareto points with real `prix.run()`.
      real_time_pareto_only: When `measure_real_time=True`, only time
        Pareto-optimal points (default True).
      real_time_repeats: Timed forward-pass repeats for `measure_real_time`.
      reference_dtype: Plaintext reference dtype (`"float64"` or `"float32"`).
      seed: Deterministic seed for `prix.simulate()` accuracy runs.
    """
    entries = _normalize_sweep_configs(configs)
    input_shape = (
        tuple(sample_input)
        if isinstance(sample_input, (tuple, list))
        else tuple(sample_input.shape)
    )
    if pareto_x is None:
        if hardware is not None:
            pareto_x = "est_total_ms"
        elif network is not None:
            pareto_x = "est_comm_ms"
        else:
            pareto_x = "rounds"
    if pareto_y is None:
        pareto_y = "max_abs_err" if measure_accuracy else "preproc_bytes_l128"

    points: list[SweepPoint] = []
    resolved_hw = None
    for entry in entries:
        est = estimate_cost(
            model,
            input_shape,
            world_size=world_size,
            mode=entry["mode"],
            overrides=entry["overrides"] or None,
            network=network,
            hardware=hardware,
        )
        if resolved_hw is None and est.hardware is not None:
            resolved_hw = est.hardware
        pt = SweepPoint(
            label=entry["label"],
            mode=entry["mode"],
            overrides=entry["overrides"],
            world_size=int(world_size),
            network=network,
            hardware=est.hardware,
            rounds=est.rounds,
            online_bytes=est.online_bytes,
            preproc_bytes_l128=est.preproc_bytes_l128,
            matmul_flops=est.matmul_flops,
            fss_prg_blocks=est.fss_prg_blocks,
            est_comm_ms=est.est_comm_ms,
            est_compute_ms=est.est_compute_ms,
            est_total_ms=est.est_total_ms,
            bottleneck=est.bottleneck,
        )
        if measure_accuracy:
            if isinstance(sample_input, (tuple, list)):
                raise ValueError(
                    "sample_input must be a real tensor (not a shape tuple) "
                    "when measure_accuracy=True"
                )
            diff_rep = diff_plaintext(
                lambda _m=model: copy.deepcopy(_m),
                lambda _x=sample_input: _x,
                mode=entry["mode"],
                overrides=entry["overrides"] or None,
                world_size=world_size,
                reference_dtype=reference_dtype,
                seed=seed,
            )
            out_d = diff_rep.output_diff
            if out_d is not None:
                pt.max_abs_err = float(out_d.max_abs_err)
                pt.mae = float(out_d.mae)
                pt.rel_l2_err = float(out_d.rel_l2_err)
                pt.cos_sim = float(out_d.cos_sim)
        if audit_ranges:
            from prix.diagnostics.range_audit import audit_model_ranges

            audit_rep = audit_model_ranges(
                copy.deepcopy(model),
                sample_input,
                mode=entry["mode"],
                overrides=entry["overrides"] or None,
                world_size=world_size,
                seed=seed,
            )
            pt.range_violations = (
                audit_rep.total_domain_violations
                + audit_rep.total_trunc_failures
            )
        points.append(pt)

    report = SweepReport(
        points,
        pareto_x=pareto_x,
        pareto_y=pareto_y,
        network=network,
        hardware=resolved_hw,
    )

    if measure_real_time:
        targets = (
            [p for p in report.points if p.pareto_optimal]
            if real_time_pareto_only
            else report.points
        )
        if isinstance(network, (tuple, list)) and len(network) == 2:
            run_net = (float(network[0]) / 2.0, float(network[1]))
        elif isinstance(network, dict):
            lat = network.get("latency_ms")
            if lat is None and "rtt_ms" in network:
                lat = float(network["rtt_ms"]) / 2.0
            bw = network.get("bandwidth_mbps")
            run_net = (
                (float(lat or 0.0), float(bw))
                if bw is not None
                else (float(lat or 0.0), float("inf"))
            )
        elif network in ("lan", "wan"):
            run_net = network
        else:
            run_net = None
        for pt in targets:
            with prix.override_mode(pt.mode, overrides=pt.overrides or None):
                res = prix.run(
                    _real_time_worker,
                    model,
                    sample_input,
                    real_time_repeats,
                    world_size=world_size,
                    network=run_net,
                )
            if res is not None:
                pt.wall_ms, pt.security_profile = float(res[0]), res[1]

    return report

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Numerical health, range auditing (`audit_ranges`), and auto-calibration."""

import contextlib
import copy
import dataclasses
import json
import math

import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics import ringprobe


@dataclasses.dataclass
class RangeAuditReport:
    """Structured report of domain, truncation, and ring-width health."""

    ring_bits: tuple[int, ...]
    domain_sites: dict
    trunc_sites: dict
    ring_sites: dict
    first_trunc_failure: dict | None = None
    mode: str | None = None

    @property
    def total_domain_violations(self) -> int:
        """Total elements outside configured nonlinearity domains."""
        return sum(
            int(s.get("violations", 0)) for s in self.domain_sites.values()
        )

    @property
    def total_trunc_failures(self) -> int:
        """Total empirical truncation wrap-around failures in Z_{2^64}."""
        return sum(int(s.get("failures", 0)) for s in self.trunc_sites.values())

    @property
    def ok(self) -> bool:
        """True iff zero domain violations and zero 64-bit trunc failures."""
        return (
            self.total_domain_violations == 0 and self.total_trunc_failures == 0
        )

    def survives_ring(self, k: int) -> bool:
        """Return True if all observed values fit cleanly inside Z_{2^k}."""
        key = f"viol_k{int(k)}"
        for s in self.ring_sites.values():
            if int(s.get(key, 0)) > 0:
                return False
        for s in self.trunc_sites.values():
            if int(s.get(key, 0)) > 0:
                return False
        return True

    def failing_sites(self) -> list[str]:
        """Return names of sites with domain violations or trunc failures."""
        out = [
            f"domain:{tag}"
            for tag, s in sorted(self.domain_sites.items())
            if int(s.get("violations", 0)) > 0
        ]
        out.extend(
            f"trunc:{tag}"
            for tag, s in sorted(self.trunc_sites.items())
            if int(s.get("failures", 0)) > 0
        )
        return out

    def summary(self, *, fmt="text") -> str:
        """Render a human-readable text or Markdown audit summary."""
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"Range Audit ({status}) | "
            f"Domain violations: {self.total_domain_violations} | "
            f"Trunc failures (64b): {self.total_trunc_failures} | "
            "Ring survivability: "
            + ", ".join(
                f"k={k}:{'OK' if self.survives_ring(k) else 'WRAP'}"
                for k in self.ring_bits
            )
        ]
        if self.domain_sites:
            headers = [
                "Domain Site",
                "Calls",
                "Observed Range",
                "Allowed Domain",
                "Violations",
            ]
            rows = []
            for tag, s in sorted(self.domain_sites.items()):
                lo = "-inf" if s["lo"] is None else f"{s['lo']:g}"
                hi = "inf" if s["hi"] is None else f"{s['hi']:g}"
                rbr = "]" if (s.get("inclusive_hi") or s["hi"] is None) else ")"
                rows.append(
                    [
                        tag,
                        str(s["calls"]),
                        f"[{s['min_x']:.4g}, {s['max_x']:.4g}]",
                        f"[{lo}, {hi}{rbr}",
                        f"{s['violations']}/{s['n']}",
                    ]
                )
            lines.append(_format_table(headers, rows, fmt=fmt))
        if self.trunc_sites:
            headers = [
                "Trunc Site",
                "Calls",
                "Max |x| (log2)",
                "Failures",
                "Pred Fail",
            ]
            rows = []
            for tag, s in sorted(self.trunc_sites.items()):
                mx = s.get("max_abs_x", 0.0)
                mx_l2 = f"{math.log2(mx):.1f}" if mx > 0 else "-inf"
                rows.append(
                    [
                        tag,
                        str(s["calls"]),
                        mx_l2,
                        f"{s['failures']}/{s['n']}",
                        f"{s.get('pred_fail', 0.0):.2e}",
                    ]
                )
            lines.append(_format_table(headers, rows, fmt=fmt))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary of this audit report."""
        return {
            "mode": self.mode,
            "ok": self.ok,
            "ring_bits": list(self.ring_bits),
            "survives_ring": {
                str(k): self.survives_ring(k) for k in self.ring_bits
            },
            "total_domain_violations": self.total_domain_violations,
            "total_trunc_failures": self.total_trunc_failures,
            "domain_sites": copy.deepcopy(self.domain_sites),
            "trunc_sites": copy.deepcopy(self.trunc_sites),
            "ring_sites": copy.deepcopy(self.ring_sites),
            "first_trunc_failure": copy.deepcopy(self.first_trunc_failure),
        }

    def to_json(self, indent=2) -> str:
        """Serialize this audit report to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _format_table(headers, rows, *, fmt="text"):
    if fmt == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
        ]
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows))
        for i in range(len(headers))
    ]

    def _row(r):
        return f"{r[0]:<{widths[0]}}  " + "  ".join(
            f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
        )

    sep = "-" * len(_row(headers))
    return "\n".join([_row(headers), sep, *(_row(r) for r in rows)])


class _AuditHandle:
    """Context handle yielded by `audit_ranges()`; `.report` holds results."""

    def __init__(self):
        self.report: RangeAuditReport | None = None

    def summary(self, **kwargs) -> str:
        """Delegate to `self.report.summary(...)`."""
        return self.report.summary(**kwargs)

    def to_dict(self) -> dict:
        """Delegate to `self.report.to_dict()`."""
        return self.report.to_dict()


@contextlib.contextmanager
def audit_ranges(
    *,
    ring_bits=(32, 48, 64),
    on_violation="record",
    check_trunc=True,
    check_range=True,
):
    """Audit nonlinearity domains, truncation wrap-arounds, and ring widths.

    Thread-safe context manager that works inside both `prix.simulate()` and
    `prix.run()`. Because auditing opens secret values to inspect their
    magnitudes, `security_profile()["secure"]` is `False` while active and
    timings / round counts inside this block are not representative of normal
    execution.

    Usage inside a party function:

        with prix.diagnostics.audit_ranges() as audit:
            out = model(x)
        print(audit.summary())
    """
    handle = _AuditHandle()
    prev = ringprobe.push_thread_context(
        enabled=bool(check_trunc),
        range_enabled=bool(check_range),
        range_mode=on_violation,
        ring_bits=ring_bits,
    )
    try:
        yield handle
    finally:
        rb = ringprobe._cur_ring_bits()
        dom = ringprobe.range_stats()
        tr = ringprobe.trunc_outcomes()
        rs = ringprobe.stats()
        first = ringprobe.trunc_first_failure()
        ringprobe.pop_thread_context(prev)
        handle.report = RangeAuditReport(
            ring_bits=tuple(rb),
            domain_sites=dom,
            trunc_sites=tr,
            ring_sites=rs,
            first_trunc_failure=first,
        )


def audit_model_ranges(
    model,
    *inputs,
    mode="spline",
    overrides=None,
    ring_bits=(32, 48, 64),
    on_violation="record",
    world_size=2,
    seed=0,
):
    """Run `model(*inputs)` under `prix.simulate()` and return RangeAuditReport.

    Convenience wrapper that runs a plaintext `prix.nn.Module` privately in
    one call (without requiring a module-level worker function) and returns
    the rank-0 `RangeAuditReport`.
    """
    import prix

    def _worker():
        priv_model = copy.deepcopy(model).make_private(src=0)
        priv_inputs = [
            prix.array(x, src=0) if not isinstance(x, prix.Array) else x
            for x in inputs
        ]
        with audit_ranges(ring_bits=ring_bits, on_violation=on_violation) as a:
            priv_model(*priv_inputs)
        if comm.get().get_rank() == 0:
            a.report.mode = mode
            return a.report
        return None

    return prix.simulate(
        _worker,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        seed=seed,
    )


@dataclasses.dataclass
class CalibrationReport:
    """Result of `prix.diagnostics.calibrate(...)`."""

    mode: str | None
    norm_prescales: dict
    activation_ranges: dict
    recommended_overrides: dict
    precision_bits: int
    precision_sweep: list = dataclasses.field(default_factory=list)
    applied: bool = False

    def summary(self, *, fmt="text") -> str:
        """Render a human-readable calibration summary."""
        lines = [
            f"Calibration Report (mode={self.mode}, "
            f"precision_bits={self.precision_bits}, applied={self.applied})"
        ]
        if self.norm_prescales:
            headers = ["Norm Module", "Max |x|", "Prescale Bits"]
            rows = [
                [path, f"{mx:.4g}", str(bits)]
                for path, (mx, bits) in sorted(self.norm_prescales.items())
            ]
            lines.append(_format_table(headers, rows, fmt=fmt))
        if self.activation_ranges:
            headers = ["Activation", "Max |x|", "Gate Bound", "Status"]
            rows = [
                [
                    fn,
                    f"{mx:.4g}",
                    "unbounded" if bnd is None else f"{bnd:.4g}",
                    "OK" if ok else "WIDEN",
                ]
                for fn, (mx, bnd, ok) in sorted(self.activation_ranges.items())
            ]
            lines.append(_format_table(headers, rows, fmt=fmt))
        if self.precision_sweep:
            headers = [
                "precision_bits",
                "Max Abs Err",
                "Rel L2 Err",
                "Meets Target",
            ]
            rows = [
                [
                    str(r["precision_bits"]),
                    f"{r['max_abs_err']:.3e}",
                    f"{r['rel_l2_err']:.3e}",
                    "YES" if r["ok"] else "NO",
                ]
                for r in self.precision_sweep
            ]
            lines.append(_format_table(headers, rows, fmt=fmt))
        if self.recommended_overrides:
            lines.append(
                "Recommended overrides: "
                + json.dumps(self.recommended_overrides)
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary of calibration results."""
        return {
            "mode": self.mode,
            "precision_bits": int(self.precision_bits),
            "applied": bool(self.applied),
            "norm_prescales": {
                k: {"max_abs": float(mx), "prescale_bits": int(bits)}
                for k, (mx, bits) in self.norm_prescales.items()
            },
            "activation_ranges": {
                k: {
                    "max_abs": float(mx),
                    "bound": None if bnd is None else float(bnd),
                    "ok": bool(ok),
                }
                for k, (mx, bnd, ok) in self.activation_ranges.items()
            },
            "recommended_overrides": dict(self.recommended_overrides),
            "precision_sweep": list(self.precision_sweep),
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def calibrate(
    model,
    *inputs,
    mode=None,
    overrides=None,
    target_max_err=None,
    precision_candidates=(12, 14, 16, 18),
    margin_bits=1,
    apply=True,
    world_size=2,
    seed=0,
):
    """Auto-calibrate norm prescales, activation gate domains, and precision.

    Runs plaintext calibration passes on `model(*inputs)` to:
      1. Set (or recommend) per-layer `prescale_bits` on every `LayerNorm` /
         `RMSNorm` via `prix.nn.calibrate_norm_prescale`.
      2. Measure every activation's `max |x|` and compute any required
         `functions.<fn>.spline_input_bits` or `dmpf_input_bits` widening so
         values stay inside gate domains with `margin_bits` of headroom.
      3. When `target_max_err` is specified, evaluate `precision_candidates`
         via `prix.simulate()` + `compare_plaintext()` and pick the smallest
         `precision_bits` meeting `target_max_err`.

    Args:
      model: Public `prix.nn.Module` (before `.make_private()`).
      *inputs: Representative plaintext calibration inputs.
      mode: Target MPC preset (default: active config / `"spline"`).
      overrides: Optional base config overrides dict.
      target_max_err: Optional max absolute output error budget; triggers
        automated `encoder.precision_bits` selection when set.
      precision_candidates: Sorted candidate `precision_bits` values to probe
        when `target_max_err` is provided.
      margin_bits: Extra headroom bits for activation gate bounds (default 1).
      apply: If True (default), writes calibrated `prescale_bits` directly onto
        `model`'s norm modules; if False, calibrates a copy and only reports.
      world_size: Number of parties for optional precision sweep (default 2).
      seed: Deterministic simulation seed for optional precision sweep.

    Returns:
      `CalibrationReport` with `.norm_prescales`, `.activation_ranges`,
      `.recommended_overrides`, and `.precision_bits`.
    """
    import prix
    from prix.nn.activations import _ACT_NODES
    from prix.nn.activations import calibrate_activation_range
    from prix.nn.norm import calibrate_norm_prescale

    target_model = model if apply else copy.deepcopy(model)
    eff_mode = mode if mode is not None else cfg.DEFAULT_MODE
    rec_overrides = dict(overrides or {})

    with prix.override_mode(eff_mode, overrides=overrides):
        f_default = int(cfg.encoder.precision_bits)
        norm_rep = calibrate_norm_prescale(
            target_model, *inputs, precision_bits=f_default
        )
        act_rep = calibrate_activation_range(
            target_model,
            *inputs,
            precision_bits=f_default,
            margin_bits=margin_bits,
            strict=False,
        )
        # Compute required gate-domain widening overrides for any failing act.
        for fn_name, (mx, bound, ok) in act_rep.items():
            if ok or bound is None or mx <= 0:
                continue
            sec = _ACT_NODES[fn_name]
            fcfg = getattr(cfg.functions, sec)
            needed_int_bits = max(
                1, math.ceil(math.log2(mx)) + int(margin_bits) + 1
            )
            if fcfg.method == "spline":
                needed_in = needed_int_bits
                key = f"functions.{sec}.spline_input_bits"
                cur = max(
                    int(getattr(fcfg, "spline_input_bits", 0) or 0),
                    int(rec_overrides.get(key, 0) or 0),
                )
                if needed_in > cur:
                    rec_overrides[key] = int(needed_in)
            elif fcfg.method == "fusefss":
                needed_in = needed_int_bits
                key = f"functions.{sec}.dmpf_input_bits"
                cur = max(
                    int(getattr(fcfg, "dmpf_input_bits", 0) or 0),
                    int(rec_overrides.get(key, 0) or 0),
                )
                if needed_in > cur:
                    rec_overrides[key] = int(needed_in)

    chosen_f = int(rec_overrides.get("encoder.precision_bits", f_default))
    sweep_rows = []
    if target_max_err is not None:
        from prix.diagnostics.diff import diff_plaintext

        sorted_cands = sorted(int(c) for c in precision_candidates)
        chosen_f = sorted_cands[-1]
        matched = False
        for f_cand in sorted_cands:
            cand_ov = dict(rec_overrides)
            cand_ov["encoder.precision_bits"] = f_cand
            cand_model = copy.deepcopy(target_model)
            with prix.override_mode(eff_mode, overrides=cand_ov):
                calibrate_norm_prescale(
                    cand_model, *inputs, precision_bits=f_cand
                )
            inp_payload = inputs[0] if len(inputs) == 1 else tuple(inputs)
            rep = diff_plaintext(
                lambda _m=cand_model: copy.deepcopy(_m),
                lambda _x=inp_payload: _x,
                mode=eff_mode,
                overrides=cand_ov,
                world_size=world_size,
                seed=seed,
            )
            err_max = float(rep.output_diff.max_abs_err)
            err_l2 = float(rep.output_diff.rel_l2_err)
            meets = math.isfinite(err_max) and err_max <= float(target_max_err)
            sweep_rows.append(
                {
                    "precision_bits": f_cand,
                    "max_abs_err": err_max,
                    "rel_l2_err": err_l2,
                    "ok": meets,
                }
            )
            if meets:
                chosen_f = f_cand
                matched = True
                break
        rec_overrides["encoder.precision_bits"] = chosen_f
        if apply and (matched or chosen_f != f_default):
            with prix.override_mode(eff_mode, overrides=rec_overrides):
                norm_rep = calibrate_norm_prescale(
                    target_model, *inputs, precision_bits=chosen_f
                )

    return CalibrationReport(
        mode=eff_mode,
        norm_prescales=norm_rep,
        activation_ranges=act_rep,
        recommended_overrides=rec_overrides,
        precision_bits=chosen_f,
        precision_sweep=sweep_rows,
        applied=bool(apply),
    )

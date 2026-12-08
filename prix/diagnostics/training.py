#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private training cost estimation and gradient divergence diagnostics."""

import copy
import dataclasses
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.config import cfg
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import reset_weight_registry
from prix.diagnostics.breakdown import CostBreakdown
from prix.diagnostics.breakdown import _fmt_bytes
from prix.diagnostics.breakdown import breakdown
from prix.diagnostics.breakdown import cost_scope
from prix.diagnostics.cost_model import _SYM_TLS
from prix.diagnostics.cost_model import HardwareProfile
from prix.diagnostics.cost_model import _get_compute_stats
from prix.diagnostics.cost_model import _reset_compute_stats
from prix.diagnostics.cost_model import _resolve_hardware
from prix.diagnostics.cost_model import _resolve_network
from prix.diagnostics.cost_model import _symbolic_copy_module
from prix.diagnostics.cost_model import _SymbolicComm
from prix.diagnostics.cost_model import _SymbolicDealer
from prix.diagnostics.cost_model import meta_array


def _phase_metrics(bd: CostBreakdown, scope_name: str) -> dict:
    for node in bd.by_op(inclusive=True):
        if node.name == scope_name:
            return {
                "rounds": int(node.rounds),
                "online_bytes": int(node.online_bytes),
                "preproc_bytes_l128": float(node.preproc_bytes_l128),
            }
    return {"rounds": 0, "online_bytes": 0, "preproc_bytes_l128": 0.0}


class TrainingCostEstimate:
    """Symbolic cost breakdown for one private training step (fwd/bwd/opt)."""

    def __init__(
        self,
        mode,
        world_size,
        cost_breakdown: CostBreakdown,
        *,
        optimizer="sgd",
        trainable_params=0,
        frozen_params=0,
        network=None,
        est_comm_ms=None,
        hardware=None,
        est_compute_ms=None,
        matmul_flops=0,
        fss_prg_blocks=0,
        elem_ops=0,
    ):
        self.mode = mode
        self.world_size = int(world_size)
        self.breakdown = cost_breakdown
        self.optimizer = optimizer
        self.trainable_params = int(trainable_params)
        self.frozen_params = int(frozen_params)
        self.network = network
        self.est_comm_ms = est_comm_ms
        self.hardware = hardware
        self.est_compute_ms = est_compute_ms
        self.matmul_flops = int(matmul_flops)
        self.fss_prg_blocks = int(fss_prg_blocks)
        self.elem_ops = int(elem_ops)
        self.forward = _phase_metrics(cost_breakdown, "train.forward")
        self.backward = _phase_metrics(cost_breakdown, "train.backward")
        self.opt = _phase_metrics(cost_breakdown, "train.optimizer")

    @property
    def rounds(self) -> int:
        """Total online rounds for the full training step."""
        return int(self.breakdown.total.rounds)

    @property
    def online_bytes(self) -> int:
        """Total online bytes (1P) for the full training step."""
        return int(self.breakdown.total.online_bytes)

    @property
    def preproc_bytes_l128(self) -> float:
        """Total preprocessing key bytes (L128) for the full training step."""
        return float(self.breakdown.total.preproc_bytes_l128)

    @property
    def est_total_ms(self) -> float | None:
        """Estimated total step latency (`est_comm_ms + est_compute_ms`)."""
        if self.est_comm_ms is None and self.est_compute_ms is None:
            return None
        return float(self.est_comm_ms or 0.0) + float(
            self.est_compute_ms or 0.0
        )

    @property
    def backward_to_forward_bytes(self) -> float:
        """Ratio of backward online bytes to forward online bytes."""
        f = self.forward["online_bytes"]
        return (self.backward["online_bytes"] / f) if f > 0 else 0.0

    def summary(self, *, fmt="text") -> str:
        """Render a per-phase (forward / backward / optimizer) summary table."""
        headers = ["Phase", "Rounds", "Online (1P)", "Preproc (L128)"]
        phases = [
            ("forward", self.forward),
            ("backward", self.backward),
            (f"optimizer ({self.optimizer or 'none'})", self.opt),
            (
                "TOTAL",
                {
                    "rounds": self.rounds,
                    "online_bytes": self.online_bytes,
                    "preproc_bytes_l128": self.preproc_bytes_l128,
                },
            ),
        ]
        rows = [
            [
                name,
                str(m["rounds"]),
                _fmt_bytes(m["online_bytes"]),
                _fmt_bytes(m["preproc_bytes_l128"]),
            ]
            for name, m in phases
        ]
        hdr = (
            f"Training Step ({self.mode}, N={self.world_size}, "
            f"trainable={self.trainable_params:,}, "
            f"frozen={self.frozen_params:,})"
        )
        if self.est_comm_ms is not None:
            hdr += f" | Comm: {self.est_comm_ms:.2f} ms"
        if self.est_compute_ms is not None:
            hdr += f" | Compute: {self.est_compute_ms:.2f} ms"
        if self.est_comm_ms is not None and self.est_compute_ms is not None:
            hdr += f" | Total: {self.est_total_ms:.2f} ms"
        if fmt == "markdown":
            lines = [
                hdr,
                "| " + " | ".join(headers) + " |",
                "| --- | ---: | ---: | ---: |",
            ]
            for r in rows:
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)
        widths = [
            max([len(headers[i]), *(len(r[i]) for r in rows)])
            for i in range(len(headers))
        ]

        def _row(r):
            return f"{r[0]:<{widths[0]}}  " + "  ".join(
                f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
            )

        sep = "-" * len(_row(headers))
        lines = [hdr, _row(headers), sep]
        for idx, r in enumerate(rows):
            if idx == len(rows) - 1:
                lines.append(sep)
            lines.append(_row(r))
        return "\n".join(lines)

    def to_latex(self, *, caption=None, label=None) -> str:
        """Render a `booktabs` LaTeX phase table."""
        phases = [
            ("Forward", self.forward),
            ("Backward", self.backward),
            (f"Optimizer ({self.optimizer or 'none'})", self.opt),
        ]
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\begin{tabular}{lrrr}",
            r"\toprule",
            r"Phase & Rounds & Online (1P) & Preproc (L128) \\",
            r"\midrule",
        ]
        for name, m in phases:
            nm = name.replace("_", r"\_")
            lines.append(
                f"{nm} & {m['rounds']} & {_fmt_bytes(m['online_bytes'])} & "
                f"{_fmt_bytes(m['preproc_bytes_l128'])} \\\\"
            )
        lines.extend(
            [
                r"\midrule",
                f"\\textbf{{Total}} & {self.rounds} & "
                f"{_fmt_bytes(self.online_bytes)} & "
                f"{_fmt_bytes(self.preproc_bytes_l128)} \\\\",
                r"\bottomrule",
                r"\end{tabular}",
            ]
        )
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize estimate to a JSON-safe dict."""
        hw_val = (
            self.hardware.to_dict()
            if isinstance(self.hardware, HardwareProfile)
            else self.hardware
        )
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "optimizer": self.optimizer,
            "trainable_params": self.trainable_params,
            "frozen_params": self.frozen_params,
            "rounds": self.rounds,
            "online_bytes": self.online_bytes,
            "preproc_bytes_l128": self.preproc_bytes_l128,
            "forward": dict(self.forward),
            "backward": dict(self.backward),
            "optimizer_step": dict(self.opt),
            "backward_to_forward_bytes": self.backward_to_forward_bytes,
            "matmul_flops": self.matmul_flops,
            "fss_prg_blocks": self.fss_prg_blocks,
            "elem_ops": self.elem_ops,
            "network": self.network,
            "est_comm_ms": self.est_comm_ms,
            "hardware": hw_val,
            "est_compute_ms": self.est_compute_ms,
            "est_total_ms": self.est_total_ms,
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class MultiModeTrainingCostReport:
    """Side-by-side training cost comparison across multiple modes."""

    def __init__(
        self, estimates: dict, *, world_size=2, network=None, hardware=None
    ):
        self.estimates = dict(estimates)
        self.world_size = int(world_size)
        self.network = network
        self.hardware = hardware

    def __getitem__(self, mode):
        return self.estimates[mode]

    def summary(self, *, fmt="text") -> str:
        """Render a side-by-side training step comparison table."""
        has_comm = any(
            e.est_comm_ms is not None for e in self.estimates.values()
        )
        has_comp = any(
            e.est_compute_ms is not None for e in self.estimates.values()
        )
        headers = [
            "Mode",
            "Fwd R",
            "Bwd R",
            "Opt R",
            "Total R",
            "Online (1P)",
            "Preproc (L128)",
        ]
        if has_comm:
            headers.append("Comm (ms)")
        if has_comp:
            headers.append("Compute (ms)")
        if has_comm and has_comp:
            headers.append("Total (ms)")
        rows = []
        for m, e in self.estimates.items():
            r = [
                str(m),
                str(e.forward["rounds"]),
                str(e.backward["rounds"]),
                str(e.opt["rounds"]),
                str(e.rounds),
                _fmt_bytes(e.online_bytes),
                _fmt_bytes(e.preproc_bytes_l128),
            ]
            if has_comm:
                r.append(
                    "-" if e.est_comm_ms is None else f"{e.est_comm_ms:.2f}"
                )
            if has_comp:
                r.append(
                    "-"
                    if e.est_compute_ms is None
                    else f"{e.est_compute_ms:.2f}"
                )
            if has_comm and has_comp:
                r.append(
                    "-" if e.est_total_ms is None else f"{e.est_total_ms:.2f}"
                )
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
            max([len(headers[i]), *(len(r[i]) for r in rows)])
            for i in range(len(headers))
        ]

        def _row(r):
            return f"{r[0]:<{widths[0]}}  " + "  ".join(
                f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
            )

        sep = "-" * len(_row(headers))
        return "\n".join([_row(headers), sep, *(_row(r) for r in rows)])

    def to_dict(self) -> dict:
        """Serialize to JSON-safe dict."""
        hw_val = (
            self.hardware.to_dict()
            if isinstance(self.hardware, HardwareProfile)
            else self.hardware
        )
        return {
            "world_size": self.world_size,
            "network": self.network,
            "hardware": hw_val,
            "modes": {m: e.to_dict() for m, e in self.estimates.items()},
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _run_single_training_symbolic(
    model,
    input_specs,
    *,
    loss_fn,
    optimizer,
    optimizer_kwargs,
    world_size,
    mode,
    overrides,
    network,
    hardware,
    steady_state,
    respect_requires_grad,
):
    import prix.communicator as comm
    import prix.dealer as _dealer

    saved_cfg = copy.deepcopy(cfg.config)
    sym_comm = _SymbolicComm(world_size=world_size, rank=0)
    sym_dealer = _SymbolicDealer(world_size=world_size)

    old_comm_get = comm.get
    old_comm_init = comm.is_initialized
    old_sym_dealer = getattr(_dealer._SYMBOLIC_DEALER_TLS, "instance", None)
    prev_sym = getattr(_SYM_TLS, "active", False)
    saved_wreg = (
        dict(_dealer.base._WREG.reg)
        if hasattr(_dealer.base._WREG, "reg")
        else None
    )
    saved_preproc = dict(_dealer.base._PREPROC_STATS)

    try:
        if mode is not None:
            cfg.load_config(mode)
        if overrides:
            prix._apply_overrides(overrides)
        prix._check_insecure_settings()
        prix._check_fss_world_size(world_size)

        comm.get = lambda: sym_comm
        comm.is_initialized = lambda: True
        _dealer._SYMBOLIC_DEALER_TLS.instance = sym_dealer

        reset_preproc_stats()
        reset_weight_registry()
        _reset_compute_stats()
        _SYM_TLS.active = True

        w_src = 1 if cfg.mpc.get("he_linear", False) else 0
        sym_model = _symbolic_copy_module(model, src=w_src)
        # Preserve frozen vs trainable flags if requested (e.g., LoRA).
        orig_req = {}
        for path, mod in model.named_modules():
            for pname, p in mod.named_parameters(recurse=False):
                key = f"{path}.{pname}" if path else pname
                orig_req[key] = bool(
                    mod._requires_grad.get(
                        pname, getattr(p, "requires_grad", True)
                    )
                )

        trainable_list = []
        n_train = 0
        n_frozen = 0
        for path, mod in sym_model.named_modules():
            mod.training = True
            for pname, p in mod.named_parameters(recurse=False):
                key = f"{path}.{pname}" if path else pname
                req = orig_req.get(key, True) if respect_requires_grad else True
                mod._requires_grad[pname] = req
                p.requires_grad = req
                if req:
                    trainable_list.append(p)
                    n_train += int(p.nelement())
                    if steady_state:
                        # Steady-state updated weights use Beaver triples.
                        p._is_parameter = False
                        p._plain_encoded = None
                        p._wview = None
                else:
                    n_frozen += int(p.nelement())

        sym_inputs = []
        for spec in input_specs:
            if isinstance(spec, prix.Array):
                sym_inputs.append(
                    meta_array(
                        spec.shape,
                        precision=spec.precision,
                        ptype=spec.ptype,
                    )
                )
            elif hasattr(spec, "shape"):
                sym_inputs.append(meta_array(spec.shape))
            elif isinstance(spec, (tuple, list)):
                sym_inputs.append(meta_array(tuple(spec)))
            else:
                sym_inputs.append(spec)

        opt_obj = None
        opt_name = (
            str(optimizer).strip().lower() if optimizer is not None else None
        )
        opt_kw = dict(optimizer_kwargs or {})
        if opt_name == "sgd" and trainable_list:
            opt_kw.setdefault("lr", 0.01)
            opt_obj = prix.optim.SGD(trainable_list, **opt_kw)
        elif opt_name == "adam" and trainable_list:
            opt_kw.setdefault("lr", 1e-3)
            opt_obj = prix.optim.Adam(trainable_list, **opt_kw)
        elif opt_name not in (None, "none", "sgd", "adam"):
            raise ValueError(
                f"optimizer must be 'sgd', 'adam', or None; got {optimizer!r}"
            )

        eff_loss_fn = (
            loss_fn if loss_fn is not None else (lambda y: y.square().mean())
        )

        with breakdown(root=sym_model, comm_override=sym_comm) as bd:
            with prix.enable_grad():
                with cost_scope("train.forward"):
                    out = sym_model(*sym_inputs)
                    loss = eff_loss_fn(out)
                with cost_scope("train.backward"):
                    loss.backward()
            if opt_obj is not None:
                with cost_scope("train.optimizer"):
                    opt_obj.step()

        net_cfg = _resolve_network(network)
        est_comm_ms = None
        if net_cfg is not None:
            rtt_ms, bw_mbps = net_cfg
            tx_ms = (
                (bd.result.total.online_bytes * 8.0) / (bw_mbps * 1e3)
                if math.isfinite(bw_mbps) and bw_mbps > 0
                else 0.0
            )
            est_comm_ms = bd.result.total.rounds * rtt_ms + tx_ms

        comp = _get_compute_stats()
        hw_prof = _resolve_hardware(hardware)
        est_compute_ms = (
            hw_prof.estimate_ms(
                matmul_flops=comp["matmul_flops"],
                fss_prg_blocks=comp["fss_prg_blocks"],
                elem_ops=comp["elem_ops"],
            )
            if hw_prof is not None
            else None
        )

        return TrainingCostEstimate(
            mode=mode or "active",
            world_size=world_size,
            cost_breakdown=bd.result,
            optimizer=opt_name,
            trainable_params=n_train,
            frozen_params=n_frozen,
            network=network,
            est_comm_ms=est_comm_ms,
            hardware=hw_prof,
            est_compute_ms=est_compute_ms,
            matmul_flops=comp["matmul_flops"],
            fss_prg_blocks=comp["fss_prg_blocks"],
            elem_ops=comp["elem_ops"],
        )
    finally:
        _SYM_TLS.active = prev_sym
        comm.get = old_comm_get
        comm.is_initialized = old_comm_init
        _dealer._SYMBOLIC_DEALER_TLS.instance = old_sym_dealer
        if saved_wreg is None:
            reset_weight_registry()
        else:
            _dealer.base._WREG.reg = saved_wreg
        _dealer.base._PREPROC_STATS.update(saved_preproc)
        cfg.set_config(saved_cfg)


def estimate_training_cost(
    model,
    *input_specs,
    loss_fn=None,
    optimizer="sgd",
    optimizer_kwargs=None,
    world_size=2,
    mode=None,
    modes=None,
    overrides=None,
    network=None,
    hardware=None,
    steady_state=True,
    respect_requires_grad=False,
):
    """Estimate exact symbolic forward + backward + optimizer step costs.

    Runs on 0-byte `_MetaShare`s so even large Transformers or LoRA adapters
    finish in milliseconds and report separate forward, backward, and optimizer
    rounds, online bytes, preprocessing key bytes, and roofline latency.

    Args:
      model: Public `prix.nn.Module`.
      *input_specs: Input shape tuples (e.g. `(4, 128, 768)`).
      loss_fn: Callable `loss_fn(model_output) -> scalar Array`. Defaults to
        mean-squared output `lambda y: y.square().mean()`.
      optimizer: `"sgd"` (default), `"adam"`, or `None` (forward+backward only).
      optimizer_kwargs: Optional dict forwarded to `SGD` / `Adam`.
      world_size: Number of MPC parties (default 2).
      mode: Single preset name.
      modes: Optional sequence of preset names returning
        `MultiModeTrainingCostReport`.
      overrides: Optional config overrides dict.
      network: Optional network profile (`"lan"`, `"wan"`, `(rtt_ms, bw_mbps)`).
      hardware: Optional hardware profile (`"cpu"`, `"gpu"`, `"tpu"`, `"auto"`,
        or `HardwareProfile`).
      steady_state: If True (default), treats trainable parameters as updated
        dynamic weights (general Beaver triples), while frozen parameters keep
        masked-weight preprocessing.
      respect_requires_grad: If True, only differentiates parameters marked
        trainable on `model` (e.g., LoRA adapters).
    """
    resolved_hw = _resolve_hardware(hardware)
    if modes is not None:
        if mode is not None:
            raise ValueError("Pass either `mode=` or `modes=`, not both")
        out = {
            m: _run_single_training_symbolic(
                model,
                input_specs,
                loss_fn=loss_fn,
                optimizer=optimizer,
                optimizer_kwargs=optimizer_kwargs,
                world_size=world_size,
                mode=m,
                overrides=overrides,
                network=network,
                hardware=resolved_hw,
                steady_state=steady_state,
                respect_requires_grad=respect_requires_grad,
            )
            for m in modes
        }
        return MultiModeTrainingCostReport(
            out, world_size=world_size, network=network, hardware=resolved_hw
        )
    return _run_single_training_symbolic(
        model,
        input_specs,
        loss_fn=loss_fn,
        optimizer=optimizer,
        optimizer_kwargs=optimizer_kwargs,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        network=network,
        hardware=resolved_hw,
        steady_state=steady_state,
        respect_requires_grad=respect_requires_grad,
    )


@dataclasses.dataclass
class GradDiff:
    """Numerical divergence metrics for one parameter's gradient."""

    name: str
    shape: tuple[int, ...]
    mae: float
    rmse: float
    max_abs_err: float
    rel_l2_err: float
    cos_sim: float
    plain_norm: float
    mpc_norm: float
    mpc_zero_frac: float

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict."""
        d = dataclasses.asdict(self)
        d["shape"] = list(self.shape)
        return d


class GradientDiffReport:
    """Parameter-by-parameter plaintext vs. MPC gradient comparison report."""

    def __init__(
        self,
        grads: list[GradDiff],
        *,
        plain_loss: float,
        mpc_loss: float,
        mode=None,
        world_size=2,
        reference_dtype="float64",
    ):
        self.grads = list(grads)
        self.plain_loss = float(plain_loss)
        self.mpc_loss = float(mpc_loss)
        self.mode = mode
        self.world_size = int(world_size)
        self.reference_dtype = str(reference_dtype)

    def __len__(self) -> int:
        return len(self.grads)

    def __getitem__(self, key):
        if isinstance(key, str):
            for g in self.grads:
                if g.name == key:
                    return g
            raise KeyError(key)
        return self.grads[key]

    @property
    def max_grad_err(self) -> float:
        """Largest `max_abs_err` across all parameter gradients."""
        return max(g.max_abs_err for g in self.grads) if self.grads else 0.0

    def first_divergence(
        self,
        *,
        max_abs: float | None = None,
        rel_l2: float | None = None,
        min_cos: float | None = None,
    ) -> GradDiff | None:
        """Return the first parameter gradient exceeding any threshold."""
        if max_abs is None and rel_l2 is None and min_cos is None:
            max_abs = 0.1
        for g in self.grads:
            if max_abs is not None and (
                math.isnan(g.max_abs_err) or g.max_abs_err > max_abs
            ):
                return g
            if rel_l2 is not None and (
                math.isnan(g.rel_l2_err) or g.rel_l2_err > rel_l2
            ):
                return g
            if min_cos is not None and (
                math.isnan(g.cos_sim) or g.cos_sim < min_cos
            ):
                return g
        return None

    def summary(self, *, fmt="text") -> str:
        """Render a text or Markdown table of parameter gradient errors."""
        headers = [
            "Parameter",
            "Shape",
            "MaxAbsErr",
            "RelL2",
            "CosSim",
            "PlainNorm",
            "MPCNorm",
            "Zero%",
        ]
        rows = [
            [
                g.name,
                "x".join(str(d) for d in g.shape),
                f"{g.max_abs_err:.3e}",
                f"{g.rel_l2_err:.3e}",
                f"{g.cos_sim:.5f}",
                f"{g.plain_norm:.3e}",
                f"{g.mpc_norm:.3e}",
                f"{100.0 * g.mpc_zero_frac:.1f}%",
            ]
            for g in self.grads
        ]
        hdr = (
            f"Gradient Diff (mode={self.mode}, ref={self.reference_dtype}) | "
            f"Plain loss: {self.plain_loss:.5f} | MPC loss: {self.mpc_loss:.5f}"
        )
        if fmt == "markdown":
            lines = [
                hdr,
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
        return "\n".join([hdr, _row(headers), sep, *(_row(r) for r in rows)])

    def to_dict(self) -> dict:
        """Serialize report to a JSON-safe dictionary."""
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "reference_dtype": self.reference_dtype,
            "plain_loss": self.plain_loss,
            "mpc_loss": self.mpc_loss,
            "max_grad_err": self.max_grad_err,
            "grads": [g.to_dict() for g in self.grads],
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _compute_grad_diff(name, plain_g, mpc_g) -> GradDiff:
    p = np.asarray(plain_g, dtype=np.float64).ravel()
    m = np.asarray(mpc_g, dtype=np.float64).ravel()
    diff = m - p
    mae = float(np.mean(np.abs(diff))) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    p_norm = float(np.linalg.norm(p))
    m_norm = float(np.linalg.norm(m))
    rel_l2 = (
        float(np.linalg.norm(diff)) / p_norm
        if p_norm > 1e-12
        else float(np.linalg.norm(diff))
    )
    if p_norm > 1e-12 and m_norm > 1e-12:
        cos_sim = float(np.dot(p, m) / (p_norm * m_norm))
    elif p_norm <= 1e-12 and m_norm <= 1e-12:
        cos_sim = 1.0
    else:
        cos_sim = 0.0
    zero_frac = float(np.mean(m == 0.0)) if m.size else 0.0
    return GradDiff(
        name=name,
        shape=tuple(np.shape(plain_g)),
        mae=mae,
        rmse=rmse,
        max_abs_err=max_abs,
        rel_l2_err=rel_l2,
        cos_sim=cos_sim,
        plain_norm=p_norm,
        mpc_norm=m_norm,
        mpc_zero_frac=zero_frac,
    )


def diff_gradients(
    model_fn,
    input_fn,
    loss_fn=None,
    *,
    mode=None,
    world_size=2,
    overrides=None,
    reference_dtype="float64",
    seed=0,
    dealer=None,
) -> GradientDiffReport:
    """Compare private MPC gradients against `float64` (or `float32`) JAX grad.

    Args:
      model_fn: Zero-arg deterministic factory returning a plaintext `Module`.
      input_fn: Zero-arg factory returning plaintext input array (or tuple).
      loss_fn: Differentiable loss `loss_fn(output)` working on both JAX arrays
        and `prix.Array` (defaults to `lambda y: (y * y).mean()`).
      mode: PriX preset name.
      world_size: Number of simulated MPC parties (default 2).
      overrides: Optional config overrides dict.
      reference_dtype: `"float64"` (default) or `"float32"`.
      seed: Deterministic simulation seed.
      dealer: Optional dealer mode override.
    """
    if reference_dtype not in ("float64", "float32"):
        raise ValueError(
            f"reference_dtype must be 'float64' or 'float32', got "
            f"{reference_dtype!r}"
        )
    ref_dt = jnp.float64 if reference_dtype == "float64" else jnp.float32
    eff_loss = loss_fn if loss_fn is not None else (lambda y: (y * y).mean())

    # 1. Exact plaintext reference gradients via jax.value_and_grad.
    plain_model = model_fn()
    plain_model.train(True)
    raw_in = input_fn()
    in_tuple = tuple(raw_in) if isinstance(raw_in, tuple) else (raw_in,)
    plain_in = tuple(
        jnp.asarray(x, dtype=ref_dt)
        if isinstance(x, (np.ndarray, jnp.ndarray))
        else x
        for x in in_tuple
    )

    param_refs = []  # list of (full_name, module, local_name)
    param_dict = {}
    for path, mod in plain_model.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            if p is None:
                continue
            full = f"{path}.{pname}" if path else pname
            param_refs.append((full, mod, pname))
            param_dict[full] = jnp.asarray(p, dtype=ref_dt)

    def _plain_loss(pdict):
        saved = []
        for full, mod, pname in param_refs:
            saved.append((mod, pname, mod._parameters[pname]))
            mod._parameters[pname] = pdict[full]
        try:
            out = plain_model(*plain_in)
            return jnp.asarray(eff_loss(out), dtype=ref_dt)
        finally:
            for mod, pname, orig in saved:
                mod._parameters[pname] = orig

    plain_loss_val, plain_grads = jax.value_and_grad(_plain_loss)(param_dict)
    plain_loss_f = float(np.asarray(plain_loss_val))

    # 2. Private MPC forward + backward via prix.simulate().
    def _worker():
        import prix.communicator as comm

        m = model_fn()
        m.train(True)
        m.make_private(src=0)
        for _, p in m.named_parameters():
            if isinstance(p, prix.Array):
                p.requires_grad = True
                p.grad = None
        priv_in = tuple(
            prix.array(x, src=0)
            if isinstance(x, (np.ndarray, jnp.ndarray))
            else x
            for x in in_tuple
        )
        with prix.enable_grad():
            out = m(*priv_in)
            loss = eff_loss(out)
            loss.backward()
        loss_val = float(np.asarray(loss.reconstruct(), dtype=np.float64))
        mpc_grads = {}
        for path, mod in m.named_modules():
            for pname, p in mod.named_parameters(recurse=False):
                if p is None:
                    continue
                full = f"{path}.{pname}" if path else pname
                if p.grad is not None:
                    mpc_grads[full] = np.asarray(
                        p.grad.reconstruct(), dtype=np.float64
                    )
                else:
                    mpc_grads[full] = np.zeros(p.shape, dtype=np.float64)
        if comm.get().get_rank() == 0:
            return loss_val, mpc_grads
        return None

    mpc_loss_f, mpc_grads = prix.simulate(
        _worker,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        seed=seed,
        dealer=dealer,
    )

    diffs = [
        _compute_grad_diff(full, plain_grads[full], mpc_grads[full])
        for full, _, _ in param_refs
    ]
    return GradientDiffReport(
        diffs,
        plain_loss=plain_loss_f,
        mpc_loss=mpc_loss_f,
        mode=mode or cfg.DEFAULT_MODE,
        world_size=world_size,
        reference_dtype=reference_dtype,
    )

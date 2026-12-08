#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Autoregressive LLM generation, KV-cache & speculative decoding cost model."""

import copy
import dataclasses
import json
import math

import prix
from prix.config import cfg
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import reset_weight_registry
from prix.diagnostics.breakdown import _fmt_bytes
from prix.diagnostics.breakdown import breakdown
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


@dataclasses.dataclass
class PhaseCost:
    """Cost summary for one generation phase (prefill or decode)."""

    rounds: int
    online_bytes: int
    preproc_bytes_l128: float
    matmul_flops: int
    fss_prg_blocks: int
    elem_ops: int
    est_comm_ms: float | None = None
    est_compute_ms: float | None = None

    @property
    def est_total_ms(self) -> float | None:
        """Total predicted latency for this phase (`comm + compute`)."""
        if self.est_comm_ms is None and self.est_compute_ms is None:
            return None
        return float(self.est_comm_ms or 0.0) + float(
            self.est_compute_ms or 0.0
        )

    def to_dict(self) -> dict:
        """Return JSON-serializable dict."""
        d = dataclasses.asdict(self)
        d["est_total_ms"] = self.est_total_ms
        return d


@dataclasses.dataclass
class GenerationCostEstimate:
    """Full autoregressive LLM generation cost model (TTFT, TPOT, KV, spec)."""

    mode: str
    world_size: int
    batch_size: int
    prompt_len: int
    gen_len: int
    prefill: PhaseCost
    decode: PhaseCost
    kv_cache_bytes: int
    network: object = None
    hardware: object = None
    speculative: dict | None = None

    @property
    def total_rounds(self) -> int:
        """Total online rounds across prefill + all decode steps."""
        return int(self.prefill.rounds + self.decode.rounds)

    @property
    def total_online_bytes(self) -> int:
        """Total online bytes (1P) across prefill + all decode steps."""
        return int(self.prefill.online_bytes + self.decode.online_bytes)

    @property
    def total_preproc_bytes_l128(self) -> float:
        """Total preprocessing key bytes (L128) across prefill + decode."""
        return float(
            self.prefill.preproc_bytes_l128 + self.decode.preproc_bytes_l128
        )

    @property
    def ttft_ms(self) -> float | None:
        """Time-to-First-Token in ms (prefill phase)."""
        return self.prefill.est_total_ms

    @property
    def tpot_ms(self) -> float | None:
        """Mean Time-Per-Output-Token in ms across decode steps."""
        if self.gen_len <= 1 or self.decode.est_total_ms is None:
            return None
        return float(self.decode.est_total_ms) / float(self.gen_len - 1)

    @property
    def total_ms(self) -> float | None:
        """Total generation latency (prefill + all decode steps) in ms."""
        if (
            self.prefill.est_total_ms is None
            and self.decode.est_total_ms is None
        ):
            return None
        return float(self.prefill.est_total_ms or 0.0) + float(
            self.decode.est_total_ms or 0.0
        )

    @property
    def tokens_per_sec(self) -> float | None:
        """Mean decode throughput in tokens/second."""
        if self.tpot_ms is None or self.tpot_ms <= 0:
            return None
        return 1000.0 / self.tpot_ms

    def summary(self, *, fmt="text") -> str:
        """Render a human-readable generation summary table."""
        has_ms = self.total_ms is not None
        headers = ["Phase", "Rounds", "Online (1P)", "Preproc (L128)"]
        if has_ms:
            headers.append("Est. Latency")
        rows = [
            [
                f"Prefill (P={self.prompt_len})",
                str(self.prefill.rounds),
                _fmt_bytes(self.prefill.online_bytes),
                _fmt_bytes(self.prefill.preproc_bytes_l128),
                *(
                    [f"{self.ttft_ms:.2f} ms (TTFT)"]
                    if has_ms and self.ttft_ms is not None
                    else (["-"] if has_ms else [])
                ),
            ],
            [
                f"Decode (G-1={max(0, self.gen_len - 1)})",
                str(self.decode.rounds),
                _fmt_bytes(self.decode.online_bytes),
                _fmt_bytes(self.decode.preproc_bytes_l128),
                *(
                    [
                        f"{self.decode.est_total_ms:.2f} ms "
                        f"({self.tpot_ms:.2f} ms/tok)"
                    ]
                    if has_ms
                    and self.decode.est_total_ms is not None
                    and self.tpot_ms is not None
                    else (["-"] if has_ms else [])
                ),
            ],
            [
                "TOTAL",
                str(self.total_rounds),
                _fmt_bytes(self.total_online_bytes),
                _fmt_bytes(self.total_preproc_bytes_l128),
                *([f"{self.total_ms:.2f} ms"] if has_ms else []),
            ],
        ]
        hdr = (
            f"Generation Cost ({self.mode}, N={self.world_size}, "
            f"B={self.batch_size}, P={self.prompt_len}, G={self.gen_len}) | "
            f"KV cache (1P): {_fmt_bytes(self.kv_cache_bytes)}"
        )
        if self.tokens_per_sec is not None:
            hdr += f" | Decode: {self.tokens_per_sec:.2f} tok/s"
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
        else:
            widths = [
                max(len(headers[i]), *(len(r[i]) for r in rows))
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
        if self.speculative is not None:
            sp = self.speculative
            sp_line = (
                f"Speculative (gamma={sp['gamma']}, "
                f"alpha={sp['accept_rate']:.2f}, "
                f"E[acc]={sp['expected_accepted']:.2f} tok/iter): "
                f"decode_rounds={sp['decode_rounds']} "
                f"({sp['round_speedup']:.2f}x fewer rounds)"
            )
            if sp.get("spec_tpot_ms") is not None:
                sp_line += (
                    f", TPOT={sp['spec_tpot_ms']:.2f} ms/tok "
                    f"({sp['latency_speedup']:.2f}x speedup)"
                )
            lines.append(sp_line)
        return "\n".join(lines)

    def to_latex(self, *, caption=None, label=None) -> str:
        """Render a `booktabs` LaTeX generation cost table."""
        has_ms = self.total_ms is not None
        cols = "lrrrr" if has_ms else "lrrr"
        hdr = "Phase & Rounds & Online (1P) & Preproc (L128)"
        if has_ms:
            hdr += " & Est. Latency (ms)"
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\begin{{tabular}}{{{cols}}}",
            r"\toprule",
            hdr + r" \\",
            r"\midrule",
        ]
        for label_p, ph in (
            (f"Prefill ($P={self.prompt_len}$)", self.prefill),
            (f"Decode ($G-1={max(0, self.gen_len - 1)}$)", self.decode),
        ):
            row = (
                f"{label_p} & {ph.rounds} & {_fmt_bytes(ph.online_bytes)} & "
                f"{_fmt_bytes(ph.preproc_bytes_l128)}"
            )
            if has_ms:
                row += f" & {ph.est_total_ms:.2f}"
            lines.append(row + r" \\")
        tot_row = (
            f"\\textbf{{Total}} & {self.total_rounds} & "
            f"{_fmt_bytes(self.total_online_bytes)} & "
            f"{_fmt_bytes(self.total_preproc_bytes_l128)}"
        )
        if has_ms:
            tot_row += f" & {self.total_ms:.2f}"
        lines.extend(
            [
                r"\midrule",
                tot_row + r" \\",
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
        """Return JSON-serializable dict."""
        hw_val = (
            self.hardware.to_dict()
            if isinstance(self.hardware, HardwareProfile)
            else self.hardware
        )
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "batch_size": self.batch_size,
            "prompt_len": self.prompt_len,
            "gen_len": self.gen_len,
            "prefill": self.prefill.to_dict(),
            "decode": self.decode.to_dict(),
            "total_rounds": self.total_rounds,
            "total_online_bytes": self.total_online_bytes,
            "total_preproc_bytes_l128": self.total_preproc_bytes_l128,
            "kv_cache_bytes": self.kv_cache_bytes,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "total_ms": self.total_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "network": self.network,
            "hardware": hw_val,
            "speculative": copy.deepcopy(self.speculative),
        }

    def to_json(self, indent=2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class MultiModeGenerationCostReport:
    """Side-by-side LLM generation comparison across multiple modes."""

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
        """Render side-by-side TTFT / TPOT / total generation table."""
        has_ms = any(e.total_ms is not None for e in self.estimates.values())
        headers = ["Mode", "Total R", "Online (1P)", "Preproc (L128)"]
        if has_ms:
            headers.extend(["TTFT (ms)", "TPOT (ms)", "Total (ms)", "tok/s"])
        rows = []
        for m, e in self.estimates.items():
            r = [
                str(m),
                str(e.total_rounds),
                _fmt_bytes(e.total_online_bytes),
                _fmt_bytes(e.total_preproc_bytes_l128),
            ]
            if has_ms:
                r.append(f"{e.ttft_ms:.2f}" if e.ttft_ms is not None else "-")
                r.append(f"{e.tpot_ms:.2f}" if e.tpot_ms is not None else "-")
                r.append(f"{e.total_ms:.2f}" if e.total_ms is not None else "-")
                r.append(
                    f"{e.tokens_per_sec:.2f}"
                    if e.tokens_per_sec is not None
                    else "-"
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


def _compute_phase_latencies(
    rounds, online_bytes, comp_stats, net_cfg, hw_prof
):
    est_comm = None
    if net_cfg is not None:
        rtt_ms, bw_mbps = net_cfg
        tx_ms = (
            (online_bytes * 8.0) / (bw_mbps * 1e3)
            if math.isfinite(bw_mbps) and bw_mbps > 0
            else 0.0
        )
        est_comm = rounds * rtt_ms + tx_ms
    est_comp = (
        hw_prof.estimate_ms(
            matmul_flops=comp_stats["matmul_flops"],
            fss_prg_blocks=comp_stats["fss_prg_blocks"],
            elem_ops=comp_stats["elem_ops"],
        )
        if hw_prof is not None
        else None
    )
    return est_comm, est_comp


def _seed_meta_kv_cache(model, batch_size: int, cached_len: int):
    """Build a symbolic `KVCache` pre-populated to `cached_len` tokens."""
    cache = model.init_cache()
    if cached_len <= 0:
        return cache
    for i, layer in enumerate(model.layers):
        attn = layer.attn
        k = meta_array((batch_size, cached_len, attn.n_kv_heads, attn.head_dim))
        v = meta_array((batch_size, cached_len, attn.n_kv_heads, attn.head_dim))
        cache.update(i, k, v)
    return cache


def _measure_symbolic_step(
    sym_model,
    sym_comm,
    *,
    batch_size: int,
    step_len: int,
    cached_len: int,
    last_only: bool,
    include_argmax: bool,
    net_cfg,
    hw_prof,
) -> PhaseCost:
    sym_comm.reset_communication_stats()
    reset_preproc_stats()
    _reset_compute_stats()
    cache = _seed_meta_kv_cache(sym_model, batch_size, cached_len)
    x_emb = meta_array((batch_size, step_len, sym_model.dim))
    with breakdown(root=sym_model, comm_override=sym_comm) as bd:
        logits = sym_model(
            x_emb, kv_cache=cache, start_pos=cached_len, last_only=last_only
        )
        if include_argmax:
            # Argmax over last token's vocabulary logits + 1 opening round.
            tok = logits[:, -1, :].argmax(dim=-1, one_hot=False)
            tok.reconstruct()
    comp = _get_compute_stats()
    r = int(bd.result.total.rounds)
    ob = int(bd.result.total.online_bytes)
    pb = float(bd.result.total.preproc_bytes_l128)
    ec, ep = _compute_phase_latencies(r, ob, comp, net_cfg, hw_prof)
    return PhaseCost(
        rounds=r,
        online_bytes=ob,
        preproc_bytes_l128=pb,
        matmul_flops=comp["matmul_flops"],
        fss_prg_blocks=comp["fss_prg_blocks"],
        elem_ops=comp["elem_ops"],
        est_comm_ms=ec,
        est_compute_ms=ep,
    )


def _sum_phases(phases: list[PhaseCost], net_cfg, hw_prof) -> PhaseCost:
    r = sum(p.rounds for p in phases)
    ob = sum(p.online_bytes for p in phases)
    pb = sum(p.preproc_bytes_l128 for p in phases)
    mm = sum(p.matmul_flops for p in phases)
    prg = sum(p.fss_prg_blocks for p in phases)
    el = sum(p.elem_ops for p in phases)
    ec, ep = _compute_phase_latencies(
        r,
        ob,
        {"matmul_flops": mm, "fss_prg_blocks": prg, "elem_ops": el},
        net_cfg,
        hw_prof,
    )
    return PhaseCost(
        rounds=r,
        online_bytes=ob,
        preproc_bytes_l128=pb,
        matmul_flops=mm,
        fss_prg_blocks=prg,
        elem_ops=el,
        est_comm_ms=ec,
        est_compute_ms=ep,
    )


def _scale_phase(p: PhaseCost, factor: float, net_cfg, hw_prof) -> PhaseCost:
    r = round(p.rounds * factor)
    ob = round(p.online_bytes * factor)
    pb = float(p.preproc_bytes_l128 * factor)
    mm = round(p.matmul_flops * factor)
    prg = round(p.fss_prg_blocks * factor)
    el = round(p.elem_ops * factor)
    ec, ep = _compute_phase_latencies(
        r,
        ob,
        {"matmul_flops": mm, "fss_prg_blocks": prg, "elem_ops": el},
        net_cfg,
        hw_prof,
    )
    return PhaseCost(
        rounds=r,
        online_bytes=ob,
        preproc_bytes_l128=pb,
        matmul_flops=mm,
        fss_prg_blocks=prg,
        elem_ops=el,
        est_comm_ms=ec,
        est_compute_ms=ep,
    )


def _run_single_generation_symbolic(
    model,
    *,
    prompt_len,
    gen_len,
    batch_size,
    mode,
    world_size,
    overrides,
    network,
    hardware,
    include_argmax,
    last_only,
    draft_model,
    gamma,
    accept_rate,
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
        reset_weight_registry()
        _SYM_TLS.active = True

        net_cfg = _resolve_network(network)
        hw_prof = _resolve_hardware(hardware)
        w_src = 1 if cfg.mpc.get("he_linear", False) else 0
        sym_model = _symbolic_copy_module(model, src=w_src)

        p_len = int(prompt_len)
        g_len = int(gen_len)
        bsz = int(batch_size)

        # 1. Prefill phase (produces first generated token).
        prefill = _measure_symbolic_step(
            sym_model,
            sym_comm,
            batch_size=bsz,
            step_len=p_len,
            cached_len=0,
            last_only=bool(last_only),
            include_argmax=bool(include_argmax),
            net_cfg=net_cfg,
            hw_prof=hw_prof,
        )

        # 2. Decode phase (g_len - 1 autoregressive steps).
        n_dec = max(0, g_len - 1)
        if n_dec == 0:
            decode = PhaseCost(
                0,
                0,
                0.0,
                0,
                0,
                0,
                0.0 if net_cfg else None,
                0.0 if hw_prof else None,
            )
        elif n_dec <= 16:
            steps = [
                _measure_symbolic_step(
                    sym_model,
                    sym_comm,
                    batch_size=bsz,
                    step_len=1,
                    cached_len=p_len + t,
                    last_only=False,
                    include_argmax=bool(include_argmax),
                    net_cfg=net_cfg,
                    hw_prof=hw_prof,
                )
                for t in range(n_dec)
            ]
            decode = _sum_phases(steps, net_cfg, hw_prof)
        else:
            # Attention cost is affine in cached_len; average first + last step.
            first = _measure_symbolic_step(
                sym_model,
                sym_comm,
                batch_size=bsz,
                step_len=1,
                cached_len=p_len,
                last_only=False,
                include_argmax=bool(include_argmax),
                net_cfg=net_cfg,
                hw_prof=hw_prof,
            )
            last = _measure_symbolic_step(
                sym_model,
                sym_comm,
                batch_size=bsz,
                step_len=1,
                cached_len=p_len + n_dec - 1,
                last_only=False,
                include_argmax=bool(include_argmax),
                net_cfg=net_cfg,
                hw_prof=hw_prof,
            )
            avg_two = _sum_phases([first, last], net_cfg, hw_prof)
            decode = _scale_phase(avg_two, n_dec / 2.0, net_cfg, hw_prof)

        # Peak KV cache memory per party (int64 shares = 8 bytes/elem).
        total_seq = p_len + g_len
        kv_bytes = 0
        for layer in sym_model.layers:
            attn = layer.attn
            kv_bytes += (
                2 * bsz * total_seq * attn.n_kv_heads * attn.head_dim * 8
            )

        # 3. Optional private speculative decoding model.
        spec_info = None
        if draft_model is not None and n_dec > 0:
            sym_draft = _symbolic_copy_module(draft_model, src=0)
            g_k = int(gamma)
            alpha = float(accept_rate)
            if not (0.0 <= alpha <= 1.0):
                raise ValueError(
                    f"accept_rate must be in [0, 1], got {accept_rate!r}"
                )
            exp_acc = (
                float(g_k + 1)
                if alpha >= 1.0 - 1e-12
                else (1.0 - alpha ** (g_k + 1)) / (1.0 - alpha)
            )
            n_iters = max(1, math.ceil(n_dec / exp_acc))
            mid_pos = p_len + n_dec // 2

            # One draft step at midpoint cache length (times gamma).
            d_step = _measure_symbolic_step(
                sym_draft,
                sym_comm,
                batch_size=bsz,
                step_len=1,
                cached_len=mid_pos,
                last_only=False,
                include_argmax=bool(include_argmax),
                net_cfg=net_cfg,
                hw_prof=hw_prof,
            )
            # Parallel verification of (gamma + 1) tokens on target model.
            t_ver = _measure_symbolic_step(
                sym_model,
                sym_comm,
                batch_size=bsz,
                step_len=g_k + 1,
                cached_len=mid_pos,
                last_only=False,
                include_argmax=bool(include_argmax),
                net_cfg=net_cfg,
                hw_prof=hw_prof,
            )
            # Prefix-AND (ceil(log2 gamma) rounds) + match verification rounds.
            prefix_rounds = max(1, math.ceil(math.log2(max(2, g_k)))) + 1
            iter_rounds = g_k * d_step.rounds + t_ver.rounds + prefix_rounds
            iter_bytes = (
                g_k * d_step.online_bytes
                + t_ver.online_bytes
                + bsz * g_k * 8 * prefix_rounds
            )
            iter_pre = (
                g_k * d_step.preproc_bytes_l128 + t_ver.preproc_bytes_l128
            )
            spec_rounds = iter_rounds * n_iters
            spec_bytes = iter_bytes * n_iters
            spec_pre = iter_pre * n_iters
            iter_comp = {
                "matmul_flops": (g_k * d_step.matmul_flops + t_ver.matmul_flops)
                * n_iters,
                "fss_prg_blocks": (
                    g_k * d_step.fss_prg_blocks + t_ver.fss_prg_blocks
                )
                * n_iters,
                "elem_ops": (g_k * d_step.elem_ops + t_ver.elem_ops) * n_iters,
            }
            spec_comm, spec_comp = _compute_phase_latencies(
                spec_rounds, spec_bytes, iter_comp, net_cfg, hw_prof
            )
            spec_dec_ms = (
                None
                if (spec_comm is None and spec_comp is None)
                else float(spec_comm or 0.0) + float(spec_comp or 0.0)
            )
            spec_tpot = (
                spec_dec_ms / float(n_dec) if spec_dec_ms is not None else None
            )
            lat_speedup = (
                (decode.est_total_ms / spec_dec_ms)
                if (decode.est_total_ms and spec_dec_ms and spec_dec_ms > 0)
                else None
            )
            spec_info = {
                "gamma": g_k,
                "accept_rate": alpha,
                "expected_accepted": exp_acc,
                "outer_iters": n_iters,
                "decode_rounds": spec_rounds,
                "decode_online_bytes": spec_bytes,
                "decode_preproc_bytes_l128": spec_pre,
                "round_speedup": (
                    decode.rounds / spec_rounds if spec_rounds > 0 else 1.0
                ),
                "spec_decode_ms": spec_dec_ms,
                "spec_tpot_ms": spec_tpot,
                "spec_total_ms": (
                    (prefill.est_total_ms + spec_dec_ms)
                    if (
                        prefill.est_total_ms is not None
                        and spec_dec_ms is not None
                    )
                    else None
                ),
                "latency_speedup": lat_speedup,
            }

        return GenerationCostEstimate(
            mode=mode or "active",
            world_size=world_size,
            batch_size=bsz,
            prompt_len=p_len,
            gen_len=g_len,
            prefill=prefill,
            decode=decode,
            kv_cache_bytes=kv_bytes,
            network=network,
            hardware=hw_prof,
            speculative=spec_info,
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


def estimate_generation_cost(
    model,
    *,
    prompt_len: int,
    gen_len: int,
    batch_size: int = 1,
    mode=None,
    modes=None,
    world_size: int = 2,
    overrides=None,
    network="wan",
    hardware=None,
    include_argmax: bool = True,
    last_only: bool = True,
    draft_model=None,
    gamma: int = 4,
    accept_rate: float = 0.7,
):
    """Estimate prefill (TTFT), decode (TPOT), KV-cache & speculative costs.

    Runs zero-compute symbolic traces on `CachedDecoderLM` (instantiated even
    under `meta_init()` for 7B-70B models) to predict TTFT, TPOT, tok/s,
    KV-cache memory, and private speculative-decoding speedups.
    """
    resolved_hw = _resolve_hardware(hardware)
    if modes is not None:
        if mode is not None:
            raise ValueError("Pass either `mode=` or `modes=`, not both")
        out = {
            m: _run_single_generation_symbolic(
                model,
                prompt_len=prompt_len,
                gen_len=gen_len,
                batch_size=batch_size,
                mode=m,
                world_size=world_size,
                overrides=overrides,
                network=network,
                hardware=resolved_hw,
                include_argmax=include_argmax,
                last_only=last_only,
                draft_model=draft_model,
                gamma=gamma,
                accept_rate=accept_rate,
            )
            for m in modes
        }
        return MultiModeGenerationCostReport(
            out, world_size=world_size, network=network, hardware=resolved_hw
        )
    return _run_single_generation_symbolic(
        model,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        mode=mode,
        world_size=world_size,
        overrides=overrides,
        network=network,
        hardware=resolved_hw,
        include_argmax=include_argmax,
        last_only=last_only,
        draft_model=draft_model,
        gamma=gamma,
        accept_rate=accept_rate,
    )

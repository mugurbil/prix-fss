#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified MPC comparison dispatcher across FSS, Step, and GMW backends."""

import prix.communicator as comm
from prix.config import cfg
from prix.diagnostics.breakdown import cost_scope

CMP_MODES = ("step_sum", "step_2r", "step_3r", "gmw")
_STEP_MODES = ("step_sum", "step_2r", "step_3r")


def cmp_method() -> str:
    """Return the configured `mpc.cmp` comparison mode."""
    from prix.protocol_registry import get_comparison
    from prix.protocol_registry import list_comparisons

    m = str(getattr(cfg.mpc, "cmp", "step_sum") or "step_sum").strip().lower()
    if m not in CMP_MODES and get_comparison(m) is None:
        valid = (*CMP_MODES, *list_comparisons())
        raise ValueError(f"mpc.cmp must be one of {valid}, got {m!r}")
    return m


def active_backend() -> str:
    """Return active backend ('fss', 'step_*', 'gmw', or custom)."""
    from prix.protocol_registry import get_comparison

    m = cmp_method()
    if get_comparison(m) is not None:
        return m
    if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
        return "fss"
    if comm.get().get_world_size() < 2:
        return "gmw"
    return m


def step_active() -> bool:
    """Return True when comparisons use Step (N >= 2)."""
    return active_backend() in _STEP_MODES


def max_real_bits():
    """Return max `b` where comparisons are exact for |x| < 2^b, or None."""
    f = int(cfg.encoder.precision_bits)
    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        nbits = int(getattr(cfg.mpc, "fss_bits", 64) or 64)
        return nbits - 2 - f
    if cmp_method() in _STEP_MODES:
        nbits = int(getattr(cfg.mpc, "cmp_bits", 48) or 48)
        return nbits - 1 - f
    return None


def cmp_bit_bound() -> int:
    """Return the active comparison bit width bound for padding calculations."""
    if step_active():
        return int(getattr(cfg.mpc, "cmp_bits", 48))
    return int(getattr(cfg.mpc, "fss_bits", 64))


def ltz(x, nbits=None, widen: bool = False):
    """Return 1 for elements < 0 and 0 otherwise (precision=0)."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"cmp.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            return custom.ltz(x, nbits=nbits, widen=widen)
        if backend == "fss":
            from prix import fss
            from prix.diagnostics import ringprobe

            ringprobe.record("cmp", x.share)
            return fss.fss_ltz(x)
        if backend in _STEP_MODES:
            from prix import step

            return step.step_cmp(
                x,
                "ltz",
                nbits=nbits,
                widen=widen,
                f2_monos=(backend == "step_3r"),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_ltz(x)


def eqz(x, nbits=None, widen: bool = False):
    """Return 1 for elements == 0 and 0 otherwise (precision=0)."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"eq.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            if custom.eqz is not None:
                return custom.eqz(x, nbits=nbits, widen=widen)
            # Synthesize (x == 0) == (not (x < 0)) and (not (-x < 0)).
            from prix.array import IgnoreEncodings

            ge0 = 1 - custom.ltz(x, nbits=nbits, widen=widen)
            le0 = 1 - custom.ltz(-x, nbits=nbits, widen=widen)
            with IgnoreEncodings([ge0, le0]):
                return ge0 * le0
        if backend in _STEP_MODES:
            from prix import step

            return step.step_cmp(
                x,
                "eqz",
                nbits=nbits,
                widen=widen,
                f2_monos=(backend == "step_3r"),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_eqz(x)


def neq(x, nbits=None, widen: bool = False):
    """Return 1 for elements != 0 and 0 otherwise (precision=0)."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    if backend in _STEP_MODES or get_comparison(backend) is not None:
        return 1 - eqz(x, nbits=nbits, widen=widen)
    with cost_scope(f"eq.{backend}"):
        from prix import circuit

        return circuit.gmw_neq(x)


def relu(x, return_ltz: bool = False):
    """Return `max(x, 0)` (and optionally `x < 0`)."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"relu.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            if custom.relu is not None:
                return custom.relu(x, return_ltz=return_ltz)
            is_neg = custom.ltz(x, nbits=None, widen=False)
            pos = 1 - is_neg
            out = x * pos
            return (out, is_neg) if return_ltz else out
        if backend == "fss":
            from prix import fss

            return fss.fss_relu(x, return_ltz=return_ltz)
        if backend in _STEP_MODES:
            from prix import step

            return step.step_relu(
                x,
                return_ltz=return_ltz,
                f2_monos=(backend == "step_3r"),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_relu(x, return_ltz=return_ltz)


def abs_val(x, return_ltz: bool = False):
    """Return `|x|` (and optionally `x < 0`)."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    if backend in ("fss", *_STEP_MODES) or get_comparison(backend) is not None:
        if return_ltz:
            relu_x, is_neg = relu(x, return_ltz=True)
            return 2 * relu_x - x, is_neg
        return 2 * relu(x) - x
    with cost_scope(f"abs.{backend}"):
        from prix import circuit

        return circuit.gmw_abs(x, return_ltz=return_ltz)


def gate_cmp_bits(x):
    """Comparison width for activation tail gates on `x`, or None.

    `mpc.gate_input_bits = b` narrows the Step comparisons of activation tail
    gates (`ltz_and_abs_lt`, and the two-threshold GeLU/SiLU gate) to
    `b + precision + 2` bits (capped at `mpc.cmp_bits`; one headroom bit
    covers the shifted inputs `x -+ width` for `width <= 2^b`): exact for
    `|x| < 2^b`, silently wrong outside, like `spline_input_bits`.
    """
    b = getattr(cfg.mpc, "gate_input_bits", None)
    if b is None:
        return None
    b = int(b)
    if b < 1:
        raise ValueError(f"mpc.gate_input_bits must be >= 1, got {b}")
    from prix.diagnostics import ringprobe

    ringprobe.record_range("gate.cmp", x, -(2.0**b), 2.0**b)
    return b + int(x.precision) + 2


def max_cmp_bits(x):
    """Comparison width for Softmax pairwise max differences, or None.

    When `mpc.gate_input_bits = b` is set under Step, pairs `(x_i - x_j)` stay
    within `2^(b+1)` plus the attention causal mask (`-1024`); adding 4 bits of
    headroom (`b + precision + 4`, i.e., 32 bits at `b=12, f=16`) covers
    `|x_i - x_j| < 2^15`.
    """
    b = getattr(cfg.mpc, "gate_input_bits", None)
    if b is None:
        return None
    b = int(b)
    if b < 1:
        raise ValueError(f"mpc.gate_input_bits must be >= 1, got {b}")
    from prix.diagnostics import ringprobe

    ringprobe.record_range("softmax.max", x, -(2.0**b), 2.0**b)
    return max(b, 8) + int(x.precision) + 4


def ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Return `(x < 0, |x| < width[, x * (x < 0)])` in one batched pass.

    Under Step, `mpc.gate_input_bits` narrows the comparison (`gate_cmp_bits`).
    """
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"cmp.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            if custom.ltz_and_abs_lt is not None:
                return custom.ltz_and_abs_lt(
                    x, width, return_neg_part=return_neg_part
                )
            from prix.array import IgnoreEncodings

            is_neg = custom.ltz(x, nbits=None, widen=False)
            lt_pos = custom.ltz(x - width, nbits=None, widen=False)
            gt_neg = custom.ltz(-x - width, nbits=None, widen=False)
            with IgnoreEncodings([lt_pos, gt_neg]):
                in_band = lt_pos * gt_neg
            if return_neg_part:
                return is_neg, in_band, x * is_neg
            return is_neg, in_band
        if backend == "fss":
            from prix import fss

            return fss.fss_ltz_and_abs_lt(
                x, width, return_neg_part=return_neg_part
            )
        if backend in _STEP_MODES:
            from prix import step

            return step.step_ltz_and_abs_lt(
                x,
                width,
                return_neg_part=return_neg_part,
                f2_monos=(backend == "step_3r"),
                nbits=gate_cmp_bits(x),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_ltz_and_abs_lt(
            x, width, return_neg_part=return_neg_part
        )


def lt_multi(
    x,
    thresholds,
    thresholds_are_raw: bool = False,
    nbits=None,
    widen: bool = False,
):
    """Return stacked `[x < t_0, ..., x < t_{K-1}]` in one batched pass."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"cmp.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            if custom.lt_multi is not None:
                return custom.lt_multi(
                    x,
                    thresholds,
                    thresholds_are_raw=thresholds_are_raw,
                    nbits=nbits,
                    widen=widen,
                )
            import prix
            from prix.array import Array

            if not thresholds:
                raise ValueError("lt_multi requires at least one threshold")
            is_rank0 = comm.get().get_rank() == 0
            parts = []
            for t in thresholds:
                if thresholds_are_raw:
                    sh = x.share - int(t) if is_rank0 else x.share
                    diff = Array.from_shares(
                        sh,
                        precision=x.precision,
                        device=x.device,
                    )
                else:
                    diff = x - float(t)
                parts.append(custom.ltz(diff, nbits=nbits, widen=widen))
            return prix.stack(parts, dim=0)
        if backend == "fss":
            from prix import fss

            return fss.fss_lt_multi_const(
                x, thresholds, thresholds_are_raw=thresholds_are_raw
            )
        if backend in _STEP_MODES:
            from prix import step

            return step.step_lt_multi(
                x,
                thresholds,
                thresholds_are_raw=thresholds_are_raw,
                nbits=nbits,
                widen=widen,
                f2_monos=(backend == "step_3r"),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_lt_multi(
            x, thresholds, thresholds_are_raw=thresholds_are_raw
        )


def max_pairwise(x, y, nbits=None):
    """Return elementwise `max(x, y)`."""
    from prix.protocol_registry import get_comparison

    backend = active_backend()
    with cost_scope(f"cmp.{backend}"):
        custom = get_comparison(backend)
        if custom is not None:
            if custom.max_pairwise is not None:
                return custom.max_pairwise(x, y)
            return y + relu(x - y)
        if backend == "fss":
            from prix import fss

            return fss.fss_max_pairwise(x, y)
        if backend in _STEP_MODES:
            from prix import step

            return y + step.step_relu(
                x - y,
                nbits=nbits,
                f2_monos=(backend == "step_3r"),
                sum_mode=(backend == "step_sum"),
            )
        from prix import circuit

        return circuit.gmw_max_pairwise(x, y)

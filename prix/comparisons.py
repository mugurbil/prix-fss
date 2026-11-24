#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified MPC comparison dispatcher across FSS, OneHot, and GMW backends."""

import prix.communicator as comm
from prix.config import cfg

CMP_MODES = ("onehot_3r", "onehot_2r", "gmw")


def cmp_method() -> str:
    """Return `mpc.cmp`: 'onehot_3r' (default), 'onehot_2r', or 'gmw'."""
    m = str(getattr(cfg.mpc, "cmp", "onehot_3r") or "onehot_3r").strip().lower()
    if m not in CMP_MODES:
        raise ValueError(f"mpc.cmp must be one of {CMP_MODES}, got {m!r}")
    return m


def active_backend() -> str:
    """Return active backend: 'fss', 'onehot_3r', 'onehot_2r', or 'gmw'."""
    if comm.fss_active(getattr(cfg.mpc, "protocol", "beaver") == "fss"):
        return "fss"
    if comm.get().get_world_size() < 2:
        return "gmw"
    return cmp_method()


def onehot_active() -> bool:
    """Return True when comparisons use 2- or 3-round OneHot (N >= 2)."""
    return active_backend() in ("onehot_3r", "onehot_2r")


def max_real_bits():
    """Return max `b` where comparisons are exact for |x| < 2^b, or None."""
    f = int(cfg.encoder.precision_bits)
    if getattr(cfg.mpc, "protocol", "beaver") == "fss":
        nbits = int(getattr(cfg.mpc, "fss_bits", 64) or 64)
        return nbits - 2 - f
    if cmp_method() in ("onehot_3r", "onehot_2r"):
        nbits = int(getattr(cfg.mpc, "cmp_bits", 48) or 48)
        return nbits - 1 - f
    return None


def cmp_bit_bound() -> int:
    """Return the active comparison bit width bound for padding calculations."""
    if onehot_active():
        return int(getattr(cfg.mpc, "cmp_bits", 48))
    return int(getattr(cfg.mpc, "fss_bits", 64))


def ltz(x, nbits=None, widen: bool = False):
    """Return 1 for elements < 0 and 0 otherwise (precision=0)."""
    backend = active_backend()
    if backend == "fss":
        from prix import fss
        from prix.diagnostics import ringprobe

        ringprobe.record("cmp", x.share)
        return fss.fss_ltz(x)
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return onehot.onehot_cmp(
            x,
            "ltz",
            nbits=nbits,
            widen=widen,
            f2_monos=(backend == "onehot_3r"),
        )
    from prix import circuit

    return circuit.gmw_ltz(x)


def eqz(x, nbits=None, widen: bool = False):
    """Return 1 for elements == 0 and 0 otherwise (precision=0)."""
    backend = active_backend()
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return onehot.onehot_cmp(
            x,
            "eqz",
            nbits=nbits,
            widen=widen,
            f2_monos=(backend == "onehot_3r"),
        )
    from prix import circuit

    return circuit.gmw_eqz(x)


def neq(x, nbits=None, widen: bool = False):
    """Return 1 for elements != 0 and 0 otherwise (precision=0)."""
    backend = active_backend()
    if backend in ("onehot_3r", "onehot_2r"):
        return 1 - eqz(x, nbits=nbits, widen=widen)
    from prix import circuit

    return circuit.gmw_neq(x)


def relu(x, return_ltz: bool = False):
    """Return `max(x, 0)` (and optionally `x < 0`)."""
    backend = active_backend()
    if backend == "fss":
        from prix import fss

        return fss.fss_relu(x, return_ltz=return_ltz)
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return onehot.onehot_relu(
            x, return_ltz=return_ltz, f2_monos=(backend == "onehot_3r")
        )
    from prix import circuit

    return circuit.gmw_relu(x, return_ltz=return_ltz)


def abs_val(x, return_ltz: bool = False):
    """Return `|x|` (and optionally `x < 0`)."""
    backend = active_backend()
    if backend in ("fss", "onehot_3r", "onehot_2r"):
        if return_ltz:
            relu_x, is_neg = relu(x, return_ltz=True)
            return 2 * relu_x - x, is_neg
        return 2 * relu(x) - x
    from prix import circuit

    return circuit.gmw_abs(x, return_ltz=return_ltz)


def ltz_and_abs_lt(x, width, return_neg_part: bool = False):
    """Return `(x < 0, |x| < width[, x * (x < 0)])` in one batched pass."""
    backend = active_backend()
    if backend == "fss":
        from prix import fss

        return fss.fss_ltz_and_abs_lt(x, width, return_neg_part=return_neg_part)
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return onehot.onehot_ltz_and_abs_lt(
            x,
            width,
            return_neg_part=return_neg_part,
            f2_monos=(backend == "onehot_3r"),
        )
    from prix import circuit

    return circuit.gmw_ltz_and_abs_lt(x, width, return_neg_part=return_neg_part)


def lt_multi(
    x,
    thresholds,
    thresholds_are_raw: bool = False,
    nbits=None,
    widen: bool = False,
):
    """Return stacked `[x < t_0, ..., x < t_{K-1}]` in one batched pass."""
    backend = active_backend()
    if backend == "fss":
        from prix import fss

        return fss.fss_lt_multi_const(
            x, thresholds, thresholds_are_raw=thresholds_are_raw
        )
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return onehot.onehot_lt_multi(
            x,
            thresholds,
            thresholds_are_raw=thresholds_are_raw,
            nbits=nbits,
            widen=widen,
            f2_monos=(backend == "onehot_3r"),
        )
    from prix import circuit

    return circuit.gmw_lt_multi(
        x, thresholds, thresholds_are_raw=thresholds_are_raw
    )


def max_pairwise(x, y):
    """Return elementwise `max(x, y)`."""
    backend = active_backend()
    if backend == "fss":
        from prix import fss

        return fss.fss_max_pairwise(x, y)
    if backend in ("onehot_3r", "onehot_2r"):
        from prix import onehot

        return y + onehot.onehot_relu(x - y, f2_monos=(backend == "onehot_3r"))
    from prix import circuit

    return circuit.gmw_max_pairwise(x, y)

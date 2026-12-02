#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ring-width probe (study instrumentation, off by default).

PriX computes over Z_{2^64}. To decide whether a smaller ring Z_{2^k}
(e.g. k = 32) would be correct for a workload, it suffices to know the
magnitude of every value at the points where a k-bit ring would first break:

  - ``trunc_prob``  inputs to probabilistic TruncPr [CdH10, EGK+20], which
                    needs |x| < 2^(l-1) with l <= k - 2;
  - ``cmp``         inputs to secure comparisons (DCF/DPF or carry-lookahead),
                    which need |x| < 2^(k-2) for the sign to be meaningful;
  - ``sigma_tr``    inputs to SIGMA's faithful Truncate-Reduce, which need
                    |x| < 2^(k-1).

With ``PRIX_RING_PROBE=1`` (or :func:`enable`) every such value is
reconstructed (an extra opening, so timings and round counts are NOT
meaningful in this mode) and summarised per site. Nothing else changes: results
are bit-identical to an unprobed run. The candidate ring widths come from
``PRIX_RING_BITS`` (comma list, default ``"32"``; 64 evaluates the actual ring).

Empirical truncation detector
-----------------------------
:func:`record_trunc_outcome` is called right AFTER a truncation with the input
shares ``x`` and the output shares ``y``. It reconstructs both (two extra
openings, probe mode only) and counts the elements whose result is wrong, i.e.
``|y - x/d| >= TRUNC_TOL`` (d = divisor, 2^m for a shift). Every correct
truncation path in PriX has ``|y - x/d| < 2``: probabilistic TruncPr is
floor(x/2^m) + {0, 1}, and SIGMA's ARS is round-half-up (or the exact floor
under ``sigma_ars_floor``). A wrap-around
instead is off by ~2^64/d (>= 2^2 for every d <= 2^62), so ``TRUNC_TOL = 2``
separates the two cases exactly; ±1-ulp errors are by design of probabilistic
truncation and are not failures. It also accumulates the PREDICTED failure
count so a driver can compare observation with theory. Only secure
truncation is recorded (PriX rejects local share truncation), so every tag is
``trunc_prob*`` or ``trunc_sigma*``: it never fails for x in
    [-2^(l-1), 2^(l-1)) (l = 62 for PriX's TruncPr, 63 for SIGMA's ARS with a
    2^62 gap); outside, fails w.p. clip((|x| - 2^(l-1)) / 2^l, 0, 1)
(:func:`prob_trunc_fail_prob`). ``range_viol`` counts the elements outside the
range (= ``pred_fail_bound``). Per k: l_k = l - (64 - k).
"""

import math
import os
import warnings

import numpy as np

from prix.runtime.tls import PartyLocal


def _parse_range_env(spec):
    """Parses `PRIX_RANGE_PROBE` into `(enabled, mode)`."""
    if spec is None:
        return False, "record"
    val = str(spec).strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return False, "record"
    if val in ("1", "true", "yes", "on", "record"):
        return True, "record"
    if val in ("warn", "raise"):
        return True, val
    raise ValueError(
        f"PRIX_RANGE_PROBE: expected 0/1/record/warn/raise, got {spec!r}"
    )


def parse_ring_bits(spec):
    """Parses `'32,64'` into sorted, unique ring widths in `[2, 64]`."""
    if spec is None or str(spec).strip() == "":
        spec = "32"
    bits = sorted(
        {int(b) for b in str(spec).replace(" ", "").split(",") if b != ""}
    )
    for b in bits:
        if not 2 <= b <= 64:
            raise ValueError(f"PRIX_RING_BITS: ring width {b} outside [2, 64]")
    return tuple(bits)


ENABLED = os.environ.get("PRIX_RING_PROBE", "0") == "1"
RING_BITS = parse_ring_bits(
    os.environ.get("PRIX_RING_BITS", "32")
)  # candidate ring widths to evaluate
ACTUAL_RING_BITS = 64
# |y - x/d| >= TRUNC_TOL counts as a truncation failure (see module docstring).
TRUNC_TOL = 2.0
# The l of every TruncPr call in prix/ (array, approximations, pipeline).
PROB_TRUNC_L = 62
# SIGMA ARS gap 2^62: x + 2^62 in [0, 2^63) <=> TruncPr condition with l = 63.
SIGMA_ARS_L = 63

_STATS = {}
_TRUNC = {}
_RANGE = {}
_SEQ = {
    "calls": 0,
    "max_abs_x_before": 0.0,
    "first": None,
}  # call order across tags (cascade attribution)

RANGE_ENABLED, RANGE_MODE = _parse_range_env(
    os.environ.get("PRIX_RANGE_PROBE", "0")
)


# Appended to truncation-outcome tags of built-in hooks (stress buckets).
TAG_SUFFIX = ""

# Optional thread-local override installed by `audit_ranges()` so concurrent
# `prix.simulate()` party threads stay isolated from module globals.
_TLS = PartyLocal()


def _tls_ctx():
    return getattr(_TLS, "ctx", None)


def _cur_stats():
    ctx = _tls_ctx()
    return ctx["stats"] if ctx is not None else _STATS


def _cur_trunc():
    ctx = _tls_ctx()
    return ctx["trunc"] if ctx is not None else _TRUNC


def _cur_range():
    ctx = _tls_ctx()
    return ctx["range"] if ctx is not None else _RANGE


def _cur_seq():
    ctx = _tls_ctx()
    return ctx["seq"] if ctx is not None else _SEQ


def _cur_ring_bits():
    ctx = _tls_ctx()
    return ctx["ring_bits"] if ctx is not None else RING_BITS


def _cur_range_mode():
    ctx = _tls_ctx()
    return ctx["range_mode"] if ctx is not None else RANGE_MODE


def enabled():
    """Returns whether the ring-width probe is currently enabled."""
    ctx = _tls_ctx()
    if ctx is not None:
        return bool(ctx["enabled"])
    return ENABLED


def range_enabled():
    """Returns whether the nonlinearity input-domain probe is enabled."""
    ctx = _tls_ctx()
    if ctx is not None:
        return bool(ctx["range_enabled"])
    return RANGE_ENABLED


def push_thread_context(
    *,
    enabled=True,
    range_enabled=True,
    range_mode="record",
    ring_bits=(32, 48, 64),
):
    """Install a thread-local probe context; returns previous context."""
    prev = getattr(_TLS, "ctx", None)
    rb = parse_ring_bits(
        ring_bits
        if isinstance(ring_bits, str)
        else ",".join(map(str, ring_bits))
    )
    mode_norm = str(range_mode).strip().lower()
    if mode_norm not in ("record", "warn", "raise"):
        raise ValueError(
            "range_mode must be 'record', 'warn', or 'raise', "
            f"got {range_mode!r}"
        )
    _TLS.ctx = {
        "enabled": bool(enabled),
        "range_enabled": bool(range_enabled),
        "range_mode": mode_norm,
        "ring_bits": rb,
        "stats": {},
        "trunc": {},
        "range": {},
        "seq": {"calls": 0, "max_abs_x_before": 0.0, "first": None},
    }
    return prev


def pop_thread_context(prev=None):
    """Restore previous thread-local probe context and return popped state."""
    cur = getattr(_TLS, "ctx", None)
    _TLS.ctx = prev
    return cur


def trunc_tag(name):
    """Returns `name + TAG_SUFFIX` for built-in truncation hooks."""
    return name + TAG_SUFFIX


def enable(on=True, ring_bits=None):
    """Enables or disables the ring-width probe at runtime."""
    global ENABLED, RING_BITS
    ENABLED = bool(on)
    if ring_bits is not None:
        RING_BITS = parse_ring_bits(
            ring_bits
            if isinstance(ring_bits, str)
            else ",".join(map(str, ring_bits))
        )


def reset():
    """Resets all accumulated magnitude, truncation, and range statistics."""
    _cur_stats().clear()
    reset_trunc()
    reset_range()


def reset_trunc():
    """Resets accumulated empirical truncation-outcome statistics."""
    _cur_trunc().clear()
    _cur_seq().update(calls=0, max_abs_x_before=0.0, first=None)


def enable_range(on=True, mode="record"):
    """Enables or disables the nonlinearity input-domain probe at runtime.

    Args:
      on: Whether to enable domain probing.
      mode: Action on domain violation: `'record'` (accumulate stats only),
        `'warn'` (also emit `RuntimeWarning`), or `'raise'` (raise
        `ValueError`).
    """
    global RANGE_ENABLED, RANGE_MODE
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("record", "warn", "raise"):
        raise ValueError(
            f"enable_range: mode must be 'record', 'warn', or 'raise', "
            f"got {mode!r}"
        )
    RANGE_ENABLED = bool(on)
    RANGE_MODE = mode_norm


def reset_range():
    """Resets accumulated nonlinearity input-domain statistics."""
    _cur_range().clear()


def stats():
    """Returns per-site element counts, max log2(|x|), and violation counts."""
    out = {}
    for tag, s in _cur_stats().items():
        d = {
            "n": int(s["n"]),
            "calls": int(s["calls"]),
            "max_abs_log2": (math.log2(s["max"]) if s["max"] > 0 else None),
        }
        for k in s["ring_bits"]:
            d[f"viol_k{k}"] = int(s[f"viol_k{k}"])
        d["log2_hist"] = {str(b): int(c) for b, c in sorted(s["hist"].items())}
        out[tag] = d
    return out


def _threshold(tag, k, l_bits=None, **kwargs):
    """Computes `|x|` at or above which a k-bit ring is incorrect for `tag`.

    For TruncPr the default is `l_bits = k - 2` (threshold `2^(k-3)`; `2^61` at
    `k = 64`, matching the `l = 62` used throughout `prix/`). With an explicit
    `l_bits` (or `l`, the `l` of the 64-bit call), the k-bit ring keeps the
    same headroom: `l_k = l_bits - (64 - k)`.
    """
    if "l" in kwargs:
        if l_bits is not None:
            raise TypeError("Specify at most one of 'l_bits' or 'l'")
        l_bits = kwargs.pop("l")
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(
            f"_threshold() got an unexpected keyword argument {bad!r}"
        )
    if tag == "trunc_prob":
        lk = (k - 2) if l_bits is None else int(l_bits) - (ACTUAL_RING_BITS - k)
        return 2.0 ** (lk - 1)
    if tag == "cmp":
        return 2.0 ** (k - 2)
    return 2.0 ** (k - 1)  # sigma_tr


def _open(*shares):
    """Reconstructs int64 share arrays with one `all_reduce`."""
    from prix import communicator as comm

    c = comm.get()
    flat = [np.asarray(s, dtype=np.int64).ravel() for s in shares]
    shapes = [np.shape(s) for s in shares]
    v = np.asarray(
        c.all_reduce(
            np.concatenate(flat) if len(flat) > 1 else flat[0], op="sum"
        ),
        dtype=np.int64,
    )
    out, o = [], 0
    for f, shp in zip(flat, shapes, strict=True):
        out.append(v[o : o + f.size].reshape(shp))
        o += f.size
    return c.get_rank(), out


def record(tag, share):
    """Reconstructs `share` and accumulates magnitude statistics under `tag`."""
    if not enabled():
        return
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return
    rank, (v,) = _open(share)
    v = v.ravel()
    if rank != 0 or v.size == 0:
        return
    a = np.abs(v.astype(np.float64))
    rb = _cur_ring_bits()
    s = _cur_stats().setdefault(
        tag,
        {
            "n": 0,
            "calls": 0,
            "max": 0.0,
            "hist": {},
            "ring_bits": rb,
            **{f"viol_k{k}": 0 for k in rb},
        },
    )
    s["n"] += a.size
    s["calls"] += 1
    s["max"] = max(s["max"], float(a.max()))
    for k in s["ring_bits"]:
        s[f"viol_k{k}"] += int(np.count_nonzero(a >= _threshold(tag, k)))
    b, cnt = np.unique(
        np.floor(np.log2(np.maximum(a, 1.0))).astype(np.int64),
        return_counts=True,
    )
    for bi, ci in zip(b.tolist(), cnt.tolist(), strict=True):
        s["hist"][bi] = s["hist"].get(bi, 0) + ci


# --- Empirical truncation detector ---


def site_kind(tag):
    """Returns `'prob'` for a prob/SIGMA truncation tag; raises otherwise.

    PriX has no other truncation (local share truncation is rejected), so any
    other tag is a typo that would otherwise be scored against no model.
    """
    if tag.startswith("trunc_prob") or tag.startswith("trunc_sigma"):
        return "prob"
    raise ValueError(
        f"unknown truncation site {tag!r}: expected trunc_prob* or trunc_sigma*"
    )


def _bitlen(a):
    """Computes the bit length of `|x|` (exact for `|x| < 2^53`)."""
    return np.where(a >= 1.0, np.floor(np.log2(np.maximum(a, 1.0))) + 1.0, 0.0)


def prob_trunc_fail_prob(abs_x, l_bits):
    """Per-element failure probability of [EGK+20] TruncPr outside its range.

    Computes `clip((|x| - 2^(l-1)) / 2^l, 0, 1)` (as in
    `prix.protocols._prob_trunc_pre/post_reveal`). The opened value is
    `c' = (x + 2^(l-1) + 2^l b + r'') mod 2^(l+1)` with `r''` uniform in
    `[0, 2^l)`; the protocol recovers the carry of `a' + r''`
    (`a' = x + 2^(l-1)`) from bit `l`. For `a'` in `[2^l, 2^(l+1))` that bit is
    wrong iff `a' + r'' >= 2^(l+1)`, i.e. w.p. `(x - 2^(l-1)) / 2^l`;
    symmetrically for `x < -2^(l-1)`; for `|x| >= 3 * 2^(l-1)` it always fails.
    SIGMA's ARS with a `2^62` gap empirically follows the same law with `l = 63`
    (validated by the stress mode of `benchmarks/trunc_failure_study.py`).
    """
    return np.clip(
        (np.asarray(abs_x, dtype=np.float64) - 2.0 ** (l_bits - 1))
        / 2.0**l_bits,
        0.0,
        1.0,
    )


def _range_viol(x, l_bits):
    """Returns whether `x` is outside `[-2^(l-1), 2^(l-1))`."""
    if l_bits - 1 >= 63:
        return np.zeros(np.shape(x), dtype=bool)
    if l_bits - 1 < 0:
        return np.ones(np.shape(x), dtype=bool)
    b = np.int64(1) << np.int64(l_bits - 1)
    return (x < -b) | (x >= b)


def _pop_l_kwarg(kwargs, l_bits):
    if "l" in kwargs:
        if l_bits is not None:
            raise TypeError("Cannot specify both 'l_bits' and 'l'")
        l_bits = kwargs.pop("l")
    if kwargs:
        bad = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected keyword argument(s): {bad}")
    return l_bits


def trunc_outcome_core(
    tag, x, y, divisor, l_bits=None, tol=TRUNC_TOL, ring_bits=None, **kwargs
):
    """Pure-numpy core of :func:`record_trunc_outcome` on reconstructed values.

    `x`: int64 truncation input; `y`: int64 output; `divisor`: positive int or
    int array broadcastable to `x` (`2^m` for a shift by `m`). Returns the
    per-call increments (see `_merge_trunc`).
    """
    l_bits = _pop_l_kwarg(kwargs, l_bits)
    ring_bits = _cur_ring_bits() if ring_bits is None else tuple(ring_bits)
    x = np.asarray(x, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    d = np.asarray(divisor, dtype=np.int64)
    if np.any(d <= 0):
        raise ValueError("record_trunc_outcome: divisor must be positive")
    x, y, d = (a.ravel() for a in np.broadcast_arrays(x, y, d))
    kind = site_kind(tag)
    if l_bits is None:
        l_bits = SIGMA_ARS_L if tag.startswith("trunc_sigma") else PROB_TRUNC_L
    # Exact error without overflow: q = floor(x/d), rem in [0, d);
    # err = (y - q) - rem/d with y - q taken mod 2^64 (signed), which is exact
    # in every non-wrapped case.
    q = np.floor_divide(x, d)
    with np.errstate(over="ignore"):
        rem = x - q * d
        diff = y - q
    err = diff.astype(np.float64) - rem.astype(np.float64) / d.astype(
        np.float64
    )
    aerr = np.abs(err)
    fail = aerr >= tol
    a = np.abs(x.astype(np.float64))
    inc = {
        "kind": kind,
        "n": int(x.size),
        "calls": 1,
        "failures": int(np.count_nonzero(fail)),
        "max_abs_err": float(aerr.max()) if x.size else 0.0,
        "max_abs_err_ok": float(aerr[~fail].max()) if np.any(~fail) else 0.0,
        "max_abs_x": float(a.max()) if x.size else 0.0,
        "l": l_bits,
        "tol": float(tol),
    }
    viol = _range_viol(x, l_bits)
    p = prob_trunc_fail_prob(a, l_bits)
    inc["pred_fail"] = float(p.sum())
    inc["pred_var"] = float((p * (1.0 - p)).sum())
    inc["pred_fail_bound"] = float(
        np.count_nonzero(viol)
    )  # every range violation fails
    inc["range_viol"] = int(np.count_nonzero(viol))
    for k in ring_bits:
        lk = l_bits - (ACTUAL_RING_BITS - k)
        inc[f"viol_k{k}"] = int(np.count_nonzero(_range_viol(x, lk)))
        inc[f"pred_fail_exact_k{k}"] = float(prob_trunc_fail_prob(a, lk).sum())
    inc["fail_in_range"] = int(np.count_nonzero(fail & ~viol))  # must be 0
    inc["fail_out_of_range"] = int(np.count_nonzero(fail & viol))
    if np.any(fail):
        b, cnt = np.unique(
            _bitlen(a[fail]).astype(np.int64), return_counts=True
        )
        inc["fail_bitlen_hist"] = {
            int(bi): int(ci)
            for bi, ci in zip(b.tolist(), cnt.tolist(), strict=True)
        }
    return inc


_SUM_KEYS_SKIP = (
    "kind",
    "l",
    "tol",
    "max_abs_err",
    "max_abs_err_ok",
    "max_abs_x",
    "fail_bitlen_hist",
)


def _merge_trunc(acc, inc):
    """Accumulates per-call increments `inc` into `acc`."""
    if not acc:
        acc.update({k: v for k, v in inc.items() if k != "fail_bitlen_hist"})
        acc["fail_bitlen_hist"] = dict(inc.get("fail_bitlen_hist", {}))
        acc["l_values"] = sorted({inc["l"]}) if inc.get("l") is not None else []
        return acc
    for k, v in inc.items():
        if k in _SUM_KEYS_SKIP:
            continue
        acc[k] = acc.get(k, 0) + v
    for k in ("max_abs_err", "max_abs_err_ok", "max_abs_x"):
        acc[k] = max(acc.get(k, 0.0), inc[k])
    for b, c in inc.get("fail_bitlen_hist", {}).items():
        acc["fail_bitlen_hist"][b] = acc["fail_bitlen_hist"].get(b, 0) + c
    if inc.get("l") is not None and inc["l"] not in acc["l_values"]:
        acc["l_values"] = sorted(acc["l_values"] + [inc["l"]])
    return acc


def record_trunc_outcome_values(
    tag, x, y, divisor, l_bits=None, tol=TRUNC_TOL, **kwargs
):
    """Accumulates one truncation outcome from reconstructed values."""
    l_bits = _pop_l_kwarg(kwargs, l_bits)
    inc = trunc_outcome_core(tag, x, y, divisor, l_bits=l_bits, tol=tol)
    seq = _cur_seq()
    seq["calls"] += 1
    if seq["first"] is None:
        if inc["failures"]:
            seq["first"] = {
                "call": seq["calls"],
                "tag": tag,
                "failures": inc["failures"],
                "n": inc["n"],
                "pred_fail": inc["pred_fail"],
                "max_abs_x": inc["max_abs_x"],
                "max_abs_x_log2": math.log2(inc["max_abs_x"])
                if inc["max_abs_x"] > 0
                else None,
                "max_abs_x_before": seq["max_abs_x_before"],
                "fail_bitlen_hist": {
                    str(b): c
                    for b, c in sorted(inc.get("fail_bitlen_hist", {}).items())
                },
            }
        else:
            seq["max_abs_x_before"] = max(
                seq["max_abs_x_before"], inc["max_abs_x"]
            )
    _merge_trunc(_cur_trunc().setdefault(tag, {}), inc)


def trunc_first_failure():
    """Returns the first truncation call that had a failure, or `None`.

    Once one truncation fails, its garbage output (`|x| ~ 2^(64-m)`) feeds
    later truncations, which then fail with probability `~1/2` each; per-site
    counts after that point measure the cascade, not independent wrap-arounds.
    Includes the total number of calls and the largest `|x|` seen before.
    """
    seq = _cur_seq()
    return (
        None
        if seq["first"] is None
        else {**seq["first"], "total_calls": seq["calls"]}
    )


def record_trunc_outcome(
    tag,
    x_share,
    y_share,
    divisor_or_bits,
    l_bits=None,
    bits=False,
    tol=TRUNC_TOL,
    **kwargs,
):
    """Empirical truncation-failure detector; call after `y = trunc(x)`.

    `x_share`/`y_share`: this party's int64 shares of the input/output;
    `divisor_or_bits`: the integer divisor (int or int array) or, with
    `bits=True`, the shift `m` (divisor `2^m`); `l_bits` (or `l`): the TruncPr
    parameter for prob-truncation tags. No-op unless the probe is enabled; when
    enabled it costs one extra opening of `(x, y)` per call and must be called
    by every party.
    """
    l_bits = _pop_l_kwarg(kwargs, l_bits)
    if not enabled():
        return
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return
    d = (1 << int(divisor_or_bits)) if bits else divisor_or_bits
    if not np.isscalar(d):
        d = np.asarray(d, dtype=np.int64)
    rank, (x, y) = _open(x_share, y_share)
    if rank != 0 or x.size == 0:
        return
    record_trunc_outcome_values(tag, x, y, d, l_bits=l_bits, tol=tol)


def trunc_outcomes():
    """Per-tag accumulated detector results (plain dict, JSON-serialisable)."""
    out = {}
    for tag, s in _cur_trunc().items():
        d = dict(s)
        d["fail_bitlen_hist"] = {
            str(b): int(c)
            for b, c in sorted(s.get("fail_bitlen_hist", {}).items())
        }
        d["observed_rate"] = (d["failures"] / d["n"]) if d.get("n") else None
        d["predicted_rate"] = (d["pred_fail"] / d["n"]) if d.get("n") else None
        out[tag] = d
    return out


# --- Nonlinearity input-domain probe ---


def record_range_values(
    tag, x, lo, hi, inclusive_hi=False, *, rank=0, warn_or_raise=True
):
    """Accumulates domain-violation stats for reconstructed float values `x`."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return
    below = int(np.count_nonzero(arr < float(lo))) if lo is not None else 0
    if hi is not None:
        hi_f = float(hi)
        above = int(
            np.count_nonzero(arr > hi_f if inclusive_hi else arr >= hi_f)
        )
    else:
        above = 0
    viol = below + above
    x_min = float(arr.min())
    x_max = float(arr.max())
    s = _cur_range().setdefault(
        tag,
        {
            "n": 0,
            "calls": 0,
            "violations": 0,
            "below_lo": 0,
            "above_hi": 0,
            "min_x": x_min,
            "max_x": x_max,
            "lo": float(lo) if lo is not None else None,
            "hi": float(hi) if hi is not None else None,
            "inclusive_hi": bool(inclusive_hi),
        },
    )
    s["n"] += int(arr.size)
    s["calls"] += 1
    s["violations"] += viol
    s["below_lo"] += below
    s["above_hi"] += above
    s["min_x"] = min(s["min_x"], x_min)
    s["max_x"] = max(s["max_x"], x_max)
    s["lo"] = float(lo) if lo is not None else None
    s["hi"] = float(hi) if hi is not None else None
    s["inclusive_hi"] = bool(inclusive_hi)

    if viol > 0 and warn_or_raise:
        lo_str = "-inf" if lo is None else f"{float(lo):g}"
        hi_str = "inf" if hi is None else f"{float(hi):g}"
        rbr = "]" if (inclusive_hi or hi is None) else ")"
        msg = (
            f"Domain violation at {tag!r}: {viol}/{arr.size} elements outside "
            f"[{lo_str}, {hi_str}{rbr} (observed [{x_min:.6g}, {x_max:.6g}])"
        )
        rmode = _cur_range_mode()
        if rmode == "raise":
            raise ValueError(msg)
        if rmode == "warn" and rank == 0:
            warnings.warn(msg, RuntimeWarning, stacklevel=3)


def record_range(tag, arr_or_share, lo, hi, scale=None, inclusive_hi=False):
    """Reconstructs `arr_or_share` and checks real values against `[lo, hi)`.

    No-op unless `range_enabled()` is True (`PRIX_RANGE_PROBE=1`,
    :func:`enable_range`, or :func:`prix.diagnostics.audit_ranges`). When
    enabled, reconstructs the secret-shared input via one extra `all_reduce`
    across all parties (so timings and round counts are not meaningful while
    probing) and records per-site domain statistics.
    """
    if not range_enabled():
        return
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode():
        return
    if hasattr(arr_or_share, "share"):
        share = arr_or_share.share
        if scale is None:
            scale = float(1 << int(arr_or_share.precision))
    else:
        share = arr_or_share
        if scale is None:
            from prix.config import cfg

            scale = float(1 << int(cfg.encoder.precision_bits))
    rank, (v,) = _open(share)
    if v.size == 0:
        return
    x = v.astype(np.float64) / float(scale)
    record_range_values(tag, x, lo, hi, inclusive_hi=inclusive_hi, rank=rank)


def range_stats():
    """Returns per-site accumulated nonlinearity domain statistics."""
    out = {}
    for tag, s in _cur_range().items():
        d = dict(s)
        d["violation_rate"] = (d["violations"] / d["n"]) if d.get("n") else 0.0
        out[tag] = d
    return out

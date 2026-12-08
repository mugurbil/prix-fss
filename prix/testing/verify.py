#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Automated protocol verification harness (`prix.testing`).

Provides one-line verification for custom and built-in approximations,
comparisons, truncations, and presets:
  - Numerical accuracy vs `float64` reference across grids & edge shapes
  - Dealer-mode parity across `online`, `offline`, `simulated`
  - Zero-compute symbolic cost parity (`estimate_cost()` vs real execution)
  - Statistical view-independence smoke test (bug-catching check for
    unmasked openings or deterministic share leaks; NOT a formal security proof)
  - Optional autograd finite-difference gradient check and 3-party check
"""

import copy
import dataclasses
import json
import math

import numpy as np

import prix
from prix.approximations.registry import _FN_TO_CFG_SECTION
import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import reset_preproc_stats
from prix.diagnostics.cost_model import estimate_cost
from prix.diagnostics.cost_model import meta_array


def _ref_erf(x):
    try:
        from scipy.special import erf as sp_erf

        return sp_erf(x)
    except ImportError:
        return np.vectorize(math.erf, otypes=[np.float64])(x)


def _ref_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _ref_gelu(x):
    return 0.5 * x * (1.0 + _ref_erf(x / math.sqrt(2.0)))


def _ref_silu(x):
    return x * _ref_sigmoid(x)


def _ref_softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _ref_log_softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))
    return x - lse


def _ref_layernorm(x):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5)


_REFERENCE_FNS = {
    "gelu": _ref_gelu,
    "silu": _ref_silu,
    "sigmoid": _ref_sigmoid,
    "tanh": np.tanh,
    "erf": _ref_erf,
    "exp": np.exp,
    "log": np.log,
    "reciprocal": lambda x: 1.0 / x,
    "sqrt": np.sqrt,
    "inv_sqrt": lambda x: 1.0 / np.sqrt(x),
    "sin": np.sin,
    "cos": np.cos,
    "cossin": lambda x: (np.cos(x), np.sin(x)),
    "softmax": _ref_softmax,
    "log_softmax": _ref_log_softmax,
    "layernorm": _ref_layernorm,
    "max": lambda x: np.max(x, axis=-1),
}

_DEFAULT_DOMAINS = {
    "gelu": (-5.0, 5.0),
    "silu": (-5.0, 5.0),
    "sigmoid": (-5.0, 5.0),
    "tanh": (-4.0, 4.0),
    "erf": (-3.5, 3.5),
    "exp": (-6.0, 0.0),
    "log": (0.25, 8.0),
    "reciprocal": (0.5, 8.0),
    "sqrt": (0.25, 16.0),
    "inv_sqrt": (0.25, 16.0),
    "sin": (-3.0, 3.0),
    "cos": (-3.0, 3.0),
    "cossin": (-3.0, 3.0),
    "softmax": (-4.0, 4.0),
    "log_softmax": (-4.0, 4.0),
    "layernorm": (-4.0, 4.0),
    "max": (-6.0, 6.0),
}


@dataclasses.dataclass
class VerificationCheck:
    """Result of one verification check in a `VerificationReport`."""

    name: str
    passed: bool
    summary: str
    details: dict = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize this check to a JSON-safe dict."""
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "summary": self.summary,
            "details": dict(self.details),
        }


@dataclasses.dataclass
class VerificationReport:
    """Aggregated result from `prix.testing.verify_*`."""

    target: str
    checks: list[VerificationCheck]

    @property
    def passed(self) -> bool:
        """True iff every executed check passed."""
        return all(c.passed for c in self.checks)

    def __getitem__(self, name: str) -> VerificationCheck:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(f"No check named {name!r}")

    def assert_passed(self) -> "VerificationReport":
        """Raise `AssertionError` with full summary if any check failed."""
        if not self.passed:
            raise AssertionError(self.summary())
        return self

    def summary(self, *, fmt="text") -> str:
        """Render a text or Markdown verification table."""
        status = "PASS" if self.passed else "FAIL"
        headers = ["Check", "Status", "Details"]
        rows = [
            [c.name, "PASS" if c.passed else "FAIL", c.summary]
            for c in self.checks
        ]
        if fmt == "markdown":
            lines = [
                f"### Verification: `{self.target}` ({status})",
                "| " + " | ".join(headers) + " |",
                "| --- | --- | --- |",
            ]
            for r in rows:
                lines.append("| " + " | ".join(r) + " |")
            return "\n".join(lines)
        w0 = max([len(headers[0]), *(len(r[0]) for r in rows)])
        w1 = max([len(headers[1]), *(len(r[1]) for r in rows)])
        lines = [
            f"Verification: {self.target} [{status}]",
            f"{headers[0]:<{w0}}  {headers[1]:<{w1}}  {headers[2]}",
            "-" * (w0 + w1 + 44),
        ]
        for r in rows:
            lines.append(f"{r[0]:<{w0}}  {r[1]:<{w1}}  {r[2]}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize report to a plain JSON-safe dictionary."""
        return {
            "target": self.target,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }

    def to_json(self, indent=2) -> str:
        """Serialize report to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _apply_approx_op(x, fn_name):
    if fn_name == "layernorm":
        from prix.approximations import layernorm

        w = np.ones((x.shape[-1],), dtype=np.float32)
        b = np.zeros((x.shape[-1],), dtype=np.float32)
        return layernorm(x, w, b, eps=1e-5)
    if fn_name == "max":
        res = x.max(dim=-1)
        return res[0] if isinstance(res, tuple) else res
    if fn_name in ("softmax", "log_softmax"):
        return getattr(x, fn_name)(dim=-1)
    return getattr(x, fn_name)()


def _reconstruct_result(res):
    if isinstance(res, tuple):
        return tuple(np.asarray(r.reconstruct(), dtype=np.float64) for r in res)
    return np.asarray(res.reconstruct(), dtype=np.float64)


def _result_diff_metrics(got, expected):
    if isinstance(got, tuple):
        diffs = [
            np.abs(
                np.asarray(g, dtype=np.float64)
                - np.asarray(e, dtype=np.float64)
            )
            for g, e in zip(got, expected, strict=True)
        ]
        flat = np.concatenate([d.ravel() for d in diffs])
    else:
        flat = np.abs(
            np.asarray(got, dtype=np.float64)
            - np.asarray(expected, dtype=np.float64)
        ).ravel()
    return {
        "max_abs_err": float(np.max(flat)) if flat.size else 0.0,
        "mean_abs_err": float(np.mean(flat)) if flat.size else 0.0,
        "p99_abs_err": float(np.percentile(flat, 99)) if flat.size else 0.0,
    }


def _check_view_independence(
    op_fn,
    x_a_np,
    x_b_np,
    *,
    mode,
    overrides,
    world_size=2,
    trials=8,
    base_seed=100,
):
    """Statistical smoke test for obvious share or wire leakage.

    This is a bug-catching sanity check (NOT a formal cryptographic proof).
    It flags protocols that accidentally open secret inputs unmasked or return
    deterministic/plaintext shares on a single party.
    """
    shares_a = []
    shares_b = []
    wire_leaks = 0
    total_wire_checks = 0
    plain_share_hits = 0

    for t in range(int(trials)):
        seed_t = int(base_seed) + t * 17
        pair = []
        for x_np in (x_a_np, x_b_np):
            enc_target = np.round(
                x_np * (1 << int(cfg.encoder.precision_bits))
            ).astype(np.int64)

            def _worker(_x=x_np):
                c = comm.get()
                rank = c.get_rank()
                wire_vals = []
                orig_ar = c.all_reduce

                def _record_opened(val):
                    if isinstance(val, (list, tuple)):
                        for item in val:
                            _record_opened(item)
                        return
                    try:
                        wire_vals.append(
                            np.asarray(val, dtype=np.int64).ravel()
                        )
                    except Exception:  # noqa: BLE001
                        pass

                def _spy_ar(arr, op="sum", batched=False, async_op=False):
                    res = orig_ar(
                        arr, op=op, batched=batched, async_op=async_op
                    )
                    if rank == 0:
                        if async_op and isinstance(res, comm.AsyncCommHandle):
                            orig_wait = res._wait_fn

                            def _wrapped_wait():
                                val = orig_wait()
                                _record_opened(val)
                                return val

                            res._wait_fn = _wrapped_wait
                        else:
                            _record_opened(res)
                    return res

                c.all_reduce = _spy_ar
                try:
                    x_arr = prix.array(_x, src=0)
                    y_arr = op_fn(x_arr)
                finally:
                    c.all_reduce = orig_ar

                y_main = y_arr[0] if isinstance(y_arr, tuple) else y_arr
                sh0 = np.asarray(y_main.share, dtype=np.int64).ravel()
                plain = np.asarray(
                    y_main.reconstruct(), dtype=np.float64
                ).ravel()
                if rank == 0:
                    return (
                        sh0,
                        plain,
                        wire_vals,
                        int(y_main.precision),
                    )
                return None

            res0 = prix.simulate(
                _worker,
                world_size=world_size,
                mode=mode,
                overrides=overrides,
                seed=seed_t,
            )
            sh0, plain, wire_vals, y_prec = res0
            enc_plain = np.round(plain * (1 << y_prec)).astype(np.int64)
            # Check if rank-0 share equals plaintext output directly.
            if (
                sh0.size >= 4
                and enc_plain.size == sh0.size
                and np.all(np.abs(sh0 - enc_plain) <= 4)
                and np.any(enc_plain != 0)
            ):
                plain_share_hits += 1
            # Check if any opened wire vector matches encoded secret input x.
            x_flat = enc_target.ravel()
            for wv in wire_vals:
                if wv.size == x_flat.size and x_flat.size >= 8:
                    total_wire_checks += 1
                    if np.all(wv == x_flat) or np.all(wv == -x_flat):
                        wire_leaks += 1
            pair.append(sh0)
        shares_a.append(pair[0])
        shares_b.append(pair[1])

    # Normalize int64 shares to [-1, 1] and compare empirical means between x_A
    # and x_B. Uniform random int64 shares have mean 0, std = 1/sqrt(3) ~ 0.58.
    sa = np.concatenate(shares_a).astype(np.float64) / float(2**63)
    sb = np.concatenate(shares_b).astype(np.float64) / float(2**63)
    n = max(1, min(sa.size, sb.size))
    # Standard error of difference of two uniform[-1, 1] sample means.
    se_uniform = math.sqrt(2.0 / (3.0 * n))
    z_score = abs(float(np.mean(sa) - np.mean(sb))) / max(se_uniform, 1e-12)
    # Also detect zero-variance (constant) shares across trials.
    std_a = float(np.std(sa))
    std_b = float(np.std(sb))
    constant_share = (std_a < 1e-6 and std_b < 1e-6) and n >= 16

    ok = (
        wire_leaks == 0
        and plain_share_hits == 0
        and not constant_share
        and z_score < 6.0
    )
    reasons = []
    if wire_leaks > 0:
        reasons.append(f"{wire_leaks} unmasked input opening(s) detected")
    if plain_share_hits > 0:
        reasons.append(
            f"rank-0 share matched plaintext in {plain_share_hits} trial(s)"
        )
    if constant_share:
        reasons.append("rank-0 share has near-zero variance across trials")
    if z_score >= 6.0:
        reasons.append(f"share distribution shift z={z_score:.2f} >= 6.0")
    summary = (
        f"smoke-test OK (z={z_score:.2f}, std={std_a:.2f}, "
        f"wire_checks={total_wire_checks}; not a formal proof)"
        if ok
        else "; ".join(reasons)
    )
    return VerificationCheck(
        name="view_independence",
        passed=ok,
        summary=summary,
        details={
            "z_score": float(z_score),
            "std_a": std_a,
            "std_b": std_b,
            "wire_leaks": wire_leaks,
            "plain_share_hits": plain_share_hits,
            "constant_share": constant_share,
            "trials": int(trials),
            "disclaimer": (
                "Statistical bug-catching smoke test, not a formal proof."
            ),
        },
    )


def _run_dealer_and_symbolic_checks(
    op_fn,
    x_np,
    *,
    mode,
    overrides,
    world_size=2,
    check_dealers=("online", "offline", "simulated"),
    check_symbolic=True,
    seed=42,
):
    """Shared dealer-parity and symbolic-parity verification checks."""
    from prix import dealer as dealer_mod
    from prix.diagnostics.breakdown import breakdown

    checks = []
    dealer_results = {}
    for dlr in check_dealers:
        dlr_ov = dict(overrides or {})
        if dlr == "simulated":
            dlr_ov["mpc.simulated_dealer"] = True

        if dlr in ("offline", "files"):
            # Trace -> generate -> codec -> replay single-use offline bundle.
            from prix.dealer.bundle_gen import _trace_party
            from prix.dealer.bundle_replay import Trace

            trace_ov = dict(overrides or {})
            trace_ov["mpc.simulated_dealer"] = True
            tr_json = prix.simulate(
                _trace_party,
                lambda: op_fn(prix.array(x_np, src=0)),
                world_size=world_size,
                mode=mode,
                overrides=trace_ov,
                dealer="simulated",
                seed=seed,
            )
            tr = Trace.from_json(tr_json)
            with prix.override_mode(mode, overrides=overrides):
                _, batches = dealer_mod.generate(tr, n=1)
                bundle_bytes = [dealer_mod.dumps(b) for b in batches[0]]

            def _replay_worker(_bundles=bundle_bytes):
                c = comm.get()
                rank = c.get_rank()
                bundle = dealer_mod.loads(_bundles[rank])
                with dealer_mod.replay(bundle):
                    x_arr = prix.array(x_np, src=0)
                    c.reset_communication_stats()
                    reset_preproc_stats()
                    with breakdown() as bd:
                        y_arr = op_fn(x_arr)
                val = _reconstruct_result(y_arr)
                if rank == 0:
                    return {
                        "rounds": int(bd.result.total.rounds),
                        "online_bytes": int(bd.result.total.online_bytes),
                        "preproc_bytes_l128": float(
                            bd.result.total.preproc_bytes_l128
                        ),
                        "val": val,
                    }
                return None

            dealer_results[dlr] = prix.simulate(
                _replay_worker,
                world_size=world_size,
                mode=mode,
                overrides=dlr_ov,
                dealer="files",
                seed=seed,
            )
            continue

        def _worker():
            x_arr = prix.array(x_np, src=0)
            c = comm.get()
            c.reset_communication_stats()
            reset_preproc_stats()
            with breakdown() as bd:
                y_arr = op_fn(x_arr)
            val = _reconstruct_result(y_arr)
            if c.get_rank() == 0:
                return {
                    "rounds": int(bd.result.total.rounds),
                    "online_bytes": int(bd.result.total.online_bytes),
                    "preproc_bytes_l128": float(
                        bd.result.total.preproc_bytes_l128
                    ),
                    "val": val,
                }
            return None

        dealer_results[dlr] = prix.simulate(
            _worker,
            world_size=world_size,
            mode=mode,
            overrides=dlr_ov,
            dealer=dlr,
            seed=seed,
        )

    if len(dealer_results) >= 2:
        names = list(dealer_results)
        ref = dealer_results[names[0]]
        mismatches = []
        max_val_diff = 0.0
        for name in names[1:]:
            cur = dealer_results[name]
            if cur["rounds"] != ref["rounds"]:
                mismatches.append(
                    f"{name} rounds={cur['rounds']} != "
                    f"{names[0]} {ref['rounds']}"
                )
            if cur["online_bytes"] != ref["online_bytes"]:
                mismatches.append(
                    f"{name} bytes={cur['online_bytes']} != "
                    f"{names[0]} {ref['online_bytes']}"
                )
            dm = _result_diff_metrics(cur["val"], ref["val"])["max_abs_err"]
            max_val_diff = max(max_val_diff, dm)
        # Allow tiny 1-2 ulp probabilistic-truncation jitter between different
        # dealer PRG streams, while catching real value divergence.
        val_ok = max_val_diff <= 1e-2
        if not val_ok:
            mismatches.append(
                f"max output diff across dealers = {max_val_diff:.3e}"
            )
        ok = len(mismatches) == 0
        checks.append(
            VerificationCheck(
                name="dealer_parity",
                passed=ok,
                summary=(
                    f"{'/'.join(names)} match "
                    f"(rounds={ref['rounds']}, bytes={ref['online_bytes']}, "
                    f"max_diff={max_val_diff:.2e})"
                    if ok
                    else "; ".join(mismatches)
                ),
                details={
                    "dealers": {
                        k: {
                            "rounds": v["rounds"],
                            "online_bytes": v["online_bytes"],
                            "preproc_bytes_l128": v["preproc_bytes_l128"],
                        }
                        for k, v in dealer_results.items()
                    },
                    "max_val_diff": max_val_diff,
                },
            )
        )

    if check_symbolic:
        ref = next(iter(dealer_results.values())) if dealer_results else None
        if ref is None:

            def _worker_ref():
                x_arr = prix.array(x_np, src=0)
                c = comm.get()
                c.reset_communication_stats()
                reset_preproc_stats()
                with breakdown() as bd:
                    op_fn(x_arr)
                if c.get_rank() == 0:
                    return {
                        "rounds": int(bd.result.total.rounds),
                        "online_bytes": int(bd.result.total.online_bytes),
                        "preproc_bytes_l128": float(
                            bd.result.total.preproc_bytes_l128
                        ),
                    }
                return None

            ref = prix.simulate(
                _worker_ref,
                world_size=world_size,
                mode=mode,
                overrides=overrides,
                seed=seed,
            )

        est = estimate_cost(
            lambda: op_fn(meta_array(x_np.shape)),
            mode=mode,
            overrides=overrides,
            world_size=world_size,
        )
        ok_r = est.rounds == ref["rounds"]
        ok_b = est.online_bytes == ref["online_bytes"]
        ok_p = abs(est.preproc_bytes_l128 - ref["preproc_bytes_l128"]) <= 1.0
        ok = ok_r and ok_b and ok_p
        checks.append(
            VerificationCheck(
                name="symbolic_parity",
                passed=ok,
                summary=(
                    f"exact match (rounds={est.rounds}, "
                    f"bytes={est.online_bytes}, "
                    f"preproc_l128={est.preproc_bytes_l128:.0f} B)"
                    if ok
                    else (
                        f"mismatch: est=({est.rounds}r, {est.online_bytes}B, "
                        f"{est.preproc_bytes_l128:.0f}B pre) vs "
                        f"real=({ref['rounds']}r, {ref['online_bytes']}B, "
                        f"{ref['preproc_bytes_l128']:.0f}B pre)"
                    )
                ),
                details={
                    "est_rounds": est.rounds,
                    "real_rounds": ref["rounds"],
                    "est_bytes": est.online_bytes,
                    "real_bytes": ref["online_bytes"],
                    "est_preproc_l128": est.preproc_bytes_l128,
                    "real_preproc_l128": ref["preproc_bytes_l128"],
                },
            )
        )
    return checks


def verify_approximation(
    fn_name,
    method_name,
    *,
    reference=None,
    domain=None,
    num_points=48,
    max_abs_err=0.05,
    mean_abs_err=None,
    base_mode="spline",
    overrides=None,
    world_size=2,
    check_dealers=("online", "offline", "simulated"),
    check_symbolic=True,
    check_leakage=True,
    check_autograd=False,
    autograd_tol=0.1,
    check_3pc=False,
    leakage_trials=8,
    seed=42,
) -> VerificationReport:
    """Run a comprehensive verification suite on an approximation method.

    Args:
      fn_name: PriX nonlinearity name (e.g. `"gelu"`, `"exp"`, `"sigmoid"`).
      method_name: Method name (built-in or registered via
        `@prix.register_approximation`).
      reference: Optional `float64` reference callable `f(x_np)`; defaults to
        PriX's exact `float64` reference for `fn_name`.
      domain: `(lo, hi)` test domain (defaults to a sensible range per op).
      num_points: Number of grid points for accuracy evaluation (default 48).
      max_abs_err: Maximum allowed absolute error vs `float64` reference.
      mean_abs_err: Optional maximum allowed mean absolute error.
      base_mode: Base preset to apply `functions.<section>.method` onto.
      overrides: Extra config overrides (e.g. method-specific hyperparameters).
      world_size: Number of MPC parties (default 2).
      check_dealers: Dealer modes to verify for round/byte/output parity.
      check_symbolic: Verify `estimate_cost()` matches real rounds/bytes.
      check_leakage: Run statistical view-independence smoke test.
      check_autograd: Verify `prix.grad` matches finite differences.
      autograd_tol: Max gradient error tolerance when `check_autograd=True`.
      check_3pc: Also test accuracy at `world_size=3`.
      leakage_trials: Number of randomized trials for leakage smoke test.
      seed: Deterministic simulation seed.
    """
    fn_key = str(fn_name).strip()
    if fn_key not in _FN_TO_CFG_SECTION:
        raise ValueError(
            f"Unknown function {fn_name!r}; expected one of "
            f"{sorted(_FN_TO_CFG_SECTION)}"
        )
    sec = _FN_TO_CFG_SECTION[fn_key]
    ref_fn = reference if reference is not None else _REFERENCE_FNS[fn_key]
    lo, hi = (
        _DEFAULT_DOMAINS[fn_key]
        if domain is None
        else (float(domain[0]), float(domain[1]))
    )
    eff_overrides = dict(overrides or {})
    eff_overrides[f"functions.{sec}.method"] = str(method_name)

    # Build grid + edge points (include 0 if inside domain; 2D for row ops).
    if fn_key in ("softmax", "log_softmax", "layernorm", "max"):
        rng = np.random.default_rng(int(seed))
        x_grid = rng.uniform(lo, hi, size=(4, max(6, int(num_points) // 4)))
        x_odd = rng.uniform(lo, hi, size=(3, 5))
    else:
        pts = np.linspace(lo, hi, int(num_points), dtype=np.float64)
        if lo < 0.0 < hi and not np.any(np.isclose(pts, 0.0)):
            pts[len(pts) // 2] = 0.0
        x_grid = pts
        x_odd = np.linspace(lo, hi, 15, dtype=np.float64).reshape(3, 5)

    def op_fn(x):
        return _apply_approx_op(x, fn_key)

    checks: list[VerificationCheck] = []

    # 1. Numerical accuracy on grid + odd 2D shape.
    def _acc_worker():
        y1 = _reconstruct_result(op_fn(prix.array(x_grid, src=0)))
        y2 = _reconstruct_result(op_fn(prix.array(x_odd, src=0)))
        return (y1, y2) if comm.get().get_rank() == 0 else None

    got_grid, got_odd = prix.simulate(
        _acc_worker,
        world_size=world_size,
        mode=base_mode,
        overrides=eff_overrides,
        seed=seed,
    )
    m_grid = _result_diff_metrics(got_grid, ref_fn(x_grid))
    m_odd = _result_diff_metrics(got_odd, ref_fn(x_odd))
    max_e = max(m_grid["max_abs_err"], m_odd["max_abs_err"])
    mean_e = max(m_grid["mean_abs_err"], m_odd["mean_abs_err"])
    acc_ok = max_e <= float(max_abs_err) and (
        mean_abs_err is None or mean_e <= float(mean_abs_err)
    )
    checks.append(
        VerificationCheck(
            name="accuracy",
            passed=acc_ok,
            summary=(
                f"max_err={max_e:.3e} (tol={max_abs_err:.3e}), "
                f"mean_err={mean_e:.3e}, p99={m_grid['p99_abs_err']:.3e}"
            ),
            details={"grid": m_grid, "odd_shape": m_odd, "domain": [lo, hi]},
        )
    )

    # 2 & 3. Dealer parity + Symbolic parity.
    checks.extend(
        _run_dealer_and_symbolic_checks(
            op_fn,
            x_odd,
            mode=base_mode,
            overrides=eff_overrides,
            world_size=world_size,
            check_dealers=check_dealers,
            check_symbolic=check_symbolic,
            seed=seed,
        )
    )

    # 4. Statistical view-independence smoke test.
    if check_leakage:
        if fn_key in ("softmax", "log_softmax", "layernorm", "max"):
            x_a = np.full((4, 8), lo, dtype=np.float64)
            x_a[:, -1] = hi
            x_b = np.full((4, 8), hi, dtype=np.float64)
            x_b[:, 0] = lo
        else:
            x_a = np.full((32,), lo, dtype=np.float64)
            x_b = np.full((32,), hi, dtype=np.float64)
        with prix.override_mode(base_mode, overrides=eff_overrides):
            checks.append(
                _check_view_independence(
                    op_fn,
                    x_a,
                    x_b,
                    mode=base_mode,
                    overrides=eff_overrides,
                    world_size=world_size,
                    trials=leakage_trials,
                    base_seed=int(seed) + 100,
                )
            )

    # 5. Optional autograd gradient check.
    if check_autograd:
        eps = 1e-4
        pad = 0.05 * (hi - lo)
        if fn_key in ("softmax", "log_softmax", "layernorm", "max"):
            x_ag = np.linspace(
                lo + pad, hi - pad, 12, dtype=np.float64
            ).reshape(3, 4)
        else:
            x_ag = np.linspace(lo + pad, hi - pad, 10, dtype=np.float64)

        def _ag_worker():
            xa = prix.array(x_ag, src=0, requires_grad=True)
            y = op_fn(xa)
            y_main = y[0] if isinstance(y, tuple) else y
            loss = (y_main * y_main).sum()
            loss.backward()
            g = np.asarray(xa.grad.reconstruct(), dtype=np.float64)
            return g if comm.get().get_rank() == 0 else None

        got_grad = prix.simulate(
            _ag_worker,
            world_size=world_size,
            mode=base_mode,
            overrides=eff_overrides,
            seed=seed,
        )
        # Central finite differences of sum(ref(x)^2).
        fd_grad = np.zeros_like(x_ag, dtype=np.float64)
        for idx in np.ndindex(x_ag.shape):
            xp = x_ag.copy()
            xm = x_ag.copy()
            xp[idx] += eps
            xm[idx] -= eps
            rp = ref_fn(xp)
            rm = ref_fn(xm)
            rp = rp[0] if isinstance(rp, tuple) else rp
            rm = rm[0] if isinstance(rm, tuple) else rm
            fd_grad[idx] = (np.sum(rp * rp) - np.sum(rm * rm)) / (2.0 * eps)
        g_err = float(np.max(np.abs(got_grad - fd_grad)))
        ag_ok = g_err <= float(autograd_tol)
        checks.append(
            VerificationCheck(
                name="autograd",
                passed=ag_ok,
                summary=f"max_grad_err={g_err:.3e} (tol={autograd_tol:.3e})",
                details={"max_grad_err": g_err, "tol": float(autograd_tol)},
            )
        )

    # 6. Optional 3-party check.
    if check_3pc:

        def _w3():
            y = _reconstruct_result(op_fn(prix.array(x_odd, src=0)))
            return y if comm.get().get_rank() == 0 else None

        got3 = prix.simulate(
            _w3,
            world_size=3,
            mode=base_mode,
            overrides=eff_overrides,
            seed=seed,
        )
        m3 = _result_diff_metrics(got3, ref_fn(x_odd))
        ok3 = m3["max_abs_err"] <= float(max_abs_err)
        checks.append(
            VerificationCheck(
                name="multi_party_3pc",
                passed=ok3,
                summary=(
                    f"3PC max_err={m3['max_abs_err']:.3e} "
                    f"(tol={max_abs_err:.3e})"
                ),
                details=m3,
            )
        )

    return VerificationReport(
        target=f"approximation:{fn_key}/{method_name}", checks=checks
    )


def verify_comparison(
    cmp_name,
    *,
    domain=(-8.0, 8.0),
    num_points=32,
    base_mode="curl",
    overrides=None,
    world_size=2,
    check_dealers=("online", "simulated"),
    check_symbolic=True,
    check_leakage=True,
    leakage_trials=8,
    seed=42,
) -> VerificationReport:
    """Verify a custom or built-in comparison backend (`mpc.cmp`)."""
    from prix import comparisons

    eff_overrides = dict(overrides or {})
    eff_overrides["mpc.cmp"] = str(cmp_name)
    lo, hi = float(domain[0]), float(domain[1])
    pts = np.linspace(lo, hi, int(num_points), dtype=np.float64)
    pts[len(pts) // 2] = 0.0
    x_2d = np.linspace(lo, hi, 12, dtype=np.float64).reshape(3, 4)

    checks: list[VerificationCheck] = []

    def _acc_worker():
        xa = prix.array(pts, src=0)
        ltz_v = np.asarray(comparisons.ltz(xa).reconstruct(), dtype=np.float64)
        rel_v = np.asarray(comparisons.relu(xa).reconstruct(), dtype=np.float64)
        eqz_v = np.asarray(comparisons.eqz(xa).reconstruct(), dtype=np.float64)
        ltm_v = np.asarray(
            comparisons.lt_multi(xa, [-2.0, 0.0, 2.0]).reconstruct(),
            dtype=np.float64,
        )
        x_b = prix.array(pts[::-1].copy(), src=0)
        mp_v = np.asarray(
            comparisons.max_pairwise(xa, x_b).reconstruct(), dtype=np.float64
        )
        if comm.get().get_rank() == 0:
            return ltz_v, rel_v, eqz_v, ltm_v, mp_v
        return None

    ltz_v, rel_v, eqz_v, ltm_v, mp_v = prix.simulate(
        _acc_worker,
        world_size=world_size,
        mode=base_mode,
        overrides=eff_overrides,
        seed=seed,
    )
    e_ltz = float(np.max(np.abs(ltz_v - (pts < 0.0).astype(np.float64))))
    e_rel = float(np.max(np.abs(rel_v - np.maximum(pts, 0.0))))
    e_eqz = float(np.max(np.abs(eqz_v - (pts == 0.0).astype(np.float64))))
    exp_ltm = np.stack(
        [(pts < t).astype(np.float64) for t in (-2.0, 0.0, 2.0)], axis=0
    )
    e_ltm = float(np.max(np.abs(ltm_v - exp_ltm)))
    e_mp = float(np.max(np.abs(mp_v - np.maximum(pts, pts[::-1]))))
    acc_ok = (
        e_ltz == 0.0
        and e_eqz == 0.0
        and e_ltm == 0.0
        and e_rel <= 1e-3
        and e_mp <= 1e-3
    )
    checks.append(
        VerificationCheck(
            name="accuracy",
            passed=acc_ok,
            summary=(
                f"ltz={e_ltz:.1e}, eqz={e_eqz:.1e}, relu={e_rel:.2e}, "
                f"lt_multi={e_ltm:.1e}, max_pw={e_mp:.2e}"
            ),
            details={
                "ltz_err": e_ltz,
                "eqz_err": e_eqz,
                "relu_err": e_rel,
                "lt_multi_err": e_ltm,
                "max_pairwise_err": e_mp,
            },
        )
    )

    def op_fn(x):
        return comparisons.ltz(x)

    checks.extend(
        _run_dealer_and_symbolic_checks(
            op_fn,
            x_2d,
            mode=base_mode,
            overrides=eff_overrides,
            world_size=world_size,
            check_dealers=check_dealers,
            check_symbolic=check_symbolic,
            seed=seed,
        )
    )

    if check_leakage:
        x_a = np.full((32,), lo, dtype=np.float64)
        x_b = np.full((32,), hi, dtype=np.float64)
        with prix.override_mode(base_mode, overrides=eff_overrides):
            checks.append(
                _check_view_independence(
                    op_fn,
                    x_a,
                    x_b,
                    mode=base_mode,
                    overrides=eff_overrides,
                    world_size=world_size,
                    trials=leakage_trials,
                    base_seed=int(seed) + 100,
                )
            )

    return VerificationReport(target=f"comparison:{cmp_name}", checks=checks)


def verify_truncation(
    trunc_name,
    *,
    shift_bits=16,
    domain=(-100.0, 100.0),
    num_points=48,
    max_ulp_err=2,
    base_mode="curl",
    overrides=None,
    world_size=2,
    check_dealers=("online", "simulated"),
    check_symbolic=True,
    check_leakage=True,
    leakage_trials=8,
    seed=42,
) -> VerificationReport:
    """Verify a custom or built-in truncation (`encoder.truncation`)."""
    eff_overrides = dict(overrides or {})
    eff_overrides["encoder.truncation"] = str(trunc_name)
    m = int(shift_bits)
    lo, hi = float(domain[0]), float(domain[1])
    pts = np.linspace(lo, hi, int(num_points), dtype=np.float64)
    pts[len(pts) // 2] = 0.0

    # Test raw integer shift by `m` bits (simulating a fixed-point product).
    with prix.override_mode(base_mode, overrides=eff_overrides):
        f_bits = int(cfg.encoder.precision_bits)
    scaled_ints = np.round(pts * (1 << (f_bits + m))).astype(np.int64)
    expected_q = scaled_ints.astype(np.float64) / float(1 << m)

    def _op(x):
        return x.trunc_pr(62, m)

    checks: list[VerificationCheck] = []

    def _acc_worker():
        x_arr = prix.Array.from_shares(
            scaled_ints
            if comm.get().get_rank() == 0
            else np.zeros_like(scaled_ints),
            precision=0,
        )
        # Re-share via PRZS so shares are properly randomized.
        x_arr = x_arr + prix.Array.PRZS(
            scaled_ints.shape, ptype=prix.Ptype.arithmetic
        )
        y_arr = _op(x_arr)
        y_raw = np.asarray(y_arr.reconstruct(), dtype=np.int64)
        # Also test batch_trunc on two non-empty slices when possible.
        mid = len(scaled_ints) // 2
        if mid >= 1:
            end = min(len(scaled_ints), 2 * mid)
            b1, b2 = prix.batch_trunc([(x_arr[:mid], m), (x_arr[mid:end], m)])
            b1_v = np.asarray(b1.reconstruct(), dtype=np.int64)
            b2_v = np.asarray(b2.reconstruct(), dtype=np.int64)
        else:
            (b1,) = prix.batch_trunc([(x_arr, m)])
            b1_v = np.asarray(b1.reconstruct(), dtype=np.int64)
            b2_v = None
        if comm.get().get_rank() == 0:
            return y_raw, b1_v, b2_v
        return None

    y_raw, b1_v, b2_v = prix.simulate(
        _acc_worker,
        world_size=world_size,
        mode=base_mode,
        overrides=eff_overrides,
        seed=seed,
    )
    ulp_err = float(np.max(np.abs(y_raw.astype(np.float64) - expected_q)))
    mid = len(scaled_ints) // 2
    if b2_v is not None:
        end = min(len(scaled_ints), 2 * mid)
        b_err = max(
            float(np.max(np.abs(b1_v.astype(np.float64) - expected_q[:mid]))),
            float(
                np.max(np.abs(b2_v.astype(np.float64) - expected_q[mid:end]))
            ),
        )
    else:
        b_err = float(np.max(np.abs(b1_v.astype(np.float64) - expected_q)))
    acc_ok = ulp_err <= float(max_ulp_err) and b_err <= float(max_ulp_err)
    checks.append(
        VerificationCheck(
            name="accuracy",
            passed=acc_ok,
            summary=(
                f"max_ulp_err={ulp_err:.2f}, batch_ulp_err={b_err:.2f} "
                f"(tol={max_ulp_err})"
            ),
            details={"max_ulp_err": ulp_err, "batch_ulp_err": b_err},
        )
    )

    x_small = np.linspace(lo, hi, 12, dtype=np.float64).reshape(3, 4)
    checks.extend(
        _run_dealer_and_symbolic_checks(
            _op,
            x_small,
            mode=base_mode,
            overrides=eff_overrides,
            world_size=world_size,
            check_dealers=check_dealers,
            check_symbolic=check_symbolic,
            seed=seed,
        )
    )

    if check_leakage:
        x_a = np.full((32,), lo, dtype=np.float64)
        x_b = np.full((32,), hi, dtype=np.float64)
        with prix.override_mode(base_mode, overrides=eff_overrides):
            checks.append(
                _check_view_independence(
                    _op,
                    x_a,
                    x_b,
                    mode=base_mode,
                    overrides=eff_overrides,
                    world_size=world_size,
                    trials=leakage_trials,
                    base_seed=int(seed) + 100,
                )
            )

    return VerificationReport(target=f"truncation:{trunc_name}", checks=checks)


def verify_preset(
    mode,
    *,
    model=None,
    sample_input=None,
    overrides=None,
    max_abs_err=0.1,
    world_size=2,
    check_dealers=("online", "simulated"),
    check_symbolic=True,
    check_ranges=True,
    seed=42,
) -> VerificationReport:
    """Verify a full preset end-to-end on a model (fidelity, parity, ranges)."""
    from prix.diagnostics.diff import diff_plaintext
    from prix.diagnostics.range_audit import audit_model_ranges

    if model is None:
        model = prix.nn.Sequential(
            prix.nn.Linear(8, 12),
            prix.nn.LayerNorm(12),
            prix.nn.GELU(),
            prix.nn.Linear(12, 4),
        )
        model.eval()
    if sample_input is None:
        rng = np.random.default_rng(int(seed))
        sample_input = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)

    checks: list[VerificationCheck] = []

    # 1. Plaintext fidelity via diff_plaintext.
    diff_rep = diff_plaintext(
        lambda: copy.deepcopy(model),
        lambda: sample_input,
        mode=mode,
        overrides=overrides,
        world_size=world_size,
        seed=seed,
    )
    out_err = float(diff_rep.output_diff.max_abs_err)
    rel_err = float(diff_rep.output_diff.rel_l2_err)
    acc_ok = out_err <= float(max_abs_err)
    checks.append(
        VerificationCheck(
            name="accuracy",
            passed=acc_ok,
            summary=(
                f"max_abs_err={out_err:.3e} (tol={max_abs_err:.3e}), "
                f"rel_l2={rel_err:.3e}"
            ),
            details={
                "max_abs_err": out_err,
                "rel_l2_err": rel_err,
                "cosine_sim": float(diff_rep.output_diff.cos_sim),
            },
        )
    )

    # 2 & 3. Steady-state dealer parity + symbolic parity.
    import prix.dealer as dealer_mod
    from prix.diagnostics.breakdown import breakdown

    dealer_results = {}
    for dlr in check_dealers:
        dlr_ov = dict(overrides or {})
        if dlr == "simulated":
            dlr_ov["mpc.simulated_dealer"] = True

        if dlr in ("offline", "files"):
            from prix.dealer.bundle_gen import _trace_party
            from prix.dealer.bundle_replay import Trace

            trace_ov = dict(overrides or {})
            trace_ov["mpc.simulated_dealer"] = True

            def _trace_step():
                m = copy.deepcopy(model).make_private(src=0)
                x = prix.array(sample_input, src=0)
                m(x)
                return m(x)

            tr_json = prix.simulate(
                _trace_party,
                _trace_step,
                world_size=world_size,
                mode=mode,
                overrides=trace_ov,
                dealer="simulated",
                seed=seed,
            )
            tr = Trace.from_json(tr_json)
            with prix.override_mode(mode, overrides=overrides):
                _, batches = dealer_mod.generate(tr, n=1)
                bundle_bytes = [dealer_mod.dumps(b) for b in batches[0]]

            def _replay_worker(_bundles=bundle_bytes):
                c = comm.get()
                rank = c.get_rank()
                bundle = dealer_mod.loads(_bundles[rank])
                with dealer_mod.replay(bundle):
                    m = copy.deepcopy(model).make_private(src=0)
                    x = prix.array(sample_input, src=0)
                    m(x)
                    c.reset_communication_stats()
                    reset_preproc_stats()
                    with breakdown() as bd:
                        y = m(x)
                val = np.asarray(y.reconstruct(), dtype=np.float64)
                if rank == 0:
                    return {
                        "rounds": int(bd.result.total.rounds),
                        "online_bytes": int(bd.result.total.online_bytes),
                        "preproc_bytes_l128": float(
                            bd.result.total.preproc_bytes_l128
                        ),
                        "val": val,
                    }
                return None

            dealer_results[dlr] = prix.simulate(
                _replay_worker,
                world_size=world_size,
                mode=mode,
                overrides=dlr_ov,
                dealer="files",
                seed=seed,
            )
            continue

        def _worker():
            m = copy.deepcopy(model).make_private(src=0)
            x = prix.array(sample_input, src=0)
            # Warmup pass absorbs one-time masked-weight/HE setup openings.
            m(x)
            c = comm.get()
            c.reset_communication_stats()
            reset_preproc_stats()
            with breakdown() as bd:
                y = m(x)
            val = np.asarray(y.reconstruct(), dtype=np.float64)
            if c.get_rank() == 0:
                return {
                    "rounds": int(bd.result.total.rounds),
                    "online_bytes": int(bd.result.total.online_bytes),
                    "preproc_bytes_l128": float(
                        bd.result.total.preproc_bytes_l128
                    ),
                    "val": val,
                }
            return None

        dealer_results[dlr] = prix.simulate(
            _worker,
            world_size=world_size,
            mode=mode,
            overrides=dlr_ov,
            dealer=dlr,
            seed=seed,
        )

    if len(dealer_results) >= 2:
        names = list(dealer_results)
        ref = dealer_results[names[0]]
        mismatches = []
        max_vd = 0.0
        for name in names[1:]:
            cur = dealer_results[name]
            if cur["rounds"] != ref["rounds"]:
                mismatches.append(
                    f"{name} rounds={cur['rounds']} != "
                    f"{names[0]} {ref['rounds']}"
                )
            if cur["online_bytes"] != ref["online_bytes"]:
                mismatches.append(
                    f"{name} bytes={cur['online_bytes']} != "
                    f"{names[0]} {ref['online_bytes']}"
                )
            max_vd = max(max_vd, float(np.max(np.abs(cur["val"] - ref["val"]))))
        if max_vd > 1e-2:
            mismatches.append(f"max output diff={max_vd:.3e}")
        ok = len(mismatches) == 0
        checks.append(
            VerificationCheck(
                name="dealer_parity",
                passed=ok,
                summary=(
                    f"{'/'.join(names)} match "
                    f"(rounds={ref['rounds']}, bytes={ref['online_bytes']})"
                    if ok
                    else "; ".join(mismatches)
                ),
                details={"max_val_diff": max_vd},
            )
        )

    if check_symbolic:
        if dealer_results:
            ref = next(iter(dealer_results.values()))
        else:

            def _sym_ref_worker():
                m = copy.deepcopy(model).make_private(src=0)
                x = prix.array(sample_input, src=0)
                m(x)
                c = comm.get()
                c.reset_communication_stats()
                reset_preproc_stats()
                with breakdown() as bd:
                    m(x)
                if c.get_rank() == 0:
                    return {
                        "rounds": int(bd.result.total.rounds),
                        "online_bytes": int(bd.result.total.online_bytes),
                        "preproc_bytes_l128": float(
                            bd.result.total.preproc_bytes_l128
                        ),
                    }
                return None

            ref = prix.simulate(
                _sym_ref_worker,
                world_size=world_size,
                mode=mode,
                overrides=overrides,
                seed=seed,
            )
        est = estimate_cost(
            copy.deepcopy(model),
            sample_input.shape,
            mode=mode,
            overrides=overrides,
            world_size=world_size,
        )
        ok = (
            est.rounds == ref["rounds"]
            and est.online_bytes == ref["online_bytes"]
            and abs(est.preproc_bytes_l128 - ref["preproc_bytes_l128"]) <= 1.0
        )
        checks.append(
            VerificationCheck(
                name="symbolic_parity",
                passed=ok,
                summary=(
                    f"exact match (rounds={est.rounds}, "
                    f"bytes={est.online_bytes}, "
                    f"preproc_l128={est.preproc_bytes_l128:.0f} B)"
                    if ok
                    else (
                        f"est=({est.rounds}r, {est.online_bytes}B, "
                        f"{est.preproc_bytes_l128:.0f}B) vs "
                        f"real=({ref['rounds']}r, {ref['online_bytes']}B, "
                        f"{ref['preproc_bytes_l128']:.0f}B)"
                    )
                ),
                details={
                    "est_rounds": est.rounds,
                    "real_rounds": ref["rounds"],
                    "est_bytes": est.online_bytes,
                    "real_bytes": ref["online_bytes"],
                },
            )
        )

    if check_ranges:
        audit = audit_model_ranges(
            copy.deepcopy(model),
            sample_input,
            mode=mode,
            overrides=overrides,
            world_size=world_size,
            seed=seed,
        )
        checks.append(
            VerificationCheck(
                name="range_audit",
                passed=audit.ok,
                summary=(
                    "0 domain violations, 0 trunc failures"
                    if audit.ok
                    else (
                        f"{audit.total_domain_violations} domain violation(s), "
                        f"{audit.total_trunc_failures} trunc failure(s): "
                        f"{audit.failing_sites()}"
                    )
                ),
                details=audit.to_dict(),
            )
        )

    return VerificationReport(target=f"preset:{mode}", checks=checks)

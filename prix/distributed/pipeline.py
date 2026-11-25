#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Communication-computation overlap and software pipelining for PriX.

Enables double-buffering and asynchronous overlapping of cross-party
cryptographic network transfers with local accelerator (GPU/TPU/CPU)
operations.
"""

from collections.abc import Callable
import threading
import time
from typing import Optional

import jax
import jax.numpy as jnp

import prix
from prix.array import Array
from prix.array import _defer_gemm_shift
import prix.communicator as comm
from prix.communicator import AsyncCommHandle as AsyncCommHandle
from prix.config import cfg
from prix.config.config import SIGMA_ARS_MODES
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.distributed.sharding import infer_triple_devices
from prix.encoder import DATATYPE
from prix.encoder import encode as encode
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.protocols import _beaver_matmul_combine
from prix.protocols import _beaver_matmul_combine_ed
from prix.protocols import _beaver_pre_diff
from prix.protocols import _beaver_pre_same_shape
from prix.protocols import _linear_matmul_combine
from prix.protocols import _prob_trunc_post_reveal
from prix.protocols import _prob_trunc_pre_reveal
from prix.protocols import _sub_jit
from prix.protocols import _w_src_kw
from prix.protocols import masked_weights_active
from prix.ring import _eval_ring_op as _eval_ring_op

__all__ = [
    "PipelinedLinearExecutor",
    "pipelined_linear",
    "execute_with_pipeline",
    "MicroBatchPipeline",
    "get_active_pipeline",
    "benchmark_overlap",
]

_PIPELINE_TLS = threading.local()


def get_active_pipeline() -> Optional["MicroBatchPipeline"]:
    """Return the currently active MicroBatchPipeline on this thread."""
    return getattr(_PIPELINE_TLS, "active", None)


class PipelinedLinearExecutor:
    """Execute linear transforms over micro-batches with comm-compute overlap.

    Overlaps the cross-party Beaver difference network exchange of micro-batch i
    with the local accelerator GEMM computation of micro-batch i-1.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

    @staticmethod
    def execute(
        microbatches: list[Array],
        weight: Array,
        bias: Array | None = None,
    ) -> list[Array]:
        """Execute y_k = x_k @ weight.T + bias via a 2-stage pipeline."""
        if not microbatches:
            return []
        if getattr(cfg.mpc, "active_security", False):
            # Delegate to standard matmul so Beaver-sacrifice checks run.
            w_t = (
                weight.t()
                if hasattr(weight, "t")
                else jnp.swapaxes(weight, -1, -2)
            )
            out = []
            for mb in microbatches:
                y = mb.matmul(w_t)
                if bias is not None:
                    y = y + bias
                out.append(y)
            return out

        w_t = (
            weight.t() if hasattr(weight, "t") else jnp.swapaxes(weight, -1, -2)
        )
        f_cfg = int(cfg.encoder.precision_bits)
        allow_double_defer = False
        max_prod_bits = 52
        max_mb_prec = max(mb.precision for mb in microbatches)
        if isinstance(w_t, Array) and w_t.precision > f_cfg:
            if w_t.precision + max_mb_prec > max_prod_bits or (
                not allow_double_defer and max_mb_prec > f_cfg
            ):
                w_t = w_t.trunc_pr(62, w_t.precision - f_cfg)
                w_t.precision = f_cfg

        dealer = get_dealer()
        results = []

        # Two-stage queues for Round 1 (Beaver) and Round 2 (prob trunc):
        in_flight_r1 = []
        in_flight_r2 = []

        def _launch_opening(x_k):
            if x_k.precision > f_cfg and (
                (
                    not allow_double_defer
                    and isinstance(w_t, Array)
                    and w_t.precision > f_cfg
                )
                or (
                    isinstance(w_t, Array)
                    and x_k.precision + w_t.precision > max_prod_bits
                )
            ):
                x_k = x_k.trunc_pr(62, x_k.precision - f_cfg)
                x_k.precision = f_cfg

            dev_a, dev_b, dev_c = infer_triple_devices("matmul", x_k, w_t)
            x_sh = (
                to_jax(x_k.share, device=dev_a, dtype=DATATYPE)
                if isinstance(dev_a, jax.sharding.NamedSharding)
                else x_k.share
            )
            y_sh = (
                to_jax(w_t.share, device=dev_b, dtype=DATATYPE)
                if isinstance(dev_b, jax.sharding.NamedSharding)
                else w_t.share
            )

            # Check for masked weights linear triple optimization
            is_param = getattr(w_t, "_is_parameter", False)
            if (
                masked_weights_active()
                and is_param
                and (
                    not getattr(dealer, "MASKED_WEIGHTS", False)
                    or getattr(w_t, "_wview", None) is not None
                )
            ):
                w_plain = getattr(w_t, "_plain_encoded", None)
                if w_plain is not None and isinstance(
                    dev_b, jax.sharding.NamedSharding
                ):
                    w_plain = to_jax(w_plain, device=dev_b, dtype=DATATYPE)
                a, c = dealer.generate_linear_triple(
                    x_k.size(),
                    w_t.size(),
                    "matmul",
                    device=(dev_a, dev_c),
                    _w_plain=w_plain,
                    _wview=getattr(w_t, "_wview", None),
                    _dev_b=dev_b,
                    **_w_src_kw(w_t),
                )
                eps_s = _sub_jit(x_sh, a.share)
                handle = comm.get().all_reduce(eps_s, op="sum", async_op=True)
                return ("linear", handle, c, y_sh, dev_c, x_k)

            # General Beaver triple path
            a, b, c = dealer.generate_additive_triple(
                x_k.size(), w_t.size(), "matmul", device=(dev_a, dev_b, dev_c)
            )
            if x_k.size() == w_t.size() and dev_a == dev_b:
                ed_share = _beaver_pre_same_shape(x_sh, y_sh, a.share, b.share)
                handle = comm.get().all_reduce(
                    ed_share, op="sum", async_op=True
                )
                return (
                    "general_same",
                    handle,
                    (a, b, c),
                    (x_sh, y_sh),
                    dev_c,
                    x_k,
                )
            else:
                eps_s, delta_s = _beaver_pre_diff(x_sh, y_sh, a.share, b.share)
                handle = comm.get().all_reduce(
                    [eps_s, delta_s], op="sum", batched=True, async_op=True
                )
                return (
                    "general_diff",
                    handle,
                    (a, b, c),
                    (x_sh, y_sh),
                    dev_c,
                    x_k,
                )

        def _run_gemm_and_launch_trunc(item):
            kind = item[0]
            is_rank0 = comm.get().get_rank() == 0
            if kind == "linear":
                _, handle, c, y_sh, dev_c, x_k = item
                epsilon = handle.wait()
                c.share = _linear_matmul_combine(c.share, epsilon, y_sh)
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            elif kind == "general_same":
                _, handle, (a, b, c), (x_sh, y_sh), dev_c, x_k = item
                ed = handle.wait()
                c.share = _beaver_matmul_combine_ed(
                    c.share, ed, a.share, b.share, is_rank0
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            else:
                _, handle, (a, b, c), (x_sh, y_sh), dev_c, x_k = item
                res = handle.wait()
                epsilon, delta = res[0], res[1]
                c.share = _beaver_matmul_combine(
                    c.share,
                    epsilon,
                    delta,
                    a.share,
                    b.share,
                    is_rank0,
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            f_cfg = int(cfg.encoder.precision_bits)
            if x_k.precision > 0 and w_t.precision > 0:
                if _defer_gemm_shift("matmul", x_k.precision + w_t.precision):
                    out.precision = x_k.precision + w_t.precision
                    return ("done", out)
                deferred = max(x_k.precision, w_t.precision) > f_cfg
                out.precision = f_cfg if deferred else x_k.precision
                if cfg.encoder.truncation == "prob":
                    m = (
                        (x_k.precision + w_t.precision - f_cfg)
                        if deferred
                        else int(w_t.precision)
                    )
                    ringprobe.record("trunc_prob", out.share)
                    if use_fused_kernels() and hasattr(
                        dealer, "prob_trunc_rng_and_pre"
                    ):
                        enc_c_share, r_sh, b_sh = dealer.prob_trunc_rng_and_pre(
                            out.share, 62, m
                        )
                    else:
                        r, r_p, b = dealer.prob_trunc_rng(
                            out.size(), 62, m, device=out.device
                        )
                        enc_c_share = _prob_trunc_pre_reveal(
                            out.share,
                            r.share,
                            r_p.share,
                            b.share,
                            62,
                            m,
                            is_rank0,
                        )
                        r_sh, b_sh = r.share, b.share
                    t_handle = comm.get().all_reduce(
                        enc_c_share, op="sum", async_op=True
                    )
                    return (
                        "prob_async",
                        out,
                        t_handle,
                        r_sh,
                        b_sh,
                        m,
                        is_rank0,
                    )
                if comm.fss_active(cfg.encoder.truncation in SIGMA_ARS_MODES):
                    from prix.fss.truncation import _ARS_GAP_BITS

                    m = (
                        (x_k.precision + w_t.precision - f_cfg)
                        if deferred
                        else int(w_t.precision)
                    )
                    if m <= 0 or int(out.share.size) == 0:
                        return ("done", out)
                    ringprobe.record("trunc_prob", out.share)
                    round_nearest = cfg.encoder.truncation == "sigma_ars"
                    party_id = comm.get().get_rank()
                    out_shape = out.size()
                    x_flat = out.share.reshape(-1)
                    key = dealer.generate_sigma_tr_key(
                        out_shape, j_depth=m, device=out.device, with_msb=True
                    )
                    r_sh, r_hi_sh, s_dcf, cw_dcf, v_cw_dcf, g_cw_dcf, msb_sh = (
                        key
                    )
                    offset = (1 << _ARS_GAP_BITS) + (
                        (1 << (m - 1)) if round_nearest else 0
                    )
                    shifted = x_flat + jnp.int64(offset) if is_rank0 else x_flat
                    t_handle = comm.get().all_reduce(
                        shifted + r_sh.reshape(-1), op="sum", async_op=True
                    )
                    return (
                        "sigma_ars_async",
                        out,
                        t_handle,
                        r_hi_sh,
                        msb_sh,
                        s_dcf,
                        cw_dcf,
                        v_cw_dcf,
                        g_cw_dcf,
                        m,
                        party_id,
                        out_shape,
                    )
                return (
                    "sync_trunc",
                    out,
                    x_k.precision,
                    w_t.precision,
                    f_cfg,
                    deferred,
                )
            out.precision = (
                x_k.precision if x_k.precision > 0 else w_t.precision
            )
            return ("done", out)

        def _finalize_trunc_and_bias(r2_item):
            tag = r2_item[0]
            if tag == "prob_async":
                _, out, t_handle, r_sh, b_sh, m, is_rank0 = r2_item
                c_rev = t_handle.wait()
                y_share = _prob_trunc_post_reveal(
                    c_rev, r_sh, b_sh, 62, m, is_rank0
                )
                ringprobe.record_trunc_outcome(
                    ringprobe.trunc_tag("trunc_prob"),
                    out.share,
                    y_share,
                    m,
                    bits=True,
                    l=62,
                )
                out = Array.from_shares(
                    y_share, precision=out.precision, device=out.device
                )
            elif tag == "sigma_ars_async":
                from prix.fss.truncation import _sigma_ars_eval_jit

                (
                    _,
                    out,
                    t_handle,
                    r_hi_sh,
                    msb_sh,
                    s_dcf,
                    cw_dcf,
                    v_cw_dcf,
                    g_cw_dcf,
                    m,
                    party_id,
                    out_shape,
                ) = r2_item
                x_hat = t_handle.wait()
                y_share = _sigma_ars_eval_jit(
                    x_hat,
                    r_hi_sh.reshape(-1),
                    msb_sh.reshape(-1),
                    s_dcf,
                    cw_dcf,
                    v_cw_dcf,
                    g_cw_dcf,
                    party_id,
                    m,
                ).reshape(out_shape)
                ringprobe.record_trunc_outcome(
                    ringprobe.trunc_tag("trunc_sigma"),
                    out.share,
                    y_share,
                    m,
                    bits=True,
                    l=ringprobe.SIGMA_ARS_L,
                )
                out = Array.from_shares(
                    y_share, precision=out.precision, device=out.device
                )
            elif tag == "sync_trunc":
                _, out, x_prec, w_prec, f_cfg, deferred = r2_item
                m = (x_prec + w_prec - f_cfg) if deferred else int(w_prec)
                out = out.trunc_pr(62, m)
                if deferred:
                    out.precision = f_cfg
            else:
                _, out = r2_item

            if bias is not None:
                out = out.add(bias) if hasattr(out, "add") else (out + bias)
            return out

        # Double-buffering pipeline loop across Round 1, GEMM, and Round 2:
        for mb in microbatches:
            in_flight_r1.append(_launch_opening(mb))

            if len(in_flight_r1) >= 2:
                earlier_r1 = in_flight_r1.pop(0)
                in_flight_r2.append(_run_gemm_and_launch_trunc(earlier_r1))

            if len(in_flight_r2) >= 2:
                earlier_r2 = in_flight_r2.pop(0)
                results.append(_finalize_trunc_and_bias(earlier_r2))

        while in_flight_r1:
            rem_r1 = in_flight_r1.pop(0)
            in_flight_r2.append(_run_gemm_and_launch_trunc(rem_r1))
            if len(in_flight_r2) >= 2:
                earlier_r2 = in_flight_r2.pop(0)
                results.append(_finalize_trunc_and_bias(earlier_r2))

        while in_flight_r2:
            rem_r2 = in_flight_r2.pop(0)
            results.append(_finalize_trunc_and_bias(rem_r2))

        return results


def pipelined_linear(
    x_microbatches: list[Array],
    weight: Array,
    bias: Array | None = None,
) -> list[Array]:
    """Evaluate x @ weight.T + bias across micro-batches with overlap."""
    return PipelinedLinearExecutor.execute(x_microbatches, weight, bias)


def _pipelined_linear_bwd(ctx, g):
    """Backward rule for `execute_with_pipeline` (`y = x @ weight.T + bias`)."""
    from prix.autograd.rules import _shape
    from prix.autograd.rules import _swap_last
    from prix.autograd.rules import _unbroadcast

    x, weight, bias = ctx.args
    grads = []
    if isinstance(x, Array) and x.requires_grad:
        bp = get_active_pipeline()
        if (
            bp is not None
            and bp.num_microbatches > 1
            and g.ndim > 0
            and g.shape[bp.active_dim % g.ndim] >= bp.num_microbatches
        ):
            bd = bp.active_dim % g.ndim
            g_mbs = bp.split_batch(g, dim=bd)
            dx_mbs = PipelinedLinearExecutor.execute(g_mbs, weight.t(), None)
            dx_raw = bp.merge_batch(dx_mbs, dim=bd)
        else:
            dx_raw = g.matmul(weight)
        grads.append((x, _unbroadcast(dx_raw, _shape(x))))
    if isinstance(weight, Array) and weight.requires_grad:
        w_t_shape = (weight.shape[1], weight.shape[0])
        dw_t = _unbroadcast(_swap_last(x).matmul(g), w_t_shape)
        grads.append((weight, dw_t.t()))
    if isinstance(bias, Array) and bias.requires_grad:
        grads.append((bias, _unbroadcast(g, _shape(bias))))
    return grads


def execute_with_pipeline(
    pipe: "MicroBatchPipeline",
    x: Array,
    weight: Array,
    bias: Array | None = None,
) -> Array:
    """Split `x` along `pipe.active_dim`, run pipelined linear, and merge.

    Records an autograd node when gradients are enabled so `MicroBatchPipeline`
    supports reverse-mode differentiation in both forward and backward passes.
    """
    from prix.autograd import engine as autograd

    d = pipe.active_dim % x.ndim
    needs_grad = autograd._ANY_REQUIRES_GRAD and autograd._needs_grad(
        (x, weight, bias), {}
    )
    if not needs_grad:
        mbs = pipe.split_batch(x, dim=d)
        outs = PipelinedLinearExecutor.execute(mbs, weight, bias)
        return pipe.merge_batch(outs, dim=d)

    ctx = autograd.Context((x, weight, bias), {"dim": d})
    with autograd.no_grad():
        mbs = pipe.split_batch(x, dim=d)
        outs = PipelinedLinearExecutor.execute(mbs, weight, bias)
        out = pipe.merge_batch(outs, dim=d)
    ctx.out = out
    ctx.inputs = tuple(
        a for a in (x, weight, bias) if isinstance(a, Array) and a.requires_grad
    )
    return autograd._mark(
        out, autograd.Node("pipelined_linear", _pipelined_linear_bwd, ctx)
    )


class MicroBatchPipeline:
    """Orchestrator splitting batches into micro-batches for pipelined runs.

    Evaluates modules or layer callables using a pipelined compute/communication
    schedule. Can be used either via `pipeline.run(fn, x, dim=0)` or as a
    context manager (`with MicroBatchPipeline(num_microbatches=4):`).
    """

    def __init__(self, num_microbatches: int = 2, dim: int = 0):
        if num_microbatches < 1:
            raise ValueError("num_microbatches must be >= 1")
        self.num_microbatches = num_microbatches
        self.active_dim = int(dim)
        self._ctx_stack: list[tuple[MicroBatchPipeline | None, int]] = []

    def __enter__(self) -> "MicroBatchPipeline":
        prev_pipe = getattr(_PIPELINE_TLS, "active", None)
        self._ctx_stack.append((prev_pipe, self.active_dim))
        if self.num_microbatches > 1:
            _PIPELINE_TLS.active = self
        else:
            _PIPELINE_TLS.active = None
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        prev_pipe, prev_dim = self._ctx_stack.pop()
        self.active_dim = prev_dim
        _PIPELINE_TLS.active = prev_pipe
        return False

    def split_batch(self, x: Array, dim: int = 0) -> list[Array]:
        """Splits an Array along `dim` into `num_microbatches` slices."""
        n = x.shape[dim]
        chunk_size = (n + self.num_microbatches - 1) // self.num_microbatches
        slices = []
        for i in range(0, n, chunk_size):
            end = min(n, i + chunk_size)
            idx = [slice(None)] * x.ndim
            idx[dim] = slice(i, end)
            slices.append(x[tuple(idx)])
        return slices

    def merge_batch(self, microbatches: list[Array], dim: int = 0) -> Array:
        """Concatenates microbatches back into a single Array along `dim`."""
        if len(microbatches) == 1:
            return microbatches[0]
        return prix.cat(microbatches, dim=dim)

    def run(
        self, module_fn: Callable[[Array], Array], x: Array, dim: int = 0
    ) -> Array:
        """Execute `module_fn` over `x` with communication-computation overlap.

        Uses `num_microbatches` micro-batches in linear projections while
        keeping elementwise nonlinearities batch-fused.
        """
        if self.num_microbatches == 1:
            return module_fn(x)

        prev_pipe = getattr(_PIPELINE_TLS, "active", None)
        prev_dim = self.active_dim
        _PIPELINE_TLS.active = self
        self.active_dim = dim
        try:
            return module_fn(x)
        finally:
            self.active_dim = prev_dim
            _PIPELINE_TLS.active = prev_pipe


def benchmark_overlap(
    fn_sync: Callable[[], object],
    fn_pipelined: Callable[[], object],
    warmup: int = 2,
    repeat: int = 5,
) -> dict:
    """Compare wall-clock time between synchronous and pipelined execution.

    `fn_sync` and `fn_pipelined` should return their outputs (Arrays, JAX
    arrays, or nested lists/tuples/dicts of them): every timed call waits for
    the device work producing them (`block_until_ready`) before the clock is
    read, so asynchronously dispatched work cannot fall outside the timed
    window. Returns sync_time_s, pipelined_time_s, speedup, and time_saved_s.
    """
    from prix.communicator.communicator import _block_until_ready

    def _run(fn):
        _block_until_ready(fn())

    # Warmup
    for _ in range(warmup):
        _run(fn_sync)
        _run(fn_pipelined)

    comm.get().barrier()
    t0 = time.monotonic()
    for _ in range(repeat):
        _run(fn_sync)
    comm.get().barrier()
    sync_time = (time.monotonic() - t0) / repeat

    comm.get().barrier()
    t1 = time.monotonic()
    for _ in range(repeat):
        _run(fn_pipelined)
    comm.get().barrier()
    pipe_time = (time.monotonic() - t1) / repeat

    speedup = sync_time / max(pipe_time, 1e-9)
    time_saved = max(0.0, sync_time - pipe_time)

    return {
        "sync_time_s": sync_time,
        "pipelined_time_s": pipe_time,
        "speedup": speedup,
        "time_saved_s": time_saved,
    }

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
from prix import ringprobe
from prix.array import Array
import prix.communicator as comm
from prix.communicator import AsyncCommHandle as AsyncCommHandle
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import encode as encode
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.protocols import _beaver_matmul_combine
from prix.protocols import _beaver_matmul_combine_ed
from prix.protocols import _beaver_pre_diff
from prix.protocols import _beaver_pre_same_shape
from prix.protocols import _egk_post_reveal
from prix.protocols import _egk_pre_reveal
from prix.protocols import _linear_matmul_combine
from prix.protocols import _sub_jit
from prix.protocols import _w_src_kw
from prix.provider import _eval_ring_op as _eval_ring_op
from prix.provider import get_default_provider
from prix.sharding import infer_triple_devices

__all__ = [
    "PipelinedLinearExecutor",
    "pipelined_linear",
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

        w_t = (
            weight.t() if hasattr(weight, "t") else jnp.swapaxes(weight, -1, -2)
        )
        if (
            isinstance(w_t, Array)
            and cfg.encoder.truncation == "fission"
            and w_t.precision > cfg.encoder.precision_bits
        ):
            w_t = w_t.egk_trunc_pr(
                62, w_t.precision - cfg.encoder.precision_bits
            )
            w_t.precision = cfg.encoder.precision_bits

        provider = get_default_provider()
        results = []

        # Two-stage queues for Round 1 (Beaver opening) and Round 2 (EGK):
        in_flight_r1 = []
        in_flight_r2 = []

        def _launch_opening(x_k):
            if (
                cfg.encoder.truncation == "fission"
                and x_k.precision > cfg.encoder.precision_bits
            ):
                x_k = x_k.egk_trunc_pr(
                    62, x_k.precision - cfg.encoder.precision_bits
                )
                x_k.precision = cfg.encoder.precision_bits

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

            do_local_trunc = (
                x_k.precision > 0
                and w_t.precision > 0
                and cfg.encoder.truncation == "crypten"
                and comm.get().get_world_size() <= 2
                and not ringprobe.ENABLED
            )
            if (
                do_local_trunc
                and comm.is_initialized()
                and comm.get().get_world_size() >= 2
            ):
                import prix

                prix.check_truncation_security(comm.get().get_world_size())
            trunc_div = (1 << w_t.precision) if do_local_trunc else 1

            # Check for masked weights linear triple optimization
            is_param = getattr(w_t, "_is_parameter", False)
            if (
                getattr(cfg.mpc, "protocol", "beaver") == "fss"
                and not getattr(cfg.mpc, "active_security", False)
                and is_param
                and (
                    not getattr(provider, "MASKED_WEIGHTS", False)
                    or getattr(w_t, "_wview", None) is not None
                )
            ):
                w_plain = getattr(w_t, "_plain_encoded", None)
                if w_plain is not None and isinstance(
                    dev_b, jax.sharding.NamedSharding
                ):
                    w_plain = to_jax(w_plain, device=dev_b, dtype=DATATYPE)
                a, c = provider.generate_linear_triple(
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
                return ("linear", handle, c, y_sh, trunc_div, dev_c, x_k)

            # General Beaver triple path
            a, b, c = provider.generate_additive_triple(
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
                    trunc_div,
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
                    trunc_div,
                    dev_c,
                    x_k,
                )

        def _run_gemm_and_launch_trunc(item):
            kind = item[0]
            is_rank0 = comm.get().get_rank() == 0
            if kind == "linear":
                _, handle, c, y_sh, trunc_div, dev_c, x_k = item
                epsilon = handle.wait()
                c.share = _linear_matmul_combine(
                    c.share, epsilon, y_sh, trunc_div
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            elif kind == "general_same":
                _, handle, (a, b, c), (x_sh, y_sh), trunc_div, dev_c, x_k = item
                ed = handle.wait()
                c.share = _beaver_matmul_combine_ed(
                    c.share, ed, a.share, b.share, trunc_div, is_rank0
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            else:
                _, handle, (a, b, c), (x_sh, y_sh), trunc_div, dev_c, x_k = item
                res = handle.wait()
                epsilon, delta = res[0], res[1]
                c.share = _beaver_matmul_combine(
                    c.share,
                    epsilon,
                    delta,
                    a.share,
                    b.share,
                    trunc_div,
                    is_rank0,
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            out.precision = (
                x_k.precision if x_k.precision > 0 else w_t.precision
            )

            # Handle fixed-point truncation (async for 1-round EGK TruncPr)
            if trunc_div <= 1 and x_k.precision > 0 and w_t.precision > 0:
                method = cfg.encoder.truncation
                if (
                    method == "egk"
                    and getattr(cfg.encoder, "trunc_pr", "egk") != "sigma_ars"
                ):
                    m = int(w_t.precision)
                    ringprobe.record("trunc_egk", out.share)
                    if (
                        use_fused_kernels()
                        and hasattr(provider, "egk_rng_and_pre")
                        and not provider.tracing
                        and len(provider.tuple_cache) == 0
                    ):
                        enc_c_share, r_sh, b_sh = provider.egk_rng_and_pre(
                            out.share, 62, m
                        )
                    else:
                        r, r_p, b = provider.egk_trunc_pr_rng(
                            out.size(), 62, m, device=out.device
                        )
                        enc_c_share = _egk_pre_reveal(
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
                    return ("egk_async", out, t_handle, r_sh, b_sh, m, is_rank0)
                return ("sync_trunc", out, method, x_k.precision, w_t.precision)
            return ("done", out)

        def _finalize_trunc_and_bias(r2_item):
            tag = r2_item[0]
            if tag == "egk_async":
                _, out, t_handle, r_sh, b_sh, m, is_rank0 = r2_item
                c_rev = t_handle.wait()
                y_share = _egk_post_reveal(c_rev, r_sh, b_sh, 62, m, is_rank0)
                ringprobe.record_trunc_outcome(
                    ringprobe.trunc_tag("trunc_egk"),
                    out.share,
                    y_share,
                    m,
                    bits=True,
                    l=62,
                )
                out = Array.from_shares(
                    y_share, precision=out.precision, device=out.device
                )
            elif tag == "sync_trunc":
                _, out, method, x_prec, w_prec = r2_item
                if method == "crypten":
                    out = out.div_(2**w_prec)
                elif method == "egk":
                    out = out.egk_trunc_pr(62, w_prec)
                elif method == "fission":
                    out.precision = x_prec + w_prec
                else:
                    raise ValueError(f"Unsupported truncation method {method}")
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


class MicroBatchPipeline:
    """Orchestrator splitting batches into micro-batches for pipelined runs.

    Evaluates modules or layer callables using a pipelined compute/communication
    schedule.
    """

    def __init__(self, num_microbatches: int = 2):
        if num_microbatches < 1:
            raise ValueError("num_microbatches must be >= 1")
        self.num_microbatches = num_microbatches
        self.active_dim = 0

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

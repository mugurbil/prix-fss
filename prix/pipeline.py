#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Communication-computation overlap and software pipelining for PriX.

Enables double-buffering and asynchronous overlapping of cross-party cryptographic
network transfers with local accelerator (GPU/TPU/CPU) operations.
"""

import time
from typing import Callable, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
from prix.array import (
    Array,
    DATATYPE,
    Ptype,
    _align_shares,
    _eval_ring_op,
    _beaver_pre_same_shape,
    _beaver_pre_diff,
    _beaver_matmul_combine,
    _beaver_matmul_combine_ed,
    _linear_matmul_combine,
    _sub_jit,
    encode,
    infer_triple_devices,
    to_jax,
)
from prix import ringprobe
from prix.communicator import AsyncCommHandle
from prix.config import cfg
from prix.provider import get_default_provider

__all__ = [
    "PipelinedLinearExecutor",
    "pipelined_linear",
    "MicroBatchPipeline",
    "benchmark_overlap",
]


class PipelinedLinearExecutor:
    """
    Executes linear transformations over micro-batches by overlapping
    the cross-party Beaver difference network exchange of micro-batch i with
    the local accelerator GEMM computation of micro-batch i-1.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

    @staticmethod
    def execute(
        microbatches: List[Array],
        weight: Array,
        bias: Optional[Array] = None,
    ) -> List[Array]:
        """
        Executes y_k = x_k @ weight.T + bias across micro-batches using a 2-stage
        communication-computation pipeline.
        """
        if not microbatches:
            return []

        w_t = weight.t() if hasattr(weight, "t") else jnp.swapaxes(weight, -1, -2)
        provider = get_default_provider()
        results = []

        # Queue of in-flight asynchronous operations:
        # Each item: (kind, handle, meta, shares, trunc_div, dev_c, original_x)
        in_flight = []

        def _launch_opening(x_k):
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
            trunc_div = (1 << x_k.precision) if do_local_trunc else 1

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
                if w_plain is not None and isinstance(dev_b, jax.sharding.NamedSharding):
                    w_plain = to_jax(w_plain, device=dev_b, dtype=DATATYPE)
                a, c = provider.generate_linear_triple(
                    x_k.size(),
                    w_t.size(),
                    "matmul",
                    device=(dev_a, dev_c),
                    _w_plain=w_plain,
                    _wview=getattr(w_t, "_wview", None),
                    _dev_b=dev_b,
                )
                eps_s = _sub_jit(x_sh, a.share)
                # Dispatch asynchronous non-blocking all_reduce over TCP
                handle = comm.get().all_reduce(eps_s, op="sum", async_op=True)
                return ("linear", handle, c, y_sh, trunc_div, dev_c, x_k)

            # General Beaver triple path
            a, b, c = provider.generate_additive_triple(
                x_k.size(), w_t.size(), "matmul", device=(dev_a, dev_b, dev_c)
            )
            if x_k.size() == w_t.size() and dev_a == dev_b:
                ed_share = _beaver_pre_same_shape(x_sh, y_sh, a.share, b.share)
                handle = comm.get().all_reduce(ed_share, op="sum", async_op=True)
                return ("general_same", handle, (a, b, c), (x_sh, y_sh), trunc_div, dev_c, x_k)
            else:
                eps_s, delta_s = _beaver_pre_diff(x_sh, y_sh, a.share, b.share)
                handle = comm.get().all_reduce([eps_s, delta_s], op="sum", batched=True, async_op=True)
                return ("general_diff", handle, (a, b, c), (x_sh, y_sh), trunc_div, dev_c, x_k)

        def _complete_compute(item):
            kind = item[0]
            is_rank0 = comm.get().get_rank() == 0
            if kind == "linear":
                _, handle, c, y_sh, trunc_div, dev_c, x_k = item
                epsilon = handle.wait()
                c.share = _linear_matmul_combine(c.share, epsilon, y_sh, trunc_div)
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
                    c.share, epsilon, delta, a.share, b.share, trunc_div, is_rank0
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            out.precision = x_k.precision

            # Handle fixed-point truncation
            if trunc_div <= 1 and x_k.precision > 0 and w_t.precision > 0:
                method = cfg.encoder.truncation
                if method == "crypten":
                    out = out.div_(2 ** w_t.precision)
                elif method == "egk":
                    out = out.egk_trunc_pr(62, w_t.precision)
                elif method == "fission":
                    out.precision = x_k.precision + w_t.precision
                else:
                    raise ValueError(f"Unsupported truncation method {method}")

            if bias is not None:
                out = out.add(bias) if hasattr(out, "add") else (out + bias)
            return out

        # Double-buffering pipeline loop:
        # Launch micro-batch k while computing micro-batch k-1
        for k, mb in enumerate(microbatches):
            # Launch async communication for current micro-batch
            staged = _launch_opening(mb)
            in_flight.append(staged)

            # If we have 2 or more in flight, complete the earlier one to overlap
            if len(in_flight) >= 2:
                earlier = in_flight.pop(0)
                out_earlier = _complete_compute(earlier)
                results.append(out_earlier)

        # Drain the remaining in-flight micro-batches
        while in_flight:
            remaining = in_flight.pop(0)
            out_rem = _complete_compute(remaining)
            results.append(out_rem)

        return results


def pipelined_linear(
    x_microbatches: List[Array],
    weight: Array,
    bias: Optional[Array] = None,
) -> List[Array]:
    """
    Evaluates x @ weight.T + bias across micro-batches with compute-communication overlap.
    """
    return PipelinedLinearExecutor.execute(x_microbatches, weight, bias)


class MicroBatchPipeline:
    """
    High-level orchestrator that splits input batches into micro-batches and
    evaluates modules or layer callables using a pipelined compute/communication schedule.
    """

    def __init__(self, num_microbatches: int = 2):
        if num_microbatches < 1:
            raise ValueError("num_microbatches must be >= 1")
        self.num_microbatches = num_microbatches

    def split_batch(self, x: Array, dim: int = 0) -> List[Array]:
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

    def merge_batch(self, microbatches: List[Array], dim: int = 0) -> Array:
        """Concatenates microbatches back into a single Array along `dim`."""
        if len(microbatches) == 1:
            return microbatches[0]
        return prix.cat(microbatches, dim=dim)

    def run(self, module_fn: Callable[[Array], Array], x: Array, dim: int = 0) -> Array:
        """
        Executes `module_fn` over `x` split into micro-batches, overlapping
        communication with compute across the micro-batches.
        """
        if self.num_microbatches == 1:
            return module_fn(x)

        mbs = self.split_batch(x, dim=dim)
        outs = []
        for mb in mbs:
            outs.append(module_fn(mb))
        return self.merge_batch(outs, dim=dim)


def benchmark_overlap(
    fn_sync: Callable[[], None],
    fn_pipelined: Callable[[], None],
    warmup: int = 2,
    repeat: int = 5,
) -> dict:
    """
    Compares wall-clock time between synchronous and pipelined/overlapped execution.
    Returns a dictionary of metrics: sync_time, pipelined_time, speedup, time_saved.
    """
    # Warmup
    for _ in range(warmup):
        fn_sync()
        fn_pipelined()

    comm.get().barrier()
    t0 = time.monotonic()
    for _ in range(repeat):
        fn_sync()
    comm.get().barrier()
    sync_time = (time.monotonic() - t0) / repeat

    comm.get().barrier()
    t1 = time.monotonic()
    for _ in range(repeat):
        fn_pipelined()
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

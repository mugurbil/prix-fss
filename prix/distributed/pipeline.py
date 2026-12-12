#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Communication-computation overlap and software pipelining for PriX.

Enables asynchronous overlapping of cross-party cryptographic network transfers
with local accelerator (GPU/TPU/CPU) operations at two granularities:

1. Whole-model / whole-step staggered micro-batch pipelining
   (`MicroBatchPipeline.run`, `MicroBatchPipeline.run_training_step`, and
   `with prix.no_grad(), MicroBatchPipeline(M): model(x)`): runs `M` micro-batch
   lanes in deterministic round-robin order, yielding the CPU/dealer turn at
   every network round so one lane's compute (PRG key generation, FSS tree
   expansion, XLA kernels) overlaps with the other lanes' in-flight transfers
   across all layers and nonlinearities, while sharing a single dynamic weight
   opening (`delta = W - b`) and deferring `dW` truncation across lanes.
2. Layer-level linear pipelining (`PipelinedLinearExecutor`,
   `pipelined_linear`, `execute_with_pipeline`): overlaps Beaver openings,
   local GEMMs, and interactive truncations (`prob`, `sigma_ars*`, `step_ars*`)
   within a single linear projection (used when callers invoke linear layers
   directly or with stateful `kv_cache`).
"""

from collections.abc import Callable
import contextlib
import threading
import time
from typing import Optional

import jax
import jax.numpy as jnp

import prix
from prix.array import Array
from prix.array import _defer_gemm_shift
import prix.communicator as comm
from prix.communicator.communicator import get_pipeline_lane
from prix.communicator.communicator import set_pipeline_lane
from prix.config import cfg
from prix.config.config import SIGMA_ARS_MODES
from prix.config.config import STEP_ARS_MODES
from prix.config.config import STEP_TELE_MODES
from prix.dealer import get_dealer
from prix.diagnostics import ringprobe
from prix.distributed.sharding import infer_triple_devices
from prix.encoder import DATATYPE
from prix.encoder import encode
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.protocols import _beaver_matmul_combine
from prix.protocols import _beaver_matmul_combine_ed
from prix.protocols import _beaver_pre_diff
from prix.protocols import _beaver_pre_same_shape
from prix.protocols import _beaver_protocol
from prix.protocols import _linear_matmul_combine
from prix.protocols import _prob_trunc_post_reveal
from prix.protocols import _prob_trunc_pre_reveal
from prix.protocols import _sub_jit
from prix.protocols import _w_src_kw
from prix.protocols import masked_weights_active
from prix.runtime.tls import PartyLocal
from prix.runtime.tls import bind_party_context
from prix.runtime.tls import current_party_token

__all__ = [
    "PipelinedLinearExecutor",
    "pipelined_linear",
    "execute_with_pipeline",
    "MicroBatchPipeline",
    "get_active_pipeline",
    "in_staggered_lane",
    "no_pipeline_yield",
    "benchmark_overlap",
]

_PIPELINE_TLS = PartyLocal()


def get_active_pipeline() -> Optional["MicroBatchPipeline"]:
    """Return the currently active MicroBatchPipeline on this party."""
    return getattr(_PIPELINE_TLS, "active", None)


def in_staggered_lane() -> bool:
    """Return True if the current thread is inside a staggered pipeline lane."""
    return get_pipeline_lane() is not None


@contextlib.contextmanager
def no_pipeline_yield():
    """Suppress staggered lane yielding within a one-time atomic section."""
    lane = get_pipeline_lane()
    if lane is None:
        yield
        return
    sched, _ = lane
    with sched.no_yield():
        yield


def _slice_along_dim(arr, dim: int, start: int, end: int):
    idx = [slice(None)] * arr.ndim
    idx[dim] = slice(start, end)
    return arr[tuple(idx)]


class _StaggeredScheduler:
    """Deterministic round-robin cooperative scheduler for `M` lanes.

    Exactly one lane runs Python, dealer, and XLA compute at a time and yields
    the turn whenever it is about to wait on an async collective whose send is
    already dispatched. Because all parties follow the identical turn order
    (`0 -> 1 -> ... -> M-1 -> 0 ...`), dealer calls, PRNG offsets, and
    communicator sequence IDs stay in strict lockstep while each lane's compute
    overlaps with the other lanes' in-flight network transfers.
    """

    def __init__(
        self,
        num_lanes: int,
        dim: int,
        lane_sizes: list[int],
        *,
        defer_dw_trunc: bool = False,
    ):
        self.num_lanes = int(num_lanes)
        self.dim = int(dim)
        self.lane_sizes = [int(s) for s in lane_sizes]
        self.total_batch = sum(self.lane_sizes)
        self.defer_dw_trunc = bool(defer_dw_trunc)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._turn = 0
        self._done = [False] * self.num_lanes
        self._sent = [False] * self.num_lanes
        self._no_yield_depth = 0
        self._error = None

        # Per-layer shared dynamic-weight Beaver slots (opened once on lane 0).
        self._slot_cursor = [0] * self.num_lanes
        self._weight_slots = {}

    def can_yield(self) -> bool:
        """Return True if the active lane may yield on collective waits."""
        return self._no_yield_depth == 0 and self._error is None

    @contextlib.contextmanager
    def no_yield(self):
        """Temporarily disable yielding (e.g. one-time lazy setup)."""
        self._no_yield_depth += 1
        try:
            yield
        finally:
            self._no_yield_depth -= 1

    def acquire_initial_turn(self, lane_id: int):
        """Block lane `lane_id` until its first deterministic turn arrives."""
        with self._lock:
            while self._turn != lane_id and self._error is None:
                self._cv.wait()
            if self._error is not None:
                raise self._error

    def mark_sent(self, lane_id: int):
        """Record that `lane_id` dispatched an async collective."""
        self._sent[lane_id] = True

    def _next_active_locked(self, cur: int) -> int:
        for step in range(1, self.num_lanes + 1):
            nxt = (cur + step) % self.num_lanes
            if not self._done[nxt]:
                return nxt
        return -1

    def yield_before_wait(self, lane_id: int):
        """Pass the CPU turn to the next active lane before waiting."""
        if not self._sent[lane_id]:
            return
        self._sent[lane_id] = False
        with self._lock:
            if self._error is not None:
                raise self._error
            nxt = self._next_active_locked(lane_id)
            if nxt == -1 or nxt == lane_id:
                return
            self._turn = nxt
            self._cv.notify_all()
            while self._turn != lane_id and self._error is None:
                self._cv.wait()
            if self._error is not None:
                raise self._error

    def mark_done(self, lane_id: int):
        """Mark `lane_id` finished and hand the turn to the next active lane."""
        with self._lock:
            self._done[lane_id] = True
            self._sent[lane_id] = False
            if self._turn == lane_id:
                self._turn = self._next_active_locked(lane_id)
                self._cv.notify_all()

    def abort(self, err: BaseException):
        """Record a lane failure and wake all lanes so none can hang."""
        with self._lock:
            if self._error is None:
                self._error = err
            self._cv.notify_all()

    def next_weight_slot(self, lane_id: int) -> int:
        """Return the next deterministic shared-weight slot index for a lane."""
        idx = self._slot_cursor[lane_id]
        self._slot_cursor[lane_id] = idx + 1
        return idx


def staggered_shared_weight_beaver(x, y):
    """Run a Beaver `matmul(x, y)` sharing one `delta = y - b` across lanes.

    Returns the untruncated `Array` product if a staggered lane with a shared
    dynamic 2-D weight is active, or `None` to fall back to standard Beaver.
    """
    lane = get_pipeline_lane()
    if lane is None:
        return None
    if getattr(y, "_shared_weight_id", None) is None:
        return None
    if getattr(cfg.mpc, "active_security", False):
        return None
    sched, lane_id = lane
    if sched.num_lanes <= 1 or x.dim() < 2 or y.dim() != 2:
        return None
    slice_dim = sched.dim % x.dim()
    if slice_dim >= x.dim() - 1:
        return None
    if x.size()[slice_dim] != sched.lane_sizes[lane_id]:
        return None

    dev_a, dev_b, dev_c = infer_triple_devices("matmul", x, y)
    if (
        isinstance(dev_a, jax.sharding.NamedSharding)
        or isinstance(dev_b, jax.sharding.NamedSharding)
        or isinstance(dev_c, jax.sharding.NamedSharding)
    ):
        return None

    is_rank0 = comm.get().get_rank() == 0
    if lane_id > 0:
        peek_idx = sched._slot_cursor[lane_id]
        slot = sched._weight_slots.get(peek_idx)
        if (
            slot is None
            or slot.get("weight_id") != y._shared_weight_id
            or slot["a"][lane_id] is None
            or tuple(slot["a"][lane_id].shape) != tuple(x.size())
            or tuple(slot["b"].shape) != tuple(y.size())
        ):
            return None
        slot_idx = sched.next_weight_slot(lane_id)
        a_sh = slot["a"][lane_id]
        c_sh = slot["c"][lane_id]
        eps_s = _sub_jit(x.share, a_sh)
        epsilon = comm.get().all_reduce(eps_s, op="sum")
        delta = slot["delta"]
    else:
        slot_idx = sched.next_weight_slot(lane_id)
        dealer = get_dealer()
        full_shape = list(x.size())
        full_shape[slice_dim] = sched.total_batch
        a_full, b_shared, c_full = dealer.generate_additive_triple(
            tuple(full_shape),
            y.size(),
            "matmul",
            device=(dev_a, dev_b, dev_c),
        )
        a_slices, c_slices = [], []
        off = 0
        for sz in sched.lane_sizes:
            end = off + sz
            a_slices.append(_slice_along_dim(a_full.share, slice_dim, off, end))
            c_slices.append(_slice_along_dim(c_full.share, slice_dim, off, end))
            off = end
        slot = {
            "weight_id": y._shared_weight_id,
            "a": a_slices,
            "c": c_slices,
            "b": b_shared.share,
            "delta": None,
            "remaining": sched.num_lanes,
        }
        sched._weight_slots[slot_idx] = slot
        a_sh = a_slices[0]
        c_sh = c_slices[0]
        eps_s, delta_s = _beaver_pre_diff(x.share, y.share, a_sh, slot["b"])
        epsilon, delta = comm.get().all_reduce(
            [eps_s, delta_s], op="sum", batched=True
        )
        slot["delta"] = delta

    out_sh = _beaver_matmul_combine(
        c_sh, epsilon, delta, a_sh, slot["b"], is_rank0
    )
    slot["a"][lane_id] = None
    slot["c"][lane_id] = None
    slot["remaining"] -= 1
    if slot["remaining"] == 0:
        sched._weight_slots.pop(slot_idx, None)
    return Array.from_shares(out_sh, precision=0, device=dev_c)


def staggered_dw_matmul(x_t, g):
    """Untruncated `x_t @ g` for deferred `dW` accumulation across lanes.

    Returns an `Array` at precision `x_t.precision + g.precision` when inside
    `MicroBatchPipeline.run_training_step`, or `None` otherwise.
    """
    lane = get_pipeline_lane()
    if lane is None:
        return None
    sched, _ = lane
    if not sched.defer_dw_trunc or not isinstance(g, Array):
        return None
    if x_t.precision <= 0 or g.precision <= 0:
        return None
    f_cfg = int(cfg.encoder.precision_bits)
    max_prod_bits = 52
    a = x_t
    b = g
    if (a.precision > f_cfg and b.precision > f_cfg) or (
        a.precision + b.precision > max_prod_bits
    ):
        if a.precision >= b.precision and a.precision > f_cfg:
            a = a.trunc_pr(62, a.precision - f_cfg)
            a.precision = f_cfg
        if (a.precision > f_cfg and b.precision > f_cfg) or (
            b.precision > f_cfg and a.precision + b.precision > max_prod_bits
        ):
            b = b.trunc_pr(62, b.precision - f_cfg)
            b.precision = f_cfg
    out = _beaver_protocol("matmul", a, b)
    out.precision = a.precision + b.precision
    return out


def _run_staggered_lanes(
    lane_fns: list[Callable[[], object]],
    dim: int,
    lane_sizes: list[int],
    *,
    defer_dw_trunc: bool = False,
) -> list:
    """Execute `lane_fns` across `M` deterministically staggered threads."""
    n = len(lane_fns)
    if n == 0:
        return []
    if n == 1:
        return [lane_fns[0]()]

    sched = _StaggeredScheduler(
        n, dim, lane_sizes, defer_dw_trunc=defer_dw_trunc
    )
    parent_token = current_party_token()
    from prix.autograd import is_grad_enabled
    from prix.autograd import set_grad_enabled

    parent_grad_enabled = is_grad_enabled()
    results = [None] * n

    def _worker(lane_id: int):
        prev_lane = None
        try:
            with bind_party_context(parent_token):
                set_grad_enabled(parent_grad_enabled)
                sched.acquire_initial_turn(lane_id)
                prev_lane = set_pipeline_lane((sched, lane_id))
                results[lane_id] = lane_fns[lane_id]()
                set_pipeline_lane(prev_lane)
                prev_lane = None
                sched.mark_done(lane_id)
        except BaseException as err:  # noqa: BLE001
            if prev_lane is not None or get_pipeline_lane() is not None:
                set_pipeline_lane(prev_lane)
            sched.abort(err)

    threads = [
        threading.Thread(
            target=_worker,
            args=(k,),
            name=f"prix-pipe-lane-{k}",
            daemon=True,
        )
        for k in range(n)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if sched._error is not None:
        raise sched._error
    return results


def _can_share_weight_triple(
    microbatches: list[Array],
    slice_dim: int,
    dev_a,
    dev_b,
    dev_c,
) -> bool:
    """Return True if `microbatches` can share one `delta = W^T - b`."""
    if len(microbatches) <= 1:
        return False
    mb0 = microbatches[0]
    if mb0.ndim < 2 or not (0 <= slice_dim < mb0.ndim - 1):
        return False
    if (
        isinstance(dev_a, jax.sharding.NamedSharding)
        or isinstance(dev_b, jax.sharding.NamedSharding)
        or isinstance(dev_c, jax.sharding.NamedSharding)
    ):
        return False
    ref_shape = mb0.size()
    for mb in microbatches[1:]:
        if mb.ndim != mb0.ndim:
            return False
        s = mb.size()
        for ax in range(mb0.ndim):
            if ax != slice_dim and s[ax] != ref_shape[ax]:
                return False
    return True


class PipelinedLinearExecutor:
    """Execute linear transforms over micro-batches with comm-compute overlap.

    Overlaps the cross-party Beaver difference network exchange of micro-batch i
    with the local accelerator GEMM computation of micro-batch i-1 and the
    interactive truncation rounds (`prob`, `sigma_ars*`, `step_ars*`) of
    earlier micro-batches. When weights are dynamic (general Beaver triples),
    shares a single `delta = W^T - b` opening across all micro-batches so zero
    redundant weight bytes are transmitted.
    """

    @staticmethod
    def execute(
        microbatches: list[Array],
        weight: Array,
        bias: Array | None = None,
        dim: int = 0,
    ) -> list[Array]:
        """Execute y_k = x_k @ weight.T + bias via a multi-stage pipeline."""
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
        max_prod_bits = 52
        max_mb_prec = max(mb.precision for mb in microbatches)
        if w_t.precision > f_cfg:
            if (
                w_t.precision + max_mb_prec > max_prod_bits
                or max_mb_prec > f_cfg
            ):
                w_t = w_t.trunc_pr(62, w_t.precision - f_cfg)
                w_t.precision = f_cfg

        # Pre-normalize any micro-batch whose precision cannot defer with w_t.
        norm_mbs = []
        for mb in microbatches:
            x_k = mb
            if x_k.precision > f_cfg and (
                w_t.precision > f_cfg
                or x_k.precision + w_t.precision > max_prod_bits
            ):
                x_k = x_k.trunc_pr(62, x_k.precision - f_cfg)
                x_k.precision = f_cfg
            norm_mbs.append(x_k)

        dealer = get_dealer()
        results = []

        # Determine whether static masked weights apply or if general Beaver
        # micro-batches can share a single `delta = W^T - b` opening.
        is_param = getattr(w_t, "_is_parameter", False)
        use_linear_triple = (
            masked_weights_active()
            and is_param
            and (
                not getattr(dealer, "MASKED_WEIGHTS", False)
                or getattr(w_t, "_wview", None) is not None
            )
        )
        shared_beaver = None
        if not use_linear_triple:
            dev_a0, dev_b0, dev_c0 = infer_triple_devices(
                "matmul", norm_mbs[0], w_t
            )
            slice_dim = int(dim) % max(1, norm_mbs[0].ndim)
            if _can_share_weight_triple(
                norm_mbs, slice_dim, dev_a0, dev_b0, dev_c0
            ):
                full_shape = list(norm_mbs[0].size())
                full_shape[slice_dim] = sum(
                    mb.size()[slice_dim] for mb in norm_mbs
                )
                a_full, b_shared, c_full = dealer.generate_additive_triple(
                    tuple(full_shape),
                    w_t.size(),
                    "matmul",
                    device=(dev_a0, dev_b0, dev_c0),
                )
                a_slices, c_slices = [], []
                off = 0
                for mb in norm_mbs:
                    sz = mb.size()[slice_dim]
                    a_slices.append(
                        _slice_along_dim(a_full.share, slice_dim, off, off + sz)
                    )
                    c_slices.append(
                        _slice_along_dim(c_full.share, slice_dim, off, off + sz)
                    )
                    off += sz
                shared_beaver = {
                    "a": a_slices,
                    "c": c_slices,
                    "b": b_shared.share,
                    "delta": None,
                    "dev_c": dev_c0,
                }

        # Three-stage queues: Round 1 (Beaver), Round 2 (trunc R1),
        # Round 3 (Step-ARS R2 / finalization).
        in_flight_r1 = []
        in_flight_r2 = []
        in_flight_r3 = []
        step_ars_active = cfg.encoder.truncation in STEP_ARS_MODES

        def _launch_opening(idx: int, x_k: Array):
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

            if use_linear_triple:
                from prix.diagnostics.cost_model import _MetaShare

                w_plain = getattr(w_t, "_plain_encoded", None)
                if (
                    w_plain is not None
                    and not getattr(dealer, "MASKED_WEIGHTS", False)
                    and not isinstance(w_plain, _MetaShare)
                ):
                    stage_dev = (
                        dev_b
                        if dev_b is not None
                        else (
                            jax.devices()[0]
                            if jax.default_backend() != "cpu"
                            else None
                        )
                    )
                    if stage_dev is not None:
                        w_plain = to_jax(
                            w_plain, device=stage_dev, dtype=DATATYPE
                        )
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

            if shared_beaver is not None:
                a_sh = shared_beaver["a"][idx]
                c_sh = shared_beaver["c"][idx]
                b_sh = shared_beaver["b"]
                if idx == 0:
                    eps_s, delta_s = _beaver_pre_diff(x_sh, y_sh, a_sh, b_sh)
                    handle = comm.get().all_reduce(
                        [eps_s, delta_s], op="sum", batched=True, async_op=True
                    )
                    return (
                        "shared_first",
                        handle,
                        (a_sh, b_sh, c_sh),
                        shared_beaver["dev_c"],
                        x_k,
                    )
                eps_s = _sub_jit(x_sh, a_sh)
                handle = comm.get().all_reduce(eps_s, op="sum", async_op=True)
                return (
                    "shared_rest",
                    handle,
                    (a_sh, b_sh, c_sh),
                    shared_beaver["dev_c"],
                    x_k,
                )

            # General per-microbatch Beaver triple fallback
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
            elif kind == "shared_first":
                _, handle, (a_sh, b_sh, c_sh), dev_c, x_k = item
                epsilon, delta = handle.wait()
                shared_beaver["delta"] = delta
                out_sh = _beaver_matmul_combine(
                    c_sh, epsilon, delta, a_sh, b_sh, is_rank0
                )
                out = Array.from_shares(out_sh, precision=0, device=dev_c)
            elif kind == "shared_rest":
                _, handle, (a_sh, b_sh, c_sh), dev_c, x_k = item
                epsilon = handle.wait()
                delta = shared_beaver["delta"]
                out_sh = _beaver_matmul_combine(
                    c_sh, epsilon, delta, a_sh, b_sh, is_rank0
                )
                out = Array.from_shares(out_sh, precision=0, device=dev_c)
            elif kind == "general_same":
                _, handle, (a, b, c), (_x_sh, _y_sh), dev_c, x_k = item
                ed = handle.wait()
                c.share = _beaver_matmul_combine_ed(
                    c.share, ed, a.share, b.share, is_rank0
                )
                if isinstance(dev_c, jax.sharding.NamedSharding):
                    c.share = to_jax(c.share, device=dev_c, dtype=DATATYPE)
                out = c
            else:
                _, handle, (a, b, c), (_x_sh, _y_sh), dev_c, x_k = item
                epsilon, delta = handle.wait()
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
                m = (
                    (x_k.precision + w_t.precision - f_cfg)
                    if deferred
                    else int(w_t.precision)
                )
                if cfg.encoder.truncation == "prob":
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
                if cfg.encoder.truncation in STEP_ARS_MODES:
                    from prix.step.truncation import step_ars_batch_gen

                    if m <= 0 or int(out.share.size) == 0:
                        return ("done", out)
                    gen = step_ars_batch_gen(
                        [(out, m)], **STEP_ARS_MODES[cfg.encoder.truncation]
                    )
                    try:
                        h1 = next(gen)
                    except StopIteration as stop:
                        y_out = stop.value[0]
                        y_out.precision = out.precision
                        return ("done", y_out)
                    return ("step_ars_r1", gen, h1, out.precision)
                if cfg.encoder.truncation in STEP_TELE_MODES:
                    import numpy as np

                    from prix.diagnostics.cost_model import _MetaShare
                    from prix.diagnostics.cost_model import is_symbolic_mode
                    from prix.step import tele_kernels
                    from prix.step.truncation import _ARS_GAP_BITS
                    from prix.step.truncation import _ars_r1_mask_jit

                    if m <= 0 or int(out.share.size) == 0:
                        return ("done", out)
                    if comm.get().get_world_size() == 1:
                        y_sh = (
                            _MetaShare(out.size(), np.int64)
                            if (
                                is_symbolic_mode()
                                or isinstance(out.share, _MetaShare)
                            )
                            else jax.lax.shift_right_arithmetic(
                                out.share, jnp.int64(m)
                            )
                        )
                        return (
                            "done",
                            Array.from_shares(
                                y_sh,
                                precision=out.precision,
                                device=out.device,
                            ),
                        )
                    ringprobe.record("trunc_prob", out.share)
                    max_chunks = STEP_TELE_MODES[cfg.encoder.truncation][
                        "max_chunks"
                    ]
                    lay = tele_kernels.resolve_tele_layout(
                        m, max_chunks=max_chunks
                    )
                    out_shape = out.size()
                    if is_symbolic_mode():
                        dealer.generate_step_tele(
                            int(out.nelement()),
                            m,
                            max_chunks=max_chunks,
                            device=out.device,
                        )
                        t_handle = comm.get().all_reduce(
                            _MetaShare((int(out.nelement()),), np.int64),
                            op="sum",
                            async_op=True,
                        )
                        return (
                            "step_tele_async",
                            out,
                            t_handle,
                            None,
                            lay,
                            m,
                            is_rank0,
                            out_shape,
                        )
                    x_flat = to_jax(out.share, dtype=DATATYPE).reshape(-1)
                    r_sh, blk_sh = dealer.generate_step_tele(
                        int(x_flat.size),
                        m,
                        max_chunks=max_chunks,
                        device=out.device,
                    )
                    offset = (1 << _ARS_GAP_BITS) if is_rank0 else 0
                    t_handle = comm.get().all_reduce(
                        _ars_r1_mask_jit(x_flat, r_sh.share, jnp.int64(offset)),
                        op="sum",
                        async_op=True,
                    )
                    return (
                        "step_tele_async",
                        out,
                        t_handle,
                        blk_sh,
                        lay,
                        m,
                        is_rank0,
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

        def _advance_r2_to_r3(r2_item):
            if r2_item[0] != "step_ars_r1":
                return r2_item
            _, gen, h1, out_prec = r2_item
            c1 = h1.wait()
            try:
                h2 = gen.send(c1)
            except StopIteration as stop:
                y_out = stop.value[0]
                y_out.precision = out_prec
                return ("done", y_out)
            return ("step_ars_r2", gen, h2, out_prec)

        def _finalize_trunc_and_bias(r3_item):
            tag = r3_item[0]
            if tag == "prob_async":
                _, out, t_handle, r_sh, b_sh, m, is_rank0 = r3_item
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
                ) = r3_item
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
            elif tag == "step_tele_async":
                import numpy as np

                from prix.diagnostics.cost_model import _MetaShare
                from prix.diagnostics.cost_model import is_symbolic_mode
                from prix.step import tele_kernels

                _, out, t_handle, blk_sh, lay, m, is_rank0, out_shape = r3_item
                c_rev = t_handle.wait()
                if is_symbolic_mode():
                    y_share = _MetaShare(out_shape, np.int64)
                else:
                    c_rev = to_jax(c_rev, dtype=DATATYPE)
                    y_share = tele_kernels.tele_output_share(
                        c_rev, blk_sh.share, lay, is_rank0
                    ).reshape(out_shape)
                ringprobe.record_trunc_outcome(
                    ringprobe.trunc_tag("trunc_prob"),
                    out.share,
                    y_share,
                    m,
                    bits=True,
                    l=ringprobe.SIGMA_ARS_L,
                    tol=max(ringprobe.TRUNC_TOL, lay.c_chunks / 2.0 + 1.0),
                )
                out = Array.from_shares(
                    y_share, precision=out.precision, device=out.device
                )
            elif tag == "step_ars_r2":
                _, gen, h_cur, out_prec = r3_item
                try:
                    while True:
                        val = h_cur.wait()
                        h_cur = gen.send(val)
                except StopIteration as stop:
                    out = stop.value[0]
                    out.precision = out_prec
            elif tag == "sync_trunc":
                _, out, x_prec, w_prec, f_cfg, deferred = r3_item
                m = (x_prec + w_prec - f_cfg) if deferred else int(w_prec)
                out = out.trunc_pr(62, m)
                if deferred:
                    out.precision = f_cfg
            else:
                _, out = r3_item

            if bias is not None:
                out = out.add(bias) if hasattr(out, "add") else (out + bias)
            return out

        # Pipeline loop across Round 1 (Beaver), GEMM + Trunc R1, and Trunc R2:
        if step_ars_active:
            for idx, mb in enumerate(norm_mbs):
                in_flight_r1.append(_launch_opening(idx, mb))
                if len(in_flight_r1) >= 2:
                    in_flight_r2.append(
                        _run_gemm_and_launch_trunc(in_flight_r1.pop(0))
                    )
                if len(in_flight_r2) >= 2:
                    in_flight_r3.append(_advance_r2_to_r3(in_flight_r2.pop(0)))
                if len(in_flight_r3) >= 2:
                    results.append(
                        _finalize_trunc_and_bias(in_flight_r3.pop(0))
                    )
            while in_flight_r1:
                in_flight_r2.append(
                    _run_gemm_and_launch_trunc(in_flight_r1.pop(0))
                )
                if len(in_flight_r2) >= 2:
                    in_flight_r3.append(_advance_r2_to_r3(in_flight_r2.pop(0)))
                if len(in_flight_r3) >= 2:
                    results.append(
                        _finalize_trunc_and_bias(in_flight_r3.pop(0))
                    )
            while in_flight_r2:
                in_flight_r3.append(_advance_r2_to_r3(in_flight_r2.pop(0)))
                if len(in_flight_r3) >= 2:
                    results.append(
                        _finalize_trunc_and_bias(in_flight_r3.pop(0))
                    )
            while in_flight_r3:
                results.append(_finalize_trunc_and_bias(in_flight_r3.pop(0)))
        else:
            for idx, mb in enumerate(norm_mbs):
                in_flight_r1.append(_launch_opening(idx, mb))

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
    dim: int = 0,
) -> list[Array]:
    """Evaluate x @ weight.T + bias across micro-batches with overlap."""
    return PipelinedLinearExecutor.execute(x_microbatches, weight, bias, dim)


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
            and not in_staggered_lane()
            and g.ndim > 0
            and g.shape[bp.active_dim % g.ndim] >= bp.num_microbatches
        ):
            bd = bp.active_dim % g.ndim
            g_mbs = bp.split_batch(g, dim=bd)
            dx_mbs = PipelinedLinearExecutor.execute(
                g_mbs, weight.t(), None, dim=bd
            )
            dx_raw = bp.merge_batch(dx_mbs, dim=bd)
        else:
            dx_raw = g.matmul(weight)
        grads.append((x, _unbroadcast(dx_raw, _shape(x))))
    if isinstance(weight, Array) and weight.requires_grad:
        w_t_shape = (weight.shape[1], weight.shape[0])
        x_sh = _shape(x)
        g_sh = _shape(g)
        if len(x_sh) > 2 and len(g_sh) == len(x_sh) and x_sh[:-2] == g_sh[:-2]:
            n_rows = 1
            for s in x_sh[:-1]:
                n_rows *= int(s)
            dw_t = _swap_last(x.reshape(n_rows, x_sh[-1])).matmul(
                g.reshape(n_rows, g_sh[-1])
            )
        else:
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
        outs = PipelinedLinearExecutor.execute(mbs, weight, bias, dim=d)
        return pipe.merge_batch(outs, dim=d)

    ctx = autograd.Context((x, weight, bias), {"dim": d})
    with autograd.no_grad():
        mbs = pipe.split_batch(x, dim=d)
        outs = PipelinedLinearExecutor.execute(mbs, weight, bias, dim=d)
        out = pipe.merge_batch(outs, dim=d)
    ctx.out = out
    ctx.inputs = tuple(
        a for a in (x, weight, bias) if isinstance(a, Array) and a.requires_grad
    )
    return autograd._mark(
        out, autograd.Node("pipelined_linear", _pipelined_linear_bwd, ctx)
    )


def _public_scalar_share(val: float, shape, precision: int, device):
    """Build an exact additive share of public scalar `val` with zero comm."""
    is_rank0 = comm.get().get_rank() == 0
    if is_rank0:
        arr = jnp.full(shape, float(val), dtype=jnp.float32)
        sh = encode(arr, precision=precision, device=device)
    else:
        sh = to_jax(jnp.zeros(shape, dtype=DATATYPE), device=device)
    return Array.from_shares(sh, precision=precision, device=device)


class MicroBatchPipeline:
    """Orchestrator splitting batches into micro-batches for pipelined runs.

    Evaluates modules, callables, or full training steps using a staggered
    compute/communication schedule across `num_microbatches` micro-batches:
    - `pipeline.run(fn, x, dim=0)` and `with prix.no_grad(), pipeline: mod(x)`
      run `M` staggered lanes across the entire module (overlapping all linear
      and nonlinear compute with network transfers).
    - `pipeline.run_training_step(model, loss_fn, x, y, optimizer)` runs `M`
      staggered forward + loss + backward lanes with shared dynamic weight
      openings and deferred `dW` truncation, then steps `optimizer`.
    - Direct calls to `Linear` / `coalesced_linear` / `kv_cache` inside
      `with pipeline:` fall back cleanly to `PipelinedLinearExecutor`.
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

    def _can_stagger(self, x: Array, dim: int) -> bool:
        from prix.diagnostics.cost_model import is_symbolic_mode

        if self.num_microbatches <= 1 or in_staggered_lane():
            return False
        if not isinstance(x, Array) or x.ndim <= 0:
            return False
        if is_symbolic_mode():
            return False
        if not comm.is_initialized() or comm.get().get_world_size() < 2:
            return False
        d = int(dim) % x.ndim
        return x.shape[d] >= self.num_microbatches

    def run(
        self, module_fn: Callable[[Array], Array], x: Array, dim: int = 0
    ) -> Array:
        """Execute `module_fn` over `x` with whole-module staggered overlap."""
        if not self._can_stagger(x, dim):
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

        d = int(dim) % x.ndim
        mbs = self.split_batch(x, dim=d)
        lane_sizes = [int(mb.shape[d]) for mb in mbs]
        outs = _run_staggered_lanes(
            [lambda mb=mb: module_fn(mb) for mb in mbs],
            dim=d,
            lane_sizes=lane_sizes,
            defer_dw_trunc=False,
        )
        return self.merge_batch(outs, dim=d)

    def run_training_step(
        self,
        model: Callable[[Array], Array],
        loss_fn: Callable[[Array, Array], Array],
        x: Array,
        y: Array,
        optimizer=None,
        dim: int = 0,
    ) -> Array:
        """Run a full forward + backward (+ optional optimizer) training step.

        Splits `(x, y)` along `dim` into `num_microbatches` micro-batches,
        executes all lanes with deterministic round-robin compute/comm overlap,
        shares dynamic weight openings (`delta = W - b`) across lanes, defers
        `dW` truncation until gradients are accumulated across all micro-batches
        (truncating each weight gradient once), and steps `optimizer` if given.
        """
        if optimizer is not None:
            optimizer.zero_grad()

        if (
            not self._can_stagger(x, dim)
            or not isinstance(y, Array)
            or y.ndim == 0
        ):
            loss = loss_fn(model(x), y)
            loss.backward()
            if optimizer is not None:
                optimizer.step()
            return loss

        d = int(dim) % x.ndim
        dy = int(dim) % y.ndim
        if y.shape[dy] != x.shape[d]:
            loss = loss_fn(model(x), y)
            loss.backward()
            if optimizer is not None:
                optimizer.step()
            return loss

        total_b = int(x.shape[d])
        x_needs_grad = bool(getattr(x, "requires_grad", False))
        with prix.no_grad():
            x_mbs = self.split_batch(x, dim=d)
            y_mbs = self.split_batch(y, dim=dy)
        if x_needs_grad:
            for mb in x_mbs:
                mb._node = None
                mb.requires_grad = True
        lane_sizes = [int(mb.shape[d]) for mb in x_mbs]
        f_cfg = int(cfg.encoder.precision_bits)

        def _make_lane(x_mb, y_mb, sz):
            scale = float(sz) / float(total_b)

            def _lane():
                loss_k = loss_fn(model(x_mb), y_mb)
                g_init = _public_scalar_share(
                    scale, loss_k.share.shape, f_cfg, loss_k.device
                )
                loss_k.backward(grad=g_init)
                return loss_k

            return _lane

        lane_fns = [
            _make_lane(x_mb, y_mb, sz)
            for x_mb, y_mb, sz in zip(x_mbs, y_mbs, lane_sizes, strict=True)
        ]
        losses = _run_staggered_lanes(
            lane_fns, dim=d, lane_sizes=lane_sizes, defer_dw_trunc=True
        )

        # Truncate deferred 2f parameter gradients once across all microbatches.
        with prix.no_grad():
            seen_ids = set()
            params = []
            if optimizer is not None:
                for p in optimizer.params:
                    if id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        params.append(p)
            if hasattr(model, "parameters"):
                for p in model.parameters():
                    if isinstance(p, Array) and id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        params.append(p)
            from prix.dealer.base import _weight_registry

            for entry in _weight_registry().values():
                p = entry.get("base")
                if isinstance(p, Array) and id(p) not in seen_ids:
                    seen_ids.add(id(p))
                    params.append(p)
            for p in params:
                if p.grad is not None and p.grad.precision > f_cfg:
                    p.grad = p.grad.trunc_pr(62, p.grad.precision - f_cfg)
                    p.grad.precision = f_cfg

            if x_needs_grad:
                x_grad = self.merge_batch([mb.grad for mb in x_mbs], dim=d)
                x.grad = x_grad if x.grad is None else x.grad + x_grad

            if all(sz == lane_sizes[0] for sz in lane_sizes):
                loss_total = losses[0]
                for lk in losses[1:]:
                    loss_total = loss_total + lk
                loss_out = loss_total.div(len(losses))
            else:
                loss_out = losses[0] * (lane_sizes[0] / float(total_b))
                for lk, sz in zip(losses[1:], lane_sizes[1:], strict=True):
                    loss_out = loss_out + lk * (sz / float(total_b))

        if optimizer is not None:
            optimizer.step()
        return loss_out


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

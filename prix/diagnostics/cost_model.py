#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-compute symbolic cost estimator (`estimate_cost`) and `meta_init`.

Executes real PriX `nn.Module`s, presets, overrides, and custom plugins on
0-byte `_MetaShare` descriptors with `_SymbolicComm` and `_SymbolicDealer`
to compute exact rounds, online communication bytes, preprocessing key bytes
(at lambda = 128), and optional analytical LAN/WAN latency in milliseconds—
even for 7B–70B parameter models.
"""

import contextlib
import copy
import dataclasses
import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from prix.communicator.communicator import AsyncCommHandle
from prix.communicator.communicator import Communicator
from prix.communicator.tcp_communicator import NETWORK_PROFILES
from prix.config import cfg
from prix.dealer.base import Dealer
from prix.dealer.base import _acct_fss_key
from prix.dealer.base import _acct_preproc
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import reset_weight_registry
from prix.diagnostics.breakdown import CostBreakdown
from prix.diagnostics.breakdown import _fmt_bytes
from prix.diagnostics.breakdown import breakdown
from prix.runtime.tls import PartyLocal

_SYM_TLS = PartyLocal()


def _reset_compute_stats():
    _SYM_TLS.compute = {
        "matmul_flops": 0,
        "fss_prg_blocks": 0,
        "elem_ops": 0,
    }


def _acct_compute(*, matmul_flops=0, fss_prg_blocks=0, elem_ops=0):
    st = getattr(_SYM_TLS, "compute", None)
    if st is None:
        return
    if matmul_flops:
        st["matmul_flops"] += int(matmul_flops)
    if fss_prg_blocks:
        st["fss_prg_blocks"] += int(fss_prg_blocks)
    if elem_ops:
        st["elem_ops"] += int(elem_ops)


def _get_compute_stats() -> dict:
    st = getattr(_SYM_TLS, "compute", None)
    if st is None:
        return {"matmul_flops": 0, "fss_prg_blocks": 0, "elem_ops": 0}
    return dict(st)


def _matmul_flops(s0, s1) -> int:
    s0, s1 = _norm_shape(s0), _norm_shape(s1)
    if len(s0) == 1 and len(s1) == 1:
        return 2 * s0[0]
    if len(s0) == 1:
        k, n = s0[0], s1[-1]
        b = _prod(s1[:-2])
        return 2 * b * k * n
    if len(s1) == 1:
        m, k = s0[-2], s0[-1]
        b = _prod(s0[:-2])
        return 2 * b * m * k
    batch = np.broadcast_shapes(s0[:-2], s1[:-2])
    m, k, n = s0[-2], s0[-1], s1[-1]
    return 2 * _prod(batch) * m * k * n


def _conv_flops(op, s0, s1, c_shape) -> int:
    if op == "conv1d":
        c_in_per_g = s1[1]
        k = s1[2]
        return 2 * _prod(c_shape) * c_in_per_g * k
    c_in_per_g = s1[1]
    kh, kw = s1[2], s1[3]
    return 2 * _prod(c_shape) * c_in_per_g * kh * kw


@dataclasses.dataclass
class HardwareProfile:
    """Compute throughput profile for roofline latency estimation.

    Rates represent effective per-party sustained 64-bit ring throughput:
      - `matmul_gops`: 64-bit ring matmul/conv Gops/s (2 MACs = 2 ops)
      - `prg_mblocks_s`: million 128-bit PRG block evaluations / s (FSS trees)
      - `elem_gops`: 64-bit elementwise ring / LUT dot-product Gops/s
    """

    name: str
    matmul_gops: float
    prg_mblocks_s: float
    elem_gops: float
    calibrated: bool = False

    def estimate_ms(
        self, *, matmul_flops: int, fss_prg_blocks: int, elem_ops: int
    ) -> float:
        """Predict local compute time in milliseconds for one party."""
        mm_ms = (
            (matmul_flops / (self.matmul_gops * 1e6))
            if self.matmul_gops > 0
            else 0.0
        )
        prg_ms = (
            (fss_prg_blocks / (self.prg_mblocks_s * 1e3))
            if self.prg_mblocks_s > 0
            else 0.0
        )
        el_ms = (
            (elem_ops / (self.elem_gops * 1e6)) if self.elem_gops > 0 else 0.0
        )
        return float(mm_ms + prg_ms + el_ms)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dict representation."""
        return dataclasses.asdict(self)


# Representative sustained 64-bit ring throughput reference profiles.
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "cpu": HardwareProfile(
        name="cpu", matmul_gops=25.0, prg_mblocks_s=120.0, elem_gops=4.0
    ),
    "gpu": HardwareProfile(
        name="gpu", matmul_gops=2500.0, prg_mblocks_s=1500.0, elem_gops=120.0
    ),
    "tpu": HardwareProfile(
        name="tpu", matmul_gops=4000.0, prg_mblocks_s=1000.0, elem_gops=150.0
    ),
}


def calibrate_hardware(
    *,
    matmul_dim=256,
    prg_elems=65536,
    elem_size=262144,
    repeats=3,
) -> HardwareProfile:
    """Measure local 64-bit ring matmul, PRG, and elementwise throughput.

    Runs lightweight (~50-200 ms) local micro-benchmarks using PriX's actual
    64-bit ring matmul (`prix.ring._int64_matmul`) and PRG kernels so
    `estimate_cost(..., hardware=calibrate_hardware())` predicts end-to-end
    (compute + communication) latency for this machine.
    """
    from prix.random import PRNGGenerator
    from prix.ring import _int64_matmul

    d = int(matmul_dim)
    a = jnp.ones((d, d), dtype=jnp.int64)
    b = jnp.ones((d, d), dtype=jnp.int64)
    # Warm up XLA kernels before timing.
    _int64_matmul(a, b).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(int(repeats)):
        _int64_matmul(a, b).block_until_ready()
    dt_mm = max(1e-6, (time.perf_counter() - t0) / int(repeats))
    matmul_gops = (2.0 * d * d * d) / (dt_mm * 1e9)

    gen = PRNGGenerator(seed=bytes(16))
    n_prg = int(prg_elems)
    gen.next_uint64((n_prg,))
    t0 = time.perf_counter()
    for _ in range(int(repeats)):
        gen.next_uint64((n_prg,))
    dt_prg = max(1e-6, (time.perf_counter() - t0) / int(repeats))
    # Each 128-bit PRG block yields two int64 words.
    prg_mblocks_s = (0.5 * n_prg) / (dt_prg * 1e6)

    n_el = int(elem_size)
    u = jnp.ones((n_el,), dtype=jnp.int64)
    v = jnp.ones((n_el,), dtype=jnp.int64)
    (u * v + u).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(int(repeats)):
        (u * v + u).block_until_ready()
    dt_el = max(1e-6, (time.perf_counter() - t0) / int(repeats))
    elem_gops = (2.0 * n_el) / (dt_el * 1e9)

    return HardwareProfile(
        name="local_calibrated",
        matmul_gops=float(matmul_gops),
        prg_mblocks_s=float(prg_mblocks_s),
        elem_gops=float(elem_gops),
        calibrated=True,
    )


def _resolve_hardware(hardware) -> HardwareProfile | None:
    if hardware is None:
        return None
    if isinstance(hardware, HardwareProfile):
        return hardware
    if isinstance(hardware, str):
        key = hardware.strip().lower()
        if key == "auto":
            return calibrate_hardware()
        if key not in HARDWARE_PROFILES:
            raise ValueError(
                f"Unknown hardware profile {hardware!r}; expected one of "
                f"{sorted(HARDWARE_PROFILES)}, 'auto', or a HardwareProfile"
            )
        return HARDWARE_PROFILES[key]
    if isinstance(hardware, dict):
        return HardwareProfile(
            name=str(hardware.get("name", "custom")),
            matmul_gops=float(hardware["matmul_gops"]),
            prg_mblocks_s=float(hardware["prg_mblocks_s"]),
            elem_gops=float(hardware["elem_gops"]),
            calibrated=bool(hardware.get("calibrated", False)),
        )
    raise TypeError(
        f"hardware must be a profile name, HardwareProfile, dict, or None; "
        f"got {type(hardware).__name__}"
    )


def is_symbolic_mode() -> bool:
    """Return True if this thread is currently running `estimate_cost()`."""
    return bool(getattr(_SYM_TLS, "active", False))


def _prod(shape) -> int:
    return math.prod(int(d) for d in shape) if len(shape) > 0 else 1


def _norm_shape(shape) -> tuple[int, ...]:
    if isinstance(shape, int):
        return (int(shape),)
    return tuple(int(d) for d in shape)


def _resolve_reshape(old_shape, new_shape) -> tuple[int, ...]:
    if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
        new_shape = tuple(new_shape[0])
    new_shape = tuple(int(d) for d in new_shape)
    total = _prod(old_shape)
    neg = [i for i, d in enumerate(new_shape) if d < 0]
    if not neg:
        return new_shape
    if len(neg) > 1:
        raise ValueError(f"cannot specify more than one -1 dim: {new_shape}")
    known = _prod([d for d in new_shape if d >= 0])
    out = list(new_shape)
    out[neg[0]] = total // max(1, known) if known else 0
    return tuple(out)


def _index_shape(shape, index) -> tuple[int, ...]:
    """Compute NumPy-exact output shape for `arr[index]` using O(1) memory."""
    if not isinstance(index, tuple):
        index = (index,)
    # Replace integer-array / boolean-array indices cleanly; for basic slicing
    # use a 1-byte strided broadcast view so huge shapes allocate zero memory.
    has_fancy = any(
        isinstance(ix, (list, np.ndarray, jnp.ndarray, _MetaShare))
        for ix in index
    )
    if not has_fancy:
        view = np.broadcast_to(np.zeros((), dtype=np.int8), shape)
        return tuple(int(d) for d in view[index].shape)
    # Handle 1D/ND index arrays (e.g. logits.flatten()[idx_keep] or take).
    expanded = []
    n_non_none = sum(1 for ix in index if ix is not None and ix is not Ellipsis)
    for ix in index:
        if ix is Ellipsis:
            expanded.extend([slice(None)] * max(0, len(shape) - n_non_none))
        else:
            expanded.append(ix)
    out_shape = []
    fancy_shapes = []
    dim_i = 0
    for ix in expanded:
        if ix is None:
            out_shape.append(1)
        elif isinstance(ix, (int, np.integer)):
            dim_i += 1
        elif isinstance(ix, slice):
            d = shape[dim_i]
            start, stop, step = ix.indices(d)
            out_shape.append(len(range(start, stop, step)))
            dim_i += 1
        else:
            arr_sh = ix.shape if hasattr(ix, "shape") else np.asarray(ix).shape
            fancy_shapes.append(tuple(int(d) for d in arr_sh))
            out_shape.append("__fancy__")
            dim_i += 1
    while dim_i < len(shape):
        out_shape.append(shape[dim_i])
        dim_i += 1
    if fancy_shapes:
        bcast = np.broadcast_shapes(*fancy_shapes)
        first = out_shape.index("__fancy__")
        cleaned = [d for d in out_shape if d != "__fancy__"]
        cleaned[first:first] = list(bcast)
        return tuple(int(d) for d in cleaned)
    return tuple(int(d) for d in out_shape)


class _MetaAt:
    def __init__(self, parent):
        self._parent = parent

    def __getitem__(self, index):
        return self

    def set(self, val):
        return self._parent.copy()

    def add(self, val):
        return self._parent.copy()


class _MetaShare:
    """Zero-byte array descriptor supporting shape/dtype propagation."""

    __array_priority__ = 1000

    def __init__(self, shape, dtype=np.int64):
        self.shape = _norm_shape(shape)
        self.dtype = np.dtype(dtype)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return _prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    @property
    def at(self):
        return _MetaAt(self)

    @property
    def T(self):  # noqa: N802
        return _MetaShare(self.shape[::-1], self.dtype)

    def __len__(self):
        if self.ndim == 0:
            raise TypeError("len() of unsized _MetaShare")
        return self.shape[0]

    def __repr__(self):
        return f"_MetaShare(shape={self.shape}, dtype={self.dtype})"

    def copy(self):
        return _MetaShare(self.shape, self.dtype)

    def astype(self, dtype):
        return _MetaShare(self.shape, dtype)

    def view(self, dtype):
        return _MetaShare(self.shape, dtype)

    def reshape(self, *shape):
        return _MetaShare(_resolve_reshape(self.shape, shape), self.dtype)

    def flatten(self):
        return _MetaShare((self.size,), self.dtype)

    def ravel(self):
        return self.flatten()

    def transpose(self, *axes):
        if not axes:
            return self.T
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return _MetaShare(tuple(self.shape[a] for a in axes), self.dtype)

    def swapaxes(self, a, b):
        axes = list(range(self.ndim))
        axes[a], axes[b] = axes[b], axes[a]
        return self.transpose(axes)

    def squeeze(self, axis=None):
        if axis is None:
            return _MetaShare(
                tuple(d for d in self.shape if d != 1), self.dtype
            )
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        axes = {a % self.ndim for a in axes}
        return _MetaShare(
            tuple(d for i, d in enumerate(self.shape) if i not in axes),
            self.dtype,
        )

    def __getitem__(self, index):
        return _MetaShare(_index_shape(self.shape, index), self.dtype)

    def _binop(self, other):
        o_shape = getattr(other, "shape", ())
        return _MetaShare(
            np.broadcast_shapes(self.shape, _norm_shape(o_shape)), self.dtype
        )

    __add__ = __radd__ = _binop
    __sub__ = __rsub__ = _binop
    __mul__ = __rmul__ = _binop
    __truediv__ = __rtruediv__ = _binop
    __floordiv__ = __rfloordiv__ = _binop
    __xor__ = __rxor__ = _binop
    __and__ = __rand__ = _binop
    __or__ = __ror__ = _binop
    __lshift__ = __rlshift__ = _binop
    __rshift__ = __rrshift__ = _binop

    def __neg__(self):
        return self.copy()

    def __invert__(self):
        return self.copy()

    def __matmul__(self, other):
        o_shape = _norm_shape(getattr(other, "shape", ()))
        _acct_compute(matmul_flops=_matmul_flops(self.shape, o_shape))
        return _MetaShare(_matmul_shape(self.shape, o_shape), self.dtype)

    def sum(self, axis=None, keepdims=False):
        return _MetaShare(_reduce_shape(self.shape, axis, keepdims), self.dtype)

    def mean(self, axis=None, keepdims=False):
        return _MetaShare(_reduce_shape(self.shape, axis, keepdims), self.dtype)


def _reduce_shape(shape, axis=None, keepdims=False) -> tuple[int, ...]:
    ndim = len(shape)
    if axis is None:
        return (1,) * ndim if keepdims else ()
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    norm_axes = {a % ndim for a in axes}
    if keepdims:
        return tuple(1 if i in norm_axes else d for i, d in enumerate(shape))
    return tuple(d for i, d in enumerate(shape) if i not in norm_axes)


def _matmul_shape(s0, s1) -> tuple[int, ...]:
    s0, s1 = _norm_shape(s0), _norm_shape(s1)
    if len(s0) == 1 and len(s1) == 1:
        return ()
    if len(s0) == 1:
        return (*s1[:-2], s1[-1])
    if len(s1) == 1:
        return s0[:-1]
    batch = np.broadcast_shapes(s0[:-2], s1[:-2])
    return (*batch, s0[-2], s1[-1])


def _conv_shape(op, x_shape, w_shape, *args, **kwargs) -> tuple[int, ...]:
    """Compute exact output shape for `conv1d` / `conv2d`."""
    stride = kwargs.get("stride", args[0] if len(args) > 0 else 1)
    padding = kwargs.get("padding", args[1] if len(args) > 1 else 0)
    dilation = kwargs.get("dilation", args[2] if len(args) > 2 else 1)
    if op == "conv1d":
        n, _, l_in = x_shape
        c_out, _, k = w_shape
        st = stride[0] if isinstance(stride, (tuple, list)) else int(stride)
        pad = padding[0] if isinstance(padding, (tuple, list)) else int(padding)
        dil = (
            dilation[0]
            if isinstance(dilation, (tuple, list))
            else int(dilation)
        )
        l_out = (l_in + 2 * pad - dil * (k - 1) - 1) // st + 1
        return (int(n), int(c_out), int(l_out))
    n, _, h_in, w_in = x_shape
    c_out, _, kh, kw = w_shape
    st = (stride, stride) if isinstance(stride, int) else tuple(stride)
    pad = (padding, padding) if isinstance(padding, int) else tuple(padding)
    dil = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    h_out = (h_in + 2 * pad[0] - dil[0] * (kh - 1) - 1) // st[0] + 1
    w_out = (w_in + 2 * pad[1] - dil[1] * (kw - 1) - 1) // st[1] + 1
    return (int(n), int(c_out), int(h_out), int(w_out))


def meta_array(
    shape, *, precision=None, ptype="arithmetic", is_parameter=False
):
    """Construct a 0-byte symbolic `prix.Array` for `estimate_cost()`."""
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    pt = Ptype(ptype)
    if precision is None:
        precision = 0 if pt == Ptype.binary else int(cfg.encoder.precision_bits)
    arr = Array(src=SENTINEL, precision=int(precision), ptype=pt)
    arr.share = _MetaShare(shape, np.int64)
    arr._is_parameter = bool(is_parameter)
    return arr


@contextlib.contextmanager
def meta_init():
    """Allocate 0-byte `_MetaShare` weights when constructing `nn.Module`s.

    Allows instantiating huge Transformers (e.g., Llama-7B / Llama-70B) in
    milliseconds with negligible RAM for `prix.diagnostics.estimate_cost()`:

        with prix.diagnostics.meta_init():
            model = MyHugeTransformer(...)
        est = prix.diagnostics.estimate_cost(
            model, (1, 128, 8192), mode="spline"
        )
    """
    orig_uniform = jax.random.uniform
    orig_normal = jax.random.normal
    orig_zeros = jnp.zeros
    orig_ones = jnp.ones
    orig_full = jnp.full

    def _meta_uniform(key, shape=(), dtype=jnp.float32, **kwargs):
        return _MetaShare(shape, np.dtype(dtype))

    def _meta_normal(key, shape=(), dtype=jnp.float32, **kwargs):
        return _MetaShare(shape, np.dtype(dtype))

    def _meta_zeros(shape, dtype=jnp.float32, **kwargs):
        return _MetaShare(shape, np.dtype(dtype))

    def _meta_ones(shape, dtype=jnp.float32, **kwargs):
        return _MetaShare(shape, np.dtype(dtype))

    def _meta_full(shape, fill_value, dtype=None, **kwargs):
        dt = np.dtype(dtype) if dtype is not None else np.float32
        return _MetaShare(shape, dt)

    jax.random.uniform = _meta_uniform
    jax.random.normal = _meta_normal
    jnp.zeros = _meta_zeros
    jnp.ones = _meta_ones
    jnp.full = _meta_full
    try:
        yield
    finally:
        jax.random.uniform = orig_uniform
        jax.random.normal = orig_normal
        jnp.zeros = orig_zeros
        jnp.ones = orig_ones
        jnp.full = orig_full


def _shape_nbytes(obj) -> int:
    if obj is None:
        return 0
    if hasattr(obj, "share"):
        return _shape_nbytes(obj.share)
    if isinstance(obj, _MetaShare):
        return obj.nbytes
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return int(obj.size) * int(np.dtype(obj.dtype).itemsize)
    if isinstance(obj, (list, tuple)):
        return sum(_shape_nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_shape_nbytes(k) + _shape_nbytes(v) for k, v in obj.items())
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, bool):
        return 1
    if isinstance(obj, (int, float)):
        return 8
    return 0


def _to_meta(obj):
    if hasattr(obj, "share"):
        obj = obj.share
    if isinstance(obj, _MetaShare):
        return obj.copy()
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return _MetaShare(obj.shape, obj.dtype)
    if isinstance(obj, list):
        return [_to_meta(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_to_meta(x) for x in obj)
    return obj


class _SymbolicComm(Communicator):
    """Zero-byte communicator recording exact rounds and payload bytes."""

    def __init__(self, world_size=2, rank=0):
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.dealer_initialized = False
        self.dealer_offset = 0
        self.dealer_group = []
        self._seq_id = 0
        self.reset_communication_stats()

    def _send_all_peers(self, payload, nbytes=None):
        nb = _shape_nbytes(payload) if nbytes is None else int(nbytes)
        for dst in range(self.world_size):
            if dst != self.rank:
                self._account_send(dst, nbytes=nb)

    def _wait_all_peers(self):
        for src in range(self.world_size):
            if src != self.rank:
                self._account_wait(src)

    def all_reduce(self, array, op="sum", batched=False, async_op=False):
        self._send_all_peers(array)
        res = _to_meta(array)

        def _wait():
            self._wait_all_peers()
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def reduce(self, array, dst, op="sum", batched=False, async_op=False):
        if self.rank != dst:
            self._account_send(dst, nbytes=_shape_nbytes(array))
            return (
                AsyncCommHandle(lambda: None, lambda: True)
                if async_op
                else None
            )
        res = _to_meta(array)

        def _wait():
            self._wait_all_peers()
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def broadcast(self, array, src, group=None, async_op=False):
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            nb = _shape_nbytes(array)
            for dst in targets:
                if dst != self.rank:
                    self._account_send(dst, nbytes=nb)
            res = _to_meta(array)
            return (
                AsyncCommHandle(lambda: res, lambda: True) if async_op else res
            )
        res = _to_meta(array)

        def _wait():
            self._account_wait(src)
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def scatter(self, scatter_list, src, size=None, async_op=False):
        if self.rank == src:
            for dst in range(self.world_size):
                if dst != self.rank:
                    self._account_send(
                        dst, nbytes=_shape_nbytes(scatter_list[dst])
                    )
            res = _to_meta(scatter_list[src])
            return (
                AsyncCommHandle(lambda: res, lambda: True) if async_op else res
            )
        res = _MetaShare(size or (), np.int64)

        def _wait():
            self._account_wait(src)
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def gather(self, array, dst, async_op=False):
        if self.rank != dst:
            self._account_send(dst, nbytes=_shape_nbytes(array))
            return (
                AsyncCommHandle(lambda: None, lambda: True)
                if async_op
                else None
            )
        res = [_to_meta(array) for _ in range(self.world_size)]

        def _wait():
            self._wait_all_peers()
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def all_gather(self, array, async_op=False):
        self._send_all_peers(array)
        res = [_to_meta(array) for _ in range(self.world_size)]

        def _wait():
            self._wait_all_peers()
            return res

        return AsyncCommHandle(_wait, lambda: True) if async_op else _wait()

    def send(self, array, dst, nbytes=None):
        self._account_send(
            dst, nbytes=_shape_nbytes(array) if nbytes is None else int(nbytes)
        )

    def recv(self, array=None, src=None):
        if src is not None:
            self._account_wait(src)
        return (
            _to_meta(array) if array is not None else _MetaShare((), np.int64)
        )

    def send_obj(self, obj, dst, group=None, nbytes=None):
        self._account_send(
            dst, nbytes=_shape_nbytes(obj) if nbytes is None else int(nbytes)
        )

    def recv_obj(self, src, group=None):
        self._account_wait(src)
        return None

    def broadcast_obj(self, obj, src, group=None):
        targets = range(self.world_size) if group is None else group
        if self.rank == src:
            nb = _shape_nbytes(obj)
            for dst in targets:
                if dst != self.rank:
                    self._account_send(dst, nbytes=nb)
        else:
            self._account_wait(src)
        return obj

    def barrier(self):
        self._account_sync_point()


class _SymbolicDealer(Dealer):
    """Zero-compute dealer matching real dealer preprocessing accounting."""

    NAME = "symbolic"
    MASKED_WEIGHTS = True

    def __init__(self, world_size=2):
        super().__init__(device=None)
        self._ws = int(world_size)

    def generate_additive_triple(
        self, size0, size1, op="mul", device=None, *args, **kwargs
    ):
        s0, s1 = _norm_shape(size0), _norm_shape(size1)
        if op == "mul":
            c_shape = tuple(np.broadcast_shapes(s0, s1))
            _acct_compute(elem_ops=4 * _prod(c_shape))
        elif op == "matmul":
            c_shape = _matmul_shape(s0, s1)
            # Beaver matmul evaluates two local matmuls: eps@b_eff + a@delta.
            _acct_compute(matmul_flops=2 * _matmul_flops(s0, s1))
        elif op in ("conv1d", "conv2d"):
            c_shape = _conv_shape(op, s0, s1, *args, **kwargs)
            _acct_compute(matmul_flops=2 * _conv_flops(op, s0, s1, c_shape))
        else:
            c_shape = s0
        _acct_preproc(64 * (_prod(s0) + _prod(s1) + _prod(c_shape)))
        return (
            meta_array(s0, precision=0),
            meta_array(s1, precision=0),
            meta_array(c_shape, precision=0),
        )

    def generate_linear_triple(
        self, size0, w_shape_or_arr, op="matmul", device=None, *args, **kwargs
    ):
        s0 = _norm_shape(size0)
        s1 = (
            _norm_shape(w_shape_or_arr.shape)
            if hasattr(w_shape_or_arr, "shape")
            else _norm_shape(w_shape_or_arr)
        )
        if op == "mul":
            c_shape = tuple(np.broadcast_shapes(s0, s1))
            _acct_compute(elem_ops=2 * _prod(c_shape))
        elif op == "matmul":
            c_shape = _matmul_shape(s0, s1)
            # Masked-weight linear triple evaluates one local matmul: eps @ W.
            _acct_compute(matmul_flops=_matmul_flops(s0, s1))
        elif op in ("conv1d", "conv2d"):
            c_shape = _conv_shape(op, s0, s1, *args, **kwargs)
            _acct_compute(matmul_flops=_conv_flops(op, s0, s1, c_shape))
        else:
            c_shape = s0
        _acct_preproc(64 * (_prod(s0) + _prod(c_shape)))
        return meta_array(s0, precision=0), meta_array(c_shape, precision=0)

    def generate_square_and_linear_mul(
        self, size0, w_shape_or_arr, device=None, *args, **kwargs
    ):
        s0 = _norm_shape(size0)
        s1 = (
            _norm_shape(w_shape_or_arr.shape)
            if hasattr(w_shape_or_arr, "shape")
            else _norm_shape(w_shape_or_arr)
        )
        c_shape = tuple(np.broadcast_shapes(s0, s1))
        _acct_compute(elem_ops=3 * _prod(s0) + 2 * _prod(c_shape))
        _acct_preproc(64 * (2 * _prod(s0) + _prod(c_shape)))
        return (
            meta_array(s0, precision=0),
            meta_array(s0, precision=0),
            meta_array(c_shape, precision=0),
        )

    def generate_square_and_mul(self, size0, size1, device=None):
        s0, s1 = _norm_shape(size0), _norm_shape(size1)
        c_shape = tuple(np.broadcast_shapes(s0, s1))
        _acct_compute(elem_ops=3 * _prod(s0) + 4 * _prod(c_shape))
        _acct_preproc(64 * (2 * _prod(s0) + _prod(s1) + _prod(c_shape)))
        return (
            meta_array(s0, precision=0),
            meta_array(s0, precision=0),
            meta_array(s1, precision=0),
            meta_array(c_shape, precision=0),
        )

    def square(self, size, device=None):
        s = _norm_shape(size)
        _acct_compute(elem_ops=3 * _prod(s))
        _acct_preproc(64 * 2 * _prod(s))
        return meta_array(s, precision=0), meta_array(s, precision=0)

    def generate_bit_mul_triple(self, size, device=None):
        s = _norm_shape(size)
        _acct_compute(elem_ops=8 * _prod(s))
        _acct_preproc(64 * 3 * _prod(s))
        return (
            meta_array(s, precision=0),
            meta_array(s, precision=0),
            meta_array(s, precision=0),
        )

    def generate_binary_triple(self, size0, size1, device=None):
        s0, s1 = _norm_shape(size0), _norm_shape(size1)
        c_shape = tuple(np.broadcast_shapes(s0, s1))
        _acct_preproc(64 * (_prod(s0) + _prod(s1) + _prod(c_shape)))
        return (
            meta_array(s0, precision=0, ptype="binary"),
            meta_array(s1, precision=0, ptype="binary"),
            meta_array(c_shape, precision=0, ptype="binary"),
        )

    def generate_spk_triples(self, shape, k_rounds=6, device=None):
        s = _norm_shape(shape)
        n = _prod(s)
        _acct_preproc(64 * 5 * int(k_rounds) * n)
        sh_a = (int(k_rounds),) + s
        sh_bc = (int(k_rounds), 2) + s
        return (
            _MetaShare(sh_a, np.int64),
            _MetaShare(sh_bc, np.int64),
            _MetaShare(sh_bc, np.int64),
        )

    def B2A_rng(self, size, device=None):  # noqa: N802
        s = _norm_shape(size)
        _acct_preproc(65 * _prod(s))
        return (
            meta_array(s, precision=0, ptype="arithmetic"),
            meta_array(s, precision=0, ptype="binary"),
        )

    def generate_one_hot(self, tensor_size, lut_size, device=None):
        s = _norm_shape(tensor_size)
        n = _prod(s)
        lut_sz = int(lut_size)
        _acct_compute(elem_ops=2 * n * lut_sz)
        _acct_preproc(64 * (n + n * lut_sz))
        return meta_array(s, precision=0), meta_array((n, lut_sz), precision=0)

    def generate_f2_embed_public(
        self,
        n_tokens,
        vocab_size,
        embed_dim,
        k_bits,
        use_lift=True,
        device=None,
    ):
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_embed_preproc_bits

        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        _acct_compute(elem_ops=n * v + n_out * k)
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=False, use_lift=lift)
        )
        r_dt = np.uint32 if k <= 32 else np.uint64
        return (
            _MetaShare((n,), np.int64),
            _MetaShare((n, w_v), np.int64),
            _MetaShare((n_out,), r_dt),
            _MetaShare((n_words, n_out), np.int64),
            _MetaShare((n_out,), np.int64) if lift else None,
            _MetaShare((n_out,), np.int64) if lift else None,
        )

    def generate_f2_embed_private(
        self,
        n_tokens,
        vocab_size,
        embed_dim,
        k_bits,
        use_lift=True,
        device=None,
        _w_plain=None,
        _wview=None,
        _w_src=0,
    ):
        from prix.step.embedding import b2a_slot_layout
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import f2_embed_preproc_bits

        n = int(n_tokens)
        v = int(vocab_size)
        d = int(embed_dim)
        k = int(k_bits)
        lift = bool(use_lift)
        _, v_pad = embed_pad_bits(v)
        w_v = max(1, v_pad >> 6)
        w_v_act = (v + 63) // 64
        m = (k + 1) if lift else 64
        n_words, _ = b2a_slot_layout(k, m)
        n_out = n * d
        _acct_compute(elem_ops=n * v + n_out * k)
        _acct_preproc(
            f2_embed_preproc_bits(n, v, d, k, private=True, use_lift=lift)
        )
        r_dt = np.uint32 if k <= 32 else np.uint64
        return (
            _MetaShare((n,), np.int64),
            _MetaShare((n, w_v), np.int64),
            _MetaShare((n, w_v_act), np.int64),
            _MetaShare((n, d), r_dt),
            _MetaShare((n_words, n_out), np.int64),
            _MetaShare((n_out,), np.int64) if lift else None,
            _MetaShare((n_out,), np.int64) if lift else None,
        )

    def generate_step(
        self,
        size,
        kind,
        nbits,
        chunk_bits=0,
        mode="cmp",
        f2_monos=True,
        device=None,
    ):
        from prix.step import kernels as step_kernels

        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = step_kernels.resolve_layout(
            kind, int(nbits), int(chunk_bits), f2_monos=bool(f2_monos)
        )
        k_masks, _ = step_kernels.mode_k_and_neg(mode)
        m_shape = (n,) if mode in ("cmp", "relu", "ars") else (k_masks, n)
        width = step_kernels.block_width(lay, mode)
        bits = step_kernels.preproc_bits(lay, n, mode)
        _acct_compute(elem_ops=2 * n * width)
        _acct_preproc(bits)
        return (
            meta_array((n,), precision=0, ptype="arithmetic"),
            meta_array(m_shape, precision=0, ptype="binary"),
            meta_array((width, n), precision=0, ptype="arithmetic"),
        )

    def generate_step_sum(
        self,
        size,
        kind,
        nbits,
        chunk_bits=0,
        mode="cmp",
        device=None,
    ):
        from prix.step import sum_kernels

        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = sum_kernels.resolve_sum_layout(
            int(nbits), int(chunk_bits), kind=kind, mode=str(mode)
        )
        k_masks, _ = sum_kernels.mode_k_and_neg(mode)
        width = sum_kernels.block_width(lay, mode)
        bits = sum_kernels.preproc_bits(lay, n, mode)
        _acct_compute(elem_ops=2 * n * width)
        _acct_preproc(bits)
        packed_n = sum_kernels.rho_packed_len(lay, n)
        return (
            meta_array((n,), precision=0, ptype="arithmetic"),
            meta_array(
                (k_masks, lay.rho_words, packed_n),
                precision=0,
                ptype="arithmetic",
            ),
            meta_array((width, n), precision=0, ptype="arithmetic"),
        )

    def generate_step_tele(self, size, shift, max_chunks=16, device=None):
        from prix.step import tele_kernels

        n = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
        lay = tele_kernels.resolve_tele_layout(
            int(shift), max_chunks=int(max_chunks)
        )
        width = lay.width
        _acct_compute(elem_ops=n * (lay.c_chunks + 4))
        _acct_preproc(tele_kernels.preproc_bits(lay, n))
        return (
            meta_array((n,), precision=0, ptype="arithmetic"),
            meta_array((width, n), precision=0, ptype="arithmetic"),
        )

    def generate_step_radix4_max(self, shape, nbits, chunk_bits=0, device=None):
        from prix.step import sum_kernels

        shape_t = tuple(shape)
        n = _prod(shape_t)
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n6 = 6 * n
        packed_6n = sum_kernels.rho_packed_len(lay, n6)
        _acct_compute(elem_ops=12 * n * lay.cdf_words)
        _acct_preproc(
            n * (64 * (45 + 6 * (lay.cdf_words + f2_w)) + 6 * lay.r2_bits)
        )
        return (
            meta_array((3,) + shape_t, precision=0, ptype="arithmetic"),
            meta_array(
                (1, lay.rho_words, packed_6n), precision=0, ptype="arithmetic"
            ),
            meta_array((lay.cdf_words, n6), precision=0, ptype="arithmetic"),
            meta_array((6, f2_w, n), precision=0, ptype="binary"),
            meta_array((3, 7, n), precision=0, ptype="arithmetic"),
            meta_array((3, 7, n), precision=0, ptype="arithmetic"),
        )

    def generate_step_radix8_max(self, shape, nbits, chunk_bits=0, device=None):
        from prix.step import sum_kernels

        shape_t = tuple(shape)
        n = _prod(shape_t)
        lay = sum_kernels.resolve_sum_f2_layout(int(nbits), int(chunk_bits))
        f2_w = sum_kernels.f2_lut_words(lay)
        n28 = 28 * n
        packed_28n = sum_kernels.rho_packed_len(lay, n28)
        _acct_compute(elem_ops=56 * n * lay.cdf_words)
        _acct_preproc(
            n * (64 * (1785 + 28 * (lay.cdf_words + f2_w)) + 28 * lay.r2_bits)
        )
        return (
            meta_array((7,) + shape_t, precision=0, ptype="arithmetic"),
            meta_array(
                (1, lay.rho_words, packed_28n), precision=0, ptype="arithmetic"
            ),
            meta_array((lay.cdf_words, n28), precision=0, ptype="arithmetic"),
            meta_array((28, f2_w, n), precision=0, ptype="binary"),
            meta_array((7, 127, n), precision=0, ptype="arithmetic"),
            meta_array((7, 127, n), precision=0, ptype="arithmetic"),
        )

    def generate_step_bior2r(
        self,
        n,
        j_depths,
        lut_size,
        cmp_nbits=0,
        k_cmp=0,
        chunk_bits=0,
        device=None,
        rem_shift=0,
    ):
        from prix.step import sum_kernels

        n_i = int(n)
        jd = tuple(int(j) for j in j_depths)
        k_wins = len(jd)
        s_sz = int(lut_size)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        cb = int(chunk_bits)
        rs_i = int(rem_shift)
        k_lut_b = 4 if rs_i > 0 else 3
        base_w_b = 7 if rs_i > 0 else 6
        act_j = [j for j in jd if j > 0]
        n_act = len(act_j)
        lays_b = [
            sum_kernels.resolve_sum_layout_custom(
                j_k,
                "ars",
                k_masks=1,
                k_lut=k_lut_b,
                base_words=base_w_b,
                chunk_bits=cb,
            )
            for j_k in act_j
        ]
        lay_cmp = (
            sum_kernels.resolve_sum_layout(
                c_nb, cb, kind="ltz", mode=f"multi_{k_c}"
            )
            if k_c > 0
            else None
        )
        cmp_mode = f"multi_{k_c}" if k_c > 0 else ""

        preproc_bits = 64 * n_i * (1 + k_wins * s_sz + 3 * n_act)
        ops = 2 * n_i * k_wins * s_sz
        if rs_i > 0:
            preproc_bits += 64 * n_i * (rs_i + 1)
            ops += 2 * n_i * (rs_i + 1)
        rho_b_metas = []
        bb_metas = []
        for lay_b in lays_b:
            width_b = lay_b.cdf_words + k_lut_b * lay_b.lut_words + 3
            packed_n = sum_kernels.rho_packed_len(lay_b, n_i)
            preproc_bits += n_i * (64 * width_b + lay_b.r2_bits)
            ops += 2 * n_i * width_b
            rho_b_metas.append(
                meta_array(
                    (1, lay_b.rho_words, packed_n),
                    precision=0,
                    ptype="arithmetic",
                )
            )
            bb_metas.append(
                meta_array((width_b, n_i), precision=0, ptype="arithmetic")
            )

        cmp_rho_meta = None
        cmp_blk_meta = None
        if lay_cmp is not None:
            width_c = sum_kernels.block_width(lay_cmp, cmp_mode)
            packed_nc = sum_kernels.rho_packed_len(lay_cmp, n_i)
            preproc_bits += n_i * (64 * width_c + k_c * lay_cmp.r2_bits)
            ops += 2 * n_i * width_c
            cmp_rho_meta = meta_array(
                (k_c, lay_cmp.rho_words, packed_nc),
                precision=0,
                ptype="arithmetic",
            )
            cmp_blk_meta = meta_array(
                (width_c, n_i), precision=0, ptype="arithmetic"
            )

        _acct_compute(elem_ops=ops)
        _acct_preproc(preproc_bits)
        out = (
            meta_array((n_i,), precision=0, ptype="arithmetic"),
            meta_array((k_wins, n_i, s_sz), precision=0, ptype="arithmetic"),
            meta_array((n_act, 3, n_i), precision=0, ptype="arithmetic"),
            tuple(rho_b_metas),
            tuple(bb_metas),
            cmp_rho_meta,
            cmp_blk_meta,
        )
        if rs_i > 0:
            return (
                *out,
                meta_array((rs_i + 1, n_i), precision=0, ptype="arithmetic"),
            )
        return out

    def generate_step_y0_gate(
        self,
        n,
        lut_size,
        j_bits,
        cmp_nbits,
        k_cmp,
        s_in=0,
        with_x_mask=False,
        chunk_bits=0,
        device=None,
    ):
        from prix.step import sum_kernels

        n_i = int(n)
        s_sz = int(lut_size)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        s_in_i = int(s_in)
        wx = bool(with_x_mask)
        cb = int(chunk_bits)
        n_u = 3 if wx else 2
        n_sc = 7 if wx else 5
        base_words = 9 if wx else 7
        lay_cmp = sum_kernels.resolve_sum_layout_custom(
            c_nb,
            "ltz",
            k_masks=k_c,
            k_lut=3 * k_c,
            base_words=base_words,
            chunk_bits=cb,
        )
        width_c = lay_cmp.cdf_words + n_sc + 3 * k_c * lay_cmp.lut_words
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)
        extra_w = 2 if s_in_i > 0 else 0

        _acct_compute(elem_ops=2 * n_i * (s_sz + width_c))
        _acct_preproc(
            n_i
            * (
                64 * (1 + s_sz + n_u + width_c + extra_w)
                + k_c * lay_cmp.r2_bits
            )
        )
        return (
            meta_array((n_i,), precision=0, ptype="arithmetic"),
            meta_array((n_i, s_sz), precision=0, ptype="arithmetic"),
            meta_array((n_u, n_i), precision=0, ptype="arithmetic"),
            meta_array(
                (k_c, lay_cmp.rho_words, packed_n),
                precision=0,
                ptype="arithmetic",
            ),
            meta_array((width_c, n_i), precision=0, ptype="arithmetic"),
            (
                meta_array((n_i,), precision=0, ptype="arithmetic")
                if s_in_i > 0
                else None
            ),
            (
                meta_array((n_i,), precision=0, ptype="arithmetic")
                if s_in_i > 0
                else None
            ),
        )

    def generate_step_y0_multi_gate(
        self,
        n,
        lut_size,
        j_depths,
        cmp_nbits,
        k_cmp,
        saturate,
        s_in=0,
        chunk_bits=0,
        device=None,
    ):
        from prix.step import sum_kernels

        n_i = int(n)
        s_sz = int(lut_size)
        jd_t = tuple(int(j) for j in j_depths)
        k_wins = len(jd_t)
        c_nb = int(cmp_nbits)
        k_c = int(k_cmp)
        sat = bool(saturate)
        s_in_i = int(s_in)
        cb = int(chunk_bits)
        n_lut_blocks = 4 * (k_wins - 1) + (6 if sat else 0)
        n_sc = 1 + 2 * k_wins + 2 * k_c + (0 if sat else 1)
        base_words = 2 + n_sc
        lay_cmp = sum_kernels.resolve_sum_layout_custom(
            c_nb,
            "ltz",
            k_masks=k_c,
            k_lut=n_lut_blocks,
            base_words=base_words,
            chunk_bits=cb,
        )
        width_c = lay_cmp.cdf_words + n_sc + n_lut_blocks * lay_cmp.lut_words
        packed_n = sum_kernels.rho_packed_len(lay_cmp, n_i)

        _acct_compute(elem_ops=2 * n_i * (k_wins * s_sz + width_c))
        _acct_preproc(
            n_i
            * (64 * (1 + k_wins * (s_sz + 2) + width_c) + k_c * lay_cmp.r2_bits)
        )
        return (
            (
                None
                if s_in_i > 0
                else meta_array((n_i,), precision=0, ptype="arithmetic")
            ),
            meta_array((k_wins, n_i, s_sz), precision=0, ptype="arithmetic"),
            meta_array((k_wins, 2, n_i), precision=0, ptype="arithmetic"),
            meta_array(
                (k_c, lay_cmp.rho_words, packed_n),
                precision=0,
                ptype="arithmetic",
            ),
            meta_array((width_c, n_i), precision=0, ptype="arithmetic"),
            (
                meta_array((n_i,), precision=0, ptype="arithmetic")
                if s_in_i > 0
                else None
            ),
        )

    def generate_step_spline_f2(
        self, n, cmp_nbits, k_thresh, max_chunk_bits=0, device=None
    ):
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        n_i = int(n)
        c_nb = int(cmp_nbits)
        k_t = int(k_thresh)
        mcb = int(max_chunk_bits)
        lay = step_spline.resolve_step_spline_f2_layout(c_nb, mcb)
        _, _, _, n_f2w = step_spline.f2_spline_lut_packing(lay, k_t)
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        _acct_compute(elem_ops=2 * n_i * (lay.cdf_words + n_f2w + 2 * k_t))
        _acct_preproc(
            n_i
            * (64 * (1 + lay.cdf_words + n_f2w + 2 * k_t) + k_t * lay.r2_bits)
        )
        return (
            meta_array((n_i,), precision=0, ptype="arithmetic"),
            meta_array((lay.cdf_words, n_i), precision=0, ptype="arithmetic"),
            meta_array(
                (k_t, lay.rho_words, packed_n), precision=0, ptype="arithmetic"
            ),
            meta_array((n_f2w, n_i), precision=0, ptype="binary"),
            meta_array((k_t, n_i), precision=0, ptype="arithmetic"),
            meta_array((k_t, n_i), precision=0, ptype="arithmetic"),
        )

    def generate_step_spline_2r(
        self,
        n,
        cmp_nbits,
        shift_idx,
        k_thresh,
        s_in=0,
        max_chunk_bits=0,
        device=None,
    ):
        from prix.step import spline as step_spline
        from prix.step import sum_kernels

        n_i = int(n)
        c_nb = int(cmp_nbits)
        k_t = int(k_thresh)
        s_in_i = int(s_in)
        mcb = int(max_chunk_bits)
        k_scales = 3 if s_in_i > 0 else 2
        lay = step_spline.resolve_step_spline_2r_layout(
            c_nb, k_t, k_scales, mcb
        )
        width_c = lay.cdf_words + k_scales + k_t * k_scales * lay.lut_words
        packed_n = sum_kernels.rho_packed_len(lay, n_i)
        extra_w = 2 if s_in_i > 0 else 0
        _acct_compute(elem_ops=2 * n_i * width_c)
        _acct_preproc(n_i * (64 * (1 + width_c + extra_w) + k_t * lay.r2_bits))
        return (
            meta_array((n_i,), precision=0, ptype="arithmetic"),
            meta_array(
                (k_t, lay.rho_words, packed_n), precision=0, ptype="arithmetic"
            ),
            meta_array((width_c, n_i), precision=0, ptype="arithmetic"),
            (
                meta_array((n_i,), precision=0, ptype="arithmetic")
                if s_in_i > 0
                else None
            ),
            (
                meta_array((n_i,), precision=0, ptype="arithmetic")
                if s_in_i > 0
                else None
            ),
        )

    def prob_trunc_rng(self, size, l_bits, m, device=None):
        s = _norm_shape(size)
        _acct_compute(elem_ops=6 * _prod(s))
        _acct_preproc((int(l_bits) + 1) * _prod(s))
        return (
            meta_array(s, precision=0),
            meta_array(s, precision=0),
            meta_array(s, precision=0),
        )

    def generate_trig_triple(self, size, period, terms, device=None):
        s = _norm_shape(size)
        n0 = _prod(s)
        t_i = int(terms)
        _acct_preproc(64 * (n0 + 2 * t_i * n0))
        uv = (t_i,) + s
        return (
            meta_array(s, precision=0),
            meta_array(uv, precision=0),
            meta_array(uv, precision=0),
        )

    def generate_dcf_key(self, size, nbits=63, mode="ltz", device=None):
        from prix.fss import dpf_cw_levels

        s = _norm_shape(size)
        n = _prod(s)
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        _acct_compute(fss_prg_blocks=2 * n * dpf_lvls)
        mode_s = str(mode)
        if mode_s.startswith("multi_"):
            m_multi = int(mode_s.split("_")[1])
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
            b2a_s = (m_multi,) + s
        elif mode_s == "ltz":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
            b2a_s = s
        elif mode_s == "relu":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
            b2a_s = s
        elif mode_s == "ltz_abs_lt_b2a":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
            b2a_s = (2,) + s
        else:
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)
            b2a_s = (2,) + s
        base = (
            _MetaShare(s, np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((dpf_lvls, 2, n), np.uint64),
            _MetaShare((n,), np.uint64),
            _MetaShare(b2a_s, np.int64),
            _MetaShare(b2a_s, np.int64),
        )
        if mode_s in ("relu", "ltz_abs_lt"):
            return (*base, _MetaShare(s, np.int64))
        return base

    def generate_radix4_max_key(self, size, nbits=63, device=None):
        from prix.fss import dpf_cw_levels

        s = _norm_shape(size)
        n = _prod(s)
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        _acct_compute(fss_prg_blocks=12 * n * dpf_lvls)
        _acct_fss_key(n, dpf_levels=6 * dpf_lvls, ring_elems=45, bit_elems=12)
        return (
            _MetaShare((3,) + s, np.int64),
            _MetaShare((2, 6 * n), np.uint64),
            _MetaShare((dpf_lvls, 2, 6 * n), np.uint64),
            _MetaShare((6 * n,), np.uint64),
            _MetaShare((6 * n,), np.int64),
            _MetaShare((3, 7, n), np.int64),
            _MetaShare((3, 7, n), np.int64),
        )

    def generate_wave_key(
        self, size, J=5, j_depth=14, mode="bior", device=None
    ):
        s = _norm_shape(size)
        n = _prod(s)
        J_i, j_i, mode_s = int(J), int(j_depth), str(mode)
        if mode_s == "haar":
            _acct_compute(fss_prg_blocks=2 * n * (J_i + j_i), elem_ops=4 * n)
            _acct_fss_key(n, dpf_levels=J_i + j_i, ring_elems=4)
            return (
                _MetaShare((n,), np.int64),
                _MetaShare((2, n), np.uint64),
                _MetaShare((J_i + j_i, 2, n), np.uint64),
                _MetaShare((3, n), np.int64),
            )
        if mode_s == "bior_tr":
            _acct_compute(fss_prg_blocks=2 * n * J_i, elem_ops=8 * n)
            _acct_fss_key(n, dpf_levels=J_i, ring_elems=9)
            return (
                _MetaShare((n,), np.int64),
                _MetaShare((2, n), np.uint64),
                _MetaShare((J_i, 2, n), np.uint64),
                _MetaShare((8, n), np.int64),
            )
        dcf_cw = max(0, j_i - 3)
        _acct_compute(
            fss_prg_blocks=2 * n * (J_i + j_i + dcf_cw + 1), elem_ops=10 * n
        )
        _acct_fss_key(n, dpf_levels=J_i + j_i, dcf_levels=j_i, ring_elems=10)
        return (
            _MetaShare((n,), np.int64),
            _MetaShare((n,), np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((J_i + j_i, 2, n), np.uint64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((dcf_cw, 2, n), np.uint64),
            _MetaShare((dcf_cw, n), np.int64),
            _MetaShare((8, n), np.int64),
            _MetaShare((8, n), np.int64),
        )

    def generate_wave_full_key(
        self, size, J, j_depth, nbits, linear=False, device=None
    ):
        from prix.fss import wave_full

        s = _norm_shape(size)
        n = _prod(s)
        rows = wave_full.wave_full_tuple_rows(bool(linear))
        dcf_cw = max(0, int(j_depth) - 3)
        _acct_compute(
            fss_prg_blocks=2 * n * (int(nbits) + dcf_cw + 1),
            elem_ops=(2 + rows) * n,
        )
        _acct_fss_key(
            n,
            dpf_levels=int(nbits),
            dcf_levels=int(j_depth),
            ring_elems=2 + rows,
        )
        return (
            _MetaShare((n,), np.int64),
            _MetaShare((n,), np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((int(nbits), 2, n), np.uint64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((dcf_cw, 2, n), np.uint64),
            _MetaShare((dcf_cw, n), np.int64),
            _MetaShare((8, n), np.int64),
            _MetaShare((rows, n), np.int64),
        )

    def generate_gated_wave_key(
        self,
        size,
        nbits=63,
        dcf_mode="ltz_abs_lt",
        J=5,
        j_depths=(14,),
        wave_mode="bior",
        device=None,
    ):
        from prix.fss import dpf_cw_levels

        s = _norm_shape(size)
        n = _prod(s)
        dcf_s, wmode = str(dcf_mode), str(wave_mode)
        dpf_lvls = dpf_cw_levels(int(nbits), True)
        _acct_compute(fss_prg_blocks=2 * n * dpf_lvls)
        if dcf_s.startswith("multi_"):
            m_multi = int(dcf_s.split("_")[1])
            _acct_fss_key(
                n,
                dpf_levels=dpf_lvls,
                ring_elems=1 + m_multi,
                bit_elems=1 + m_multi,
            )
        elif dcf_s == "ltz":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=2, bit_elems=2)
        elif dcf_s == "relu":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=2)
        elif dcf_s == "ltz_abs_lt_b2a":
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=3, bit_elems=3)
        else:
            _acct_fss_key(n, dpf_levels=dpf_lvls, ring_elems=4, bit_elems=3)
        dcf_len = 7 if dcf_s in ("relu", "ltz_abs_lt") else 6
        if dcf_s.startswith("multi_"):
            b2a_s = (int(dcf_s.split("_")[1]),) + s
        elif dcf_s in ("ltz", "relu"):
            b2a_s = s
        else:
            b2a_s = (2,) + s
        outs = [
            _MetaShare(s, np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((dpf_lvls, 2, n), np.uint64),
            _MetaShare((n,), np.uint64),
            _MetaShare(b2a_s, np.int64),
            _MetaShare(b2a_s, np.int64),
        ]
        if dcf_len == 7:
            outs.append(_MetaShare(s, np.int64))
        for jk in j_depths:
            jk_i = int(jk)
            if wmode == "haar" or jk_i == 0:
                _acct_compute(
                    fss_prg_blocks=2 * n * (int(J) + jk_i), elem_ops=4 * n
                )
                _acct_fss_key(n, dpf_levels=int(J) + jk_i, ring_elems=3)
                outs.extend(
                    [
                        _MetaShare((2, n), np.uint64),
                        _MetaShare((int(J) + jk_i, 2, n), np.uint64),
                        _MetaShare((3, n), np.int64),
                    ]
                )
            else:
                dcf_cw = max(0, jk_i - 3)
                _acct_compute(
                    fss_prg_blocks=2 * n * (int(J) + jk_i + dcf_cw + 1),
                    elem_ops=9 * n,
                )
                _acct_fss_key(
                    n, dpf_levels=int(J) + jk_i, dcf_levels=jk_i, ring_elems=9
                )
                outs.extend(
                    [
                        _MetaShare((n,), np.int64),
                        _MetaShare((2, n), np.uint64),
                        _MetaShare((int(J) + jk_i, 2, n), np.uint64),
                        _MetaShare((2, n), np.uint64),
                        _MetaShare((dcf_cw, 2, n), np.uint64),
                        _MetaShare((dcf_cw, n), np.int64),
                        _MetaShare((8, n), np.int64),
                        _MetaShare((8, n), np.int64),
                    ]
                )
        return tuple(outs)

    def generate_spline_key(self, size, *spec, device=None):
        from prix.fss import spline as fss_spline

        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        s = _norm_shape(size)
        n = _prod(s)
        p = int(coeffs.shape[1])
        cw_lvls = fss_spline.spline_cw_levels(nbits)
        n_leaves = fss_spline.spline_n_leaves(nbits)
        bits = fss_spline.spline_key_bits(n, p, nbits)
        _acct_compute(
            fss_prg_blocks=2 * n * max(1, cw_lvls + 1), elem_ops=4 * n * p
        )
        _acct_preproc(bits, bits)
        return (
            _MetaShare(s, np.int64),
            _MetaShare((n, p), np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((cw_lvls, 2, n), np.uint64),
            _MetaShare((cw_lvls, n, p), np.int64),
            _MetaShare((n, n_leaves, p), np.int64),
        )

    def generate_grotto_key(self, size, *spec, device=None):
        from prix.fss import grotto
        from prix.fss import spline as fss_spline

        _, _, coeffs, nbits, _ = fss_spline.spec_from_args(*spec)
        s = _norm_shape(size)
        n = _prod(s)
        p = int(coeffs.shape[1])
        bits = grotto.grotto_key_bits(n, p, nbits)
        _acct_compute(fss_prg_blocks=2 * n * nbits, elem_ops=4 * n * p)
        _acct_preproc(bits, bits)
        return (
            _MetaShare(s, np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((nbits, 2, n), np.uint64),
            _MetaShare((grotto.tuple_words(p), n), np.int64),
        )

    def generate_fusefss_key(self, size, *spec, device=None, step=None):
        from prix.fss import fusefss

        starts, _, coeffs, nbits, _, _ = fusefss.spec_from_args(*spec)
        s = _norm_shape(size)
        n = _prod(s)
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])
        cw_lvls = fusefss.vdcf_cw_levels(nbits)
        n_leaves = fusefss.vdcf_n_leaves(nbits)
        if step == "mask":
            _acct_preproc(n * 64, n * 64)
            return _MetaShare(s, np.int64)
        if isinstance(step, (tuple, list)) and step and step[0] == "chunk":
            bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits) - n * 64
            _acct_compute(
                fss_prg_blocks=2 * n * m_pieces * max(1, cw_lvls + 1),
                elem_ops=4 * n * m_pieces * p,
            )
            _acct_preproc(bits, bits)
            return (
                _MetaShare((n, p), np.int64),
                _MetaShare((2, n * m_pieces), np.uint64),
                _MetaShare((cw_lvls, 2, n * m_pieces), np.uint64),
                _MetaShare((cw_lvls, n * m_pieces, p), np.int64),
                _MetaShare((n * m_pieces, n_leaves, p), np.int64),
            )
        bits = fusefss.fusefss_key_bits(n, m_pieces, p, nbits)
        _acct_compute(
            fss_prg_blocks=2 * n * m_pieces * max(1, cw_lvls + 1),
            elem_ops=4 * n * m_pieces * p,
        )
        _acct_preproc(bits, bits)
        return (
            _MetaShare(s, np.int64),
            _MetaShare((n, p), np.int64),
            _MetaShare((2, n * m_pieces), np.uint64),
            _MetaShare((cw_lvls, 2, n * m_pieces), np.uint64),
            _MetaShare((cw_lvls, n * m_pieces, p), np.int64),
            _MetaShare((n * m_pieces, n_leaves, p), np.int64),
        )

    def generate_sigma_tr_key(
        self, size, j_depth=16, device=None, with_msb=False
    ):
        s = _norm_shape(size)
        n = _prod(s)
        j_i = int(j_depth)
        dcf_cw = max(0, j_i - 3)
        k = 3 if with_msb else 2
        _acct_compute(fss_prg_blocks=2 * n * (dcf_cw + 1), elem_ops=4 * n)
        _acct_fss_key(n, dcf_levels=j_i, ring_elems=k)
        base = (
            _MetaShare((n,), np.int64),
            _MetaShare((n,), np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((dcf_cw, 2, n), np.uint64),
            _MetaShare((dcf_cw, n), np.int64),
            _MetaShare((8, n), np.int64),
        )
        return (*base, _MetaShare((n,), np.int64)) if with_msb else base

    def generate_dpf_embed_key(self, size, J, device=None):
        s = _norm_shape(size)
        n = _prod(s)
        _acct_compute(fss_prg_blocks=2 * n * int(J), elem_ops=2 * n)
        _acct_fss_key(n, dpf_levels=int(J), ring_elems=2)
        return (
            _MetaShare((n,), np.int64),
            _MetaShare((2, n), np.uint64),
            _MetaShare((int(J), 2, n), np.uint64),
            _MetaShare((n,), np.int64),
        )

    def __getattr__(self, name):
        """Support user-registered custom correlations in symbolic mode."""
        from prix.dealer.registry import get_correlation

        spec = get_correlation(name)
        if spec is None:
            raise AttributeError(f"_SymbolicDealer has no attribute {name!r}")

        def _custom(*args, device=None, **kwargs):
            if spec.key_bits is not None:
                res = spec.key_bits(self._ws, *args, **kwargs)
                if isinstance(res, tuple):
                    _acct_preproc(res[0], res[1])
                else:
                    _acct_preproc(res, res)
            # Infer return structure using a tiny 1-element RNG pass if needed.
            from prix.dealer.registry import DealerRNG
            from prix.random import PRNGGenerator

            rng = DealerRNG(PRNGGenerator(seed=bytes(16)), self._ws)
            out = spec.fn(self._ws, rng, *args, **kwargs)[0]
            if spec.key_bits is None:
                from prix.dealer.registry import _payload_bits

                bits = _payload_bits(out)
                _acct_preproc(bits, bits)
            return out

        return _custom


def _resolve_network(network):
    """Return `(rtt_ms, bandwidth_mbps)` or `None`."""
    if network is None:
        return None
    if isinstance(network, str):
        key = network.strip().lower()
        if key not in NETWORK_PROFILES:
            raise ValueError(
                f"Unknown network profile {network!r}; expected one of "
                f"{sorted(NETWORK_PROFILES)} or (rtt_ms, bandwidth_mbps)"
            )
        lat_one_way, bw = NETWORK_PROFILES[key]
        if lat_one_way is None and bw is None:
            return None
        return (2.0 * float(lat_one_way or 0.0), float(bw or float("inf")))
    if isinstance(network, dict):
        rtt = network.get("rtt_ms")
        if rtt is None and "latency_ms" in network:
            rtt = 2.0 * float(network["latency_ms"])
        return (
            float(rtt or 0.0),
            float(network.get("bandwidth_mbps", float("inf"))),
        )
    rtt_ms, bw_mbps = network
    return (float(rtt_ms or 0.0), float(bw_mbps or float("inf")))


class CostEstimate:
    """Result of `estimate_cost()` for a single preset/mode."""

    def __init__(
        self,
        mode,
        world_size,
        cost_breakdown: CostBreakdown,
        *,
        network=None,
        est_comm_ms=None,
        est_rtt_ms=None,
        est_bw_ms=None,
        hardware=None,
        est_compute_ms=None,
        matmul_flops=0,
        fss_prg_blocks=0,
        elem_ops=0,
    ):
        self.mode = mode
        self.world_size = int(world_size)
        self.breakdown = cost_breakdown
        self.network = network
        self.est_comm_ms = est_comm_ms
        self.est_rtt_ms = est_rtt_ms
        self.est_bw_ms = est_bw_ms
        self.hardware = hardware
        self.est_compute_ms = est_compute_ms
        self.matmul_flops = int(matmul_flops)
        self.fss_prg_blocks = int(fss_prg_blocks)
        self.elem_ops = int(elem_ops)

    @property
    def est_total_ms(self) -> float | None:
        """Predicted total online latency (`est_comm_ms + est_compute_ms`)."""
        if self.est_comm_ms is None and self.est_compute_ms is None:
            return None
        return float(self.est_comm_ms or 0.0) + float(
            self.est_compute_ms or 0.0
        )

    @property
    def bottleneck(self) -> str | None:
        """Dominant latency term: `'latency'`, `'bandwidth'`, `'compute'`."""
        parts = {}
        if self.est_rtt_ms is not None:
            parts["latency"] = float(self.est_rtt_ms)
        if self.est_bw_ms is not None:
            parts["bandwidth"] = float(self.est_bw_ms)
        if self.est_compute_ms is not None:
            parts["compute"] = float(self.est_compute_ms)
        if not parts:
            return None
        return max(parts, key=parts.get)

    @property
    def rounds(self) -> int:
        """Total online communication rounds."""
        return int(self.breakdown.total.rounds)

    @property
    def online_bytes(self) -> int:
        """Total online payload bytes sent by party 0."""
        return int(self.breakdown.total.online_bytes)

    @property
    def preproc_bytes(self) -> float:
        """Total raw dealer preprocessing bytes per party."""
        return float(self.breakdown.total.preproc_bytes)

    @property
    def preproc_bytes_l128(self) -> float:
        """Total dealer preprocessing key bytes per party at lambda=128."""
        return float(self.breakdown.total.preproc_bytes_l128)

    def summary(self, by="op", **kwargs):
        """Render the underlying `CostBreakdown` summary table."""
        header = (
            f"Mode: {self.mode} (N={self.world_size}) | "
            f"Rounds: {self.rounds} | "
            f"Online (1P): {_fmt_bytes(self.online_bytes)} | "
            f"Preproc (L128): {_fmt_bytes(self.preproc_bytes_l128)}"
        )
        if self.est_comm_ms is not None:
            header += (
                f" | Est. comm ({self.network}): {self.est_comm_ms:.2f} ms"
            )
        if self.est_compute_ms is not None:
            hw_name = (
                self.hardware.name
                if isinstance(self.hardware, HardwareProfile)
                else self.hardware
            )
            header += (
                f" | Est. compute ({hw_name}): {self.est_compute_ms:.2f} ms"
            )
        if self.est_comm_ms is not None and self.est_compute_ms is not None:
            header += (
                f" | Est. total: {self.est_total_ms:.2f} ms "
                f"(bottleneck: {self.bottleneck})"
            )
        return header + "\n" + self.breakdown.summary(by=by, **kwargs)

    def to_latex(self, **kwargs):
        """Render a LaTeX breakdown table."""
        return self.breakdown.to_latex(**kwargs)

    def to_dict(self):
        """Return a JSON-serializable dictionary of this estimate."""
        hw_val = (
            self.hardware.to_dict()
            if isinstance(self.hardware, HardwareProfile)
            else self.hardware
        )
        return {
            "mode": self.mode,
            "world_size": self.world_size,
            "rounds": self.rounds,
            "online_bytes": self.online_bytes,
            "preproc_bytes": self.preproc_bytes,
            "preproc_bytes_l128": self.preproc_bytes_l128,
            "matmul_flops": self.matmul_flops,
            "fss_prg_blocks": self.fss_prg_blocks,
            "elem_ops": self.elem_ops,
            "network": self.network,
            "est_comm_ms": self.est_comm_ms,
            "est_rtt_ms": self.est_rtt_ms,
            "est_bw_ms": self.est_bw_ms,
            "hardware": hw_val,
            "est_compute_ms": self.est_compute_ms,
            "est_total_ms": self.est_total_ms,
            "bottleneck": self.bottleneck,
            "breakdown": self.breakdown.to_dict(),
        }

    def to_json(self, indent=2):
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class MultiModeCostReport:
    """Side-by-side comparison across multiple modes from `estimate_cost()`."""

    def __init__(
        self, estimates: dict, *, world_size=2, network=None, hardware=None
    ):
        self.estimates = dict(estimates)
        self.world_size = int(world_size)
        self.network = network
        self.hardware = hardware

    def __getitem__(self, mode):
        return self.estimates[mode]

    def summary(self, *, fmt="text"):
        """Render a side-by-side comparison table across all evaluated modes."""
        has_net = any(
            e.est_comm_ms is not None for e in self.estimates.values()
        )
        has_hw = any(
            e.est_compute_ms is not None for e in self.estimates.values()
        )
        headers = ["Mode", "Rounds", "Online (1P)", "Preproc (L128)"]
        if has_net:
            headers.append(f"Est. Comm ({self.network})")
        if has_hw:
            hw_label = (
                self.hardware.name
                if isinstance(self.hardware, HardwareProfile)
                else self.hardware
            )
            headers.append(f"Est. Compute ({hw_label})")
        if has_net and has_hw:
            headers.append("Est. Total")
            headers.append("Bottleneck")
        rows = []
        for m, est in self.estimates.items():
            row = [
                str(m),
                str(est.rounds),
                _fmt_bytes(est.online_bytes),
                _fmt_bytes(est.preproc_bytes_l128),
            ]
            if has_net:
                row.append(
                    f"{est.est_comm_ms:.2f} ms"
                    if est.est_comm_ms is not None
                    else "-"
                )
            if has_hw:
                row.append(
                    f"{est.est_compute_ms:.2f} ms"
                    if est.est_compute_ms is not None
                    else "-"
                )
            if has_net and has_hw:
                row.append(
                    f"{est.est_total_ms:.2f} ms"
                    if est.est_total_ms is not None
                    else "-"
                )
                row.append(str(est.bottleneck or "-"))
            rows.append(row)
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

        def fmt_row(r):
            return f"{r[0]:<{widths[0]}}  " + "  ".join(
                f"{r[i]:>{widths[i]}}" for i in range(1, len(r))
            )

        sep = "-" * len(fmt_row(headers))
        return "\n".join([fmt_row(headers), sep, *(fmt_row(r) for r in rows)])

    def to_latex(self, *, caption=None, label=None):
        """Render a `booktabs` LaTeX comparison table across modes."""
        has_net = any(
            e.est_comm_ms is not None for e in self.estimates.values()
        )
        has_hw = any(
            e.est_compute_ms is not None for e in self.estimates.values()
        )
        extra_cols = (
            (1 if has_net else 0)
            + (1 if has_hw else 0)
            + (1 if (has_net and has_hw) else 0)
        )
        cols = "l" + "r" * (3 + extra_cols)
        hdr = "Mode & Rounds & Online (1P) & Preproc (L128)"
        if has_net:
            hdr += " & Est. Comm (ms)"
        if has_hw:
            hdr += " & Est. Compute (ms)"
        if has_net and has_hw:
            hdr += " & Est. Total (ms)"
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\begin{{tabular}}{{{cols}}}",
            r"\toprule",
            hdr + r" \\",
            r"\midrule",
        ]
        for m, est in self.estimates.items():
            name = str(m).replace("_", r"\_")
            row = (
                f"{name} & {est.rounds} & {_fmt_bytes(est.online_bytes)} & "
                f"{_fmt_bytes(est.preproc_bytes_l128)}"
            )
            if has_net:
                row += (
                    f" & {est.est_comm_ms:.2f}"
                    if est.est_comm_ms is not None
                    else " & --"
                )
            if has_hw:
                row += (
                    f" & {est.est_compute_ms:.2f}"
                    if est.est_compute_ms is not None
                    else " & --"
                )
            if has_net and has_hw:
                row += (
                    f" & {est.est_total_ms:.2f}"
                    if est.est_total_ms is not None
                    else " & --"
                )
            lines.append(row + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        if caption:
            lines.append(f"\\caption{{{caption}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(r"\end{table}")
        return "\n".join(lines)

    def to_dict(self):
        """Return a JSON-serializable dict keyed by mode."""
        hw_val = (
            self.hardware.to_dict()
            if isinstance(self.hardware, HardwareProfile)
            else self.hardware
        )
        return {
            "world_size": self.world_size,
            "network": self.network,
            "hardware": hw_val,
            "modes": {m: est.to_dict() for m, est in self.estimates.items()},
        }

    def to_json(self, indent=2):
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _symbolic_copy_module(module, *, src=0):
    """Build a lightweight 0-byte private shallow copy of `module`."""
    import prix.dealer as _dealer
    from prix.nn.base import Module

    def _clone(m):
        obj = object.__new__(type(m))
        obj.__dict__.update(m.__dict__)
        obj._parameters = m._parameters.copy()
        obj._buffers = m._buffers.copy()
        obj._modules = m._modules.copy()
        obj.private = True
        for name, param in list(obj._parameters.items()):
            if param is None:
                continue
            sh = tuple(param.shape)
            arr = meta_array(sh, is_parameter=True)
            arr._w_src = int(src)
            _dealer.register_weight(arr)
            if int(src) == 0:
                arr._plain_encoded = _MetaShare(sh, np.int64)
            obj._parameters[name] = arr
        for name, buf in list(obj._buffers.items()):
            if buf is None:
                continue
            if hasattr(buf, "shape"):
                obj._buffers[name] = meta_array(tuple(buf.shape))
        for name, child in list(obj._modules.items()):
            if isinstance(child, Module):
                obj._modules[name] = _clone(child)
        return obj

    return _clone(module)


def _run_single_symbolic(
    fn_or_model,
    input_specs,
    *,
    world_size,
    mode,
    overrides,
    network,
    hardware,
    masked_weights,
    weight_src,
):
    import prix
    import prix.communicator as comm
    import prix.dealer as _dealer
    from prix.nn.base import Module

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
        if masked_weights is not None:
            cfg.mpc.masked_weights = bool(masked_weights)
        prix._check_insecure_settings()
        prix._check_fss_world_size(world_size)

        comm.get = lambda: sym_comm
        comm.is_initialized = lambda: True
        _dealer._SYMBOLIC_DEALER_TLS.instance = sym_dealer

        reset_preproc_stats()
        reset_weight_registry()
        _reset_compute_stats()
        _SYM_TLS.active = True

        root_mod = None
        if isinstance(fn_or_model, Module):
            w_src = (
                1
                if (weight_src is None and cfg.mpc.get("he_linear", False))
                else int(weight_src or 0)
            )
            sym_model = _symbolic_copy_module(fn_or_model, src=w_src)
            root_mod = sym_model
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
            with breakdown(root=root_mod, comm_override=sym_comm) as bd:
                sym_model(*sym_inputs)
        else:
            with breakdown(comm_override=sym_comm) as bd:
                fn_or_model(*input_specs)

        bd.result.mode = mode
        bd.result.world_size = world_size

        net_cfg = _resolve_network(network)
        est_comm_ms = None
        est_rtt_ms = None
        est_bw_ms = None
        if net_cfg is not None:
            rtt_ms, bw_mbps = net_cfg
            est_rtt_ms = bd.result.total.rounds * rtt_ms
            est_bw_ms = (
                (bd.result.total.online_bytes * 8.0) / (bw_mbps * 1e3)
                if math.isfinite(bw_mbps) and bw_mbps > 0
                else 0.0
            )
            est_comm_ms = est_rtt_ms + est_bw_ms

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

        return CostEstimate(
            mode=mode or "active",
            world_size=world_size,
            cost_breakdown=bd.result,
            network=network,
            est_comm_ms=est_comm_ms,
            est_rtt_ms=est_rtt_ms,
            est_bw_ms=est_bw_ms,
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


def estimate_cost(
    fn_or_model,
    *input_specs,
    world_size=2,
    mode=None,
    modes=None,
    overrides=None,
    network=None,
    hardware=None,
    masked_weights=None,
    weight_src=None,
):
    """Estimate exact MPC rounds, online/key bytes, and optional roofline.

    Runs `fn_or_model` on 0-byte symbolic shares so even multi-billion-parameter
    Transformers (instantiated under `prix.diagnostics.meta_init()`) finish in
    milliseconds.

    Args:
      fn_or_model: A `prix.nn.Module` (paired with `input_specs` shape tuples
        such as `(1, 128, 768)`) or a callable `fn(*input_specs)`.
      *input_specs: Input shape tuples / `ShapeDtypeStruct`s for a `Module`, or
        positional arguments for a callable.
      world_size: Number of computing parties (default 2).
      mode: Single preset name (e.g. `"spline"`).
      modes: Optional sequence of preset names (e.g. `["spline", "sigma",
        "wave", "curl"]`) returning a `MultiModeCostReport`.
      overrides: Optional `prix.cfg` overrides dict applied on top of `mode`.
      network: Optional `"lan"`, `"wan"`, or `(rtt_ms, bandwidth_mbps)` for
        analytical communication-time estimation.
      hardware: Optional `"cpu"`, `"gpu"`, `"tpu"`, `"auto"` (local
        micro-benchmark), or a `HardwareProfile` for compute + communication
        roofline latency estimation.
      masked_weights: Optional bool override for `mpc.masked_weights`.
      weight_src: Optional weight owner rank for `Module` inputs (defaults to 1
        when `mpc.he_linear` is True, else 0).
    """
    resolved_hw = _resolve_hardware(hardware)
    if modes is not None:
        if mode is not None:
            raise ValueError("Pass either `mode=` or `modes=`, not both")
        out = {}
        for m in modes:
            out[m] = _run_single_symbolic(
                fn_or_model,
                input_specs,
                world_size=world_size,
                mode=m,
                overrides=overrides,
                network=network,
                hardware=resolved_hw,
                masked_weights=masked_weights,
                weight_src=weight_src,
            )
        return MultiModeCostReport(
            out, world_size=world_size, network=network, hardware=resolved_hw
        )
    return _run_single_symbolic(
        fn_or_model,
        input_specs,
        world_size=world_size,
        mode=mode,
        overrides=overrides,
        network=network,
        hardware=resolved_hw,
        masked_weights=masked_weights,
        weight_src=weight_src,
    )

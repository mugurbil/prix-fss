#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Secret-shared tensor types and MPC protocol dispatch for PriX."""

from enum import Enum
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from prix import circuit
from prix import comparisons
from prix import protocols
import prix.communicator as comm
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import decode
from prix.encoder import encode
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.encoder import use_fused_kernels
from prix.protocols import _add_jit
from prix.protocols import _add_scalar_jit
from prix.protocols import _align_shares
from prix.protocols import _beaver_protocol
from prix.protocols import _div_scalar_jit
from prix.protocols import _evaluate_bior_lut
from prix.protocols import _evaluate_embed
from prix.protocols import _evaluate_lut
from prix.protocols import _has_fraction
from prix.protocols import _matmul_promoting_1d
from prix.protocols import _neg_jit
from prix.protocols import _rsub_scalar_jit
from prix.protocols import _secure_int_div
from prix.protocols import _square
from prix.protocols import _sub_jit
from prix.protocols import _trunc_pr_impl
from prix.random import _przs_jit
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element
from prix.ring import _eval_ring_op
from prix.ring import _int64_matmul
from prix.tensor_ops import TensorOpsMixin

SENTINEL = -1


def _trunc_pr(x, ring_bits, m):
    """Apply interactive 1-round truncation by `m` bits."""
    return protocols._trunc_pr(x, ring_bits, m, impl_fn=_trunc_pr_impl)


_GEMM_OPS = ("matmul", "conv1d", "conv2d")


def _defer_gemm_shift(op, p_out):
    """True if a GEMM output at precision `p_out` keeps its shift deferred.

    With `encoder.matmul_defer_shift` and `encoder.truncation == "prob"`, a
    matmul or convolution of two precision-f operands returns its output at 2f.
    A `spline` gate or FuseFSS DMPF gate then reads the 2f input directly (its
    index and polynomial shifts absorb the extra f bits locally, which is
    cutoff-revealing and therefore disabled under `sigma_ars`), and every other
    consumer truncates once, as the GEMM would have.
    """
    f = int(cfg.encoder.precision_bits)
    return (
        op in _GEMM_OPS
        and cfg.encoder.truncation == "prob"
        and bool(getattr(cfg.encoder, "matmul_defer_shift", False))
        and p_out <= 2 * f
    )


class Ptype(str, Enum):
    """Sharing domain for a secret-shared `Array`."""

    arithmetic = "arithmetic"
    binary = "binary"


class IgnoreEncodings:
    """Context manager to temporarily ignore fixed-point encodings."""

    def __init__(self, list_of_tensors):
        self.list_of_tensors = [
            t for t in list_of_tensors if isinstance(t, Array)
        ]
        self.encodings_cache = [t.precision for t in self.list_of_tensors]

    def __enter__(self):
        for t in self.list_of_tensors:
            t.precision = 0

    def __exit__(self, exc_type, exc_value, exc_traceback):
        for i, t in enumerate(self.list_of_tensors):
            t.precision = self.encodings_cache[i]


class Array(TensorOpsMixin):
    """Secret-shared tensor object in PriX.

    Supports both additive arithmetic sharing (`ptype="arithmetic"`) and XOR
    binary sharing (`ptype="binary"`).
    """

    __array_ufunc__ = None

    def __init__(
        self,
        array=None,
        src: int = 0,
        precision: int = None,
        device=None,
        ptype=Ptype.arithmetic,
        size=None,
        broadcast_size: bool = False,
        requires_grad: bool = False,
    ):
        self.ptype = Ptype(ptype)
        if precision is None:
            self.precision = (
                0
                if self.ptype == Ptype.binary
                else int(cfg.encoder.precision_bits)
            )
        else:
            self.precision = int(precision)
        self.device = device
        self._is_parameter = False
        self._plain_encoded = None
        self._wview = None
        self._w_src = 0
        if requires_grad:
            self.requires_grad = True

        if src == SENTINEL:
            self.share = None
            return

        if isinstance(array, list) and len(array) == 0:
            self.share = jnp.array([], dtype=DATATYPE)
            if device is not None:
                self.share = jax.device_put(self.share, resolve_device(device))
            return

        if isinstance(array, Array):
            self.share = array.share.copy()
            self.precision = (
                array.precision if precision is None else int(precision)
            )
            self.device = array.device if device is None else device
            if (
                device is not None
                and device != array.device
                and isinstance(self.share, jax.Array)
            ):
                self.share = jax.device_put(self.share, resolve_device(device))
            self.ptype = array.ptype
            self._is_parameter = getattr(array, "_is_parameter", False)
            self._plain_encoded = getattr(array, "_plain_encoded", None)
            self._wview = getattr(array, "_wview", None)
            self._w_src = getattr(array, "_w_src", 0)
            return

        world_size = comm.get().get_world_size()
        if not (isinstance(src, int) and 0 <= src < world_size):
            raise ValueError(
                f"Specified source party {src} does not exist "
                f"(world_size={world_size})"
            )

        rank = comm.get().get_rank()
        if rank == src:
            assert array is not None or size is not None, (
                "Source must provide data array or size"
            )

        if device is None and isinstance(array, jax.Array):
            sh = getattr(array, "sharding", None)
            device = (
                sh
                if (
                    isinstance(sh, jax.sharding.NamedSharding)
                    or len(array.devices()) > 1
                )
                else array.device
            )
            self.device = device

        enc_precision = 0 if self.ptype == Ptype.binary else self.precision

        if not broadcast_size:
            assert array is not None or size is not None, (
                "Must specify array or size, or set broadcast_size=True"
            )

        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if is_symbolic_mode() or isinstance(array, _MetaShare):
            if size is None and array is not None:
                size = (
                    tuple(array.shape)
                    if hasattr(array, "shape")
                    else np.asarray(array).shape
                )
            if broadcast_size:
                size = comm.get().broadcast_obj(size, src)
            self.share = _MetaShare(size or (), np.int64)
            return

        if array is not None:
            encoded = encode(array, precision=enc_precision, device=device)
            size = encoded.shape
        else:
            encoded = None
            if size is not None:
                size = tuple(size)

        if broadcast_size:
            size = comm.get().broadcast_obj(size, src)

        self.share = Array.PRZS(size, device=device, ptype=self.ptype).share
        if rank == src and encoded is not None:
            if self.ptype == Ptype.binary:
                self.share = self.share ^ encoded
            else:
                self.share = self.share + encoded

    @staticmethod
    def new(*args, **kwargs):
        """Construct a new `Array` with the given arguments."""
        return Array(*args, **kwargs)

    @staticmethod
    def from_shares(
        share, precision=None, src=0, device=None, ptype=Ptype.arithmetic
    ):
        """Wrap a raw local share tensor into an `Array`."""
        from prix.diagnostics.cost_model import _MetaShare

        result = Array(
            src=SENTINEL, precision=precision, device=device, ptype=ptype
        )
        if isinstance(share, _MetaShare):
            result.share = share
        else:
            result.share = to_jax(share, device=device, dtype=DATATYPE)
        return result

    @staticmethod
    def PRZS(*size, device=None, ptype=Ptype.arithmetic):  # noqa: N802
        """Generate a Pseudo-Random Sharing of Zero across all parties."""
        import prix
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            size = tuple(size[0])
        if is_symbolic_mode():
            result = Array(
                src=SENTINEL,
                precision=(0 if ptype == Ptype.binary else None),
                device=device,
                ptype=ptype,
            )
            result.share = _MetaShare(tuple(size), np.int64)
            return result
        result = Array(
            src=SENTINEL,
            precision=(0 if ptype == Ptype.binary else None),
            device=device,
            ptype=ptype,
        )
        g0 = prix.generators.get("prev")
        g1 = prix.generators.get("next")
        if g0 is not None and g1 is not None:
            if use_fused_kernels():
                from prix.random import prng_tag
                from prix.runtime.metal_loader import metal_active

                shape = tuple(size)
                n = int(np.prod(shape)) if len(shape) > 0 else 1
                s0, c0 = g0.next_offset(n)
                s1, c1 = g1.next_offset(n)
                diff = _przs_jit(
                    c0,
                    c1,
                    s0,
                    s1,
                    shape,
                    ptype == Ptype.binary,
                    prg=prng_tag(),
                    metal=metal_active(),
                )
                result.share = to_jax(diff, device=device, dtype=DATATYPE)
            else:
                u0 = g0.next_uint64(size)
                u1 = g1.next_uint64(size)
                diff = (u0 ^ u1) if ptype == Ptype.binary else (u0 - u1)
                result.share = to_jax(
                    diff.view(np.int64), device=device, dtype=DATATYPE
                )
        elif ptype == Ptype.binary:
            s0 = generate_kbit_random_tensor(
                size, bitlength=64, generator=g0, device=device
            )
            s1 = generate_kbit_random_tensor(
                size, bitlength=64, generator=g1, device=device
            )
            result.share = s0 ^ s1
        else:
            s0 = generate_random_ring_element(size, generator=g0, device=device)
            s1 = generate_random_ring_element(size, generator=g1, device=device)
            result.share = s0 - s1
        return result

    @staticmethod
    def rand(*sizes, bits=None, device=None, ptype=Ptype.arithmetic):
        """Generate uniform random private Array in [0, 1) or k-bit."""
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        precision_bits = cfg.encoder.precision_bits if bits is None else bits
        bin_arr = Array(
            src=SENTINEL,
            precision=precision_bits,
            device=device,
            ptype=Ptype.binary,
        )
        if is_symbolic_mode():
            bin_arr.share = _MetaShare(tuple(sizes), np.int64)
        else:
            bin_arr.share = generate_kbit_random_tensor(
                sizes, bitlength=precision_bits, device=device
            )
        if Ptype(ptype) == Ptype.binary:
            return bin_arr
        return bin_arr.to(
            Ptype.arithmetic, precision=precision_bits, bits=precision_bits
        )

    @property
    def rank(self):
        """Return the current party rank."""
        return comm.get().get_rank()

    @property
    def device(self):
        """Return the JAX device or sharding of the underlying share."""
        s = getattr(self, "share", None)
        if isinstance(s, jax.Array):
            sh = getattr(s, "sharding", None)
            if (
                isinstance(sh, jax.sharding.NamedSharding)
                or len(s.devices()) > 1
            ):
                return sh
        return getattr(self, "_device", None)

    @device.setter
    def device(self, val):
        self._device = val

    @property
    def sharding(self):
        """Return the JAX sharding of the underlying share, if any."""
        s = getattr(self, "share", None)
        if isinstance(s, jax.Array):
            return getattr(s, "sharding", None)
        return None

    @property
    def scale(self):
        """Return the fixed-point scale `2 ** self.precision`."""
        return int(2**self.precision)

    @property
    def shape(self):
        """Return the shape of the underlying share."""
        return self.share.shape

    @property
    def ndim(self):
        """Return the number of dimensions of the underlying share."""
        return self.share.ndim

    @property
    def dtype(self):
        """Return the dtype of the underlying share."""
        return self.share.dtype

    @property
    def data(self):
        """Return the raw share tensor."""
        return self.share

    @data.setter
    def data(self, value):
        self.share = jnp.asarray(value, dtype=DATATYPE)

    def clone(self):
        """Return a shallow copy of this `Array`."""
        result = Array(
            src=SENTINEL,
            precision=self.precision,
            device=self.device,
            ptype=self.ptype,
        )
        result.share = self.share
        return result

    def copy_(self, other):
        """Copy share and metadata from `other` into `self` in-place."""
        self.share = other.share
        self.precision = other.precision
        self.ptype = other.ptype
        self.device = other.device
        self._is_parameter = False
        self._plain_encoded = None
        self._wview = None
        self._w_src = None
        return self

    def __repr__(self):
        """Return a string representation of this `Array`."""
        if getattr(cfg.debug, "debug_mode", False) and comm.is_initialized():
            plain = self.reconstruct()
            return (
                f"Array(share={self.share}, plain_text={plain}, "
                f"ptype={self.ptype})"
            )
        return (
            f"Array(share={self.share}, precision={self.precision}, "
            f"ptype={self.ptype})"
        )

    def __bool__(self):
        raise RuntimeError("Cannot evaluate private Arrays to boolean values")

    @staticmethod
    def reveal_batch(tensor_or_list, dst=None, async_op=False):
        """Reveal a batch of `Array`s in a single collective operation."""
        if isinstance(tensor_or_list, Array):
            return tensor_or_list.reveal(dst=dst, async_op=async_op)
        assert isinstance(tensor_or_list, list), (
            f"Invalid input type: {type(tensor_or_list)}"
        )
        if not tensor_or_list:
            return []
        ptype0 = tensor_or_list[0].ptype
        if any(t.ptype != ptype0 for t in tensor_or_list[1:]):
            raise TypeError(
                "reveal_batch requires all Arrays to have the same Ptype"
            )
        op = "bxor" if ptype0 == Ptype.binary else "sum"
        shares = [t.share for t in tensor_or_list]
        if dst is None:
            return comm.get().all_reduce(
                shares, op=op, batched=True, async_op=async_op
            )
        return comm.get().reduce(
            shares, dst, op=op, batched=True, async_op=async_op
        )

    def reveal(self, dst=None, async_op=False):
        """Reveal the raw ring element without fixed-point downscaling."""
        if self.share is None or self.share.size < 1:
            empty = jnp.empty(
                self.share.shape if self.share is not None else (0,),
                dtype=DATATYPE,
            )
            if async_op:
                from prix.communicator import AsyncCommHandle

                return AsyncCommHandle(lambda: empty, lambda: True)
            return empty
        op = "bxor" if self.ptype == Ptype.binary else "sum"
        if dst is None:
            return comm.get().all_reduce(self.share, op=op, async_op=async_op)
        return comm.get().reduce(self.share, dst, op=op, async_op=async_op)

    def reconstruct(self, dst=None, async_op=False):
        """Reconstruct and decode the shared Array."""
        out_dtype = (
            jnp.int64
            if (self.precision == 0 or self.ptype == Ptype.binary)
            else jnp.float64
        )
        meta_dtype = (
            np.int64
            if (self.precision == 0 or self.ptype == Ptype.binary)
            else np.float64
        )
        if self.share is not None and self.share.size < 1:
            empty = jnp.empty(self.share.shape, dtype=out_dtype)
            if async_op:
                from prix.communicator import AsyncCommHandle

                return AsyncCommHandle(lambda: empty, lambda: True)
            return empty
        revealed = self.reveal(dst=dst, async_op=async_op)
        from prix.diagnostics.cost_model import _MetaShare

        if isinstance(revealed, _MetaShare):
            return _MetaShare(revealed.shape, meta_dtype)
        if async_op:
            from prix.communicator import AsyncCommHandle

            precision = self.precision
            return AsyncCommHandle(
                lambda: (
                    _MetaShare(r.shape, meta_dtype)
                    if isinstance(r := revealed.wait(), _MetaShare)
                    else decode(r, precision)
                ),
                revealed.is_completed,
            )
        return decode(revealed, self.precision)

    def encode_(self, new_precision):
        """Rescale the fixed-point precision of this `Array` in-place."""
        new_precision = int(new_precision)
        if self.precision == new_precision:
            return self
        elif self.precision < new_precision:
            scale_factor = 2 ** (new_precision - self.precision)
            self.share = self.share * scale_factor
        else:
            scale_factor = 2 ** (self.precision - new_precision)
            self.div_(scale_factor)
        self.precision = new_precision
        return self

    def encode_as_(self, other):
        """Rescale `self` in-place to match `other.precision`."""
        return self.encode_(other.precision)

    def to(self, *args, **kwargs):
        """Convert this `Array` to a target sharing `ptype` or `device`."""
        if "ptype" in kwargs:
            target_ptype = kwargs.pop("ptype")
            return self._to_ptype(target_ptype, **kwargs)
        elif args and (
            isinstance(args[0], Ptype) or args[0] in ("arithmetic", "binary")
        ):
            return self._to_ptype(args[0], **kwargs)
        else:
            device = args[0] if args else kwargs.get("device", self.device)
            if device is not None:
                from prix.diagnostics.cost_model import _MetaShare

                self.device = device
                if not isinstance(self.share, _MetaShare):
                    self.share = jax.device_put(
                        self.share, resolve_device(device)
                    )
            return self

    def _to_ptype(self, target_ptype, **kwargs):
        target_ptype = Ptype(target_ptype)
        if self.ptype == target_ptype:
            return self.clone()
        if self.ptype == Ptype.arithmetic and target_ptype == Ptype.binary:
            return self._a2b()
        elif self.ptype == Ptype.binary and target_ptype == Ptype.arithmetic:
            return self._b2a(**kwargs)
        raise TypeError(f"Cannot convert {self.ptype} to {target_ptype}")

    _a2b = circuit.a2b
    _b2a = circuit.b2a
    _ltz = comparisons.ltz

    def _arithmetic_function_(self, y, op, *args, **kwargs):
        return self._arithmetic_function(y, op, *args, inplace=True, **kwargs)

    def _arithmetic_function(
        self, y, op, inplace=False, *args, allow_double_defer=False, **kwargs
    ):
        assert op in (
            "add",
            "sub",
            "mul",
            "matmul",
            "conv1d",
            "conv2d",
        ), f"Provided op `{op}` is not a supported arithmetic function"

        additive_func = op in ("add", "sub")
        private = isinstance(y, Array)
        public = not private

        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `{op}` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if private and y.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `{op}` requires arithmetic shares "
                f"(Ptype.arithmetic), got {y.ptype}"
            )

        result = self if inplace else self.clone()

        if (
            public
            and result.precision == 0
            and cfg.encoder.precision_bits > 0
            and _has_fraction(y)
        ):
            from prix.diagnostics.cost_model import _conv_shape
            from prix.diagnostics.cost_model import _matmul_shape
            from prix.diagnostics.cost_model import _MetaShare
            from prix.diagnostics.cost_model import is_symbolic_mode

            f = int(cfg.encoder.precision_bits)
            if additive_func:
                if not is_symbolic_mode() and not isinstance(
                    result.share, _MetaShare
                ):
                    result.share = result.share * jnp.int64(1 << f)
                result.precision = f
            elif op in ("mul", "matmul", "conv1d", "conv2d"):
                if is_symbolic_mode() or isinstance(result.share, _MetaShare):
                    y_sh = (
                        tuple(y.shape)
                        if hasattr(y, "shape")
                        else np.asarray(y).shape
                    )
                    if op == "mul":
                        out_sh = tuple(np.broadcast_shapes(result.shape, y_sh))
                    elif op == "matmul":
                        out_sh = _matmul_shape(result.shape, y_sh)
                    else:
                        out_sh = _conv_shape(
                            op, result.shape, y_sh, *args, **kwargs
                        )
                    result.share = _MetaShare(out_sh, np.int64)
                else:
                    y_enc = encode(y, precision=f, device=self.device)
                    result.share = _eval_ring_op(
                        op, result.share, y_enc, *args, **kwargs
                    )
                result.precision = f
                return result

        if public:
            from prix.diagnostics.cost_model import _conv_shape
            from prix.diagnostics.cost_model import _matmul_shape
            from prix.diagnostics.cost_model import _MetaShare
            from prix.diagnostics.cost_model import is_symbolic_mode

            if isinstance(y, (int, float, np.number)):
                if additive_func:
                    if not is_symbolic_mode() and result.rank == 0:
                        y_int = int(round((1 << result.precision) * float(y)))
                        if y_int != 0:
                            result.share = _add_scalar_jit(
                                result.share, y_int if op == "add" else -y_int
                            )
                    return result

            # A deferred-shift operand (precision f + s, e.g. a first-order LUT
            # with `encoder.lut_defer_shift`) multiplies a public value encoded
            # at f, and the truncation below removes f + s bits.
            enc_prec = result.precision
            if not additive_func:
                f = int(cfg.encoder.precision_bits)
                if result.precision > f:
                    enc_prec = f
                    if result.precision + enc_prec > 52:
                        reduced = result.trunc_pr(62, result.precision - f)
                        result.share, result.precision = reduced.share, f
            if is_symbolic_mode() or isinstance(result.share, _MetaShare):
                y_sh = (
                    tuple(y.shape)
                    if hasattr(y, "shape")
                    else np.asarray(y).shape
                )
                if additive_func or op == "mul":
                    out_sh = tuple(np.broadcast_shapes(result.shape, y_sh))
                elif op == "matmul":
                    out_sh = _matmul_shape(result.shape, y_sh)
                else:
                    out_sh = _conv_shape(
                        op, result.shape, y_sh, *args, **kwargs
                    )
                result.share = _MetaShare(out_sh, np.int64)
            else:
                y_enc = encode(y, precision=enc_prec, device=self.device)

                if additive_func:
                    if result.rank == 0:
                        result.share = (
                            result.share + y_enc
                            if op == "add"
                            else result.share - y_enc
                        )
                    else:
                        result.share = jnp.broadcast_arrays(
                            result.share, y_enc
                        )[0]
                else:
                    result.share = _eval_ring_op(
                        op, result.share, y_enc, *args, **kwargs
                    )
        else:
            from prix.diagnostics.cost_model import _MetaShare
            from prix.diagnostics.cost_model import is_symbolic_mode

            if additive_func:
                y_copy = y.clone()
                if result.precision > y_copy.precision:
                    y_copy.encode_as_(result)
                elif result.precision < y_copy.precision:
                    result.encode_as_(y_copy)
                if is_symbolic_mode() or isinstance(result.share, _MetaShare):
                    out_sh = tuple(
                        np.broadcast_shapes(result.shape, y_copy.shape)
                    )
                    result.share = _MetaShare(out_sh, np.int64)
                else:
                    r_sh, y_sh = _align_shares(result.share, y_copy.share)
                    result.share = (
                        _add_jit(r_sh, y_sh)
                        if op == "add"
                        else _sub_jit(r_sh, y_sh)
                    )
            else:
                y_arg = y
                f = int(cfg.encoder.precision_bits)
                max_prod_bits = 58 if allow_double_defer else 52
                if (
                    not allow_double_defer
                    and result.precision > f
                    and y_arg.precision > f
                ) or result.precision + y_arg.precision > max_prod_bits:
                    if (
                        result.precision >= y_arg.precision
                        and result.precision > f
                    ):
                        reduced = result.trunc_pr(62, result.precision - f)
                        result.share, result.precision = reduced.share, f
                    if (
                        not allow_double_defer
                        and result.precision > f
                        and y_arg.precision > f
                    ) or (
                        y_arg.precision > f
                        and result.precision + y_arg.precision > max_prod_bits
                    ):
                        y_arg = y_arg.trunc_pr(62, y_arg.precision - f)
                        y_arg.precision = f
                beaver_out = _beaver_protocol(
                    op,
                    result,
                    y_arg,
                    *args,
                    **kwargs,
                )
                result.share = beaver_out.share

        if not additive_func:
            if public:
                if self.precision > 0 and _defer_gemm_shift(
                    op, result.precision + enc_prec
                ):
                    result.precision = result.precision + enc_prec
                    return result
                if self.precision > 0:
                    out = result.trunc_pr(62, result.precision)
                    result.share = out.share
                    result.precision = min(
                        result.precision, cfg.encoder.precision_bits
                    )
                    return result
                else:
                    result.precision = self.precision
            else:
                if result.precision > 0 and y_arg.precision > 0:
                    f = int(cfg.encoder.precision_bits)
                    if _defer_gemm_shift(
                        op, result.precision + y_arg.precision
                    ):
                        result.precision = result.precision + y_arg.precision
                        return result
                    if max(result.precision, y_arg.precision) > f:
                        # Deferred-shift operand: product at p_x + p_y, one
                        # truncation back to f.
                        out = result.trunc_pr(
                            62, result.precision + y_arg.precision - f
                        )
                        result.share = out.share
                        result.precision = f
                        return result
                    out = result.trunc_pr(62, result.precision)
                    result.share = out.share
                    result.precision = y_arg.precision
                    return result
                elif y_arg.precision > 0:
                    result.precision = y_arg.precision
        return result

    def add(self, y):
        """Add `y` (elementwise) to this `Array`."""
        if self.ptype == Ptype.binary:
            if isinstance(y, Array):
                if y.ptype != Ptype.binary:
                    raise TypeError(
                        f"Binary addition requires binary shares "
                        f"(Ptype.binary), got {y.ptype}"
                    )
            else:
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.add(self, y)
        return self._arithmetic_function(y, "add")

    def add_(self, y):
        """Add `y` (elementwise) to this `Array` in-place."""
        if self.ptype == Ptype.binary:
            res = self.add(y)
            self.share = res.share
            return self
        return self._arithmetic_function_(y, "add")

    def sub(self, y):
        """Subtract `y` (elementwise) from this `Array`."""
        return self._arithmetic_function(y, "sub")

    def sub_(self, y):
        """Subtract `y` (elementwise) from this `Array` in-place."""
        return self._arithmetic_function_(y, "sub")

    def mul(self, y):
        """Multiply `self` by `y` (elementwise)."""
        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `mul` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if isinstance(y, (int, np.integer)):
            result = self.clone()
            result.share = self.share * int(y)
            return result
        if isinstance(y, (jnp.ndarray, np.ndarray)) and jnp.issubdtype(
            y.dtype, jnp.integer
        ):
            result = self.clone()
            result.share = self.share * jnp.asarray(y, dtype=DATATYPE)
            return result
        return self._arithmetic_function(y, "mul")

    def mul_(self, y):
        """Multiply `self` by `y` (elementwise) in-place."""
        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `mul` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if isinstance(y, (int, np.integer)):
            self.share = self.share * int(y)
            return self
        if isinstance(y, (jnp.ndarray, np.ndarray)) and jnp.issubdtype(
            y.dtype, jnp.integer
        ):
            self.share = self.share * jnp.asarray(y, dtype=DATATYPE)
            return self
        return self._arithmetic_function_(y, "mul")

    def _mul_unit_bounded(self, y):
        """Multiply unit-bounded (`[0, 1]`) operands, folding both shifts."""
        return self._arithmetic_function(y, "mul", allow_double_defer=True)

    def matmul(self, y, scale=None):
        """Matrix-multiply `self` with `y`, optionally folding `scale`."""
        if scale is None:
            return _matmul_promoting_1d(
                self, y, lambda a, b: a._arithmetic_function(b, "matmul")
            )
        s_val = float(scale)
        if s_val == 1.0:
            return _matmul_promoting_1d(
                self, y, lambda a, b: a._arithmetic_function(b, "matmul")
            )
        return _matmul_promoting_1d(
            self, y, lambda a, b: a._scaled_matmul(b, s_val)
        )

    def _scaled_matmul(self, y, scale: float):
        """2-D+ matrix product `(self @ y) * scale` with folded truncation."""
        if not isinstance(y, Array):
            return self._arithmetic_function(jnp.asarray(y) * scale, "matmul")
        if scale == 0.0:
            batch = np.broadcast_shapes(
                self.share.shape[:-2], y.share.shape[:-2]
            )
            out_shape = batch + (self.share.shape[-2], y.share.shape[-1])
            f = int(cfg.encoder.precision_bits)
            from prix.diagnostics.cost_model import _MetaShare
            from prix.diagnostics.cost_model import is_symbolic_mode

            sh = (
                _MetaShare(out_shape, np.int64)
                if is_symbolic_mode()
                else jnp.zeros(out_shape, dtype=DATATYPE)
            )
            return Array.from_shares(
                sh,
                precision=f,
                device=self.device,
                ptype=self.ptype,
            )
        f = int(cfg.encoder.precision_bits)
        if self.precision <= 0 or y.precision <= 0:
            return self._arithmetic_function(y, "matmul") * scale

        result = self.clone()
        y_arg = y
        m_mant, exp2 = math.frexp(abs(scale))
        if m_mant == 0.5:
            # Exact power of two: |scale| = 2^(exp2 - 1), no integer multiply.
            k_pow = exp2 - 1
            if (
                result.precision > f and y_arg.precision > f
            ) or result.precision + y_arg.precision > 52:
                if result.precision >= y_arg.precision and result.precision > f:
                    reduced = result.trunc_pr(62, result.precision - f)
                    result.share, result.precision = reduced.share, f
                if y_arg.precision > f and (
                    result.precision > f
                    or result.precision + y_arg.precision > 52
                ):
                    y_arg = y_arg.trunc_pr(62, y_arg.precision - f)
                    y_arg.precision = f
            p_prod = result.precision + y_arg.precision
            shift = (p_prod - f) - k_pow
            if shift < 0 and p_prod + (-shift) > 52:
                return self._arithmetic_function(y, "matmul") * scale
            if shift >= 62:
                return self._arithmetic_function(y, "matmul") * scale
            beaver_out = _beaver_protocol("matmul", result, y_arg)
            result.share = (
                -beaver_out.share if scale < 0.0 else beaver_out.share
            )
            if shift > 0:
                out = result.trunc_pr(62, shift)
                result.share = out.share
            elif shift < 0:
                result.share = result.share * jnp.int64(1 << (-shift))
            result.precision = f
            return result

        # Non-power-of-two scale: |scale| = m_mant * 2^exp2, m_mant in (0.5, 1).
        needs_pre = (
            result.precision > f and y_arg.precision > f
        ) or result.precision + y_arg.precision > 52
        if (
            needs_pre
            and result.precision >= y_arg.precision
            and result.precision > f
            and result.precision + f <= 52
        ):
            m_int = int(round(math.copysign(m_mant, scale) * (1 << f)))
            result.share = result.share * jnp.int64(m_int)
            reduced = result.trunc_pr(62, result.precision)
            result.share, result.precision = reduced.share, f
            if y_arg.precision > f and result.precision + y_arg.precision > 52:
                y_arg = y_arg.trunc_pr(62, y_arg.precision - f)
                y_arg.precision = f
            shift = (result.precision + y_arg.precision - f) - exp2
            if not (0 < shift < 62):
                return self._arithmetic_function(y, "matmul") * scale
            beaver_out = _beaver_protocol("matmul", result, y_arg)
            result.share = beaver_out.share
            out = result.trunc_pr(62, shift)
            result.share, result.precision = out.share, f
            return result

        if needs_pre:
            if result.precision >= y_arg.precision and result.precision > f:
                reduced = result.trunc_pr(62, result.precision - f)
                result.share, result.precision = reduced.share, f
            if y_arg.precision > f and (
                result.precision > f or result.precision + y_arg.precision > 52
            ):
                if y_arg.precision + f <= 52:
                    m_int = int(round(math.copysign(m_mant, scale) * (1 << f)))
                    y_scaled = y_arg.clone()
                    y_scaled.share = y_scaled.share * jnp.int64(m_int)
                    y_arg = y_scaled.trunc_pr(62, y_arg.precision)
                    y_arg.precision = f
                    shift = (result.precision + y_arg.precision - f) - exp2
                    if 0 < shift < 62:
                        beaver_out = _beaver_protocol("matmul", result, y_arg)
                        result.share = beaver_out.share
                        out = result.trunc_pr(62, shift)
                        result.share, result.precision = out.share, f
                        return result
                return self._arithmetic_function(y, "matmul") * scale

        # The mantissa adds f bits to the product. Fold it only where the
        # unfolded product already carries them (a deferred GEMM shift), so
        # folding never narrows the valid range.
        p_prod = result.precision + y_arg.precision
        if p_prod + f > 52 or not (
            needs_pre or _defer_gemm_shift("matmul", p_prod)
        ):
            return self._arithmetic_function(y, "matmul") * scale
        m_int = int(round(math.copysign(m_mant, scale) * (1 << f)))
        shift = p_prod - exp2
        if not (0 < shift < 62):
            return self._arithmetic_function(y, "matmul") * scale
        beaver_out = _beaver_protocol("matmul", result, y_arg)
        result.share = beaver_out.share * jnp.int64(m_int)
        out = result.trunc_pr(62, shift)
        result.share, result.precision = out.share, f
        return result

    def __matmul__(self, other):
        return self.matmul(other)

    def __rmatmul__(self, other):
        if isinstance(other, Array):
            return other.matmul(self)
        return _matmul_promoting_1d(
            other, self, lambda a, b: b._public_rmatmul(a)
        )

    def _public_rmatmul(self, other):
        """Public `other` @ private `self` (both at least 2-D)."""
        from prix.diagnostics.cost_model import _matmul_shape
        from prix.diagnostics.cost_model import _MetaShare
        from prix.diagnostics.cost_model import is_symbolic_mode

        result = self.clone()
        sym = is_symbolic_mode() or isinstance(result.share, _MetaShare)
        if (
            result.precision == 0
            and cfg.encoder.precision_bits > 0
            and _has_fraction(other)
        ):
            f = int(cfg.encoder.precision_bits)
            if sym:
                o_sh = (
                    tuple(other.shape)
                    if hasattr(other, "shape")
                    else np.asarray(other).shape
                )
                result.share = _MetaShare(
                    _matmul_shape(o_sh, result.shape), np.int64
                )
            else:
                other_enc = encode(other, precision=f, device=self.device)
                result.share = _int64_matmul(other_enc, result.share)
            result.precision = f
            return result
        f = int(cfg.encoder.precision_bits)
        deferred = result.precision > f
        enc_prec = f if deferred else result.precision
        if deferred and result.precision + enc_prec > 52:
            reduced = result.trunc_pr(62, result.precision - f)
            result.share, result.precision = reduced.share, f
            deferred = False
        if sym:
            o_sh = (
                tuple(other.shape)
                if hasattr(other, "shape")
                else np.asarray(other).shape
            )
            result.share = _MetaShare(
                _matmul_shape(o_sh, result.shape), np.int64
            )
        else:
            other_enc = encode(other, precision=enc_prec, device=self.device)
            result.share = _int64_matmul(other_enc, result.share)
        if self.precision > 0 and _defer_gemm_shift(
            "matmul", result.precision + enc_prec
        ):
            result.precision = result.precision + enc_prec
            return result
        if self.precision > 0:
            out = result.trunc_pr(62, result.precision)
            if deferred:
                out.precision = f
            return out
        return result

    def conv1d(self, kernel, **kwargs):
        """Apply 1D convolution of `self` with `kernel`."""
        return self._arithmetic_function(kernel, "conv1d", **kwargs)

    def conv2d(self, kernel, **kwargs):
        """Apply 2D convolution of `self` with `kernel`."""
        return self._arithmetic_function(kernel, "conv2d", **kwargs)

    def div(self, y):
        """Divide `self` by `y` (elementwise)."""
        from prix.diagnostics.cost_model import _MetaShare

        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `div` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if isinstance(y, Array) and y.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `div` requires arithmetic shares "
                f"(Ptype.arithmetic), got {y.ptype}"
            )
        result = self.clone()
        if isinstance(y, Array):
            if isinstance(result.share, _MetaShare):
                result.share = _MetaShare(
                    np.broadcast_shapes(result.shape, y.shape), np.int64
                )
            else:
                result.share = jnp.broadcast_arrays(result.share, y.share)[0]
            return result.mul(y.reciprocal())
        elif isinstance(y, (jnp.ndarray, np.ndarray)):
            if isinstance(result.share, _MetaShare):
                result.share = _MetaShare(
                    np.broadcast_shapes(result.shape, y.shape), np.int64
                )
            else:
                result.share = jnp.broadcast_arrays(
                    result.share, jnp.asarray(y)
                )[0]
        return result.div_(y)

    def div_(self, y):
        """Divide `self` by `y` (elementwise) in-place."""
        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `div` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if isinstance(y, Array):
            if y.ptype != Ptype.arithmetic:
                raise TypeError(
                    f"Arithmetic op `div` requires arithmetic shares "
                    f"(Ptype.arithmetic), got {y.ptype}"
                )
            res = self.mul(y.reciprocal())
            self.share = res.share
            self.precision = res.precision
            return self
        if isinstance(y, float) and int(y) == y:
            y = int(y)
        if isinstance(y, (jnp.ndarray, np.ndarray)) and jnp.issubdtype(
            y.dtype, jnp.floating
        ):
            if bool(jnp.all(jnp.mod(y, 1.0) == 0)):
                y = jnp.asarray(y, dtype=DATATYPE)

        if isinstance(y, (int, np.integer)) or (
            isinstance(y, (jnp.ndarray, np.ndarray))
            and jnp.issubdtype(y.dtype, jnp.integer)
        ):
            if comm.get().get_world_size() >= 2:
                res = _secure_int_div(self, y)
                self.share, self.precision = res.share, res.precision
                return self
            if isinstance(y, (int, np.integer)):
                self.share = _div_scalar_jit(self.share, int(y))
            else:
                y_arr = jnp.asarray(y, dtype=DATATYPE)
                shape = jnp.broadcast_shapes(self.share.shape, y_arr.shape)
                self.share = jax.lax.div(
                    jnp.broadcast_to(self.share, shape),
                    jnp.broadcast_to(y_arr, shape),
                )
            return self

        if isinstance(y, float):
            return self.mul_(1.0 / y)
        y_arr = jnp.asarray(y, dtype=jnp.float32)
        return self.mul_(jnp.reciprocal(y_arr))

    def divmod(self, y):
        """Return `(self // y, self % y)`."""
        divisor = self.div(y)
        remainder = self - divisor * y
        return divisor, remainder

    def mod(self, y):
        """Return `self % y`."""
        _, remainder = self.divmod(y)
        return remainder

    def trunc_pr(self, ring_bits, m):
        """Truncate shares by `m` bits via the configured protocol."""
        if m == 0:
            return self.clone()
        result = self.clone()
        result.share = _trunc_pr(result, ring_bits, m).share
        return result

    def truncmod_pr(self, ring_bits, m):
        """Return `(floor_approx, remainder)` for `m`-bit truncation."""
        divisor = self.trunc_pr(ring_bits, m)
        with IgnoreEncodings([self, divisor]):
            remainder = self - divisor * (2**m)
        return divisor, remainder

    def neg_(self):
        """Negate `self` in-place."""
        from prix.diagnostics.cost_model import _MetaShare

        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `neg` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        if not isinstance(self.share, _MetaShare):
            self.share = _neg_jit(self.share)
        return self

    def neg(self):
        """Return `-self`."""
        return self.clone().neg_()

    def square_(self):
        """Square `self` elementwise in-place."""
        if self.ptype != Ptype.arithmetic:
            raise TypeError(
                f"Arithmetic op `square` requires arithmetic shares "
                f"(Ptype.arithmetic), got {self.ptype}"
            )
        f = int(cfg.encoder.precision_bits)
        if self.precision > f and 2 * self.precision > 48:
            reduced = self.trunc_pr(62, self.precision - f)
            self.share, self.precision = reduced.share, f
        sq = _square(self)
        if self.precision > 0:
            if self.precision > f:
                sq = sq.trunc_pr(62, 2 * self.precision - f)
                self.precision = f
            else:
                sq = sq.trunc_pr(62, self.precision)
        self.share = sq.share
        return self

    def square(self):
        """Return `self * self` elementwise."""
        return self.clone().square_()

    def evaluate_lut(self, lut):
        """Evaluate a 1D lookup table `lut` at indices `self`."""
        result = self.clone()
        result.share = _evaluate_lut(result, lut).share
        return result

    def evaluate_bior_lut(
        self, luts, scale, bias, *, s_out_cap: int | None = None
    ):
        """Evaluate a Biorthogonal (5,3) wavelet lookup table."""
        result = self.clone()
        out = _evaluate_bior_lut(result, luts, scale, bias, s_out_cap=s_out_cap)
        result.share = out.share
        if out.precision > 0:
            result.precision = out.precision
        return result

    def evaluate_embed(
        self,
        embed,
        method=None,
        *,
        _encoded_table=None,
        _encoded_kbits=None,
    ):
        """Evaluate an embedding table lookup at secret-shared indices `self`.

        Args:
            embed: Embedding table `(vocab_size, embed_dim)`, either a
                secret-shared `Array` or a public `jax.Array` / `np.ndarray`.
            method: Lookup protocol (`None` / `"auto"` dispatches to `"fss"`
                when 2-party FSS is active and `"f2"` otherwise; or explicit
                `"fss"` / `"f2"` / `"arithmetic"`).
        """
        return _evaluate_embed(
            self,
            embed,
            method=method,
            encoded_table=_encoded_table,
            encoded_kbits=_encoded_kbits,
        )

    def __ixor__(self, y):
        if self.ptype != Ptype.binary:
            raise TypeError("Bitwise XOR requires binary shares (Ptype.binary)")
        if isinstance(y, Array):
            if y.ptype != Ptype.binary:
                raise TypeError(
                    "Bitwise XOR requires binary shares (Ptype.binary)"
                )
            r_sh, y_sh = _align_shares(self.share, y.share)
            self.share = r_sh ^ y_sh
        elif isinstance(y, (int, np.integer, jnp.ndarray, np.ndarray)):
            from prix.diagnostics.cost_model import _MetaShare

            if isinstance(self.share, _MetaShare):
                y_sh = y.shape if hasattr(y, "shape") else ()
                self.share = _MetaShare(
                    np.broadcast_shapes(self.shape, y_sh), np.int64
                )
                return self
            y_arr = jnp.asarray(y, dtype=DATATYPE)
            if self.rank == 0:
                self.share = self.share ^ y_arr
            else:
                self.share = jnp.broadcast_arrays(self.share, y_arr)[0]
        else:
            raise TypeError(f"Cannot XOR {type(y)} with {type(self)}")
        return self

    def __xor__(self, y):
        return self.clone().__ixor__(y)

    def __rxor__(self, y):
        return self.__xor__(y)

    def __iand__(self, y):
        if self.ptype != Ptype.binary:
            raise TypeError("Bitwise AND requires binary shares (Ptype.binary)")
        if isinstance(y, Array):
            if y.ptype != Ptype.binary:
                raise TypeError(
                    "Bitwise AND requires binary shares (Ptype.binary)"
                )
            self.share = circuit._binary_and(self, y).share
        elif isinstance(y, (int, np.integer, jnp.ndarray, np.ndarray)):
            self.share = self.share & jnp.asarray(y, dtype=DATATYPE)
        else:
            raise TypeError(f"Cannot AND {type(y)} with {type(self)}")
        return self

    def __and__(self, y):
        return self.clone().__iand__(y)

    def __rand__(self, y):
        return self.__and__(y)

    def __or__(self, y):
        return (self & y) ^ self ^ y

    def __ior__(self, y):
        res = self.__or__(y)
        self.share = res.share
        return self

    def __ror__(self, y):
        return self.__or__(y)

    def __invert__(self):
        if self.ptype != Ptype.binary:
            raise TypeError(
                "Bitwise invert requires binary shares (Ptype.binary)"
            )
        result = self.clone()
        if result.rank == 0:
            result.share = result.share ^ jnp.int64(-1)
        return result

    def lshift_(self, value):
        """Left-shift binary shares by `value` bits in-place."""
        if self.ptype != Ptype.binary:
            raise TypeError(
                "Bitwise left-shift requires binary shares (Ptype.binary)"
            )
        self.share = self.share << int(value)
        return self

    def lshift(self, value):
        """Return binary shares left-shifted by `value` bits."""
        return self.clone().lshift_(value)

    def rshift_(self, value):
        """Right-shift binary shares by `value` bits in-place."""
        if self.ptype != Ptype.binary:
            raise TypeError(
                "Bitwise right-shift requires binary shares (Ptype.binary); "
                "local share truncation on arithmetic shares is forbidden"
            )
        self.share = self.share >> int(value)
        return self

    def rshift(self, value):
        """Return binary shares right-shifted by `value` bits."""
        return self.clone().rshift_(value)

    __lshift__ = lshift
    __rshift__ = rshift
    __ilshift__ = lshift_
    __irshift__ = rshift_

    __add__ = add
    __iadd__ = add_
    __radd__ = add
    __sub__ = sub
    __isub__ = sub_

    def __rsub__(self, other):
        if (
            isinstance(other, (int, float, np.number))
            and self.ptype == Ptype.arithmetic
        ):
            from prix.diagnostics.cost_model import _MetaShare

            result = self.clone()
            if isinstance(result.share, _MetaShare):
                return result
            if result.rank == 0:
                y_int = int(round((1 << result.precision) * float(other)))
                result.share = _rsub_scalar_jit(result.share, y_int)
            else:
                result.share = _neg_jit(result.share)
            return result
        return (-self) + other

    __mul__ = mul
    __imul__ = mul_

    def __rmul__(self, other):
        if isinstance(other, Array):
            return other.mul(self)
        return self.mul(other)

    __div__ = div
    __truediv__ = div
    __itruediv__ = div_
    __neg__ = neg
    __mod__ = mod


def _to_base_precision(x):
    """Returns `x` truncated to precision f if it carries deferred bits above f.

    A deferred-shift output (e.g. a Wave first-order LUT with
    `encoder.lut_defer_shift`) carries precision f + s. Products absorb the
    extra s bits in their own truncation; every other consumer (nonlinearities,
    comparisons) expects f, so it pays the `>> s` here.
    """
    if (
        isinstance(x, Array)
        and x.ptype == Ptype.arithmetic
        and x.precision > int(cfg.encoder.precision_bits)
    ):
        f = int(cfg.encoder.precision_bits)
        y = x.trunc_pr(62, x.precision - f)
        y.precision = f
        return y
    return x


# Nonlinearities whose `spline` gate or `fusefss` DMPF gate reads a
# deferred input directly (`accepts_input_precision` in `prix.fss.spline`
# and `prix.fss.fusefss`), with their config node.
_GATE_FNS = {
    "gelu": "gelu",
    "silu": "silu",
    "sigmoid": "sigmoid_tanh",
    "tanh": "sigmoid_tanh",
    "erf": "erf",
    "exp": "exp",
    "reciprocal": "reciprocal",
    "inv_sqrt": "inv_sqrt",
}


def _gate_reads_deferred(name, x, rest_args=(), kwargs=None):
    node = _GATE_FNS.get(name)
    if node is None or not isinstance(x, Array):
        return False
    fcfg = getattr(cfg.functions, node)
    if (
        fcfg.method in ("bior", "spline_lut")
        and name in ("gelu", "silu", "sigmoid", "tanh", "erf")
        and cfg.encoder.truncation == "prob"
        and cfg.encoder.lut_indexing == "exact"
    ):
        from prix.step import lut2r

        return lut2r.step_y0_accepts_precision(
            name,
            int(x.precision),
            int(cfg.encoder.precision_bits),
            fcfg,
            fcfg.method,
            requires_grad=bool(x.requires_grad),
        )
    if fcfg.method == "step_spline":
        from prix.step import spline as step_spline

        return step_spline.step_spline_accepts_precision(
            name,
            int(x.precision),
            int(cfg.encoder.precision_bits),
            fcfg,
            requires_grad=bool(x.requires_grad),
        )
    if (
        fcfg.method not in ("spline", "fusefss")
        or cfg.encoder.truncation != "prob"
        or (comm.is_initialized() and comm.get().get_world_size() != 2)
    ):
        return False
    if fcfg.method == "spline":
        from prix.fss import spline as gates
    else:
        from prix.fss import fusefss as gates

    f = int(cfg.encoder.precision_bits)
    if name in gates.POWER_GATES:
        if name == "reciprocal":
            kw = kwargs or {}
            in_01 = (
                bool(rest_args[0])
                if rest_args
                else bool(kw.get("input_in_01", False))
            )
            if in_01 or not bool(fcfg.all_pos):
                return False
            at_least_one = (
                bool(rest_args[1])
                if len(rest_args) > 1
                else bool(kw.get("at_least_one", False))
            )
            gate_name = "reciprocal_ge1" if at_least_one else "reciprocal"
            params = gates.power_params(gate_name, fcfg, f)
        else:
            params = gates.power_params(name, fcfg, f)
    else:
        params = gates.params_from_cfg(fcfg)
    return gates.accepts_input_precision(params, x.precision, f)


def _base_precision_inputs(fn):
    """Wraps `fn` so its `Array` arguments enter at precision <= f."""
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if args and _gate_reads_deferred(name, args[0], args[1:], kwargs):
            rest = tuple(_to_base_precision(a) for a in args[1:])
            kwargs = {k: _to_base_precision(v) for k, v in kwargs.items()}
            return fn(args[0], *rest, **kwargs)
        args = tuple(_to_base_precision(a) for a in args)
        kwargs = {k: _to_base_precision(v) for k, v in kwargs.items()}
        return fn(*args, **kwargs)

    wrapper._base_precision_wrapped = True
    return wrapper


def _register_approximations():
    from prix import approximations

    for attr_name, attr_val in TensorOpsMixin.__dict__.items():
        if attr_name.startswith("__") and attr_name not in (
            "__getitem__",
            "__setitem__",
            "__len__",
        ):
            continue
        if attr_name not in Array.__dict__:
            setattr(Array, attr_name, attr_val)

    for func_name in approximations.__all__:
        if func_name in (
            "LookupTables",
            "randn",
            "get_approximation",
            "list_approximations",
            "register_approximation",
            "unregister_approximation",
        ):
            continue
        fn = getattr(approximations, func_name)
        if not getattr(fn, "_base_precision_wrapped", False):
            fn = _base_precision_inputs(fn)
            setattr(approximations, func_name, fn)
        setattr(Array, func_name, fn)

    def _op_eq(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.eq(self, y)
        return approximations.eq(self, y)

    def _op_ne(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.ne(self, y)
        return approximations.ne(self, y)

    def _op_lt(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.lt(self, y)
        return approximations.lt(self, y)

    def _op_le(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.le(self, y)
        return approximations.le(self, y)

    def _op_gt(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.gt(self, y)
        return approximations.gt(self, y)

    def _op_ge(self, y):
        if self.ptype == Ptype.binary:
            if not isinstance(y, Array):
                y = Array(
                    y,
                    src=0,
                    precision=0,
                    device=self.device,
                    ptype=Ptype.binary,
                )
            return circuit.ge(self, y)
        return approximations.ge(self, y)

    Array.eq = _op_eq
    Array.ne = _op_ne
    Array.lt = _op_lt
    Array.le = _op_le
    Array.gt = _op_gt
    Array.ge = _op_ge
    Array.__eq__ = _op_eq
    Array.__ne__ = _op_ne
    Array.__lt__ = _op_lt
    Array.__le__ = _op_le
    Array.__gt__ = _op_gt
    Array.__ge__ = _op_ge
    Array.__pow__ = approximations.pow


_register_approximations()

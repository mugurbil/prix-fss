#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Piecewise-constant and piecewise-linear lookup tables for nonlinearities.

`LookupTables` builds, caches (in memory and on disk) and serves the
fixed-point tables that the LUT-based modes (`spline`, `curl`, `wave`, `sigma`,
`fusefss`) evaluate with FSS or one-hot protocols: 0th-order Haar/step tables,
1st-order PyWavelets `bior(5,3)` wavelet tables (`bior`), and PriX's 1st-order
Chebyshev-node minimax linear spline tables (`spline_lut`). Tables are
regenerated lazily from the current `prix.cfg` whenever the configured domain
(`lut_max_bits`), resolution (`*_size_bits`) or `precision_bits` change.
"""

import builtins
import hashlib
import math
import os
import stat
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pywt

try:
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_erf = None

from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import replicated_device

__all__ = ["LookupTables"]


class _LazyLUTDict(dict):
    def __getitem__(self, key):
        if LookupTables._initialized_precision != cfg.encoder.precision_bits:
            self.clear()
            LookupTables._initialized_precision = cfg.encoder.precision_bits
        if LookupTables._is_builtin(key) or not super().__contains__(key):
            LookupTables._build_lut_by_name(
                key, device=LookupTables._default_device
            )
        return super().__getitem__(key)

    def __contains__(self, key):
        if LookupTables._initialized_precision != cfg.encoder.precision_bits:
            self.clear()
            LookupTables._initialized_precision = cfg.encoder.precision_bits
        return super().__contains__(key)


def _reciprocal_ge1(x):
    """1 / max(x, 1): the reciprocal of a softmax denominator (>= 1)."""
    with np.errstate(divide="ignore"):
        return np.minimum(np.reciprocal(x), 1.0)


def _log_ge1(x):
    """log(max(x, 1)): the log of a softmax denominator (>= 1)."""
    with np.errstate(divide="ignore"):
        return np.maximum(np.log(x), 0.0)


class LookupTables:
    """Singleton manager for wavelet-transformed Lookup Tables."""

    LUTs = _LazyLUTDict()
    _stacked_luts = {}
    _mem_cache = {}
    # Cap on log2(#samples) used to build a bior table (see `generate_bior`).
    _MAX_BIOR_SAMPLE_BITS = 24
    _initialized_precision = None
    _default_device = None
    _BUILTIN_LUT_NAMES = frozenset(
        {
            "exp_haar",
            "exp_bior",
            "exp_spline_lut",
            "nexp_low",
            "nexp_high",
            "nexp_haar",
            "nexp_bior",
            "nexp_spline_lut",
            "log_haar",
            "log_bior",
            "log_spline_lut",
            "reciprocal_haar",
            "reciprocal_bior",
            "reciprocal_spline_lut",
            "reciprocal_haar_ge1",
            "reciprocal_bior_ge1",
            "reciprocal_spline_lut_ge1",
            "log_haar_ge1",
            "log_bior_ge1",
            "log_spline_lut_ge1",
            "sqrt_haar",
            "sqrt_bior",
            "sqrt_spline_lut",
            "inv_sqrt_haar",
            "inv_sqrt_bior",
            "inv_sqrt_spline_lut",
            "inv_sqrt_tailored_haar_0",
            "inv_sqrt_tailored_haar_1",
            "inv_sqrt_float",
            "sin_haar",
            "sin_bior",
            "sin_spline_lut",
            "sin_haar_lut_only",
            "sin_bior_lut_only",
            "sin_spline_lut_lut_only",
            "cos_haar",
            "cos_bior",
            "cos_spline_lut",
            "cos_haar_lut_only",
            "cos_bior_lut_only",
            "cos_spline_lut_lut_only",
            "sigmoid_haar",
            "sigmoid_bior",
            "sigmoid_spline_lut",
            "sigmoid_haar_lut_only",
            "sigmoid_bior_lut_only",
            "sigmoid_spline_lut_lut_only",
            "tanh_haar",
            "tanh_bior",
            "tanh_spline_lut",
            "tanh_haar_lut_only",
            "tanh_bior_lut_only",
            "tanh_spline_lut_lut_only",
            "erf_haar",
            "erf_bior",
            "erf_spline_lut",
            "erf_haar_lut_only",
            "erf_bior_lut_only",
            "erf_spline_lut_lut_only",
            "gelu_haar",
            "gelu_bior",
            "gelu_spline_lut",
            "gelu_haar_sym",
            "gelu_bior_sym",
            "gelu_spline_lut_sym",
            "gelu_haar_lut_only",
            "gelu_bior_lut_only",
            "gelu_spline_lut_lut_only",
            "silu_haar",
            "silu_bior",
            "silu_spline_lut",
            "silu_haar_sym",
            "silu_bior_sym",
            "silu_spline_lut_sym",
            "silu_haar_lut_only",
            "silu_bior_lut_only",
            "silu_spline_lut_lut_only",
        }
    )

    def __new__(cls, device=None, *args, **kwargs):
        """Return or initialize the singleton `LookupTables` instance."""
        it_id = "__it__"
        it = cls.__dict__.get(it_id, None)
        if it is not None:
            if cls._initialized_precision != cfg.encoder.precision_bits:
                cls.initialize_luts(device=device)
            return it
        it = object.__new__(cls)
        setattr(cls, it_id, it)
        it.init(*args, **kwargs)
        it.initialize_luts(device=device)
        return it

    def init(self, *args, **kwargs):
        """Initialize instance state (no-op for singleton)."""

    @classmethod
    def _to_int64_np(cls, arr):
        arr_np = np.nan_to_num(
            np.asarray(arr, dtype=np.float64),
            nan=0.0,
            posinf=float(2**62 - 1),
            neginf=float(-(2**62)),
        )
        return np.clip(arr_np, float(-(2**62)), float(2**62 - 1)).astype(
            np.int64
        )

    @classmethod
    def _to_jax_lut(cls, arr, device=None):
        arr_i64 = jnp.asarray(cls._to_int64_np(arr), dtype=DATATYPE)
        if device is not None:
            arr_i64 = jax.device_put(arr_i64, replicated_device(device))
        return arr_i64

    _LUT_CACHE_VERSION = "v4"

    @classmethod
    def _safe_cache_dir(cls):
        uid = os.getuid() if hasattr(os, "getuid") else "default"
        cache_dir = os.path.join(tempfile.gettempdir(), f"prix_lut_cache_{uid}")
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        st = os.lstat(cache_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(
                f"Refusing to use non-directory LUT cache path: {cache_dir}"
            )
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise RuntimeError(
                f"LUT cache directory {cache_dir} is not owned by current user"
            )
        if hasattr(os, "chmod") and (st.st_mode & 0o077) != 0:
            os.chmod(cache_dir, 0o700)
        return cache_dir

    @classmethod
    def _fn_hash(cls, function):
        code = getattr(function, "__code__", None)
        if code is not None:
            func_bytes = code.co_code + repr(code.co_consts).encode("utf-8")
        else:
            func_bytes = getattr(function, "__name__", repr(function)).encode(
                "utf-8"
            )
        return hashlib.sha256(func_bytes).hexdigest()[:12]

    @classmethod
    def _cache_path(
        cls, kind, name, max_bits, lut_bits, negative_values, function=None
    ):
        cache_dir = cls._safe_cache_dir()
        fn_hash = cls._fn_hash(function)
        fname = (
            f"{cls._LUT_CACHE_VERSION}_{kind}_{name}_p{cfg.encoder.precision_bits}"
            f"_m{max_bits}_l{lut_bits}_n{int(bool(negative_values))}_{fn_hash}.npy"
        )
        return os.path.join(cache_dir, fname)

    @classmethod
    def _load_cached_lut(cls, cpath, expected_shape):
        if not os.path.exists(cpath):
            return None
        try:
            st = os.lstat(cpath)
            if not stat.S_ISREG(st.st_mode):
                return None
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                return None
            arr_np = np.load(cpath, allow_pickle=False)
            if arr_np.dtype != np.int64 or arr_np.shape != expected_shape:
                return None
            return arr_np
        except Exception:
            return None

    @classmethod
    def _save_cached_lut(cls, cpath, arr_np):
        try:
            tmp_p = f"{cpath}.{os.getpid()}.tmp.npy"
            np.save(tmp_p, arr_np, allow_pickle=False)
            if hasattr(os, "chmod"):
                os.chmod(tmp_p, 0o600)
            os.replace(tmp_p, cpath)
        except Exception:
            pass

    _HAAR_SAMPLINGS = ("left", "mean", "mid")

    @classmethod
    def _fn_cfg_key(cls, name):
        """Maps a table name to its `functions.<key>` config section."""
        for prefix, key in (
            ("nexp", "exp"),
            ("exp", "exp"),
            ("log", "log"),
            ("reciprocal", "reciprocal"),
            ("inv_sqrt", "inv_sqrt"),
            ("sqrt", "sqrt"),
            ("sin", "trigonometry"),
            ("cos", "trigonometry"),
            ("sigmoid", "sigmoid_tanh"),
            ("tanh", "sigmoid_tanh"),
            ("erf", "erf"),
            ("gelu", "gelu"),
            ("silu", "silu"),
        ):
            if name.startswith(prefix):
                return key
        return None

    @classmethod
    def haar_sampling(cls, name):
        """Return the 0th-order (Haar / DPF step) sampling mode for `name`.

        Uses `functions.<fn>.haar_sampling` if set, else
        `encoder.haar_sampling`, else "mean":
          left: entry k = f(x_k), the left bin edge (SIGMA's tables)
          mean: entry k = mean of f over (x_k, x_k + h]
          mid:  entry k = f(x_k + h/2)
        """
        key = cls._fn_cfg_key(name)
        fcfg = getattr(cfg.functions, key, None) if key is not None else None
        val = getattr(fcfg, "haar_sampling", None) if fcfg is not None else None
        if val is None:
            val = getattr(cfg.encoder, "haar_sampling", None) or "mean"
        val = str(val).lower()
        if val not in cls._HAAR_SAMPLINGS:
            raise ValueError(
                f"haar_sampling must be one of {cls._HAAR_SAMPLINGS}, got "
                f"{val!r} (table {name})"
            )
        return val

    @classmethod
    def generate_haar(
        cls,
        max_bits,
        lut_bits,
        function,
        name,
        negative_values=False,
        device=None,
        sampling=None,
    ):
        """Generate and cache a 0th-order Haar/step LUT for `function`."""
        if sampling is None:
            sampling = cls.haar_sampling(name)
        mem_key = (
            "haar",
            sampling,
            name,
            int(cfg.encoder.precision_bits),
            int(max_bits),
            int(lut_bits),
            bool(negative_values),
            str(device),
            cls._fn_hash(function),
        )
        if mem_key in cls._mem_cache:
            dict.__setitem__(cls.LUTs, name, cls._mem_cache[mem_key])
            return
        expected_shape = (2 ** (int(lut_bits) + int(bool(negative_values))),)
        cpath = None
        try:
            cpath = cls._cache_path(
                f"haar_{sampling}",
                name,
                max_bits,
                lut_bits,
                negative_values,
                function=function,
            )
            cached = cls._load_cached_lut(cpath, expected_shape)
            if cached is not None:
                arr_i64 = jnp.asarray(cached, dtype=DATATYPE)
                if device is not None:
                    arr_i64 = jax.device_put(arr_i64, replicated_device(device))
                cls._mem_cache[mem_key] = arr_i64
                dict.__setitem__(cls.LUTs, name, arr_i64)
                return
        except Exception:
            cpath = None
        scale = 2**cfg.encoder.precision_bits
        max_element = 2**max_bits
        if sampling in ("left", "mid"):
            # Point-sampled table: bin k covers [x_k, x_k + h) with
            # h = 2^max_bits / 2^lut_bits (index is floor(x * 2^f / 2^j)).
            # x_k = 0 is replaced by 1 ULP so singular functions stay finite.
            n = 2 ** (int(lut_bits) + int(bool(negative_values)))
            h = float(max_element) / float(2 ** int(lut_bits))
            xk = np.arange(n, dtype=np.float64) * h + (
                -float(max_element) if negative_values else 0.0
            )
            if sampling == "mid":
                xk = xk + 0.5 * h
            if not negative_values:
                xk = np.maximum(xk, 1.0 / scale)
            arr_np = cls._to_int64_np(
                np.asarray(function(xk), dtype=np.float64) * scale
            )
        else:
            sample_bits = builtins.min(
                int(cfg.encoder.precision_bits),
                builtins.max(
                    lut_bits - max_bits + 2,
                    cls._MAX_BIOR_SAMPLE_BITS - max_bits,
                ),
            )
            sample_scale = 2**sample_bits
            depth_eff = max_bits + sample_bits - lut_bits
            if negative_values:
                xs = -max_element + np.arange(
                    int(2 * max_element * sample_scale)
                ) / float(sample_scale)
            else:
                xs = np.maximum(
                    np.arange(int(max_element * sample_scale))
                    / float(sample_scale),
                    1.0 / sample_scale,
                )
            full = function(xs)
            coeffs, *_ = pywt.wavedec(full, "haar", level=depth_eff)
            arr_np = cls._to_int64_np(
                coeffs * (2 ** (-depth_eff / 2.0)) * scale
            )
        if cpath is not None:
            cls._save_cached_lut(cpath, arr_np)
        arr_i64 = jnp.asarray(arr_np, dtype=DATATYPE)
        if device is not None:
            arr_i64 = jax.device_put(arr_i64, replicated_device(device))
        cls._mem_cache[mem_key] = arr_i64
        dict.__setitem__(cls.LUTs, name, arr_i64)

    @classmethod
    def _build_first_order_table(
        cls,
        kind,
        max_bits,
        lut_bits,
        function,
        name,
        negative_values=False,
        device=None,
        endpoint=False,
    ):
        """Generate a (2, 2^lut_bits) first-order LUT at scale 2^(f + j).

        `kind` is `"bior"` (PyWavelets `bior2.2` / `bior(5,3)` filter-bank
        coefficients) or `"spline_lut"` (per-bin line through two Chebyshev
        nodes). `endpoint=True` stores the line through `(x_k, f(x_k))` and
        `(x_k + h, f(x_k + h))` (exact at knots, `_inv_sqrt_window_endpoint`).
        """
        build_kind = "endpoint" if endpoint else kind
        mem_key = (
            build_kind,
            name,
            int(cfg.encoder.precision_bits),
            int(max_bits),
            int(lut_bits),
            bool(negative_values),
            str(device),
            cls._fn_hash(function),
        )
        if mem_key in cls._mem_cache:
            dict.__setitem__(cls.LUTs, name, cls._mem_cache[mem_key])
            return
        expected_shape = (2, 2 ** (int(lut_bits) + int(bool(negative_values))))
        cpath = None
        try:
            cpath = cls._cache_path(
                build_kind,
                name,
                max_bits,
                lut_bits,
                negative_values,
                function=function,
            )
            cached = cls._load_cached_lut(cpath, expected_shape)
            if cached is not None:
                arr_i64 = jnp.asarray(cached, dtype=DATATYPE)
                if device is not None:
                    arr_i64 = jax.device_put(arr_i64, replicated_device(device))
                cls._mem_cache[mem_key] = arr_i64
                dict.__setitem__(cls.LUTs, name, arr_i64)
                return
        except Exception:
            cpath = None
        scale = 2**cfg.encoder.precision_bits
        max_element = 2**max_bits
        depth = max_bits + cfg.encoder.precision_bits - lut_bits
        if build_kind == "endpoint":
            num_intervals = 2 ** (int(lut_bits) + int(bool(negative_values)))
            h = (
                (2.0 * max_element) / float(num_intervals)
                if negative_values
                else max_element / float(num_intervals)
            )
            k = np.arange(num_intervals, dtype=np.float64)
            xk = -max_element + k * h if negative_values else k * h
            x0, x1 = xk, xk + h
            if not negative_values:
                min_x = 1.0 / (2.0 ** float(cfg.encoder.precision_bits))
                x0 = np.where(
                    x0 < min_x, x1, x0
                )  # bin 0: f(0) may be singular; use a flat bin
            coeffs = np.stack([function(x0), function(x1)], axis=0)
            arr_np = cls._to_int64_np(coeffs * scale * (2**depth))
        elif build_kind == "spline_lut":
            num_intervals = 2 ** (int(lut_bits) + int(bool(negative_values)))
            h = (
                (2.0 * max_element) / float(num_intervals)
                if negative_values
                else max_element / float(num_intervals)
            )
            k = np.arange(num_intervals, dtype=np.float64)
            xk = -max_element + k * h if negative_values else k * h
            xkp1 = xk + h
            mid = 0.5 * (xk + xkp1)
            delta = h / (2.0 * np.sqrt(2.0))
            z0 = mid - delta
            z1 = mid + delta
            if not negative_values:
                scale_f = 2.0 ** float(cfg.encoder.precision_bits)
                min_x = 1.0 / scale_f
                z0 = np.maximum(z0, min_x)
            f0 = function(z0)
            f1 = function(z1)
            ymid = 0.5 * (f0 + f1)
            diff = 0.5 * np.sqrt(2.0) * (f1 - f0)
            c0 = ymid - diff
            c1 = ymid + diff
            coeffs = np.stack([c0, c1], axis=0)
            arr_np = cls._to_int64_np(coeffs * scale * (2**depth))
        else:
            # The bior2.2 approximation coefficients at level `depth` are local
            # weighted averages of the function around each knot; sampling the
            # function at 2^sample_bits points per unit instead of 2^f changes
            # them only by the (negligible) smoothing error but lets us build
            # tables over wide domains (e.g. [0, 2^16) for the range-extended
            # inv_sqrt) without materialising 2^(max_bits + f) samples. The
            # wavelet normalisation is then rescaled from 2^(depth_eff/2) to
            # the 2^(depth/2) that the on-line protocol expects.
            # Coefficient k of `np.roll(coeffs, -2)` is centred on sample
            # 2^depth_eff k + 2 of the analysed signal, so sample i sits at
            # x_0 + (i - 2) / 2^sample_bits and knot k at the bin start x_k
            # that the on-line protocol interpolates from.
            sample_bits = builtins.min(
                int(cfg.encoder.precision_bits),
                builtins.max(
                    lut_bits - max_bits + 2,
                    cls._MAX_BIOR_SAMPLE_BITS - max_bits,
                ),
            )
            sample_scale = 2**sample_bits
            depth_eff = max_bits + sample_bits - lut_bits
            if negative_values:
                xs = -max_element + (
                    np.arange(int(2 * max_element * sample_scale)) - 2.0
                ) / float(sample_scale)
                full = function(xs)
                coeffs, *_ = pywt.wavedec(full, "bior2.2", level=depth_eff)
                coeffs = np.stack(
                    [
                        np.roll(coeffs, -2)[: 2 ** (lut_bits + 1)],
                        np.roll(coeffs, -3)[: 2 ** (lut_bits + 1)],
                    ]
                )
            else:
                # Samples left of 1 ULP (bin 0 only) use 1 ULP: these
                # functions may be singular at and below 0.
                xs = np.maximum(
                    (np.arange(int(max_element * sample_scale)) - 2.0)
                    / float(sample_scale),
                    1.0 / sample_scale,
                )
                full = function(xs)
                coeffs, *_ = pywt.wavedec(full, "bior2.2", level=depth_eff)
                coeffs = np.stack(
                    [
                        np.roll(coeffs, -2)[: 2**lut_bits],
                        np.roll(coeffs, -3)[: 2**lut_bits],
                    ]
                )
            arr_np = cls._to_int64_np(
                (coeffs * scale) * (2 ** (depth - 0.5 * depth_eff))
            )
        if cpath is not None:
            cls._save_cached_lut(cpath, arr_np)
        arr_i64 = jnp.asarray(arr_np, dtype=DATATYPE)
        if device is not None:
            arr_i64 = jax.device_put(arr_i64, replicated_device(device))
        cls._mem_cache[mem_key] = arr_i64
        dict.__setitem__(cls.LUTs, name, arr_i64)

    @classmethod
    def generate_bior(
        cls,
        max_bits,
        lut_bits,
        function,
        name,
        negative_values=False,
        device=None,
        endpoint=False,
    ):
        """Generate a (2, 2^lut_bits) PyWavelets bior2.2 wavelet LUT."""
        cls._build_first_order_table(
            "bior",
            max_bits,
            lut_bits,
            function,
            name,
            negative_values=negative_values,
            device=device,
            endpoint=endpoint,
        )

    @classmethod
    def generate_spline_lut(
        cls,
        max_bits,
        lut_bits,
        function,
        name,
        negative_values=False,
        device=None,
        endpoint=False,
    ):
        """Generate a (2, 2^lut_bits) Chebyshev-node minimax spline LUT."""
        cls._build_first_order_table(
            "spline_lut",
            max_bits,
            lut_bits,
            function,
            name,
            negative_values=negative_values,
            device=device,
            endpoint=endpoint,
        )

    @classmethod
    def _window_endpoint(cls, fcfg, e, size_bits=None):
        """Return True if every input of window `e` lies on a table knot.

        v = x * 2^e has resolution 2^(e - f), a multiple of the knot spacing
        h = 2^(lut_max_bits - size_bits). The interpolation offset is then
        always 0, so a first-order table returns its left coefficient c0; an
        endpoint table (c0 = f(x_k)) is exact there, while a Chebyshev-node
        line has error f''h^2/16. `window_endpoint_tables: False` disables it.
        """
        if not bool(getattr(fcfg, "window_endpoint_tables", True)):
            return False
        if size_bits is None:
            size_bits = (
                fcfg.lut_size_bits
                if str(getattr(fcfg, "method", "")).startswith("spline_lut")
                else fcfg.bior_size_bits
            )
        f = int(cfg.encoder.precision_bits)
        h_bits = int(fcfg.lut_max_bits) - int(size_bits)
        return int(e) - f >= h_bits

    @classmethod
    def _inv_sqrt_window_endpoint(cls, e, size_bits=None):
        """Return True if every input of range window `e` lies on a knot."""
        return cls._window_endpoint(
            cfg.functions.inv_sqrt, e, size_bits=size_bits
        )

    @classmethod
    def _reciprocal_window_endpoint(cls, e, size_bits=None):
        """Return True if every input of reciprocal window `e` is a knot."""
        return cls._window_endpoint(
            cfg.functions.reciprocal, e, size_bits=size_bits
        )

    @classmethod
    def _generate_float_lut(cls, function, mantissa_bits, name, device=None):
        """Build a SIGMA-style float LUT (Gupta et al., PoPETs 2024).

        Index e * 2^mb + m for fixed-point integer X in [2^e, 2^(e+1)) (e in
        [0, 64)) with mantissa m = floor(X / 2^(e - mb)) - 2^mb; entry =
        function((2^mb + m) * 2^(e - mb) / 2^f) * 2^f (point-sampled at the
        left end of the float bin, as SIGMA's table).
        """
        mb = int(mantissa_bits)
        f = int(cfg.encoder.precision_bits)
        mem_key = ("float", name, f, mb, str(device))
        if mem_key not in cls._mem_cache:
            e = np.repeat(np.arange(64, dtype=np.float64), 2**mb)
            m = np.tile(np.arange(2**mb, dtype=np.float64), 64)
            val = (2.0**mb + m) * np.exp2(e - mb - f)
            with np.errstate(all="ignore"):
                arr = np.asarray(function(val), dtype=np.float64) * (2.0**f)
            cls._mem_cache[mem_key] = cls._to_jax_lut(arr, device=device)
        dict.__setitem__(cls.LUTs, name, cls._mem_cache[mem_key])

    _WINDOW_PREFIXES = (
        "inv_sqrt_bior_s",
        "inv_sqrt_spline_lut_s",
        "inv_sqrt_haar_s",
        "reciprocal_bior_s",
        "reciprocal_bior_ge1_s",
        "reciprocal_spline_lut_s",
        "reciprocal_spline_lut_ge1_s",
        "reciprocal_haar_s",
        "reciprocal_haar_ge1_s",
    )

    @classmethod
    def _is_builtin(cls, name):
        """Return True if `name` is a built-in LUT name.

        Built-in tables are rebuilt on lookup (from an in-memory cache keyed by
        their current config), so a `cfg.temp_override` of their range or size
        takes effect.
        """
        return name in cls._BUILTIN_LUT_NAMES or name.startswith(
            cls._WINDOW_PREFIXES
        )

    @classmethod
    def get_lut(cls, name, device=None):
        """Return the cached or newly built LUT tensor for `name`."""
        if cls._initialized_precision != cfg.encoder.precision_bits:
            cls.LUTs.clear()
            cls._stacked_luts.clear()
            cls._initialized_precision = cfg.encoder.precision_bits
        if cls._is_builtin(name) or not dict.__contains__(cls.LUTs, name):
            cls._build_lut_by_name(name, device=device or cls._default_device)
        return dict.__getitem__(cls.LUTs, name)

    @classmethod
    def get_stacked_luts(cls, names, device=None):
        """Return cached `jnp.stack([get_lut(n) for n in names])`."""
        names_t = tuple(names)
        if cls._initialized_precision != cfg.encoder.precision_bits:
            cls.LUTs.clear()
            cls._stacked_luts.clear()
            cls._initialized_precision = cfg.encoder.precision_bits
        parts = [cls.get_lut(n, device=device) for n in names_t]
        key = (names_t, tuple(id(p) for p in parts))
        cached = cls._stacked_luts.get(key)
        if cached is not None and all(
            a is b for a, b in zip(cached[0], parts, strict=True)
        ):
            return cached[1]
        stacked = jnp.stack(parts)
        if len(cls._stacked_luts) >= 32:
            cls._stacked_luts.clear()
        cls._stacked_luts[key] = (tuple(parts), stacked)
        return stacked

    @classmethod
    def _build_lut_by_name(cls, name, device=None):
        scale = 2**cfg.encoder.precision_bits

        def sigmoid_fn(x):
            return 1.0 / (1.0 + np.exp(-x))

        def relu_fn(x):
            return x * (x > 0)

        erf_fn = (
            _scipy_erf
            if _scipy_erf is not None
            else (
                lambda x: jax.scipy.special.erf(
                    jnp.asarray(x, dtype=jnp.float64)
                ).__array__()
            )
        )

        def gelu_fn(x):
            return x * (1.0 + erf_fn(x / math.sqrt(2.0))) / 2.0

        def silu_fn(x):
            return x * sigmoid_fn(x)

        if name == "exp_haar":
            cls.generate_haar(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.haar_size_bits,
                np.exp,
                "exp_haar",
                negative_values=True,
                device=device,
            )
        elif name == "exp_bior":
            cls.generate_bior(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.bior_size_bits,
                np.exp,
                "exp_bior",
                negative_values=True,
                device=device,
            )
        elif name == "exp_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.lut_size_bits,
                np.exp,
                "exp_spline_lut",
                negative_values=True,
                device=device,
            )
        elif name in ("nexp_low", "nexp_high"):
            size = int(cfg.functions.exp.neg_lut_size)
            mem_key = (
                "split_nexp",
                int(cfg.encoder.precision_bits),
                size,
                str(device),
            )
            if mem_key not in cls._mem_cache:
                idx = np.arange(size, dtype=np.float64)
                full_low = np.exp(-idx * (16.0 / (size * size)))
                full_high = np.exp(-idx * (16.0 / size))
                cls._mem_cache[mem_key] = (
                    cls._to_jax_lut(full_low * scale, device=device),
                    cls._to_jax_lut(full_high * scale, device=device),
                )
            low_lut, high_lut = cls._mem_cache[mem_key]
            dict.__setitem__(cls.LUTs, "nexp_low", low_lut)
            dict.__setitem__(cls.LUTs, "nexp_high", high_lut)
        elif name == "nexp_haar":
            cls.generate_haar(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.haar_size_bits,
                lambda x: np.exp(-x),
                "nexp_haar",
                device=device,
            )
        elif name == "nexp_bior":
            cls.generate_bior(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.bior_size_bits,
                lambda x: np.exp(-x),
                "nexp_bior",
                device=device,
            )
        elif name == "nexp_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.exp.lut_max_bits,
                cfg.functions.exp.lut_size_bits,
                lambda x: np.exp(-x),
                "nexp_spline_lut",
                device=device,
            )
        elif name in ("log_haar", "log_haar_ge1"):
            cls.generate_haar(
                cfg.functions.log.lut_max_bits,
                cfg.functions.log.haar_size_bits,
                _log_ge1 if name.endswith("_ge1") else np.log,
                name,
                device=device,
            )
        elif name in ("log_bior", "log_bior_ge1"):
            cls.generate_bior(
                cfg.functions.log.lut_max_bits,
                cfg.functions.log.bior_size_bits,
                _log_ge1 if name.endswith("_ge1") else np.log,
                name,
                device=device,
            )
        elif name in ("log_spline_lut", "log_spline_lut_ge1"):
            cls.generate_spline_lut(
                cfg.functions.log.lut_max_bits,
                cfg.functions.log.lut_size_bits,
                _log_ge1 if name.endswith("_ge1") else np.log,
                name,
                device=device,
            )
        elif name in ("reciprocal_haar", "reciprocal_haar_ge1"):
            cls.generate_haar(
                cfg.functions.reciprocal.lut_max_bits,
                cfg.functions.reciprocal.haar_size_bits,
                _reciprocal_ge1 if name.endswith("_ge1") else np.reciprocal,
                name,
                device=device,
            )
        elif name in ("reciprocal_bior", "reciprocal_bior_ge1"):
            cls.generate_bior(
                cfg.functions.reciprocal.lut_max_bits,
                cfg.functions.reciprocal.bior_size_bits,
                _reciprocal_ge1 if name.endswith("_ge1") else np.reciprocal,
                name,
                device=device,
            )
        elif name in ("reciprocal_spline_lut", "reciprocal_spline_lut_ge1"):
            cls.generate_spline_lut(
                cfg.functions.reciprocal.lut_max_bits,
                cfg.functions.reciprocal.lut_size_bits,
                _reciprocal_ge1 if name.endswith("_ge1") else np.reciprocal,
                name,
                device=device,
            )
        elif name.startswith(
            (
                "reciprocal_bior_s",
                "reciprocal_bior_ge1_s",
                "reciprocal_spline_lut_s",
                "reciprocal_spline_lut_ge1_s",
                "reciprocal_haar_s",
                "reciprocal_haar_ge1_s",
            )
        ):
            base_part, e_str = name.rsplit("_s", 1)
            e = int(e_str)
            ge1 = base_part.endswith("_ge1")
            kind = (
                "spline_lut"
                if "spline_lut" in base_part
                else ("bior" if "bior" in base_part else "haar")
            )
            rcfg = cfg.functions.reciprocal
            scale_e = float(2**e)

            def _fn_e(x):
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = scale_e * np.reciprocal(x)
                return np.minimum(val, 1.0) if ge1 else val

            if kind == "bior":
                cls.generate_bior(
                    rcfg.lut_max_bits,
                    rcfg.bior_size_bits,
                    _fn_e,
                    name,
                    device=device,
                    endpoint=cls._reciprocal_window_endpoint(
                        e, rcfg.bior_size_bits
                    ),
                )
            elif kind == "spline_lut":
                cls.generate_spline_lut(
                    rcfg.lut_max_bits,
                    rcfg.lut_size_bits,
                    _fn_e,
                    name,
                    device=device,
                    endpoint=cls._reciprocal_window_endpoint(
                        e, rcfg.lut_size_bits
                    ),
                )
            else:
                cls.generate_haar(
                    rcfg.lut_max_bits,
                    rcfg.haar_size_bits,
                    _fn_e,
                    name,
                    device=device,
                )
        elif name == "sqrt_haar":
            cls.generate_haar(
                cfg.functions.sqrt.lut_max_bits,
                cfg.functions.sqrt.haar_size_bits,
                np.sqrt,
                "sqrt_haar",
                device=device,
            )
        elif name == "sqrt_bior":
            cls.generate_bior(
                cfg.functions.sqrt.lut_max_bits,
                cfg.functions.sqrt.bior_size_bits,
                np.sqrt,
                "sqrt_bior",
                device=device,
            )
        elif name == "sqrt_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.sqrt.lut_max_bits,
                cfg.functions.sqrt.lut_size_bits,
                np.sqrt,
                "sqrt_spline_lut",
                device=device,
            )
        elif name == "inv_sqrt_haar":
            cls.generate_haar(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.haar_size_bits,
                lambda x: np.reciprocal(np.sqrt(x)),
                "inv_sqrt_haar",
                device=device,
            )
        elif name == "inv_sqrt_tailored_haar_0":
            cls.generate_haar(
                cfg.functions.inv_sqrt.tailored_0_lut_max_bits,
                cfg.functions.inv_sqrt.tailored_0_haar_size_bits,
                lambda x: np.reciprocal(np.sqrt(x)),
                "inv_sqrt_tailored_haar_0",
                device=device,
            )
        elif name == "inv_sqrt_tailored_haar_1":
            cls.generate_haar(
                cfg.functions.inv_sqrt.tailored_1_lut_max_bits,
                cfg.functions.inv_sqrt.tailored_1_haar_size_bits,
                lambda x: np.reciprocal(np.sqrt(x)),
                "inv_sqrt_tailored_haar_1",
                device=device,
            )
        elif name == "inv_sqrt_bior":
            cls.generate_bior(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.bior_size_bits,
                lambda x: np.reciprocal(np.sqrt(x)),
                "inv_sqrt_bior",
                device=device,
            )
        elif name == "inv_sqrt_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.lut_size_bits,
                lambda x: np.reciprocal(np.sqrt(x)),
                "inv_sqrt_spline_lut",
                device=device,
            )
        elif name.startswith("inv_sqrt_bior_s"):
            # Window table for the range-extended inv_sqrt:
            # T_e(v) = 2^(e/2) * v^(-1/2), so that x^(-1/2) = T_e(2^e x).
            # Folding 2^(e/2) into the table keeps full output precision.
            e = int(name[len("inv_sqrt_bior_s") :])
            cls.generate_bior(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.bior_size_bits,
                lambda x, _k=float(2 ** (e / 2)): (
                    _k * np.reciprocal(np.sqrt(x))
                ),
                name,
                device=device,
                endpoint=cls._inv_sqrt_window_endpoint(
                    e, cfg.functions.inv_sqrt.bior_size_bits
                ),
            )
        elif name.startswith("inv_sqrt_spline_lut_s"):
            e = int(name[len("inv_sqrt_spline_lut_s") :])
            cls.generate_spline_lut(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.lut_size_bits,
                lambda x, _k=float(2 ** (e / 2)): (
                    _k * np.reciprocal(np.sqrt(x))
                ),
                name,
                device=device,
                endpoint=cls._inv_sqrt_window_endpoint(
                    e, cfg.functions.inv_sqrt.lut_size_bits
                ),
            )
        elif name == "inv_sqrt_float":
            cls._generate_float_lut(
                lambda x: np.reciprocal(np.sqrt(x)),
                int(getattr(cfg.functions.inv_sqrt, "mantissa_bits", 7)),
                name,
                device=device,
            )
        elif name.startswith("inv_sqrt_haar_s"):
            # Window table for the 0th-order (Haar / piecewise-constant)
            # range-extended inv_sqrt: T_e(v) = 2^(e/2) * v^(-1/2), so that
            # x^(-1/2) = T_e(2^e x).
            e = int(name[len("inv_sqrt_haar_s") :])
            cls.generate_haar(
                cfg.functions.inv_sqrt.lut_max_bits,
                cfg.functions.inv_sqrt.haar_size_bits,
                lambda x, _k=float(2 ** (e / 2)): (
                    _k * np.reciprocal(np.sqrt(x))
                ),
                name,
                device=device,
            )
        elif name == "sin_haar":
            cls.generate_haar(
                0,
                cfg.functions.trigonometry.haar_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_haar",
                device=device,
            )
        elif name == "sin_bior":
            cls.generate_bior(
                0,
                cfg.functions.trigonometry.bior_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_bior",
                device=device,
            )
        elif name == "sin_spline_lut":
            cls.generate_spline_lut(
                0,
                cfg.functions.trigonometry.lut_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_spline_lut",
                device=device,
            )
        elif name == "sin_haar_lut_only":
            cls.generate_haar(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.haar_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "sin_bior_lut_only":
            cls.generate_bior(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.bior_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "sin_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.lut_size_bits,
                lambda x: np.sin(x * np.pi * 2),
                "sin_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "cos_haar":
            cls.generate_haar(
                0,
                cfg.functions.trigonometry.haar_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_haar",
                device=device,
            )
        elif name == "cos_bior":
            cls.generate_bior(
                0,
                cfg.functions.trigonometry.bior_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_bior",
                device=device,
            )
        elif name == "cos_spline_lut":
            cls.generate_spline_lut(
                0,
                cfg.functions.trigonometry.lut_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_spline_lut",
                device=device,
            )
        elif name == "cos_haar_lut_only":
            cls.generate_haar(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.haar_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "cos_bior_lut_only":
            cls.generate_bior(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.bior_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "cos_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.trigonometry.lut_max_bits,
                cfg.functions.trigonometry.lut_size_bits,
                lambda x: np.cos(x * np.pi * 2),
                "cos_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "sigmoid_haar":
            cls.generate_haar(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.haar_size_bits,
                sigmoid_fn,
                "sigmoid_haar",
                device=device,
            )
        elif name == "sigmoid_bior":
            cls.generate_bior(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.bior_size_bits,
                sigmoid_fn,
                "sigmoid_bior",
                device=device,
            )
        elif name == "sigmoid_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.lut_size_bits,
                sigmoid_fn,
                "sigmoid_spline_lut",
                device=device,
            )
        elif name == "sigmoid_haar_lut_only":
            cls.generate_haar(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.haar_size_bits,
                sigmoid_fn,
                "sigmoid_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "sigmoid_bior_lut_only":
            cls.generate_bior(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.bior_size_bits,
                sigmoid_fn,
                "sigmoid_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "sigmoid_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.sigmoid_tanh.sigmoid_lut_max_bits,
                cfg.functions.sigmoid_tanh.lut_size_bits,
                sigmoid_fn,
                "sigmoid_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "tanh_haar":
            cls.generate_haar(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.haar_size_bits,
                np.tanh,
                "tanh_haar",
                device=device,
            )
        elif name == "tanh_bior":
            cls.generate_bior(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.bior_size_bits,
                np.tanh,
                "tanh_bior",
                device=device,
            )
        elif name == "tanh_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.lut_size_bits,
                np.tanh,
                "tanh_spline_lut",
                device=device,
            )
        elif name == "tanh_haar_lut_only":
            cls.generate_haar(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.haar_size_bits,
                np.tanh,
                "tanh_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "tanh_bior_lut_only":
            cls.generate_bior(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.bior_size_bits,
                np.tanh,
                "tanh_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "tanh_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.sigmoid_tanh.tanh_lut_max_bits,
                cfg.functions.sigmoid_tanh.lut_size_bits,
                np.tanh,
                "tanh_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "erf_haar":
            cls.generate_haar(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.haar_size_bits,
                erf_fn,
                "erf_haar",
                device=device,
            )
        elif name == "erf_bior":
            cls.generate_bior(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.bior_size_bits,
                erf_fn,
                "erf_bior",
                device=device,
            )
        elif name == "erf_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.lut_size_bits,
                erf_fn,
                "erf_spline_lut",
                device=device,
            )
        elif name == "erf_haar_lut_only":
            cls.generate_haar(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.haar_size_bits,
                erf_fn,
                "erf_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "erf_bior_lut_only":
            cls.generate_bior(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.bior_size_bits,
                erf_fn,
                "erf_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "erf_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.erf.lut_max_bits,
                cfg.functions.erf.lut_size_bits,
                erf_fn,
                "erf_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_haar":
            cls.generate_haar(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.haar_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_haar",
                device=device,
            )
        elif name == "gelu_bior":
            cls.generate_bior(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.bior_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_bior",
                device=device,
            )
        elif name == "gelu_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.lut_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_spline_lut",
                device=device,
            )
        elif name == "gelu_haar_sym":
            cls.generate_haar(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.haar_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_haar_sym",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_bior_sym":
            cls.generate_bior(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.bior_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_bior_sym",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_spline_lut_sym":
            cls.generate_spline_lut(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.lut_size_bits,
                lambda x: relu_fn(x) - gelu_fn(x),
                "gelu_spline_lut_sym",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_haar_lut_only":
            cls.generate_haar(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.haar_size_bits,
                gelu_fn,
                "gelu_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_bior_lut_only":
            cls.generate_bior(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.bior_size_bits,
                gelu_fn,
                "gelu_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "gelu_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.gelu.lut_max_bits,
                cfg.functions.gelu.lut_size_bits,
                gelu_fn,
                "gelu_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "silu_haar":
            cls.generate_haar(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.haar_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_haar",
                device=device,
            )
        elif name == "silu_bior":
            cls.generate_bior(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.bior_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_bior",
                device=device,
            )
        elif name == "silu_spline_lut":
            cls.generate_spline_lut(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.lut_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_spline_lut",
                device=device,
            )
        elif name == "silu_haar_sym":
            cls.generate_haar(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.haar_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_haar_sym",
                negative_values=True,
                device=device,
            )
        elif name == "silu_bior_sym":
            cls.generate_bior(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.bior_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_bior_sym",
                negative_values=True,
                device=device,
            )
        elif name == "silu_spline_lut_sym":
            cls.generate_spline_lut(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.lut_size_bits,
                lambda x: relu_fn(x) - silu_fn(x),
                "silu_spline_lut_sym",
                negative_values=True,
                device=device,
            )
        elif name == "silu_haar_lut_only":
            cls.generate_haar(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.haar_size_bits,
                silu_fn,
                "silu_haar_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "silu_bior_lut_only":
            cls.generate_bior(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.bior_size_bits,
                silu_fn,
                "silu_bior_lut_only",
                negative_values=True,
                device=device,
            )
        elif name == "silu_spline_lut_lut_only":
            cls.generate_spline_lut(
                cfg.functions.silu.lut_max_bits,
                cfg.functions.silu.lut_size_bits,
                silu_fn,
                "silu_spline_lut_lut_only",
                negative_values=True,
                device=device,
            )
        else:
            raise KeyError(f"Unknown LUT name: {name}")

    @classmethod
    def initialize_luts(cls, device=None, eager=False):
        """Initialize LUTs for configured functions (lazy by default)."""
        cls._default_device = device
        if cls._initialized_precision != cfg.encoder.precision_bits:
            cls.LUTs.clear()
            cls._stacked_luts.clear()
            cls._initialized_precision = cfg.encoder.precision_bits
        if not eager:
            return
        lut_methods = (
            "haar",
            "haar_scaled",
            "bior",
            "spline_lut",
            "bior_scaled",
            "spline_lut_scaled",
            "bior-wave",
            "haar-lut-only",
            "bior-lut-only",
            "spline_lut-lut-only",
            "tailored_haar",
            "split",
        )

        def _kind(m):
            m = str(m)
            if m.startswith("spline_lut"):
                return "spline_lut"
            if m.startswith("bior"):
                return "bior"
            return "haar"

        for fn_name, base_lut in (
            ("exp", "exp"),
            ("log", "log"),
            ("reciprocal", "reciprocal"),
            ("sqrt", "sqrt"),
            ("inv_sqrt", "inv_sqrt"),
            ("trigonometry", "sin"),
            ("sigmoid_tanh", "sigmoid"),
            ("erf", "erf"),
        ):
            m = getattr(cfg.functions, fn_name).method
            if m in lut_methods:
                cls._build_lut_by_name(f"{base_lut}_{_kind(m)}", device=device)
        for fn_name in ("gelu", "silu"):
            m = getattr(cfg.functions, fn_name).method
            if m in lut_methods:
                k = _kind(m)
                cls._build_lut_by_name(f"{fn_name}_{k}", device=device)
                if k in ("bior", "spline_lut"):
                    cls._build_lut_by_name(f"{fn_name}_{k}_sym", device=device)

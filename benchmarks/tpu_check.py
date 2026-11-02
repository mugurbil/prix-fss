#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bit-exactness and speed of PriX's mod-2^64 ring kernels on default backend.

Meant for TPUs (Colab "TPU" runtime or a Cloud TPU VM), where ring matmuls /
convolutions use int8 digit GEMMs on the MXU. For every shape it checks the
accelerator result against an exact host reference and times:
  - ring (auto): what PriX uses on this backend (int8 digits on TPU),
  - ring f64 limbs: the CPU/GPU float64-limb algorithm forced onto this
    backend (TPUs have no float64 hardware: expect it to fail, be inexact, or
    be slow),
  - ring on host CPU: the float64-limb algorithm on the host CPU, for
    reference,
  - f32 plaintext: an ordinary float32 matmul, the cost of non-private
    inference.

Usage:  python benchmarks/tpu_check.py [--quick] [--out results.json]
Exits non-zero if any PriX (auto) result is not bit-exact.
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import prix.provider as provider  # noqa: E402

MATMUL_SHAPES = [  # (lhs shape, rhs shape, label)
    ((4, 1), (1, 4), "tiny K=1"),
    ((64, 768), (768, 64), "K=768"),
    ((128, 768), (768, 3072), "BERT FFN up (L=128)"),
    ((128, 3072), (3072, 768), "BERT FFN down (L=128)"),
    ((2, 12, 128, 64), (2, 12, 64, 128), "attention QK^T (batched)"),
    ((32, 20000), (20000, 16), "K=20000 (int8 K-chunking)"),
]
QUICK = {
    "tiny K=1",
    "K=768",
    "attention QK^T (batched)",
    "K=20000 (int8 K-chunking)",
}

CONV_CASES = [  # (x shape, w shape, kwargs, label)
    (
        (8, 64, 32, 32),
        (128, 64, 3, 3),
        dict(stride=1, padding=1),
        "conv2d 3x3 64->128",
    ),
    (
        (4, 32, 33, 33),
        (64, 32, 3, 3),
        dict(stride=2, padding=1),
        "conv2d strided",
    ),
    (
        (4, 32, 33, 33),
        (64, 16, 3, 3),
        dict(stride=1, padding=1, groups=2),
        "conv2d groups=2",
    ),
    (
        (4, 32, 33, 33),
        (64, 16, 3, 3),
        dict(stride=2, padding=1, groups=2),
        "conv2d strided, groups=2",
    ),
    (
        (2, 16, 32, 32),
        (16, 1, 3, 3),
        dict(stride=1, padding=1, groups=16),
        "conv2d depthwise (groups=16)",
    ),
    (
        (4, 128, 512),
        (256, 128, 5),
        dict(stride=1, padding=2),
        "conv1d k=5 128->256",
    ),
]


def _rand(rng, shape):
    info = np.iinfo(np.int64)
    return rng.integers(
        info.min, info.max, size=shape, dtype=np.int64, endpoint=True
    )


def _ref_matmul(a, b):
    """Exact mod 2^64: NumPy integer matmul wraps on overflow (no BLAS)."""
    return np.matmul(a, b)


def _bench(fn, *args, reps):
    out = fn(*args)
    jax.block_until_ready(out)  # compile + warm up
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t)
    return out, 1e3 * statistics.median(times)


def _try(fn, *args, reps, ref):
    """Return ('exact' | 'INEXACT' | 'error: ...', ms) for a kernel."""
    try:
        out, ms = _bench(fn, *args, reps=reps)
        return (
            "exact" if np.array_equal(np.asarray(out), ref) else "INEXACT"
        ), ms
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}", None


def main():
    """Run bit-exactness and latency checks for PriX ring kernels."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--quick", action="store_true", help="small shapes only"
    )
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default=None, help="write results as JSON")
    args = parser.parse_args()

    accel = jax.devices()[0]
    cpu = jax.devices("cpu")[0]
    backend = jax.default_backend()
    print(
        f"JAX {jax.__version__} | default backend: {backend} | "
        f"devices: {jax.devices()}"
    )
    kind = "int8 digits" if provider._use_int8_matmul() else "float64 limbs"
    print(f"PriX ring matmul on this backend: {kind}")
    if backend != "tpu":
        print(
            "NOTE: not running on a TPU; results describe this backend instead."
        )
    rng = np.random.default_rng(0)
    results = {
        "_env": {
            "jax": jax.__version__,
            "backend": backend,
            "device": str(accel),
        }
    }
    ok = True

    # Sanity check of the host reference against Python big-int arithmetic.
    a, b = _rand(rng, (3, 50)), _rand(rng, (50, 2))
    big = a.astype(object) @ b.astype(object)
    wrap = np.vectorize(
        lambda v: ((int(v) + 2**63) % 2**64) - 2**63, otypes=[object]
    )
    assert np.array_equal(_ref_matmul(a, b), wrap(big).astype(np.int64)), (
        "NumPy int64 matmul does not wrap"
    )

    ring_auto = jax.jit(provider._int64_matmul)
    # Float64-limb kernel, regardless of backend.
    ring_f64 = jax.jit(provider._int64_matmul_exact)
    f32 = jax.jit(lambda x, y: x @ y)

    hdr = (
        f"{'matmul':34s} {'PriX (auto)':>18s} "
        f"{'f64 limbs here':>24s} {'host CPU f64':>13s} {'f32 plain':>10s}"
    )
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for sa, sb, label in MATMUL_SHAPES:
        if args.quick and label not in QUICK:
            continue
        a, b = _rand(rng, sa), _rand(rng, sb)
        ref = _ref_matmul(a, b)
        a_d, b_d = jax.device_put(a, accel), jax.device_put(b, accel)
        out, ms_auto = _bench(ring_auto, a_d, b_d, reps=args.reps)
        exact = np.array_equal(np.asarray(out), ref)
        ok &= exact
        if sa[-1] <= provider._MATMUL_MAX_K_16:
            st_f64, ms_f64 = _try(ring_f64, a_d, b_d, reps=args.reps, ref=ref)
        else:
            st_f64, ms_f64 = "n/a (K chunked)", None
        st_cpu, ms_cpu = (
            _try(
                ring_f64,
                jax.device_put(a, cpu),
                jax.device_put(b, cpu),
                reps=max(1, args.reps // 2),
                ref=ref,
            )
            if backend != "cpu"
            else (st_f64, ms_f64)
        )
        _, ms_f32 = _bench(
            f32,
            jax.device_put(a.astype(np.float32), accel),
            jax.device_put(b.astype(np.float32), accel),
            reps=args.reps,
        )

        def _fmt(ms):
            return "-" if ms is None else f"{ms:8.2f} ms"

        status_str = "exact" if exact else "MISMATCH"
        print(
            f"{label:34s} {status_str:>8s} {_fmt(ms_auto)} "
            f"{st_f64[:12]:>12s} {_fmt(ms_f64)} {_fmt(ms_cpu)} {_fmt(ms_f32)}"
        )
        results[f"matmul {label}"] = dict(
            lhs=sa,
            rhs=sb,
            exact=bool(exact),
            ms=ms_auto,
            f64_here=st_f64,
            f64_here_ms=ms_f64,
            host_cpu=st_cpu,
            host_cpu_ms=ms_cpu,
            f32_ms=ms_f32,
        )

    hdr = f"{'convolution':34s} {'PriX (auto)':>18s} {'host CPU int64':>15s}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for i, (xs, ws, kw, label) in enumerate(CONV_CASES):
        if args.quick and i > 0:
            continue
        x, w = _rand(rng, xs), _rand(rng, ws)
        op = "conv2d" if len(xs) == 4 else "conv1d"
        conv = jax.jit(
            lambda x, w, op=op, kw=kw: provider._eval_ring_op(op, x, w, **kw)
        )
        # Reference: native int64 convolution on host CPU (wraps mod 2^64).
        native = jax.jit(
            lambda x, w, op=op, kw=kw: _native_conv(op, x, w, **kw)
        )
        ref, ms_cpu = _bench(
            native, jax.device_put(x, cpu), jax.device_put(w, cpu), reps=1
        )
        ref = np.asarray(ref)
        out, ms = _bench(
            conv,
            jax.device_put(x, accel),
            jax.device_put(w, accel),
            reps=args.reps,
        )
        exact = np.array_equal(np.asarray(out), ref)
        ok &= exact
        status_str = "exact" if exact else "MISMATCH"
        print(f"{label:34s} {status_str:>8s} {ms:8.2f} ms {ms_cpu:12.2f} ms")
        results[f"conv {label}"] = dict(
            x=xs, w=ws, exact=bool(exact), ms=ms, host_cpu_ms=ms_cpu
        )

    results["raw int8 conv probe"] = _raw_conv_probe(rng, accel, cpu)

    print(
        "\nALL PRIX RING KERNELS BIT-EXACT"
        if ok
        else "\nFAILURE: some PriX ring kernel results are not bit-exact"
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    raise SystemExit(0 if ok else 1)


def _raw_conv_probe(rng, accel, cpu):
    """Probe plain int8 x int8 -> int32 `conv_general_dilated` on this backend.

    Tests over groups x stride x padding against the host CPU. The values stay
    far below int32 overflow, so any mismatch is a backend bug, not an
    arithmetic limit. PriX's ring conv only issues ungrouped int8 convs
    (grouped convs are split per group); this table shows which variants are
    safe.
    """
    print("\nraw int8 conv (int32 accumulation) on this backend vs. host CPU")
    print(f"{'groups':>6s} {'stride':>6s} {'padding':>7s} {'result':>10s}")
    out = {}
    for groups in (1, 2):
        for stride in (1, 2):
            for padding in (0, 1):
                x = rng.integers(-128, 128, size=(2, 8, 9, 9), dtype=np.int8)
                w = rng.integers(
                    -128, 128, size=(8, 8 // groups, 3, 3), dtype=np.int8
                )

                def conv(x, w, groups=groups, stride=stride, padding=padding):
                    return jax.lax.conv_general_dilated(
                        x,
                        w,
                        window_strides=(stride, stride),
                        padding=[(padding, padding)] * 2,
                        feature_group_count=groups,
                        dimension_numbers=("NCHW", "OIHW", "NCHW"),
                        preferred_element_type=jnp.int32,
                    )

                try:
                    got = np.asarray(
                        jax.jit(conv)(
                            jax.device_put(x, accel), jax.device_put(w, accel)
                        )
                    )
                    ref = np.asarray(
                        jax.jit(conv)(
                            jax.device_put(x, cpu), jax.device_put(w, cpu)
                        )
                    )
                    status = (
                        "exact"
                        if np.array_equal(got, ref)
                        else f"MISMATCH ({int((got != ref).sum())}/{ref.size})"
                    )
                except Exception as e:  # noqa: BLE001
                    status = f"error: {type(e).__name__}"
                print(f"{groups:6d} {stride:6d} {padding:7d} {status:>10s}")
                out[f"g{groups}_s{stride}_p{padding}"] = status
    return out


def _native_conv(op, x, w, stride=1, padding=0, dilation=1, groups=1):
    """Plain int64 `conv_general_dilated` with PriX conv1d/conv2d args."""
    nd = 1 if op == "conv1d" else 2
    return jax.lax.conv_general_dilated(
        x,
        w,
        window_strides=(stride,) * nd,
        padding=[(padding, padding)] * nd,
        rhs_dilation=(dilation,) * nd,
        feature_group_count=groups,
        dimension_numbers=("NCH", "OIH", "NCH")
        if nd == 1
        else ("NCHW", "OIHW", "NCHW"),
    )


if __name__ == "__main__":
    main()

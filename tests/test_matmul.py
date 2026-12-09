#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Bit-exactness tests for limb-split float64 ring matmul, including K-chunking.

The checks run in a *spawned* child process: prix's multiprocess launcher forks,
and forking a process whose XLA runtime has already executed work can deadlock
the children. Keeping XLA out of the pytest process lets these tests run in
the same session as the multiprocess tests in test_prix.py.
"""

import multiprocessing
import unittest


def _ref_matmul(a, b):
    """Reference int64 matmul with exact wrap-around mod 2^64 (Python ints)."""
    import numpy as np

    out = np.matmul(np.asarray(a).astype(object), np.asarray(b).astype(object))
    wrap = np.vectorize(
        lambda v: ((int(v) + 2**63) % 2**64) - 2**63, otypes=[object]
    )
    return wrap(out).astype(np.int64)


def _run_checks():
    """Runs all matmul checks; returns a list of failure messages."""
    from unittest import mock

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    import prix.ring as ring

    rng = np.random.default_rng(0)
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max

    def rand(shape):
        return rng.integers(lo, hi, size=shape, dtype=np.int64)

    failures = []

    def check(sa, sb, label):
        a, b = rand(sa), rand(sb)
        got = np.asarray(ring._int64_matmul(jnp.asarray(a), jnp.asarray(b)))
        if not np.array_equal(got, _ref_matmul(a, b)):
            failures.append(f"{label}: mismatch for shapes {sa} @ {sb}")

    # Balanced 22-bit limbs (6 GEMMs per K <= 2048 chunk); full ring.
    with mock.patch.object(ring, "_MATMUL_IMPL", "f64"):
        for k in (1, 128, 129, 512, 513, 1024, 2048, 2049):
            check((3, k), (k, 4), "exact")

        # Worst-case float64 accumulation at chunk limit (max-mag limbs).
        k = ring._MATMUL_MAX_K_22
        worst_val = np.int64(
            np.uint64(
                (
                    -(1 << 21)
                    + (1 << 22) * (-(1 << 21))
                    + (1 << 44) * (-(1 << 19))
                )
                & ((1 << 64) - 1)
            )
        )
        worst = np.full((2, k), worst_val, dtype=np.int64)
        got = np.asarray(
            ring._int64_matmul(jnp.asarray(worst), jnp.asarray(worst.T.copy()))
        )
        if not np.array_equal(got, _ref_matmul(worst, worst.T)):
            failures.append(f"f64-worst: mismatch at K={k}")

    # Shrink the limit so small matrices exercise the K-chunking path.
    # disable_jit makes patched module constants visible on every call.
    with (
        mock.patch.object(ring, "_MATMUL_IMPL", "f64"),
        mock.patch.object(ring, "_MATMUL_MAX_K_22", 16),
        jax.disable_jit(),
    ):
        for sa, sb in [
            ((3, 64), (64, 5)),  # 4 full 22-bit chunks
            ((3, 70), (70, 5)),  # remainder 6
            ((3, 66), (66, 5)),  # remainder 2
            ((2, 3, 40), (40, 5)),  # batched lhs
            ((2, 3, 40), (2, 40, 5)),  # batched lhs and rhs
            ((40,), (40, 5)),  # 1-D lhs
            ((3, 40), (40,)),  # 1-D rhs
        ]:
            check(sa, sb, "chunked")

        # Confirm the chunked path is really taken: K=70 -> 16,16,16,16,6.
        with mock.patch.object(
            ring, "_int64_matmul_exact", wraps=ring._int64_matmul_exact
        ) as spy:
            check((3, 70), (70, 5), "chunk-split")
            ks = [c.args[0].shape[-1] for c in spy.call_args_list]
            if ks != [16, 16, 16, 16, 6]:
                failures.append(
                    f"chunk-split: expected chunks [16,16,16,16,6], got {ks}"
                )

    # int8-limb path (default on TPU), forced on here so it runs on CPU too.
    with mock.patch.object(ring, "_MATMUL_IMPL", "int8"), jax.disable_jit():
        if not ring._use_int8_matmul():
            failures.append(
                "int8: _use_int8_matmul() is False with _MATMUL_IMPL='int8'"
            )
        for k in (1, 7, 128, 513):
            check((3, k), (k, 4), "int8")
        # Exercise all 3 int8 schedules (RHS-stationary, LHS-stationary,
        # Diagonal) plus 1D operands under both CPU/TPU and GPU N-padding.
        for sa, sb in [
            ((3, 40), (40, 25)),  # RHS-stationary (M <= K, M <= N)
            ((25, 40), (40, 3)),  # LHS-stationary (N < M, N <= K)
            ((25, 11), (11, 21)),  # Diagonal (M > K, N > K)
            ((2, 3, 40), (40, 5)),
            ((2, 3, 40), (2, 40, 5)),
            ((40,), (40, 5)),
            ((3, 40), (40,)),
            ((40,), (40,)),
        ]:
            check(sa, sb, "int8-shapes")
        with mock.patch("jax.default_backend", return_value="gpu"):
            for sa, sb in [
                ((5, 19), (19,)),  # 1D RHS padded to N=4 on GPU
                ((19,), (19, 7)),
                ((19,), (19,)),
                ((2, 5, 19), (19, 7)),
                ((8, 12), (12, 20)),  # GPU Diagonal (4*M > K) with pad_n
                ((19, 7), (7, 13)),  # Diagonal on GPU with pad_k & pad_n
            ]:
                check(sa, sb, "int8-gpu-pad")

        # GPU FP64 grouped path (large matrices above _GPU_FP64_STACK_MAX_ELEMS)
        with (
            mock.patch("jax.default_backend", return_value="gpu"),
            mock.patch.object(ring, "_GPU_FP64_STACK_MAX_ELEMS", 1),
        ):
            for sa, sb in [
                ((3, 19), (19, 11)),  # M <= N
                ((17, 19), (19, 5)),  # M > N
                ((2, 4, 19), (19, 7)),
            ]:
                a_np, b_np = rand(sa), rand(sb)
                got_e = np.asarray(
                    ring._int64_matmul_exact(
                        jnp.asarray(a_np), jnp.asarray(b_np)
                    )
                )
                if not np.array_equal(got_e, _ref_matmul(a_np, b_np)):
                    failures.append(f"gpu-f64-grouped[{sa}@{sb}]: mismatch")
                b0, b1, b2, b3 = ring._split_u16_f64(jnp.asarray(b_np))
                got_p = np.asarray(
                    ring._int64_matmul_presplit16(
                        jnp.asarray(a_np), b0, b1, b2, b3
                    )
                )
                if not np.array_equal(got_p, _ref_matmul(a_np, b_np)):
                    failures.append(f"gpu-p16-grouped[{sa}@{sb}]: mismatch")

        # Digit decomposition round-trips, including all-(-128)-digits case.
        edge = np.array(
            [
                0,
                1,
                -1,
                lo,
                hi,
                0x7F7F7F7F7F7F7F7F,
                -0x7F7F7F7F7F7F7F80,
                0x80,
                0xFF,
            ],
            dtype=np.int64,
        )
        for x in (edge, rand((1000,))):
            digits = ring._int8_digits(jnp.asarray(x))
            back = sum(
                np.asarray(d).astype(object) * (256**i)
                for i, d in enumerate(digits)
            )
            wrap = np.vectorize(
                lambda v: ((int(v) + 2**63) % 2**64) - 2**63, otypes=[object]
            )
            if not np.array_equal(wrap(back).astype(np.int64), x):
                failures.append(
                    "int8-digits: decomposition does not round-trip"
                )

        # Worst-case int32 accumulation at chunk limit: every digit is -128.
        k = ring._MATMUL_MAX_K_INT8
        worst = np.full((2, k), 0x7F7F7F7F7F7F7F80, dtype=np.int64)
        if any(
            int(np.asarray(d).min()) != -128 or int(np.asarray(d).max()) != -128
            for d in ring._int8_digits(jnp.asarray(worst[:, :1]))
        ):
            failures.append(
                "int8-worst: test constant does not have all digits -128"
            )
        got = np.asarray(
            ring._int64_matmul(jnp.asarray(worst), jnp.asarray(worst.T.copy()))
        )
        if not np.array_equal(got, _ref_matmul(worst, worst.T)):
            failures.append(f"int8-worst: mismatch at K={k}")

    with (
        mock.patch.object(ring, "_MATMUL_IMPL", "int8"),
        mock.patch.object(ring, "_MATMUL_MAX_K_INT8", 16),
        jax.disable_jit(),
    ):
        for sa, sb in [
            ((3, 70), (70, 5)),
            ((2, 3, 40), (2, 40, 5)),
            ((40,), (40, 5)),
            ((3, 40), (40,)),
        ]:
            check(sa, sb, "int8-chunked")
        with mock.patch.object(
            ring, "_int64_matmul_int8", wraps=ring._int64_matmul_int8
        ) as spy:
            check((3, 70), (70, 5), "int8-chunk-split")
            ks = [c.args[0].shape[-1] for c in spy.call_args_list]
            if ks != [16, 16, 16, 16, 6]:
                failures.append(
                    f"int8-chunk-split: expected [16,16,16,16,6], got {ks}"
                )

    # Jitted 3D batched int8 matmul with K % 16 != 0 (pins GPU K-16 alignment
    # against Blackwell/cuBLASLt batched s8->s32 miscomputes when N >= 32).
    with mock.patch.object(ring, "_MATMUL_IMPL", "int8"):
        check((16, 64, 9), (16, 9, 1), "int8-jit-batched-k9")
        if jax.default_backend() == "gpu":
            a_lg, b_lg = rand((16, 12544, 9)), rand((16, 9, 1))
            got_lg = np.asarray(
                ring._int64_matmul(jnp.asarray(a_lg), jnp.asarray(b_lg))
            )
            if not np.array_equal(got_lg, np.matmul(a_lg, b_lg)):
                failures.append("int8-jit-batched-large-k9: mismatch")

    failures += _conv_checks(ring, rand)
    return failures


def _ref_conv2d(x, w, stride, padding, dilation, groups):
    """Direct-loop NCHW/OIHW conv with exact wrap-around mod 2^64."""
    import numpy as np

    x = np.pad(
        np.asarray(x).astype(object),
        ((0, 0), (0, 0), (padding, padding), (padding, padding)),
    )
    w = np.asarray(w).astype(object)
    n, c, h, wd = x.shape
    o, ig, kh, kw = w.shape
    oh = (h - dilation * (kh - 1) - 1) // stride + 1
    ow = (wd - dilation * (kw - 1) - 1) // stride + 1
    og = o // groups
    out = np.zeros((n, o, oh, ow), dtype=object)
    for oc in range(o):
        g = oc // og
        for y in range(oh):
            for z in range(ow):
                patch = x[
                    :,
                    g * ig : (g + 1) * ig,
                    y * stride : y * stride
                    + dilation * (kh - 1)
                    + 1 : dilation,
                    z * stride : z * stride
                    + dilation * (kw - 1)
                    + 1 : dilation,
                ]
                prod = (patch * w[oc]).reshape(n, -1)
                for b in range(n):
                    out[b, oc, y, z] = sum(int(v) for v in prod[b])
    wrap = np.vectorize(
        lambda v: ((int(v) + 2**63) % 2**64) - 2**63, otypes=[object]
    )
    return wrap(out).astype(np.int64)


def _conv_checks(ring, rand):
    """int8-digit ring convolutions vs. an exact Python-int reference."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np

    failures = []
    cases = [  # (x shape, w shape, stride, padding, dilation, groups)
        ((2, 3, 6, 6), (4, 3, 3, 3), 1, 0, 1, 1),
        ((1, 4, 7, 5), (6, 2, 2, 3), 2, 1, 1, 2),
        ((1, 2, 8, 8), (2, 2, 3, 3), 1, 2, 2, 1),
    ]
    for impl in ("f64", "int8"):
        with (
            mock.patch.object(ring, "_MATMUL_IMPL", impl),
            jax.disable_jit(),
        ):
            for xs, ws, st, pd, dl, gr in cases:
                x, w = rand(xs), rand(ws)
                got = ring._eval_ring_op(
                    "conv2d",
                    jnp.asarray(x),
                    jnp.asarray(w),
                    stride=st,
                    padding=pd,
                    dilation=dl,
                    groups=gr,
                )
                if not np.array_equal(
                    np.asarray(got), _ref_conv2d(x, w, st, pd, dl, gr)
                ):
                    failures.append(f"conv2d[{impl}]: mismatch for {xs} * {ws}")
            # conv1d == conv2d with a height-1 image.
            x, w = rand((2, 3, 9)), rand((4, 3, 3))
            got = ring._eval_ring_op(
                "conv1d", jnp.asarray(x), jnp.asarray(w), stride=2, padding=1
            )
            ref = _ref_conv2d(
                np.pad(x, ((0, 0), (0, 0), (1, 1)))[:, :, None, :],
                w[:, :, None, :],
                1,
                0,
                1,
                1,
            )
            if not np.array_equal(np.asarray(got), ref[:, :, 0, ::2]):
                failures.append(f"conv1d[{impl}]: mismatch")

    # Channel chunking, native grouped int8 conv, and non-NCHW layouts (the
    # direct int8 conv_general_dilated path is for TPU/CPU; cuDNN rejects
    # s8->s32 convs on GPU, so execute these on CPU when a GPU is default).
    cpu_dev = jax.devices("cpu")[0]
    with (
        jax.default_device(cpu_dev),
        mock.patch("jax.default_backend", return_value="cpu"),
        mock.patch.object(ring, "_MATMUL_IMPL", "int8"),
        mock.patch.object(ring, "_MATMUL_MAX_K_INT8", 20),
        jax.disable_jit(),
    ):
        x, w = (
            rand((1, 7, 5, 5)),
            rand((3, 7, 2, 2)),
        )  # K = 28 -> chunks of 5 channels
        with mock.patch.object(
            ring, "_int64_conv_int8", wraps=ring._int64_conv_int8
        ) as spy:
            got = ring._eval_ring_op("conv2d", jnp.asarray(x), jnp.asarray(w))
            cs = [c.args[1].shape[1] for c in spy.call_args_list]
        if not np.array_equal(np.asarray(got), _ref_conv2d(x, w, 1, 0, 1, 1)):
            failures.append("conv2d-chunked: mismatch")
        if cs != [5, 2]:
            failures.append(
                f"conv2d-chunked: expected channel chunks [5, 2], got {cs}"
            )
        x, w = (
            rand((1, 12, 5, 5)),
            rand((4, 6, 2, 2)),
        )  # groups=2, K = 24 per group -> 2 chunks each
        with mock.patch.object(
            ring, "_int64_conv_int8", wraps=ring._int64_conv_int8
        ) as spy:
            got = ring._eval_ring_op(
                "conv2d",
                jnp.asarray(x),
                jnp.asarray(w),
                stride=2,
                padding=1,
                groups=2,
            )
            calls = [
                (
                    c.args[0].shape[1],
                    c.args[1].shape[0],
                    c.args[2].get("feature_group_count"),
                )
                for c in spy.call_args_list
            ]
        if not np.array_equal(np.asarray(got), _ref_conv2d(x, w, 2, 1, 1, 2)):
            failures.append("conv2d-grouped-split: mismatch")
        if calls != [(10, 4, 2), (2, 4, 2)]:
            failures.append(
                f"conv2d-grouped-split: unexpected native grouped calls {calls}"
            )

    # Non-NCHW layout (NHWC / HWIO) for int8 conv (ungrouped and grouped), plus
    # GPU im2col conv path for both f64 and int8 matmul implementations.
    with (
        jax.default_device(cpu_dev),
        mock.patch("jax.default_backend", return_value="cpu"),
        mock.patch.object(ring, "_MATMUL_IMPL", "int8"),
        jax.disable_jit(),
    ):
        x_nhwc = rand((2, 5, 5, 6))
        for gr, cin_g in ((1, 6), (2, 3)):
            w_hwio = rand((3, 2, cin_g, 8))
            ref_nhwc = np.asarray(
                jax.lax.conv_general_dilated(
                    jnp.asarray(x_nhwc),
                    jnp.asarray(w_hwio),
                    (1, 2),
                    ((1, 0), (0, 1)),
                    feature_group_count=gr,
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                )
            )
            got_nhwc = np.asarray(
                ring._ring_conv_int8_jit(
                    jnp.asarray(x_nhwc),
                    jnp.asarray(w_hwio),
                    (1, 2),
                    ((1, 0), (0, 1)),
                    None,
                    None,
                    gr,
                    1,
                    ("NHWC", "HWIO", "NHWC"),
                )
            )
            if not np.array_equal(got_nhwc, ref_nhwc):
                failures.append(f"conv2d-nhwc[groups={gr}]: mismatch")

    for impl in ("f64", "int8"):
        with (
            mock.patch("jax.default_backend", return_value="gpu"),
            mock.patch.object(ring, "_MATMUL_IMPL", impl),
            jax.disable_jit(),
        ):
            for xs, ws, st, pd, dl, gr in [
                ((2, 3, 5, 5), (4, 3, 1, 1), 1, 0, 1, 1),
                ((2, 6, 5, 6), (8, 3, 3, 2), 2, 1, 1, 2),
                ((2, 8, 6, 6), (8, 1, 3, 3), 1, 1, 1, 8),
                ((1, 3, 7, 7), (5, 3, 2, 2), 1, 1, 2, 1),
            ]:
                x, w = rand(xs), rand(ws)
                got = ring._eval_ring_op(
                    "conv2d",
                    jnp.asarray(x),
                    jnp.asarray(w),
                    stride=st,
                    padding=pd,
                    dilation=dl,
                    groups=gr,
                )
                if not np.array_equal(
                    np.asarray(got), _ref_conv2d(x, w, st, pd, dl, gr)
                ):
                    failures.append(
                        f"conv2d-gpu-im2col[{impl}][{xs}*{ws}]: mismatch"
                    )
            x1, w1 = rand((2, 6, 9)), rand((8, 3, 3))
            got1 = ring._eval_ring_op(
                "conv1d",
                jnp.asarray(x1),
                jnp.asarray(w1),
                stride=2,
                padding=1,
                groups=2,
            )
            ref1 = _ref_conv2d(
                np.pad(x1, ((0, 0), (0, 0), (1, 1)))[:, :, None, :],
                w1[:, :, None, :],
                1,
                0,
                1,
                2,
            )[:, :, 0, ::2]
            if not np.array_equal(np.asarray(got1), ref1):
                failures.append(f"conv1d-gpu-im2col[{impl}]: mismatch")

    # Worst-case int32 accumulation for channel-concatenated conv at limit.
    with mock.patch.object(ring, "_MATMUL_IMPL", "int8"), jax.disable_jit():
        k = ring._MATMUL_MAX_K_INT8
        x = np.full(
            (1, k, 2, 1), 0x7F7F7F7F7F7F7F80, dtype=np.int64
        )  # every digit is -128
        w = np.full((1, k, 1, 1), 0x7F7F7F7F7F7F7F80, dtype=np.int64)
        got = ring._eval_ring_op("conv2d", jnp.asarray(x), jnp.asarray(w))
        v = (
            0x7F7F7F7F7F7F7F80 * 0x7F7F7F7F7F7F7F80 * k + 2**63
        ) % 2**64 - 2**63
        if not np.array_equal(
            np.asarray(got), np.full((1, 1, 2, 1), v, dtype=np.int64)
        ):
            failures.append(f"conv2d-worst: mismatch at K={k}")
    return failures


class TestInt64Matmul(unittest.TestCase):
    def test_limb_matmul_exact_and_chunked(self):
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            failures = pool.apply(_run_checks)
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()

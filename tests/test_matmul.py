#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Bit-exactness tests for the limb-split float64 ring matmul, including K-chunking.

The checks run in a *spawned* child process: prix's multiprocess launcher forks, and
forking a process whose XLA runtime has already executed work can deadlock the
children. Keeping XLA out of the pytest process lets these tests run in the same
session as the multiprocess tests in test_prix.py.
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
    """Runs all matmul checks; returns a list of failure messages (empty on success)."""
    from unittest import mock

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np

    import prix.provider as provider

    rng = np.random.default_rng(0)
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    rand = lambda shape: rng.integers(lo, hi, size=shape, dtype=np.int64)
    failures = []

    def check(sa, sb, label):
        a, b = rand(sa), rand(sb)
        got = np.asarray(provider._int64_matmul(jnp.asarray(a), jnp.asarray(b)))
        if not np.array_equal(got, _ref_matmul(a, b)):
            failures.append(f"{label}: mismatch for shapes {sa} @ {sb}")

    # K <= 512 uses 3x22-bit limbs, K > 512 uses 4x16-bit limbs; full-range ring values.
    with mock.patch.object(provider, "_MATMUL_IMPL", "f64"):
        for k in (1, 128, 129, 512, 513, 1024):
            check((3, k), (k, 4), "exact")

    # Shrink the limits so small matrices exercise the chunking path. disable_jit makes the
    # patched module constants visible on every call (no stale traced constants).
    with (
        mock.patch.object(provider, "_MATMUL_IMPL", "f64"),
        mock.patch.object(provider, "_MATMUL_MAX_K_22", 4),
        mock.patch.object(provider, "_MATMUL_MAX_K_16", 16),
        jax.disable_jit(),
    ):
        for sa, sb in [
            ((3, 64), (64, 5)),  # 4 full 16-bit chunks
            ((3, 70), (70, 5)),  # remainder 6 -> 16-bit limbs
            ((3, 66), (66, 5)),  # remainder 2 -> 22-bit limbs
            ((2, 3, 40), (40, 5)),  # batched lhs
            ((2, 3, 40), (2, 40, 5)),  # batched lhs and rhs
            ((40,), (40, 5)),  # 1-D lhs
            ((3, 40), (40,)),  # 1-D rhs
        ]:
            check(sa, sb, "chunked")

        # Confirm the chunked path is really taken: K=70 -> chunks of 16,16,16,16,6.
        with mock.patch.object(
            provider, "_int64_matmul_exact", wraps=provider._int64_matmul_exact
        ) as spy:
            check((3, 70), (70, 5), "chunk-split")
            ks = [c.args[0].shape[-1] for c in spy.call_args_list]
            if ks != [16, 16, 16, 16, 6]:
                failures.append(
                    f"chunk-split: expected chunks [16,16,16,16,6], got {ks}"
                )

    # int8-limb path (default on TPU), forced on here so it runs on CPU too.
    with mock.patch.object(provider, "_MATMUL_IMPL", "int8"), jax.disable_jit():
        if not provider._use_int8_matmul():
            failures.append(
                "int8: _use_int8_matmul() is False with _MATMUL_IMPL='int8'"
            )
        for k in (1, 7, 128, 513):
            check((3, k), (k, 4), "int8")
        for sa, sb in [
            ((2, 3, 40), (40, 5)),
            ((2, 3, 40), (2, 40, 5)),
            ((40,), (40, 5)),
            ((3, 40), (40,)),
        ]:
            check(sa, sb, "int8-shapes")

        # Digit decomposition round-trips, including the all-(-128)-digits worst case.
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
            digits = provider._int8_digits(jnp.asarray(x))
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

        # Worst-case int32 accumulation at the real chunk limit: every digit is -128.
        k = provider._MATMUL_MAX_K_INT8
        worst = np.full((2, k), 0x7F7F7F7F7F7F7F80, dtype=np.int64)
        if any(
            int(np.asarray(d).min()) != -128 or int(np.asarray(d).max()) != -128
            for d in provider._int8_digits(jnp.asarray(worst[:, :1]))
        ):
            failures.append(
                "int8-worst: test constant does not have all digits -128"
            )
        got = np.asarray(
            provider._int64_matmul(
                jnp.asarray(worst), jnp.asarray(worst.T.copy())
            )
        )
        if not np.array_equal(got, _ref_matmul(worst, worst.T)):
            failures.append(f"int8-worst: mismatch at K={k}")

    with (
        mock.patch.object(provider, "_MATMUL_IMPL", "int8"),
        mock.patch.object(provider, "_MATMUL_MAX_K_INT8", 16),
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
            provider, "_int64_matmul_int8", wraps=provider._int64_matmul_int8
        ) as spy:
            check((3, 70), (70, 5), "int8-chunk-split")
            ks = [c.args[0].shape[-1] for c in spy.call_args_list]
            if ks != [16, 16, 16, 16, 6]:
                failures.append(
                    f"int8-chunk-split: expected chunks [16,16,16,16,6], got {ks}"
                )

    failures += _conv_checks(provider, rand)
    return failures


def _ref_conv2d(x, w, stride, padding, dilation, groups):
    """Direct-loop NCHW/OIHW conv with exact wrap-around mod 2^64 (Python ints)."""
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


def _conv_checks(provider, rand):
    """int8-digit ring convolutions vs. an exact Python-int reference (and the int64 conv)."""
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
            mock.patch.object(provider, "_MATMUL_IMPL", impl),
            jax.disable_jit(),
        ):
            for xs, ws, st, pd, dl, gr in cases:
                x, w = rand(xs), rand(ws)
                got = provider._eval_ring_op(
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
            got = provider._eval_ring_op(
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

    # Channel chunking, and grouped convs split into one ungrouped conv per group.
    with (
        mock.patch.object(provider, "_MATMUL_IMPL", "int8"),
        mock.patch.object(provider, "_MATMUL_MAX_K_INT8", 20),
        jax.disable_jit(),
    ):
        x, w = (
            rand((1, 7, 5, 5)),
            rand((3, 7, 2, 2)),
        )  # K = 28 -> chunks of 5 channels
        with mock.patch.object(
            provider, "_int64_conv_int8", wraps=provider._int64_conv_int8
        ) as spy:
            got = provider._eval_ring_op(
                "conv2d", jnp.asarray(x), jnp.asarray(w)
            )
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
            provider, "_int64_conv_int8", wraps=provider._int64_conv_int8
        ) as spy:
            got = provider._eval_ring_op(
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
        if calls != [(5, 2, 1), (1, 2, 1)] * 2:
            failures.append(
                f"conv2d-grouped-split: unexpected per-group calls {calls}"
            )

    # Worst-case int32 accumulation for the channel-concatenated conv at the real chunk limit.
    with mock.patch.object(provider, "_MATMUL_IMPL", "int8"), jax.disable_jit():
        k = provider._MATMUL_MAX_K_INT8
        x = np.full(
            (1, k, 2, 1), 0x7F7F7F7F7F7F7F80, dtype=np.int64
        )  # every digit is -128
        w = np.full((1, k, 1, 1), 0x7F7F7F7F7F7F7F80, dtype=np.int64)
        got = provider._eval_ring_op("conv2d", jnp.asarray(x), jnp.asarray(w))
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

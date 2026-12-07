#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Property tests for the ring kernels, with both parties in one process.

Each protocol step is a pure `jax.jit` kernel over shares, so a test splits a
value into two random additive shares, runs rank 0's and rank 1's kernels,
sums what the protocol opens, and checks the reconstructed result. No party
processes are spawned, so Hypothesis can try many inputs, including the edges
of each kernel's documented input range.
"""

from unittest import mock

import numpy as np
import pytest

try:
    from hypothesis import given
    from hypothesis import settings
    from hypothesis import strategies as st

    HAVE_HYPOTHESIS = True
except ImportError:
    HAVE_HYPOTHESIS = False

import prix  # noqa: F401  (enables jax_enable_x64)
from prix import circuit
from prix import protocols

MASK64 = (1 << 64) - 1


def _i64(v):
    """Python int (any size) -> two's complement int64 array."""
    v = np.asarray(v, dtype=object) & MASK64
    return np.asarray(
        [int(e) - (1 << 64) if e >> 63 else int(e) for e in v.ravel()],
        dtype=np.int64,
    ).reshape(v.shape)


def _share(v, rng):
    """Additive 2-out-of-2 shares of int64 values `v` over Z_2^64."""
    s0 = rng.integers(
        -(1 << 63), (1 << 63) - 1, size=np.shape(v), dtype=np.int64
    )
    return s0, _i64(np.asarray(v, dtype=object) - s0.astype(object))


def _open(a, b):
    return _i64(np.asarray(a, dtype=object) + np.asarray(b, dtype=object))


def _signed(v):
    return [int(e) for e in np.asarray(v, dtype=np.int64).ravel()]


def _xor_share(v, rng):
    v = np.asarray(v, dtype=np.int64)
    s0 = rng.integers(-(1 << 63), (1 << 63) - 1, size=v.shape, dtype=np.int64)
    return s0, s0 ^ v


if not HAVE_HYPOTHESIS:

    def test_properties_requires_hypothesis():
        """Skip cleanly when the optional `hypothesis` package is absent."""
        pytest.skip("hypothesis is not installed")


else:
    PROFILE = settings(max_examples=300, deadline=None, derandomize=True)

    # ------------------------------------------------------------------
    # Probabilistic truncation (TruncPr)
    # ------------------------------------------------------------------
    @st.composite
    def _prob_trunc_case(draw):
        ring_bits = draw(st.sampled_from([16, 32, 48, 62]))
        m = draw(st.integers(1, ring_bits - 2))
        lo, hi = -(1 << (ring_bits - 1)), (1 << (ring_bits - 1)) - 1
        edges = [lo, lo + 1, -1, 0, 1, hi - 1, hi, 1 << m, -(1 << m)]
        xs = draw(
            st.lists(
                st.one_of(st.sampled_from(edges), st.integers(lo, hi)),
                min_size=1,
                max_size=16,
            )
        )
        return ring_bits, m, xs, draw(st.integers(0, 2**32 - 1))

    @PROFILE
    @given(_prob_trunc_case())
    def test_prob_truncation_is_floor_plus_one_bit(case):
        """y = floor(x / 2^m) + {0, 1} for every x in [-2^(l-1), 2^(l-1))."""
        ring_bits, m, xs, seed = case
        rng = np.random.default_rng(seed)
        n = len(xs)
        x0, x1 = _share(xs, rng)
        r = rng.integers(0, 1 << (ring_bits - m), size=n, dtype=np.int64)
        rp = rng.integers(0, 1 << m, size=n, dtype=np.int64)
        b = rng.integers(0, 2, size=n, dtype=np.int64)
        (r0, r1), (p0, p1), (b0, b1) = (_share(v, rng) for v in (r, rp, b))
        c = _open(
            protocols._prob_trunc_pre_reveal(
                x0, r0, p0, b0, ring_bits, m, True
            ),
            protocols._prob_trunc_pre_reveal(
                x1, r1, p1, b1, ring_bits, m, False
            ),
        )
        y = _open(
            protocols._prob_trunc_post_reveal(c, r0, b0, ring_bits, m, True),
            protocols._prob_trunc_post_reveal(c, r1, b1, ring_bits, m, False),
        )
        for x, got in zip(xs, _signed(y), strict=True):
            assert got - (x >> m) in (0, 1), (ring_bits, m, x, got)

    # ------------------------------------------------------------------
    # One-hot LUT gather
    # ------------------------------------------------------------------
    @st.composite
    def _lut_case(draw):
        size = 1 << draw(st.integers(1, 10))
        k = draw(st.sampled_from([1, 1, 3]))  # K stacked tables
        n = draw(st.integers(1, 6))
        idx = draw(
            st.lists(st.integers(0, size - 1), min_size=n * k, max_size=n * k)
        )
        # z = idx - r is opened as any representative of its residue class.
        wrap = draw(
            st.lists(
                st.one_of(
                    st.sampled_from([0, -1, 1]),
                    st.integers(-(1 << 40), 1 << 40),
                ),
                min_size=n * k,
                max_size=n * k,
            )
        )
        return size, k, idx, wrap, draw(st.integers(0, 2**32 - 1))

    @PROFILE
    @given(_lut_case())
    def test_one_hot_lut_gather_returns_table_entry(case):
        """With one-hot shares of e_r and z = idx - r opened, gather-dot
        reconstructs lut[idx] (each of K stacked tables on its block)."""
        size, k, idx, wrap, seed = case
        rng = np.random.default_rng(seed)
        rows = len(idx)
        lut = rng.integers(-(1 << 40), 1 << 40, size=(k, size), dtype=np.int64)
        r = rng.integers(0, size, size=rows)
        one_hot = np.zeros((rows, size), dtype=np.int64)
        one_hot[np.arange(rows), r] = 1
        o0, o1 = _share(one_hot, rng)
        z = np.asarray(idx) - r + np.asarray(wrap, dtype=np.int64) * size
        tbl = lut[0] if k == 1 else lut
        got = _open(
            protocols._lut_gather_dot(o0, z, tbl),
            protocols._lut_gather_dot(o1, z, tbl),
        )
        block = np.repeat(np.arange(k), rows // k)
        want = lut[block, np.asarray(idx)]
        np.testing.assert_array_equal(got, want)

    # ------------------------------------------------------------------
    # Binary circuits: Beaver AND over XOR shares, single-bit B2A
    # ------------------------------------------------------------------
    _words = st.lists(
        st.one_of(
            st.sampled_from([0, -1, 1, -(1 << 63), (1 << 63) - 1]),
            st.integers(-(1 << 63), (1 << 63) - 1),
        ),
        min_size=1,
        max_size=16,
    )

    @PROFILE
    @given(_words, _words, st.integers(0, 2**32 - 1))
    def test_binary_and_of_xor_shares(xs, ys, seed):
        """Beaver AND on 64-bit XOR-shared words returns x & y bitwise."""
        n = min(len(xs), len(ys))
        x, y = np.asarray(xs[:n], np.int64), np.asarray(ys[:n], np.int64)
        rng = np.random.default_rng(seed)
        a = rng.integers(-(1 << 63), (1 << 63) - 1, size=n, dtype=np.int64)
        b = rng.integers(-(1 << 63), (1 << 63) - 1, size=n, dtype=np.int64)
        (x0, x1), (y0, y1) = _xor_share(x, rng), _xor_share(y, rng)
        (a0, a1), (b0, b1), (c0, c1) = (
            _xor_share(v, rng) for v in (a, b, a & b)
        )
        eps = (x0 ^ a0) ^ (x1 ^ a1)  # opened
        delta = (y0 ^ b0) ^ (y1 ^ b1)
        z0 = circuit._binary_and_combine(c0, eps, delta, a0, b0, True)
        z1 = circuit._binary_and_combine(c1, eps, delta, a1, b1, False)
        np.testing.assert_array_equal(np.asarray(z0) ^ np.asarray(z1), x & y)

    @PROFILE
    @given(
        st.lists(st.integers(0, 1), min_size=1, max_size=32),
        st.integers(0, 2**32 - 1),
    )
    def test_single_bit_b2a(bits, seed):
        """B2A with shared random bit r: x = r_A + z - 2 r_A z, z = x ^ r."""
        rng = np.random.default_rng(seed)
        x = np.asarray(bits, np.int64)
        r = rng.integers(0, 2, size=x.shape, dtype=np.int64)
        ra0, ra1 = _share(r, rng)
        z = x ^ r  # opened
        got = _open(
            circuit._b2a_combine(ra0, z, True),
            circuit._b2a_combine(ra1, z, False),
        )
        np.testing.assert_array_equal(got, x)


def test_lut_gather_dot_chunked_matches_unchunked():
    """Chunked `_lut_gather_dot` / `_bior_lut_gather_dot` match unchunked."""
    rng = np.random.default_rng(2026)
    size = 8
    rows_per_win = 17
    for k in (1, 3):
        rows = k * rows_per_win
        idx = rng.integers(0, size, size=rows)
        wrap = rng.integers(-10, 10, size=rows, dtype=np.int64)
        z = (idx - rng.integers(0, size, size=rows) + wrap * size).astype(
            np.int64
        )
        oh = np.zeros((rows, size), dtype=np.int64)
        oh[np.arange(rows), (idx - z) % size] = 1
        o0, o1 = _share(oh, rng)
        lut1 = rng.integers(-(1 << 30), 1 << 30, size=(k, size), dtype=np.int64)
        tbl1 = lut1[0] if k == 1 else lut1
        lut2 = rng.integers(
            -(1 << 30), 1 << 30, size=(k, 2, size), dtype=np.int64
        )
        tbl2 = lut2[0] if k == 1 else lut2

        protocols._lut_gather_dot_jit.clear_cache()
        protocols._bior_lut_gather_dot_jit.clear_cache()
        u0 = np.asarray(protocols._lut_gather_dot_jit(o0, z, tbl1))
        u1 = np.asarray(protocols._lut_gather_dot_jit(o1, z, tbl1))
        bu0 = tuple(
            np.asarray(a)
            for a in protocols._bior_lut_gather_dot_jit(o0, z, tbl2)
        )
        bu1 = tuple(
            np.asarray(a)
            for a in protocols._bior_lut_gather_dot_jit(o1, z, tbl2)
        )

        with mock.patch.object(protocols, "_LUT_DOT_CHUNK_ELEMS", 16):
            protocols._lut_gather_dot_jit.clear_cache()
            protocols._bior_lut_gather_dot_jit.clear_cache()
            try:
                c0 = np.asarray(protocols._lut_gather_dot_jit(o0, z, tbl1))
                c1 = np.asarray(protocols._lut_gather_dot_jit(o1, z, tbl1))
                bc0 = tuple(
                    np.asarray(a)
                    for a in protocols._bior_lut_gather_dot_jit(o0, z, tbl2)
                )
                bc1 = tuple(
                    np.asarray(a)
                    for a in protocols._bior_lut_gather_dot_jit(o1, z, tbl2)
                )
            finally:
                protocols._lut_gather_dot_jit.clear_cache()
                protocols._bior_lut_gather_dot_jit.clear_cache()

        # Public wrappers (including C/OpenMP CPU dispatch when available).
        d0 = np.asarray(protocols._lut_gather_dot(o0, z, tbl1))
        d1 = np.asarray(protocols._lut_gather_dot(o1, z, tbl1))
        bd0 = tuple(
            np.asarray(a) for a in protocols._bior_lut_gather_dot(o0, z, tbl2)
        )
        bd1 = tuple(
            np.asarray(a) for a in protocols._bior_lut_gather_dot(o1, z, tbl2)
        )

        np.testing.assert_array_equal(c0, u0)
        np.testing.assert_array_equal(c1, u1)
        np.testing.assert_array_equal(d0, u0)
        np.testing.assert_array_equal(d1, u1)
        block = np.repeat(np.arange(k), rows_per_win)
        np.testing.assert_array_equal(_open(c0, c1), lut1[block, idx])
        for m in range(2):
            np.testing.assert_array_equal(bc0[m], bu0[m])
            np.testing.assert_array_equal(bc1[m], bu1[m])
            np.testing.assert_array_equal(bd0[m], bu0[m])
            np.testing.assert_array_equal(bd1[m], bu1[m])
            np.testing.assert_array_equal(
                _open(bc0[m], bc1[m]), lut2[block, m, idx]
            )


def test_generate_kbit_jit_chunked_matches_unchunked():
    """Chunked `_generate_kbit_jit` matches unchunked output and `stream_np`."""
    from prix import random as prand

    seed = np.array([123456789, 987654321], dtype=np.uint64)
    offset = np.uint64((1 << 33) + 7)
    for prg in ("chacha12", "siphash24"):
        for shape in ((61,), (5, 13)):
            for bitlength in (None, 19):
                prand._generate_kbit_jit.clear_cache()
                whole = np.asarray(
                    prand._generate_kbit_jit(
                        offset, seed, shape, bitlength, prg=prg
                    )
                )
                with mock.patch.object(prand, "_PRG_CHUNK_U64", 17):
                    prand._generate_kbit_jit.clear_cache()
                    try:
                        chunked = np.asarray(
                            prand._generate_kbit_jit(
                                offset, seed, shape, bitlength, prg=prg
                            )
                        )
                    finally:
                        prand._generate_kbit_jit.clear_cache()
                np.testing.assert_array_equal(chunked, whole)
                ref = prand.stream_np(prg, seed, int(offset), shape).view(
                    np.int64
                )
                if bitlength is not None:
                    ref = ref & np.int64((1 << bitlength) - 1)
                np.testing.assert_array_equal(chunked, ref)

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CSPRNG sampling and vectorized RNS negacyclic NTT for PriX HE."""

import hashlib
import os
from typing import Any

import numpy as np

CBD_ETA = (
    21  # centered binomial parameter: sigma = sqrt(eta / 2) = 3.24, |e| <= 21
)
_MASK21 = np.uint64((1 << CBD_ETA) - 1)


class RandomSource:
    """CSPRNG byte source.

    Uses `os.urandom` unless an explicit insecure test seed is given. With
    `insecure_test_seed`, bytes come from SHAKE-256(seed || label || counter);
    this is deterministic and must only be used in tests.
    """

    def __init__(self, insecure_test_seed: Any | None = None, label: str = ""):
        self._seed = None
        self._ctr = 0
        if insecure_test_seed is not None:
            self._seed = hashlib.sha256(
                repr(insecure_test_seed).encode() + b"|" + label.encode()
            ).digest()

    def bytes(self, n: int) -> bytes:
        """Returns `n` random bytes."""
        if self._seed is None:
            return os.urandom(n)
        self._ctr += 1
        return hashlib.shake_256(
            self._seed + self._ctr.to_bytes(8, "little")
        ).digest(n)

    def u64(self, shape) -> np.ndarray:
        """Samples uniform uint64 values of the given shape."""
        n = int(np.prod(shape)) if len(tuple(shape)) else 1
        return (
            np.frombuffer(self.bytes(8 * n), dtype=np.uint64)
            .reshape(shape)
            .copy()
        )

    def uniform_bits(self, shape, bits: int) -> np.ndarray:
        """Uniform integers in [0, 2^bits) (bits <= 64) as uint64."""
        r = self.u64(shape)
        if bits < 64:
            r &= np.uint64((1 << bits) - 1)
        return r

    def ternary(self, shape) -> np.ndarray:
        """Uniform in {-1, 0, 1} (bias <= 2^-62)."""
        return (self.u64(shape) % np.uint64(3)).astype(np.int64) - 1

    def cbd(self, shape) -> np.ndarray:
        """Centered binomial CBD(eta=21) noise."""
        r = self.u64(shape)
        a = np.bitwise_count(r & _MASK21).astype(np.int64)
        b = np.bitwise_count((r >> np.uint64(CBD_ETA)) & _MASK21).astype(
            np.int64
        )
        return a - b


def _uniform_rns_from_bytes(
    buf: bytes, shape, primes: np.ndarray
) -> np.ndarray:
    """Uniform residues mod each prime from 128 random bits (bias <= 2^-97).

    `shape` ends with (L, N); limb l is reduced mod primes[l].
    """
    w = np.frombuffer(buf, dtype=np.uint64).reshape(tuple(shape) + (2,))
    q = primes.astype(np.uint64).reshape(-1, 1)
    hi = (w[..., 0] % q).astype(np.int64)
    lo = (w[..., 1] % q).astype(np.int64)
    c = np.array([pow(2, 64, int(p)) for p in primes], dtype=np.int64).reshape(
        -1, 1
    )
    qi = primes.astype(np.int64).reshape(-1, 1)
    return (hi * c % qi + lo) % qi


def expand_uniform_rns(seed: bytes, shape, primes: np.ndarray) -> np.ndarray:
    """Expands a 32-byte seed into uniform RNS polynomials via SHAKE-256."""
    n = int(np.prod(shape))
    return _uniform_rns_from_bytes(
        hashlib.shake_256(b"prix-he-a|" + seed).digest(16 * n), shape, primes
    )


# -----------------------------------------------------------------------------
# Number theory and NTT
# -----------------------------------------------------------------------------


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (
        2,
        3,
        5,
        7,
        11,
        13,
        17,
        19,
        23,
        29,
        31,
        37,
    ):  # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


_PRIME_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}


def find_ntt_primes(N: int, count: int, bits: int = 31) -> tuple[int, ...]:
    """Returns `count` largest primes p < 2^bits with p = 1 (mod 2N)."""
    key = (N, count, bits)
    if key not in _PRIME_CACHE:
        if bits > 31:
            raise ValueError(
                "primes must be < 2^31 so that products fit in int64"
            )
        step = 2 * N
        p = ((1 << bits) - 1) // step * step + 1
        out = []
        while len(out) < count:
            if p <= step:
                raise ValueError(
                    f"not enough NTT primes below 2^{bits} for N={N}"
                )
            if p < (1 << bits) and _is_prime(p):
                out.append(p)
            p -= step
        _PRIME_CACHE[key] = tuple(out)
    return _PRIME_CACHE[key]


def _primitive_2n_root(N: int, p: int) -> int:
    for g in range(2, 10_000):
        psi = pow(g, (p - 1) // (2 * N), p)
        if pow(psi, N, p) == p - 1:
            return psi
    raise ValueError(f"no primitive 2N-th root of unity mod {p}")


def _bitrev(N: int) -> np.ndarray:
    bits = N.bit_length() - 1
    r = np.zeros(N, dtype=np.int64)
    for i in range(N):
        r[i] = int(format(i, f"0{bits}b")[::-1], 2) if bits else 0
    return r


class RNSNTT:
    """Vectorized negacyclic NTT over primes q_l < 2^31 (int64 arithmetic).

    Operates on arrays of shape (..., L, N). Forward output is in bit-reversed
    order, which is irrelevant because all NTT-domain operations are pointwise.
    """

    def __init__(self, N: int, primes):
        if N & (N - 1):
            raise ValueError("N must be a power of two")
        self.N = N
        self.primes = np.asarray(primes, dtype=np.int64)
        L = len(self.primes)
        br = _bitrev(N)
        self.psi_br = np.zeros((L, N), dtype=np.int64)
        self.psi_inv_br = np.zeros((L, N), dtype=np.int64)
        self.n_inv = np.zeros((L, 1), dtype=np.int64)
        for limb, p in enumerate(self.primes.tolist()):
            if not (0 < p < (1 << 31)):
                raise ValueError(
                    f"RNS NTT prime {p} must be in (0, 2^31) for int64 Shoup"
                )
            if (p - 1) % (2 * N):
                raise ValueError(f"prime {p} is not NTT-friendly for N={N}")
            psi = _primitive_2n_root(N, p)
            psi_inv = pow(psi, -1, p)
            pw = np.array(
                [pow(psi, int(e), p) for e in range(N)], dtype=np.int64
            )
            pwi = np.array(
                [pow(psi_inv, int(e), p) for e in range(N)], dtype=np.int64
            )
            self.psi_br[limb] = pw[br]
            self.psi_inv_br[limb] = pwi[br]
            self.n_inv[limb, 0] = pow(N, -1, p)
        self._q3 = self.primes.reshape(L, 1, 1)
        q2 = self.primes.reshape(L, 1)
        self.psi_shoup = (self.psi_br << 32) // q2
        self.psi_inv_shoup = (self.psi_inv_br << 32) // q2
        self.n_inv_shoup = (self.n_inv << 32) // q2

    # -- JAX (XLA) path: jitted once per (L, N) for a fixed polynomial chunk --
    JAX_CHUNK = 16
    JAX_CHUNK_ACCEL = 256
    JAX_MIN_BATCH = 2

    def _jax_fns(self):
        fns = getattr(self, "_jax_cache", None)
        if fns is not None:
            return fns
        fns = (None, None)
        try:
            import jax
            import jax.numpy as jnp

            if jax.config.jax_enable_x64:
                psi = jnp.asarray(self.psi_br)
                psi_shoup = jnp.asarray(self.psi_shoup)
                psi_inv = jnp.asarray(self.psi_inv_br)
                psi_inv_shoup = jnp.asarray(self.psi_inv_shoup)
                q3 = jnp.asarray(self._q3)
                q2 = jnp.asarray(self.primes.reshape(-1, 1))
                n_inv = jnp.asarray(self.n_inv)
                n_inv_shoup = jnp.asarray(self.n_inv_shoup)
                N = self.N

                def _shoup_mul(x, w, ws, q):
                    quot = (x * ws) >> 32
                    rem = x * w - quot * q
                    return jnp.where(rem >= q, rem - q, rem)

                @jax.jit
                def fwd(a):
                    B, L = a.shape[0], a.shape[1]
                    t, m = N, 1
                    while m < N:
                        t >>= 1
                        A = a.reshape(B, L, m, 2, t)
                        U = A[..., 0, :]
                        V = _shoup_mul(
                            A[..., 1, :],
                            psi[:, m : 2 * m, None],
                            psi_shoup[:, m : 2 * m, None],
                            q3,
                        )
                        s = U + V
                        d = U - V
                        a = jnp.stack(
                            [
                                jnp.where(s >= q3, s - q3, s),
                                jnp.where(d < 0, d + q3, d),
                            ],
                            axis=-2,
                        ).reshape(B, L, N)
                        m <<= 1
                    return a

                @jax.jit
                def inv(a):
                    B, L = a.shape[0], a.shape[1]
                    t, m = 1, N
                    while m > 1:
                        h = m >> 1
                        A = a.reshape(B, L, h, 2, t)
                        U = A[..., 0, :]
                        V = A[..., 1, :]
                        s = U + V
                        d = U - V
                        u_out = jnp.where(s >= q3, s - q3, s)
                        d_mod = jnp.where(d < 0, d + q3, d)
                        D = _shoup_mul(
                            d_mod,
                            psi_inv[:, h : 2 * h, None],
                            psi_inv_shoup[:, h : 2 * h, None],
                            q3,
                        )
                        a = jnp.stack([u_out, D], axis=-2).reshape(B, L, N)
                        t <<= 1
                        m = h
                    return _shoup_mul(a, n_inv, n_inv_shoup, q2)

                fns = (fwd, inv)
        except Exception:  # pragma: no cover - JAX unavailable / misconfigured
            fns = (None, None)
        self._jax_cache = fns
        return fns

    def _run_jax(self, fn, a: np.ndarray) -> np.ndarray:
        import jax

        lead = a.shape[:-2]
        L, N = a.shape[-2:]
        flat = np.ascontiguousarray(a, dtype=np.int64).reshape(-1, L, N)
        B = flat.shape[0]
        is_accel = jax.default_backend() != "cpu"
        C = self.JAX_CHUNK_ACCEL if is_accel else self.JAX_CHUNK
        out = np.empty_like(flat)
        for s0 in range(0, B, C):
            blk = flat[s0 : s0 + C]
            nb = blk.shape[0]
            if nb <= 4:
                pad_to = 4
            elif is_accel and nb <= 16:
                pad_to = 16
            elif is_accel and nb <= 64:
                pad_to = 64
            else:
                pad_to = C
            if nb < pad_to:
                blk = np.concatenate(
                    [blk, np.zeros((pad_to - nb, L, N), dtype=np.int64)]
                )
            out[s0 : s0 + nb] = np.asarray(fn(blk))[:nb]
        return out.reshape(lead + (L, N))

    def _batch(self, a) -> int:
        return int(np.prod(np.shape(a)[:-2])) if np.ndim(a) > 2 else 1

    def forward(self, a: np.ndarray) -> np.ndarray:
        """Computes the forward negacyclic NTT."""
        fwd = self._jax_fns()[0]
        if fwd is not None and self._batch(a) >= self.JAX_MIN_BATCH:
            return self._run_jax(fwd, np.asarray(a))
        return self._forward_np(a)

    def inverse(self, a: np.ndarray) -> np.ndarray:
        """Computes the inverse negacyclic NTT."""
        inv = self._jax_fns()[1]
        if inv is not None and self._batch(a) >= self.JAX_MIN_BATCH:
            return self._run_jax(inv, np.asarray(a))
        return self._inverse_np(a)

    def _forward_np(self, a: np.ndarray) -> np.ndarray:
        a = np.array(a, dtype=np.int64, copy=True)
        lead = a.shape[:-2]
        L, N = a.shape[-2:]
        q = self._q3
        t, m = N, 1
        while m < N:
            t >>= 1
            A = a.reshape(lead + (L, m, 2, t))
            S = self.psi_br[:, m : 2 * m, None]
            U = A[..., 0, :]
            V = (A[..., 1, :] * S) % q
            s = U + V
            d = U - V
            A[..., 0, :] = np.where(s >= q, s - q, s)
            A[..., 1, :] = np.where(d < 0, d + q, d)
            m <<= 1
        return a

    def _inverse_np(self, a: np.ndarray) -> np.ndarray:
        a = np.array(a, dtype=np.int64, copy=True)
        lead = a.shape[:-2]
        L, N = a.shape[-2:]
        q = self._q3
        t, m = 1, N
        while m > 1:
            h = m >> 1
            A = a.reshape(lead + (L, h, 2, t))
            S = self.psi_inv_br[:, h : 2 * h, None]
            U = A[..., 0, :].copy()
            V = A[..., 1, :]
            s = U + V
            d = U - V
            A[..., 0, :] = np.where(s >= q, s - q, s)
            A[..., 1, :] = (np.where(d < 0, d + q, d) * S) % q
            t <<= 1
            m = h
        return (a * self.n_inv) % self.primes.reshape(L, 1)

    def mul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Pointwise product of NTT-domain arrays (broadcasting)."""
        return (A * B) % self.primes.reshape(-1, 1)

    def to_rns(self, a: np.ndarray) -> np.ndarray:
        """Signed small integers (..., N) -> residues (..., L, N)."""
        a = np.asarray(a, dtype=np.int64)
        return a[..., None, :] % self.primes.reshape(-1, 1)


_NTT_CACHE: dict[tuple[int, tuple[int, ...]], RNSNTT] = {}


def get_rns_ntt(N: int, primes) -> RNSNTT:
    """Returns a cached RNSNTT instance for (N, primes)."""
    key = (N, tuple(int(p) for p in primes))
    if key not in _NTT_CACHE:
        _NTT_CACHE[key] = RNSNTT(N, key[1])
    return _NTT_CACHE[key]


class NegacyclicNTT:
    """Negacyclic NTT modulo (X^N + 1) and a single prime q < 2^31."""

    def __init__(self, N: int, q: int):
        if q >= (1 << 31):
            raise ValueError(
                "NegacyclicNTT supports primes q < 2^31 (int64 products)"
            )
        self.N = N
        self.q = q
        self._ntt = get_rns_ntt(N, (q,))

    def forward(self, a: np.ndarray) -> np.ndarray:
        """Computes the forward negacyclic NTT."""
        a = np.asarray(a, dtype=np.int64) % self.q
        return self._ntt.forward(a[..., None, :])[..., 0, :]

    def inverse(self, A: np.ndarray) -> np.ndarray:
        """Computes the inverse negacyclic NTT."""
        A = np.asarray(A, dtype=np.int64)
        return self._ntt.inverse(A[..., None, :])[..., 0, :]

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Multiplies two polynomials in Z_q[X] / (X^N + 1)."""
        return self.inverse((self.forward(a) * self.forward(b)) % self.q)


def poly_mul_mod_ring(
    a: np.ndarray, b: np.ndarray, q: int, N: int
) -> np.ndarray:
    """Reference schoolbook product in Z_q[X] / (X^N + 1) using big ints."""
    full = np.convolve(np.asarray(a, dtype=object), np.asarray(b, dtype=object))
    res = np.zeros(N, dtype=object)
    res[: min(N, len(full))] = full[:N]
    if len(full) > N:
        res[: len(full) - N] = res[: len(full) - N] - full[N:]
    return np.asarray(res % q, dtype=np.int64) if q < (1 << 62) else res % q

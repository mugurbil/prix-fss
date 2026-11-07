#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""RNS-BFV homomorphic encryption and the hybrid HE-MPC linear layer of PriX.

Protocol (Cheetah-style, Huang et al., USENIX Security 2022)
-----------------------------------------------------------
Client = rank 0 (holds the RLWE secret key), server = rank 1 (the only party
that holds the plaintext weights). The input `x` is additively shared over
Z_{2^64}: x = x_0 + x_1.

1. Share conversion Z_{2^64} -> Z_t. The plaintext modulus is a power of two,
   t = 2^l, so t | 2^64 and each party reduces its own share locally:
   x_b mod t. This is exact and needs no interaction (and, unlike the previous
   `u_0` exchange, reveals nothing).
2. The client encrypts x_0 mod t under its secret key with coefficient encoding
   (Cheetah packing) and sends ALL row blocks in one message (plus its public
   key on the first call of a session).
3. The server multiplies by its plaintext weight polynomials in the NTT domain,
   adds a plaintext polynomial U whose N coefficients are ALL fresh uniform
   values in Z_t, re-randomizes with a fresh public-key encryption of zero
   (so c1 is no longer c1_in * w), and adds flooding noise to every
   coefficient. It keeps the share r = x_1 W - U_target (mod t).
4. The client decrypts and keeps a = x_0 W + U_target (mod t). Every other
   decrypted coefficient is a cross term plus an independent uniform value,
   i.e. uniform. a + r = x W (mod t).
5. Lift Z_t -> Z_{2^64}: with B = t/2 and A = a + B mod t,
   S = A + r = (y + B) + t * w with w in {0, 1} (needs |y| < t/2). One secure
   comparison D = S - t < 0 (prix `_ltz`, DCF in FSS mode) gives w;
   y = D + t * [D < 0] - B, all local afterwards. The result is then truncated
   by the weight precision with the configured truncation protocol.

Rounds: one HE round trip for all rows of the layer + one comparison +
truncation.

Encoding: messages are encoded as round(q * m / t) (not floor(q / t) * m).
With this encoding, plaintext-ciphertext multiplication does NOT produce the
(q mod t) * floor(m * w / t) term, which for a uniform client share m would be
~ t * ||w||_1 and would dominate the noise.

Security parameters (HomomorphicEncryption.org standard, 128-bit classical)
---------------------------------------------------------------------------
N = 8192, q = product of `num_primes` (default 6) NTT primes just below 2^31
(log2 q ~ 186 <= 218, the HE-standard bound for N = 8192). Secret: uniform
ternary. Errors: centered binomial with eta = 21 (sigma = 3.24, as Microsoft
SEAL's default noise sampler, |e| <= 21). All keys, noise, masks and flooding
come from the OS CSPRNG (`os.urandom`); a deterministic SHAKE-256 stream is used
only when a party is explicitly constructed with `insecure_test_seed` (tests
only), and the two parties never share a seed (each stream is domain-separated
by role).

Noise budget (per output coefficient; all bounds are worst case over public
quantities)
---------------------------------------------------------------------------
Let B_e = 21 (CBD bound), N the ring degree, d_c x m_c the packing block,
n_kc = ceil(d / d_c) the number of input chunks and 2^wb > max |W_int| a PUBLIC
weight bound.

  * fresh symmetric encryption of x_0: e + eps, |e| <= B_e, |eps| <= 1/2
  * after the plaintext products, summed over chunks:
        B_mul = (B_e + 1/2) * sum_k ||w_k||_1
              <= (B_e + 1/2) * n_kc * d_c * m_c * (2^wb - 1)
  * public-key re-randomization (u ternary, e1, e2 CBD): -e_pk*u + e1 + e2*s
        B_rr  = B_e * N + B_e * N + B_e
  * rounding of the added mask round(q U / t): 1/2
  B = B_mul + B_rr + 1/2 (the "max honest noise"; it depends on W, so it must
  be hidden).

Flooding: every coefficient of c0 gets an independent uniform value in [-F, F)
with F = 2^(ceil(log2 B) + flood_bits). Per coefficient the statistical distance
between the flooded noise and a distribution independent of W is
<= B / F <= 2^-flood_bits; with the default flood_bits = 80, the total over up
to 2^40 revealed coefficients stays <= 2^-40.

Decryption correctness needs |noise| < q / (2t); we require
        log2(B + F) <= log2(q) - l - 2      (one extra bit of slack).
Example (defaults, d = 768, m = 3072, n = 128, wb = 20, l = 45): B < 2^41,
F = 2^121, l + 1 + 122 + 1 = 169 <= log2 q ~ 186. `plan_matmul` only picks
packings that satisfy the budget and `BFVParams` rejects parameter sets that
violate the HE standard unless `allow_insecure_toy=True`.

Simulation argument: the client's view of a reply is (c1', c0') with
c1' = c1 * w + p1 * u + e2 and c0' + c1' s = (q/t) * mu + noise, mu uniform
except the target coefficients which equal a uniform share; noise is within
2^-flood_bits of the flooding distribution (hybrid 1), after which u and e2
appear only in c1', which is then pseudo-random by decision-RLWE with secret u
(hybrid 2). Hence the reply is simulatable from the client's output.
"""

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Any
import warnings
import weakref

import numpy as np

# -----------------------------------------------------------------------------
# Randomness
# -----------------------------------------------------------------------------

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

    @property
    def is_test(self) -> bool:
        """Returns True if using a deterministic test seed."""
        return self._seed is not None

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
        lead = a.shape[:-2]
        L, N = a.shape[-2:]
        flat = np.ascontiguousarray(a, dtype=np.int64).reshape(-1, L, N)
        B = flat.shape[0]
        C = self.JAX_CHUNK
        out = np.empty_like(flat)
        for s0 in range(0, B, C):
            blk = flat[s0 : s0 + C]
            nb = blk.shape[0]
            pad_to = 4 if nb <= 4 else C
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


# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------

# HomomorphicEncryption.org security standard (2018), 128-bit classical
# security, ternary secret, sigma = 3.2: maximum log2(q) per ring degree.
HE_STANDARD_MAX_LOGQ_128 = {
    1024: 27,
    2048: 54,
    4096: 109,
    8192: 218,
    16384: 438,
    32768: 881,
}


@dataclass(frozen=True)
class BFVParams:
    """RNS-BFV parameters.

    Attributes:
        poly_degree: ring degree N (power of two). 8192 by default.
        num_primes: number of ~31-bit NTT primes in q
            (log2 q ~ 31 * num_primes).
        plain_bits: l, the plaintext modulus is t = 2^l (coefficient encoding).
            Must satisfy |x W| < 2^(l-1) at scale 2^(f_x + f_w).
        flood_bits: statistical circuit-privacy parameter of the flooding
            noise (per coefficient).
        allow_insecure_toy: permit parameters below 128-bit security
            (unit tests only).
    """

    poly_degree: int = 8192
    num_primes: int = 6
    plain_bits: int = 45
    flood_bits: int = 80
    allow_insecure_toy: bool = False

    def __post_init__(self):
        N = self.poly_degree
        if N < 2 or N & (N - 1):
            raise ValueError("poly_degree must be a power of two")
        if not 2 <= self.plain_bits <= 62:
            raise ValueError("plain_bits must be in [2, 62]")
        max_logq = HE_STANDARD_MAX_LOGQ_128.get(N, 0)
        if not self.allow_insecure_toy and self.log_q > max_logq:
            raise ValueError(
                f"BFV parameters N={N}, log2(q)={self.log_q:.1f} exceed the "
                f"HE-standard bound ({max_logq}) for 128-bit security; use "
                "N >= 8192 or set allow_insecure_toy=True (tests only)."
            )
        if not self.allow_insecure_toy and self.flood_bits < 40:
            raise ValueError(
                "flood_bits must be >= 40 for statistical circuit privacy"
            )

    @property
    def primes(self) -> tuple[int, ...]:
        """Returns the RNS NTT primes."""
        return find_ntt_primes(self.poly_degree, self.num_primes)

    @property
    def coeff_modulus(self) -> int:
        """Returns the product of the RNS primes."""
        return math.prod(self.primes)

    @property
    def log_q(self) -> float:
        """Returns log2 of the coefficient modulus."""
        return math.log2(self.coeff_modulus)

    @property
    def plain_modulus(self) -> int:
        """Returns the plaintext modulus t = 2^plain_bits."""
        return 1 << self.plain_bits

    @property
    def is_secure(self) -> bool:
        """Returns True if parameters meet 128-bit HE-standard bounds."""
        return (
            self.log_q <= HE_STANDARD_MAX_LOGQ_128.get(self.poly_degree, 0)
            and self.flood_bits >= 40
        )


# -----------------------------------------------------------------------------
# Core BFV context
# -----------------------------------------------------------------------------


class BFVCiphertext:
    """A batch of RNS-BFV ciphertexts of shape (..., L, N)."""

    def __init__(self, c0: np.ndarray, c1: np.ndarray, params: BFVParams):
        self.c0 = np.asarray(c0, dtype=np.int64)
        self.c1 = np.asarray(c1, dtype=np.int64)
        self.params = params

    def to_wire(self) -> tuple[np.ndarray, np.ndarray]:
        """Serializes ciphertext components to uint32 arrays."""
        return self.c0.astype(np.uint32), self.c1.astype(np.uint32)

    @classmethod
    def from_wire(cls, data, params: BFVParams) -> "BFVCiphertext":
        """Deserializes a ciphertext from wire arrays."""
        return cls(
            np.asarray(data[0], dtype=np.int64),
            np.asarray(data[1], dtype=np.int64),
            params,
        )


class BFVContext:
    """Encoding, key generation, encryption and decryption for RNS-BFV."""

    def __init__(
        self, params: BFVParams | None = None, rng: RandomSource | None = None
    ):
        self.params = params or BFVParams()
        self.rng = rng or RandomSource()
        p = self.params
        self.N = p.poly_degree
        self.t = p.plain_modulus
        self.primes = np.array(p.primes, dtype=np.int64)
        self.L = len(self.primes)
        self.ntt = get_rns_ntt(self.N, p.primes)
        self._s_ntt_cache = (
            None  # (s, NTT(s)): the client's key is reused every call
        )
        q = p.coeff_modulus
        self.q = q
        self._q_col = self.primes.reshape(-1, 1)
        # encoding: round(q m / t) = -rho * t^{-1} (mod q_l),
        # where rho = centered((q mod t) m mod t)
        self._q_mod_t = np.uint64(q % self.t)
        self._t_inv = np.array(
            [pow(self.t, -1, int(pi)) for pi in p.primes], dtype=np.int64
        ).reshape(-1, 1)
        # decoding: t * phase / q = sum_l y_l * t / q_l (mod t),
        # where y_l = phase_l * (q/q_l)^{-1}
        self._qhat_inv = np.array(
            [pow(q // int(pi), -1, int(pi)) for pi in p.primes], dtype=np.int64
        ).reshape(-1, 1)
        self._dec_a = np.array(
            [self.t // int(pi) for pi in p.primes], dtype=np.uint64
        ).reshape(-1, 1)
        self._dec_b = np.array(
            [self.t % int(pi) for pi in p.primes], dtype=np.int64
        ).reshape(-1, 1)

    # -- encoding -------------------------------------------------------------
    def scale_message(self, m: np.ndarray) -> np.ndarray:
        """Encodes m: (..., N) as round(q * m / t) mod q in RNS form."""
        tmask = np.uint64(self.t - 1)
        mu = np.asarray(m).astype(np.int64).astype(np.uint64) & tmask
        rho = (mu * self._q_mod_t) & tmask
        rho = rho.astype(np.int64)
        rho = np.where(rho >= self.t // 2, rho - self.t, rho)
        neg = (-rho)[..., None, :] % self._q_col
        return (neg * self._t_inv) % self._q_col

    def decode_phase(self, phase: np.ndarray) -> np.ndarray:
        """Decodes RNS phases (..., L, N) to round(t * phase / q) mod t."""
        y = (phase * self._qhat_inv) % self._q_col
        yb = y * self._dec_b  # < 2^62
        integer = (
            y.astype(np.uint64) * self._dec_a
            + (yb // self._q_col).astype(np.uint64)
        ).sum(axis=-2, dtype=np.uint64)
        frac = (
            (yb % self._q_col).astype(np.float64)
            / self._q_col.astype(np.float64)
        ).sum(axis=-2)
        res = integer + np.floor(frac + 0.5).astype(np.uint64)
        return (res & np.uint64(self.t - 1)).astype(np.int64)

    # -- sampling -------------------------------------------------------------
    def sample_uniform(self, lead_shape) -> np.ndarray:
        """Samples uniform RNS polynomials of shape lead_shape + (L, N)."""
        shape = tuple(lead_shape) + (self.L, self.N)
        return _uniform_rns_from_bytes(
            self.rng.bytes(16 * int(np.prod(shape))), shape, self.primes
        )

    def sample_flood(self, lead_shape, log_bound: int) -> np.ndarray:
        """Samples uniform integers in [-2^log_bound, 2^log_bound) in RNS."""
        total_bits = log_bound + 1
        words = (total_bits + 63) // 64
        shape = tuple(lead_shape) + (self.N,)
        acc = np.zeros(tuple(lead_shape) + (self.L, self.N), dtype=np.int64)
        q = self._q_col
        qu = self.primes.astype(np.uint64).reshape(-1, 1)
        for k in range(words):
            bits = min(64, total_bits - 64 * k)
            w = self.rng.uniform_bits(shape, bits)
            wr = (w[..., None, :] % qu).astype(np.int64)
            c = np.array(
                [pow(2, 64 * k, int(p)) for p in self.primes], dtype=np.int64
            ).reshape(-1, 1)
            acc = (acc + wr * c % q) % q
        off = np.array(
            [pow(2, log_bound, int(p)) for p in self.primes], dtype=np.int64
        ).reshape(-1, 1)
        return (acc - off) % q

    def _s_ntt(self, s: np.ndarray) -> np.ndarray:
        c = self._s_ntt_cache
        if c is not None and c[0] is s:
            return c[1]
        s_ntt = self.ntt.forward(self.ntt.to_rns(s))
        self._s_ntt_cache = (s, s_ntt)
        return s_ntt

    # -- keys and encryption --------------------------------------------------
    def keygen(self) -> tuple[np.ndarray, tuple[np.ndarray, bytes]]:
        """Returns (s, (p0, a_seed)) with p0 = -(a s + e)."""
        s = self.rng.ternary((self.N,))
        a_seed = self.rng.bytes(32)
        a = expand_uniform_rns(a_seed, (self.L, self.N), self.primes)
        e = self.rng.cbd((self.N,))
        s_ntt = self.ntt.forward(self.ntt.to_rns(s))
        as_ = self.ntt.inverse(self.ntt.mul(self.ntt.forward(a), s_ntt))
        p0 = (-(as_ + self.ntt.to_rns(e))) % self._q_col
        return s, (p0, a_seed)

    def encrypt_symmetric(
        self, m: np.ndarray, s: np.ndarray
    ) -> tuple[np.ndarray, bytes]:
        """Secret-key encryption of m (..., N) with seeded c1."""
        m = np.asarray(m)
        lead = m.shape[:-1]
        seed = self.rng.bytes(32)
        c1 = expand_uniform_rns(seed, lead + (self.L, self.N), self.primes)
        s_ntt = self._s_ntt(s)
        c1s = self.ntt.inverse(self.ntt.mul(self.ntt.forward(c1), s_ntt))
        e = self.ntt.to_rns(self.rng.cbd(lead + (self.N,)))
        c0 = (-c1s + e + self.scale_message(m)) % self._q_col
        return c0, seed

    def encrypt_public(self, m: np.ndarray, pk) -> BFVCiphertext:
        """Public-key encryption (used in tests)."""
        p0, a_seed = pk
        m = np.asarray(m)
        lead = m.shape[:-1]
        a = expand_uniform_rns(a_seed, (self.L, self.N), self.primes)
        u = self.ntt.forward(
            self.ntt.to_rns(self.rng.ternary(lead + (self.N,)))
        )
        c0 = self.ntt.inverse(self.ntt.mul(u, self.ntt.forward(p0)))
        c1 = self.ntt.inverse(self.ntt.mul(u, self.ntt.forward(a)))
        c0 = (
            c0
            + self.ntt.to_rns(self.rng.cbd(lead + (self.N,)))
            + self.scale_message(m)
        ) % self._q_col
        c1 = (
            c1 + self.ntt.to_rns(self.rng.cbd(lead + (self.N,)))
        ) % self._q_col
        return BFVCiphertext(c0, c1, self.params)

    def phase(
        self, c0: np.ndarray, c1: np.ndarray, s: np.ndarray
    ) -> np.ndarray:
        """Computes the decryption phase c0 + c1 * s mod q."""
        s_ntt = self._s_ntt(s)
        return (
            c0 + self.ntt.inverse(self.ntt.mul(self.ntt.forward(c1), s_ntt))
        ) % self._q_col

    def decrypt(self, ct: BFVCiphertext, s: np.ndarray) -> np.ndarray:
        """Decrypts to plaintext polynomials in [0, t) over the batch."""
        return self.decode_phase(self.phase(ct.c0, ct.c1, s))


# -----------------------------------------------------------------------------
# Matmul packing plan and noise budget
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class MatmulPlan:
    """Cheetah packing of an (n x d) @ (d x m) product into ring degree N.

    Input poly (row block rb, input chunk kc):
        sum_{r<n_r, i<d_c} x[r, i] X^(r*d_c*m_c + i)
    Weight poly (kc, column block jb):
        sum_{j<m_c, i<d_c} W[i, j] X^(j*d_c + d_c - 1 - i)
    Their product holds (x W)[r, j] at coefficient r*d_c*m_c + j*d_c + d_c - 1
    (requires n_r * d_c * m_c <= N; wrapped terms land on indices < d_c - 1,
    never on a target).
    """

    n: int
    d: int
    m: int
    N: int
    n_r: int
    d_c: int
    m_c: int

    @property
    def n_rb(self) -> int:
        """Number of row blocks."""
        return -(-self.n // self.n_r)

    @property
    def n_kc(self) -> int:
        """Number of input chunks."""
        return -(-self.d // self.d_c)

    @property
    def n_jb(self) -> int:
        """Number of column blocks."""
        return -(-self.m // self.m_c)

    def target_index(self) -> np.ndarray:
        """Returns output coefficient indices of shape (n_r, m_c)."""
        r = np.arange(self.n_r)[:, None]
        j = np.arange(self.m_c)[None, :]
        return (
            r * self.d_c * self.m_c + j * self.d_c + self.d_c - 1
        )  # (n_r, m_c)


def honest_noise_bound(plan: MatmulPlan, weight_bits: int) -> float:
    """Worst-case honest decryption noise B of one output coefficient."""
    B_e = float(CBD_ETA)
    w_l1 = plan.n_kc * plan.d_c * plan.m_c * float((1 << weight_bits) - 1)
    return (B_e + 0.5) * w_l1 + 2.0 * B_e * plan.N + B_e + 0.5


def flood_log_bound(
    params: BFVParams, plan: MatmulPlan, weight_bits: int
) -> int:
    """Returns log2 of the flooding noise bound F."""
    return (
        int(math.ceil(math.log2(honest_noise_bound(plan, weight_bits))))
        + params.flood_bits
    )


def plan_is_feasible(
    params: BFVParams, plan: MatmulPlan, weight_bits: int
) -> bool:
    """Returns True if `plan` fits within the decryption noise budget."""
    fb = flood_log_bound(params, plan, weight_bits)
    # |noise| <= B + F <= 2F = 2^(fb + 1) must be <= q / 2^(l + 2)
    return fb + 1 <= math.floor(params.log_q) - params.plain_bits - 2


def plan_matmul(
    n: int, d: int, m: int, params: BFVParams, weight_bits: int
) -> MatmulPlan:
    """Deterministic choice of packing minimizing a simple cost model."""
    N = params.poly_degree

    def cands(limit, full):
        c = {1 << k for k in range(limit.bit_length()) if (1 << k) <= limit}
        if full <= limit:
            c.add(full)
        return sorted(c)

    best, best_cost = None, None
    for d_c in cands(min(d, N), d):
        for m_c in cands(min(m, N // d_c), m):
            n_r = max(1, min(n, N // (d_c * m_c)))
            plan = MatmulPlan(n, d, m, N, n_r, d_c, m_c)
            if not plan_is_feasible(params, plan, weight_bits):
                continue
            n_in = plan.n_rb * plan.n_kc
            n_out = plan.n_rb * plan.n_jb
            n_mul = plan.n_rb * plan.n_kc * plan.n_jb
            n_w = plan.n_kc * plan.n_jb
            # Unit = one L-limb NTT of one polynomial (measured in NumPy):
            # input ct ~ 4 NTTs (client c1*s, server c0 and c1), output ct ~ 5
            # (2 INTT, u, client decrypt), weight poly 1, one ct x pt product
            # ~ 0.3; + wire size (in + 2 out cts).
            cost = 5 * n_in + 7 * n_out + 1 * n_w + 0.3 * n_mul
            if best_cost is None or cost < best_cost:
                best, best_cost = plan, cost
    if best is None:
        raise ValueError(
            f"no packing of ({n}x{d})@({d}x{m}) fits the noise budget of "
            f"{params}; increase num_primes or decrease plain_bits / "
            "flood_bits / weight bound"
        )
    return best


def pack_inputs(x: np.ndarray, plan: MatmulPlan) -> np.ndarray:
    """(n, d) -> (n_rb, n_kc, N) input polynomials."""
    p = plan
    X = np.zeros((p.n_rb * p.n_r, p.n_kc * p.d_c), dtype=np.int64)
    X[: p.n, : p.d] = x
    X = X.reshape(p.n_rb, p.n_r, p.n_kc, p.d_c).transpose(0, 2, 1, 3)
    out = np.zeros((p.n_rb, p.n_kc, p.n_r, p.d_c * p.m_c), dtype=np.int64)
    out[..., : p.d_c] = X
    out = out.reshape(p.n_rb, p.n_kc, p.n_r * p.d_c * p.m_c)
    res = np.zeros((p.n_rb, p.n_kc, p.N), dtype=np.int64)
    res[..., : out.shape[-1]] = out
    return res


def pack_weights(W: np.ndarray, plan: MatmulPlan) -> np.ndarray:
    """(d, m) signed -> (n_kc, n_jb, N) weight polynomials."""
    p = plan
    Wp = np.zeros((p.n_kc * p.d_c, p.n_jb * p.m_c), dtype=np.int64)
    Wp[: p.d, : p.m] = W
    Wp = Wp.reshape(p.n_kc, p.d_c, p.n_jb, p.m_c).transpose(0, 2, 3, 1)[
        ..., ::-1
    ]
    Wp = Wp.reshape(p.n_kc, p.n_jb, p.m_c * p.d_c)
    res = np.zeros((p.n_kc, p.n_jb, p.N), dtype=np.int64)
    res[..., : Wp.shape[-1]] = Wp
    return res


def extract_targets(polys: np.ndarray, plan: MatmulPlan) -> np.ndarray:
    """(n_rb, n_jb, N) output polynomials -> (n, m) target coefficients."""
    p = plan
    vals = polys[:, :, p.target_index()]  # (n_rb, n_jb, n_r, m_c)
    vals = vals.transpose(0, 2, 1, 3).reshape(p.n_rb * p.n_r, p.n_jb * p.m_c)
    return vals[: p.n, : p.m]


# -----------------------------------------------------------------------------
# Client and server
# -----------------------------------------------------------------------------


class BFVLinearClient:
    """Client (rank 0) of the HE linear layer: holds the secret key."""

    def __init__(
        self,
        params: BFVParams | None = None,
        insecure_test_seed: Any | None = None,
    ):
        self.params = params or BFVParams()
        self.ctx = BFVContext(
            self.params, RandomSource(insecure_test_seed, "client")
        )
        self.sk, self.pk = self.ctx.keygen()
        self.pk_fingerprint = hashlib.sha256(
            self.pk[0].astype(np.uint32).tobytes() + self.pk[1]
        ).digest()[:16]

    def public_key_wire(self) -> dict[str, Any]:
        """Serializes the public key and fingerprint for wire transfer."""
        return {
            "p0": self.pk[0].astype(np.uint32),
            "a_seed": self.pk[1],
            "fp": self.pk_fingerprint,
        }

    def encrypt_matrix(
        self, x_mod_t: np.ndarray, plan: MatmulPlan
    ) -> dict[str, Any]:
        """Encrypts all rows of x (n, d) (values mod t) in one message."""
        polys = pack_inputs(np.asarray(x_mod_t, dtype=np.int64), plan)
        c0, seed = self.ctx.encrypt_symmetric(polys, self.sk)
        return {
            "c0": c0.astype(np.uint32),
            "c1_seed": seed,
            "shape": (plan.n, plan.d, plan.m),
        }

    def decrypt_full(self, reply: dict[str, Any]) -> np.ndarray:
        """Decrypts every coefficient of every returned ciphertext.

        Returns shape (n_rb, n_jb, N) in [0, t), which is the client's view
        of the plaintexts (used by the leakage tests).
        """
        c0 = np.asarray(reply["c0"], dtype=np.int64)
        c1 = np.asarray(reply["c1"], dtype=np.int64)
        return self.ctx.decode_phase(self.ctx.phase(c0, c1, self.sk))

    def decrypt_shares(
        self, reply: dict[str, Any], plan: MatmulPlan
    ) -> np.ndarray:
        """Client share a = x_0 W + U_target (mod t), shape (n, m)."""
        return extract_targets(self.decrypt_full(reply), plan)


WEIGHT_NTT_CACHE_BYTES = (
    1 << 30
)  # server-side cache of weight NTTs (process-local)
_WEIGHT_NTT_CACHE: dict[Any, np.ndarray] = {}


class BFVLinearServer:
    """Server (rank 1) of the HE linear layer: holds weights W (d x m)."""

    def __init__(
        self,
        weight_matrix: np.ndarray,
        params: BFVParams | None = None,
        pk: dict[str, Any] | None = None,
        weight_bits: int | None = None,
        insecure_test_seed: Any | None = None,
    ):
        self.params = params or BFVParams()
        self.W = np.asarray(weight_matrix, dtype=np.int64)
        if self.W.ndim != 2:
            raise ValueError("weight_matrix must be 2-D (d x m)")
        max_abs = int(np.max(np.abs(self.W))) if self.W.size else 0
        self.weight_bits = (
            int(weight_bits)
            if weight_bits is not None
            else max(1, max_abs.bit_length())
        )
        if max_abs >= (1 << self.weight_bits):
            raise ValueError(
                f"|W_int| = {max_abs} exceeds the public weight bound "
                f"2^{self.weight_bits}; raise mpc.he_weight_int_bits"
            )
        self.ctx = BFVContext(
            self.params, RandomSource(insecure_test_seed, "server")
        )
        self._pk_ntt = None
        if pk is not None:
            self.set_public_key(pk)

    def _weight_ntt(self, plan: MatmulPlan) -> np.ndarray:
        """NTT of packed weight polynomials (bounded LRU cache)."""
        key = (
            hashlib.sha256(self.W.tobytes()).digest(),
            self.W.shape,
            self.params,
            plan.d_c,
            plan.m_c,
        )
        hit = _WEIGHT_NTT_CACHE.pop(key, None)
        if hit is None:
            hit = self.ctx.ntt.forward(
                self.ctx.ntt.to_rns(pack_weights(self.W, plan))
            ).astype(np.uint32)
        _WEIGHT_NTT_CACHE[key] = hit
        total = sum(v.nbytes for v in _WEIGHT_NTT_CACHE.values())
        while total > WEIGHT_NTT_CACHE_BYTES and len(_WEIGHT_NTT_CACHE) > 1:
            old = next(iter(_WEIGHT_NTT_CACHE))
            total -= _WEIGHT_NTT_CACHE.pop(old).nbytes
        return hit.astype(np.int64)

    def set_public_key(self, pk: dict[str, Any]) -> None:
        """Sets and transforms the client's public key into NTT form."""
        ntt = self.ctx.ntt
        p0 = np.asarray(pk["p0"], dtype=np.int64)
        a = expand_uniform_rns(
            pk["a_seed"], (self.ctx.L, self.ctx.N), self.ctx.primes
        )
        self._pk_ntt = (ntt.forward(p0), ntt.forward(a))

    def set_public_key_ntt(self, pk_ntt) -> None:
        """Sets a pre-transformed NTT public key."""
        self._pk_ntt = pk_ntt

    def evaluate(
        self,
        query: dict[str, Any],
        x1_mod_t: np.ndarray | None = None,
        plan: MatmulPlan | None = None,
        max_chunk_bytes: int = 1 << 29,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Evaluates Enc(x_0) @ W (+ x_1 @ W) with masking and flooding.

        Returns (reply, r) where r (n, m) in [0, t) is the server's share:
        a + r = x W (mod t).
        """
        if self._pk_ntt is None:
            raise RuntimeError(
                "server has no client public key (needed for re-randomization)"
            )
        ctx, ntt = self.ctx, self.ctx.ntt
        n, d, m = query["shape"]
        if (d, m) != self.W.shape:
            raise ValueError(
                f"query shape {(n, d, m)} does not match W {self.W.shape}"
            )
        plan = plan or plan_matmul(n, d, m, self.params, self.weight_bits)
        if not plan_is_feasible(self.params, plan, self.weight_bits):
            raise ValueError("packing plan violates the noise budget")
        t = ctx.t
        L, N = ctx.L, ctx.N
        q = ctx._q_col

        c0_in = np.asarray(query["c0"], dtype=np.int64)
        if c0_in.shape != (plan.n_rb, plan.n_kc, L, N):
            raise ValueError(f"bad query ciphertext shape {c0_in.shape}")
        c1_in = expand_uniform_rns(query["c1_seed"], c0_in.shape, ctx.primes)
        X01 = ntt.forward(np.stack([c0_in, c1_in], axis=0))
        X0, X1 = X01[0], X01[1]  # (n_rb, n_kc, L, N)
        Wn = self._weight_ntt(plan)  # (n_kc, n_jb, L, N)

        # products, chunked over row blocks to bound memory
        per_rb = plan.n_jb * 2 * L * N * 8
        rb_chunk = max(1, int(max_chunk_bytes // max(1, per_rb)))
        out0 = np.empty((plan.n_rb, plan.n_jb, L, N), dtype=np.int64)
        out1 = np.empty_like(out0)
        p0n, p1n = self._pk_ntt
        for s0 in range(0, plan.n_rb, rb_chunk):
            s1 = min(plan.n_rb, s0 + rb_chunk)
            acc0 = np.zeros((s1 - s0, plan.n_jb, L, N), dtype=np.int64)
            acc1 = np.zeros_like(acc0)
            for kc in range(plan.n_kc):
                acc0 = (acc0 + X0[s0:s1, kc, None] * Wn[None, kc]) % q
                acc1 = (acc1 + X1[s0:s1, kc, None] * Wn[None, kc]) % q
            # re-randomize with a fresh public-key encryption of zero:
            # + (p0 u, p1 u)
            u = ntt.forward(
                ntt.to_rns(ctx.rng.ternary((s1 - s0, plan.n_jb, N)))
            )
            acc0 = (acc0 + u * p0n) % q
            acc1 = (acc1 + u * p1n) % q
            out01 = ntt.inverse(np.stack([acc0, acc1], axis=0))
            out0[s0:s1] = out01[0]
            out1[s0:s1] = out01[1]

        # mask: every coefficient of every output ciphertext gets a fresh
        # uniform value in Z_t
        U = ctx.rng.uniform_bits(
            (plan.n_rb, plan.n_jb, N), self.params.plain_bits
        ).astype(np.int64)
        fb = flood_log_bound(self.params, plan, self.weight_bits)
        e1 = ntt.to_rns(ctx.rng.cbd((plan.n_rb, plan.n_jb, N)))
        e2 = ntt.to_rns(ctx.rng.cbd((plan.n_rb, plan.n_jb, N)))
        flood = ctx.sample_flood((plan.n_rb, plan.n_jb), fb)
        c0 = (out0 + ctx.scale_message(U) + e1 + flood) % q
        c1 = (out1 + e2) % q

        # server share r = x_1 W - U_target (mod t)
        tmask = np.uint64(t - 1)
        U_t = extract_targets(U, plan).astype(np.uint64)
        if x1_mod_t is not None:
            x1 = np.asarray(x1_mod_t).astype(np.int64).astype(np.uint64) & tmask
            y1 = (x1 @ self.W.astype(np.uint64)) & tmask
        else:
            y1 = np.zeros((n, m), dtype=np.uint64)
        r = ((y1 - U_t) & tmask).astype(np.int64)
        reply = {"c0": c0.astype(np.uint32), "c1": c1.astype(np.uint32)}
        return reply, r


# -----------------------------------------------------------------------------
# Session caches (client keys per session; server caches client's public key)
# -----------------------------------------------------------------------------

_CLIENT_SESSIONS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_SERVER_SESSIONS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


_FALLBACK_SESSIONS: dict[tuple[str, int], dict] = {}


def clear_he_cache() -> None:
    """Drops all cached HE client keys and server-side public keys."""
    _CLIENT_SESSIONS.clear()
    _SERVER_SESSIONS.clear()
    _FALLBACK_SESSIONS.clear()
    _WEIGHT_NTT_CACHE.clear()


def _session_dict(store, kind: str, c) -> dict:
    try:
        return store.setdefault(c, {})
    except TypeError:  # communicator not weak-referenceable
        return _FALLBACK_SESSIONS.setdefault((kind, id(c)), {})


def _client_session(c, params: BFVParams):
    d = _session_dict(_CLIENT_SESSIONS, "client", c)
    if params not in d:
        d[params] = {"client": BFVLinearClient(params), "pk_sent": False}
    return d[params]


def _server_pk_cache(c) -> dict[bytes, Any]:
    return _session_dict(_SERVER_SESSIONS, "server", c)


# -----------------------------------------------------------------------------
# PriX integration
# -----------------------------------------------------------------------------

_WARNED_N = set()


def resolve_params(params: BFVParams | None = None) -> BFVParams:
    """Resolves BFV parameters from `params` or `mpc.he_*` config keys."""
    if isinstance(params, BFVParams):
        return params
    from prix.config import cfg

    mpc = getattr(cfg, "mpc", None)

    def get(key, default):
        try:
            v = mpc.get(key, default) if mpc is not None else default
        except Exception:
            v = getattr(mpc, key, default)
        return default if v is None else v

    N = int(get("he_poly_degree", 8192))
    if N < 8192:
        if N not in _WARNED_N:
            warnings.warn(
                f"mpc.he_poly_degree={N} cannot hold the flooding noise at "
                "128-bit security; using N=8192",
                stacklevel=3,
            )
            _WARNED_N.add(N)
        N = 8192
    plain_bits = get("he_plain_bits", None)
    if plain_bits is None or plain_bits == "auto":
        # |x W| < 2^51 at scale 2^(f + f_w), i.e. |y| < 2^19 at f = f_w = 16
        plain_bits = min(52, _lift_plain_bits_limit()[0])
    return BFVParams(
        poly_degree=N,
        num_primes=int(get("he_num_primes", 6)),
        plain_bits=int(plain_bits),
        flood_bits=int(get("he_flood_bits", 80)),
        allow_insecure_toy=bool(get("he_allow_insecure_toy", False)),
    )


def _matmul_fallback(x, weight, bias):
    import jax.numpy as jnp

    w_t = weight.t() if hasattr(weight, "t") else jnp.swapaxes(weight, -1, -2)
    out = x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)
    if bias is not None:
        out = out.add(bias) if hasattr(out, "add") else (out + bias)
    return out


def _lift_plain_bits_limit():
    """Returns the largest plaintext width `_lift_mod_t` lifts exactly.

    The lift takes the sign of D in [-t, t), so t = 2^plain_bits must fit the
    comparison's exact range. FSS is exact for |x| < 2^(fss_bits - 2). The
    one-hot comparison is sized per call to plain_bits + 2 bits and GMW covers
    the whole ring, so neither limits t below the ring. Returns (limit, config
    key that sets it).
    """
    from prix.config import cfg

    mpc = cfg.mpc
    if str(mpc.get("protocol", "beaver")) == "fss":
        return int(mpc.get("fss_bits", 64)) - 3, "mpc.fss_bits"
    return 62, "the ring width"


def _lift_ltz(D, plain_bits):
    """Returns shares of [D < 0] for D in [-2^plain_bits, 2^plain_bits)."""
    import prix.communicator as comm
    from prix.config import cfg
    from prix.protocols import _cmp_method
    from prix.protocols import _onehot_cmp

    fss = comm.fss_active(str(cfg.mpc.get("protocol", "beaver")) == "fss")
    if not fss and _cmp_method() == "onehot":
        return _onehot_cmp(D, "ltz", nbits=plain_bits + 2, widen=True)
    return D._ltz()


def _lift_mod_t(share_mod_t: np.ndarray, rank: int, plain_bits: int, like):
    """Z_t -> Z_{2^64} share lift with one secure comparison (step 5).

    Rank 0 holds A = a + t/2 (mod t), rank 1 holds r, both in [0, t). Returns
    int64 shares of y = A + r - t/2 (mod t, centered), valid when |y| < t/2.
    """
    import jax.numpy as jnp

    from prix.array import Array

    t = np.int64(1 << plain_bits)
    half = np.int64(1 << (plain_bits - 1))
    s = np.asarray(share_mod_t, dtype=np.int64)
    if rank == 0:
        s = ((s + half) & (t - 1)) - t  # D_0 = A - t
    D = Array.from_shares(
        jnp.asarray(s), precision=0, device=getattr(like, "device", None)
    )
    w = _lift_ltz(D, plain_bits)  # [D < 0]  <=>  no wrap
    w_sh = np.asarray(w.share, dtype=np.int64)
    y = s + t * w_sh
    if rank == 0:
        y = y - half
    return y


def evaluate_he_linear_layer(
    x,
    weight,
    bias=None,
    params: Any | None = None,
    packing: str | None = None,
    backend: str | None = None,
):
    """Evaluates Y = x @ weight.T + bias under RNS-BFV.

    Args:
        x: secret-shared `prix.Array` (..., in_features).
        weight: (out_features, in_features). Either a `prix.Array` encrypted
            with `src=1` (the server owns the weights; only rank 1 reads its
            plaintext encoding) or a public array.
        bias: optional public array or secret-shared Array; added by both
            parties.
        params: optional `BFVParams`; defaults come from `mpc.he_*` config keys.
        packing: ignored (kept for API compatibility; Cheetah coefficient
            packing is always used).
        backend: "auto" | "bfv" (both: this secure NumPy RNS-BFV backend).
            "seal" (the TenSEAL batching toy) is not a secure protocol backend
            and raises.

    Falls back to the ordinary MPC matmul when world_size != 2.
    """
    import jax.numpy as jnp

    from prix.array import Array
    import prix.communicator as comm
    from prix.config import cfg
    from prix.encoder import encode

    backend_mode = backend or cfg.mpc.get("he_backend", "auto")
    if backend_mode not in ("auto", "bfv", "seal"):
        raise ValueError(f"unknown he_backend {backend_mode!r}")
    if backend_mode == "seal":
        raise ValueError(
            "he_backend='seal' (TenSEAL BFV batching with a prime plaintext "
            "modulus) has no secure Z_2^64 <-> Z_p share conversion or circuit "
            "privacy and is only available as an insecure toy via "
            "prix.he.seal; use he_backend='bfv' (or 'auto')."
        )

    try:
        c = comm.get()
        world_size = c.get_world_size()
    except Exception:
        c, world_size = None, 1
    if world_size != 2 or not isinstance(x, Array):
        return _matmul_fallback(x, weight, bias)

    rank = c.get_rank()
    w_shape = tuple(weight.shape)
    if len(w_shape) != 2 or w_shape[1] != x.shape[-1]:
        raise ValueError(
            f"weight shape {w_shape} must be (out_features, {x.shape[-1]})"
        )
    out_features, in_features = w_shape

    f_cfg = int(cfg.encoder.precision_bits)
    if isinstance(weight, Array):
        f_w = int(weight.precision)
        plain_w = getattr(weight, "_plain_encoded", None)
        if rank == 0 and plain_w is not None:
            raise RuntimeError(
                "HE linear layers need the weights to be owned by the server "
                "(rank 1): secret-share the model with .make_private(src=1)"
            )
        if rank == 1 and plain_w is None:
            raise RuntimeError(
                "HE linear layers need the server (rank 1) to hold the "
                "plaintext weights: secret-share the model with "
                ".make_private(src=1)"
            )
    else:
        f_w = f_cfg
        plain_w = None
    int_bits = int(cfg.mpc.get("he_weight_int_bits", 6))
    weight_bits = (
        f_w + int_bits
    )  # public bound: |W| < 2^int_bits (64 by default)

    he_params = resolve_params(params)
    limit, limit_key = _lift_plain_bits_limit()
    if he_params.plain_bits > limit:
        raise ValueError(
            f"BFV plain_bits={he_params.plain_bits} exceeds the {limit} bits "
            f"the share lift's comparison is exact for (set by {limit_key}); "
            "lower mpc.he_plain_bits or use he_plain_bits: auto"
        )
    t = he_params.plain_modulus
    tmask = np.int64(t - 1)
    orig_shape = tuple(x.shape)
    x_flat = np.asarray(x.share, dtype=np.int64).reshape(-1, in_features)
    n = x_flat.shape[0]
    plan = plan_matmul(n, in_features, out_features, he_params, weight_bits)
    x_mod_t = (
        x_flat & tmask
    )  # exact local conversion Z_{2^64} -> Z_t (t | 2^64)

    if rank == 0:
        sess = _client_session(c, he_params)
        client = sess["client"]
        query = client.encrypt_matrix(x_mod_t, plan)
        query["pk"] = None if sess["pk_sent"] else client.public_key_wire()
        query["fp"] = client.pk_fingerprint
        c.send_obj(query, dst=1)
        reply = c.recv_obj(src=1)
        sess["pk_sent"] = True
        share_t = client.decrypt_shares(reply, plan)
    else:
        if plain_w is not None:
            W_enc = np.asarray(
                plain_w, dtype=np.int64
            )  # (out, in), scale 2^f_w
        else:
            W_enc = np.asarray(encode(weight, precision=f_w), dtype=np.int64)
        W_int = W_enc.reshape(out_features, in_features).T
        query = c.recv_obj(src=0)
        cache = _server_pk_cache(c)
        if query.get("pk") is not None:
            tmp = BFVLinearServer(
                np.zeros((1, 1), dtype=np.int64), he_params, pk=query["pk"]
            )
            cache[query["fp"]] = (he_params, tmp._pk_ntt)
        if query["fp"] not in cache or cache[query["fp"]][0] != he_params:
            raise RuntimeError(
                "HE server has no public key for this client session"
            )
        server = BFVLinearServer(W_int, he_params, weight_bits=weight_bits)
        server.set_public_key_ntt(cache[query["fp"]][1])
        reply, share_t = server.evaluate(query, x1_mod_t=x_mod_t, plan=plan)
        c.send_obj(reply, dst=0)

    y = _lift_mod_t(share_t, rank, he_params.plain_bits, x)
    res = x.clone()
    res.share = jnp.asarray(
        y.reshape(orig_shape[:-1] + (out_features,)), dtype=x.share.dtype
    )
    if f_w > 0:
        method = cfg.encoder.truncation
        if method == "egk":
            res = res.egk_trunc_pr(62, f_w)
        else:
            res = res.div_(1 << f_w)
    if bias is not None:
        res = res.add(bias)
    return res

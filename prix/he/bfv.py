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
import math

import numpy as np

from prix.he.ntt import RandomSource
from prix.he.ntt import expand_uniform_rns
from prix.he.ntt import find_ntt_primes
from prix.he.ntt import get_rns_ntt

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
        if int(self.num_primes) < 1:
            raise ValueError(f"num_primes must be >= 1, got {self.num_primes}")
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

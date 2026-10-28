#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Brakerski-Fan-Vercauteren (BFV) Homomorphic Encryption for PriX.

Implements SIMD plaintext-ciphertext matrix multiplication over the polynomial ring
R_q = Z_q[X] / (X^N + 1) with coefficient modulus q and plaintext modulus t = 2^f.
Enables hybrid HE-MPC linear evaluation where client inputs are encrypted under BFV,
evaluated homomorphically against server weights in a single network round, and converted
into 2-party arithmetic secret shares ([y]_0, [y]_1) for downstream non-linear FSS evaluation.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


def poly_mul_mod_ring(a: np.ndarray, b: np.ndarray, q: int, N: int) -> np.ndarray:
    """Multiplies two polynomials modulo (X^N + 1) and modulo q.

    Uses full linear convolution reduced by X^N == -1 mod (X^N + 1).
    """
    full = np.convolve(a.astype(object), b.astype(object))
    res = np.zeros(N, dtype=object)
    res[:N] = full[:N]
    if len(full) > N:
        wrap_len = len(full) - N
        res[:wrap_len] = (res[:wrap_len] - full[N:]) % q
    return res % q


@dataclass
class BFVParams:
    """Parameters for the BFV homomorphic encryption scheme."""

    poly_degree: int = 1024  # Degree N of cyclotomic polynomial X^N + 1
    plain_modulus: int = 65536  # t = 2^16 for fixed-point precision f=16
    coeff_modulus: int = 1099511627776  # q = 2^40, ensuring wide noise margin
    seed: Optional[int] = None

    @property
    def delta(self) -> int:
        return self.coeff_modulus // self.plain_modulus


class BFVCiphertext:
    """A BFV ciphertext tuple (c0, c1) in R_q x R_q."""

    def __init__(self, c0: np.ndarray, c1: np.ndarray, params: BFVParams):
        self.c0 = np.asarray(c0, dtype=object) % params.coeff_modulus
        self.c1 = np.asarray(c1, dtype=object) % params.coeff_modulus
        self.params = params

    def __add__(self, other: "BFVCiphertext") -> "BFVCiphertext":
        q = self.params.coeff_modulus
        return BFVCiphertext((self.c0 + other.c0) % q, (self.c1 + other.c1) % q, self.params)

    def __sub__(self, other: "BFVCiphertext") -> "BFVCiphertext":
        q = self.params.coeff_modulus
        return BFVCiphertext((self.c0 - other.c0) % q, (self.c1 - other.c1) % q, self.params)

    def mul_plain_scalar(self, scalar: int) -> "BFVCiphertext":
        """Multiplies ciphertext by a plaintext integer scalar modulo q."""
        q = self.params.coeff_modulus
        sc = int(scalar) % q
        return BFVCiphertext((self.c0 * sc) % q, (self.c1 * sc) % q, self.params)

    def mul_plain_poly(self, poly: np.ndarray) -> "BFVCiphertext":
        """Multiplies ciphertext by a plaintext polynomial in R_q."""
        q = self.params.coeff_modulus
        N = self.params.poly_degree
        new_c0 = poly_mul_mod_ring(self.c0, poly, q, N)
        new_c1 = poly_mul_mod_ring(self.c1, poly, q, N)
        return BFVCiphertext(new_c0, new_c1, self.params)


class BFVContext:
    """Key generation, encryption, and decryption engine for BFV."""

    def __init__(self, params: Optional[BFVParams] = None):
        self.params = params or BFVParams()
        self.rng = np.random.default_rng(self.params.seed)

    def keygen(self) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generates secret key s and public key (p0, p1).

        s in {-1, 0, 1}^N
        p0 = -(a * s + e) mod q
        p1 = a mod q
        """
        N = self.params.poly_degree
        q = self.params.coeff_modulus
        s = self.rng.choice([-1, 0, 1], size=N).astype(object) % q
        a = self.rng.integers(0, 1000000, size=N, dtype=np.int64).astype(object) % q
        e = self.rng.choice([-1, 0, 1], size=N).astype(object) % q
        p0 = (-poly_mul_mod_ring(a, s, q, N) - e) % q
        p1 = a
        return s, (p0, p1)

    def encrypt(self, message_poly: np.ndarray, pk: Tuple[np.ndarray, np.ndarray]) -> BFVCiphertext:
        """Encrypts a plaintext message polynomial m in R_t under public key pk."""
        N = self.params.poly_degree
        q = self.params.coeff_modulus
        delta = self.params.delta
        p0, p1 = pk

        u = self.rng.choice([-1, 0, 1], size=N).astype(object) % q
        e1 = self.rng.choice([-1, 0, 1], size=N).astype(object) % q
        e2 = self.rng.choice([-1, 0, 1], size=N).astype(object) % q

        m_scaled = (delta * (message_poly.astype(object) % self.params.plain_modulus)) % q
        c0 = (poly_mul_mod_ring(p0, u, q, N) + e1 + m_scaled) % q
        c1 = (poly_mul_mod_ring(p1, u, q, N) + e2) % q
        return BFVCiphertext(c0, c1, self.params)

    def decrypt(self, ct: BFVCiphertext, sk: np.ndarray) -> np.ndarray:
        """Decrypts ciphertext ct under secret key sk to plaintext polynomial in R_t."""
        N = self.params.poly_degree
        q = self.params.coeff_modulus
        t = self.params.plain_modulus

        phase = (ct.c0 + poly_mul_mod_ring(ct.c1, sk, q, N)) % q
        half_q = q // 2
        phase_centered = np.array(
            [int(x) if x <= half_q else int(x) - q for x in phase], dtype=object
        )
        dec = np.array(
            [((int(x) * t + half_q) // q) % t for x in phase_centered], dtype=np.int64
        )
        return dec


class BFVLinearClient:
    """Client for 2-party hybrid HE-MPC linear layer evaluation."""

    def __init__(self, params: Optional[BFVParams] = None):
        self.ctx = BFVContext(params)
        self.sk, self.pk = self.ctx.keygen()

    def encrypt_vector(self, x: np.ndarray) -> List[BFVCiphertext]:
        """Encrypts an input activation vector x into BFV ciphertexts."""
        x_flat = np.asarray(x, dtype=np.int64).reshape(-1)
        cts = []
        N = self.ctx.params.poly_degree
        for val in x_flat:
            m = np.zeros(N, dtype=np.int64)
            m[0] = int(val) % self.ctx.params.plain_modulus
            cts.append(self.ctx.encrypt(m, self.pk))
        return cts

    def decrypt_shares(self, masked_cts: List[BFVCiphertext]) -> np.ndarray:
        """Decrypts server masked ciphertexts to obtain Client arithmetic secret shares [y]_0."""
        t = self.ctx.params.plain_modulus
        client_shares = []
        for ct in masked_cts:
            dec = self.ctx.decrypt(ct, self.sk)
            client_shares.append(int(dec[0]))
        return np.array(client_shares, dtype=np.int64)


class BFVLinearServer:
    """Server for 2-party hybrid HE-MPC linear layer evaluation."""

    def __init__(self, weight_matrix: np.ndarray, params: Optional[BFVParams] = None):
        self.W = np.asarray(weight_matrix, dtype=np.int64)
        self.params = params or BFVParams()
        self.rng = np.random.default_rng(self.params.seed)

    def evaluate_linear(
        self, client_cts: List[BFVCiphertext]
    ) -> Tuple[List[BFVCiphertext], np.ndarray]:
        """Evaluates linear layer W homomorphically on client ciphertexts.

        Returns:
            (masked_cts, server_shares) where:
            masked_cts = Enc(x @ W - r)
            server_shares = r
            Satisfying: [y]_0 + [y]_1 = (x @ W - r) + r = x @ W (mod t).
        """
        D_in, D_out = self.W.shape
        if len(client_cts) != D_in:
            raise ValueError(f"Input ciphertext dimension {len(client_cts)} does not match W rows {D_in}")

        q = self.params.coeff_modulus
        t = self.params.plain_modulus
        delta = self.params.delta
        N = self.params.poly_degree

        server_shares = self.rng.integers(0, t, size=D_out, dtype=np.int64)
        masked_cts = []

        for j in range(D_out):
            c0_accum = np.zeros(N, dtype=object)
            c1_accum = np.zeros(N, dtype=object)
            for i in range(D_in):
                w_ij = int(self.W[i, j])
                c0_accum = (c0_accum + client_cts[i].c0 * w_ij) % q
                c1_accum = (c1_accum + client_cts[i].c1 * w_ij) % q

            # Homomorphically subtract Delta * r_j to mask the output
            m_mask = np.zeros(N, dtype=object)
            m_mask[0] = int(server_shares[j])
            c0_masked = (c0_accum - (delta * m_mask) % q) % q
            masked_cts.append(BFVCiphertext(c0_masked, c1_accum, self.params))

        return masked_cts, server_shares

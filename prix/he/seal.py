#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""INSECURE TOY: Microsoft SEAL (TenSEAL) BFV batching adapter.

This module is kept only for micro-benchmarks of TenSEAL's `BFVTensor.mm`. It is
NOT a secure two-party protocol and is not used by `prix.nn.Linear`
(`evaluate_he_linear_layer(..., backend='seal')` raises):

  * the plaintext modulus is a prime (SIMD batching), so the parties' Z_{2^64}
    shares cannot be converted to Z_t shares locally; no secure conversion
    protocol is implemented;
  * TenSEAL's high-level API gives no access to the raw ciphertext, so the
    server cannot add flooding noise or re-randomize, i.e. there is no circuit
    privacy (the client can learn information about W from the decryption
    noise).

The supported, secure backend is the RNS-BFV implementation in `prix.he.bfv`
(power-of-two plaintext modulus, coefficient encoding, full masking, flooding,
N = 8192).

Every class here raises unless constructed with `allow_insecure_toy=True`. Masks
are uniform over Z_t and come from the OS CSPRNG; there is no shared seed
between the parties.
"""

from dataclasses import dataclass
import secrets
from typing import Any

import numpy as np

_TOY_ERROR = (
    "prix.he.seal is an INSECURE toy (prime plaintext modulus without secure "
    "share conversion, no circuit privacy); pass allow_insecure_toy=True to "
    "use it for micro-benchmarks, or use the secure prix.he.bfv backend."
)


def is_seal_available() -> bool:
    """Returns True if TenSEAL (Microsoft SEAL backend) is available."""
    try:
        import tenseal  # noqa: F401

        return True
    except Exception:
        return False


@dataclass(frozen=True)
class SEALParams:
    """Parameters for the TenSEAL BFV batching toy.

    Attributes:
        poly_modulus_degree: Cyclotomic polynomial degree N (power of two,
            default 4096; TenSEAL then uses SEAL's default 128-bit coefficient
            modulus for N).
        plain_modulus: NTT-friendly prime plaintext modulus t == 1 (mod 2N).
    """

    poly_modulus_degree: int = 4096
    plain_modulus: int = 1073750017


def _check_toy(allow_insecure_toy: bool) -> None:
    if not allow_insecure_toy:
        raise RuntimeError(_TOY_ERROR)
    if not is_seal_available():
        raise RuntimeError(
            "tenseal is required for prix.he.seal but is not available."
        )


class SEALLinearClient:
    """INSECURE TOY client.

    Holds the secret key and encrypts/decrypts BFV tensors.
    """

    def __init__(
        self, params: SEALParams | None = None, allow_insecure_toy: bool = False
    ):
        _check_toy(allow_insecure_toy)
        import tenseal as ts

        self.params = params or SEALParams()
        self.ctx = ts.context(
            ts.SCHEME_TYPE.BFV,
            poly_modulus_degree=self.params.poly_modulus_degree,
            plain_modulus=self.params.plain_modulus,
        )
        self.ctx.generate_galois_keys()

    def export_public_context(self) -> bytes:
        """Exports the public context without the secret key.

        Includes public, relinearization, and Galois keys.
        """
        return self.ctx.serialize(save_secret_key=False)

    def encrypt(self, x: np.ndarray) -> bytes:
        """Encrypts a 1D or 2D array (values mod t) into BFVTensor bytes."""
        import tenseal as ts

        x_arr = np.asarray(x, dtype=np.int64) % self.params.plain_modulus
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        return ts.bfv_tensor(self.ctx, x_arr).serialize()

    def decrypt_shares(
        self, masked_ct_bytes: bytes, is_1d: bool = False
    ) -> np.ndarray:
        """Decrypts the masked result to the client share in [0, t)."""
        import tenseal as ts

        tensor = ts.bfv_tensor_from(self.ctx, masked_ct_bytes)
        dec = (
            np.array(tensor.decrypt().tolist(), dtype=np.int64)
            % self.params.plain_modulus
        )
        return dec[0] if is_1d else dec


class SEALLinearServer:
    """INSECURE TOY server.

    Evaluates BFVTensor.mm(W) and subtracts a uniform mask r in Z_t.
    """

    def __init__(
        self,
        weight_matrix: np.ndarray,
        public_context: bytes | Any,
        params: SEALParams | None = None,
        allow_insecure_toy: bool = False,
    ):
        _check_toy(allow_insecure_toy)
        import tenseal as ts

        self.params = params or SEALParams()
        self.ctx = (
            ts.context_from(public_context)
            if isinstance(public_context, bytes)
            else public_context
        )
        w_arr = np.asarray(weight_matrix, dtype=np.int64)
        if w_arr.ndim == 1:
            w_arr = w_arr[:, None]
        self.W = w_arr

    def evaluate_linear(
        self,
        client_ct_bytes: bytes,
        is_1d: bool = False,
        server_x_share: np.ndarray | None = None,
    ) -> tuple[bytes, np.ndarray]:
        """Evaluates linear layer and returns (Enc(x_0 W + x_1 W - r), r).

        r is uniform in Z_t (shares mod t).
        """
        import tenseal as ts

        t = self.params.plain_modulus
        client_tensor = ts.bfv_tensor_from(self.ctx, client_ct_bytes)
        res = client_tensor.mm(self.W % t)
        shape = tuple(res.shape)
        n = int(np.prod(shape))
        r = np.array(
            [secrets.randbelow(t) for _ in range(n)], dtype=np.int64
        ).reshape(shape)
        if server_x_share is not None:
            x1 = np.asarray(server_x_share, dtype=object) % t
            if x1.ndim == 1:
                x1 = x1[None, :]
            y1 = np.asarray(
                (x1 @ (self.W.astype(object) % t)) % t, dtype=np.int64
            )
        else:
            y1 = np.zeros(shape, dtype=np.int64)
        offset = ((r - y1) % t).tolist()
        res.sub_(offset)
        if is_1d and shape[0] == 1:
            r = r[0]
        return res.serialize(), r


_CACHED_CLIENT: SEALLinearClient | None = None


def get_or_create_client(
    params: SEALParams | None = None, allow_insecure_toy: bool = False
) -> SEALLinearClient:
    """Returns a cached toy client matching params, or creates a new one."""
    global _CACHED_CLIENT
    params = params or SEALParams()
    if _CACHED_CLIENT is None or _CACHED_CLIENT.params != params:
        _CACHED_CLIENT = SEALLinearClient(
            params, allow_insecure_toy=allow_insecure_toy
        )
    return _CACHED_CLIENT


def clear_seal_cache() -> None:
    """Clears the cached toy client."""
    global _CACHED_CLIENT
    _CACHED_CLIENT = None

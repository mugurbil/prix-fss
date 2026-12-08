#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Cheetah-style packed HE linear layer protocol and PriX Array integration."""

from dataclasses import dataclass
import hashlib
import math
from typing import Any
import warnings
import weakref

import numpy as np

from prix.diagnostics.breakdown import scoped
from prix.he.bfv import BFVContext
from prix.he.bfv import BFVParams
from prix.he.ntt import CBD_ETA
from prix.he.ntt import RandomSource
from prix.he.ntt import expand_uniform_rns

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

    def _validate_rns_array(self, arr: np.ndarray, name: str) -> np.ndarray:
        """Validate peer RNS array is in [0, q_l) to prevent Shoup overflow."""
        arr_i64 = np.asarray(arr, dtype=np.int64)
        if arr_i64.ndim < 2 or arr_i64.shape[-2:] != (self.ctx.L, self.ctx.N):
            raise ValueError(
                f"invalid HE {name} shape {arr_i64.shape}, expected "
                f"(..., {self.ctx.L}, {self.ctx.N})"
            )
        if np.any(arr_i64 < 0) or np.any(arr_i64 >= self.ctx._q_col):
            raise ValueError(f"HE {name} contains residue outside [0, q_l)")
        return arr_i64

    def decrypt_full(self, reply: dict[str, Any]) -> np.ndarray:
        """Decrypts every coefficient of every returned ciphertext.

        Returns shape (n_rb, n_jb, N) in [0, t), which is the client's view
        of the plaintexts (used by the leakage tests).
        """
        c0 = self._validate_rns_array(reply["c0"], "reply.c0")
        c1 = self._validate_rns_array(reply["c1"], "reply.c1")
        if c0.shape != c1.shape:
            raise ValueError(
                f"HE reply c0 shape {c0.shape} != c1 shape {c1.shape}"
            )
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
        if weight_bits is None:
            from prix.random import warn_once

            warn_once(
                "he_secret_weight_bound",
                "BFVLinearServer called without explicit public weight_bits; "
                "deriving flooding bound from max|W| leaks ceil(log2 max|W|).",
            )
            self.weight_bits = max(1, max_abs.bit_length())
        else:
            self.weight_bits = int(weight_bits)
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

    def _validate_rns_array(self, arr: np.ndarray, name: str) -> np.ndarray:
        arr_i64 = np.asarray(arr, dtype=np.int64)
        if arr_i64.ndim < 2 or arr_i64.shape[-2:] != (self.ctx.L, self.ctx.N):
            raise ValueError(
                f"invalid HE {name} shape {arr_i64.shape}, expected "
                f"(..., {self.ctx.L}, {self.ctx.N})"
            )
        if np.any(arr_i64 < 0) or np.any(arr_i64 >= self.ctx._q_col):
            raise ValueError(f"HE {name} contains residue outside [0, q_l)")
        return arr_i64

    def _weight_ntt(self, plan: MatmulPlan) -> np.ndarray:
        """NTT of packed weight polynomials (bounded LRU cache)."""
        w_key = hashlib.sha256(self.W.tobytes()).digest()
        key = (
            w_key,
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
        p0 = self._validate_rns_array(pk["p0"], "pk.p0")
        if p0.shape != (self.ctx.L, self.ctx.N):
            raise ValueError(
                f"invalid HE pk.p0 shape {p0.shape}, expected "
                f"{(self.ctx.L, self.ctx.N)}"
            )
        a_seed = bytes(pk["a_seed"])
        if len(a_seed) != 32:
            raise ValueError(f"invalid HE pk.a_seed length {len(a_seed)}")
        a = expand_uniform_rns(
            a_seed, (self.ctx.L, self.ctx.N), self.ctx.primes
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

        c0_in = self._validate_rns_array(query["c0"], "query.c0")
        if c0_in.shape != (plan.n_rb, plan.n_kc, L, N):
            raise ValueError(f"bad query ciphertext shape {c0_in.shape}")
        c1_seed = bytes(query["c1_seed"])
        if len(c1_seed) != 32:
            raise ValueError(f"invalid HE query.c1_seed length {len(c1_seed)}")
        c1_in = expand_uniform_rns(c1_seed, c0_in.shape, ctx.primes)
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
    step comparison is sized per call to plain_bits + 2 bits and GMW covers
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
    from prix import comparisons

    return comparisons.ltz(D, nbits=int(plain_bits) + 2, widen=True)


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


@scoped("he_linear")
def evaluate_he_linear_layer(
    x,
    weight,
    bias=None,
    params: Any | None = None,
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

    Falls back to the ordinary MPC matmul when world_size != 2.
    """
    import jax.numpy as jnp

    from prix.array import Array
    from prix.array import _to_base_precision
    import prix.communicator as comm
    from prix.config import cfg
    from prix.encoder import encode

    try:
        c = comm.get()
        world_size = c.get_world_size()
    except Exception:
        c, world_size = None, 1
    if world_size != 2 or not isinstance(x, Array):
        return _matmul_fallback(x, weight, bias)

    from prix.autograd import is_grad_enabled

    if is_grad_enabled() and any(
        isinstance(t, Array) and t.requires_grad for t in (x, weight, bias)
    ):
        raise NotImplementedError(
            "HE linear layers do not support autograd (requires_grad=True); "
            "run under prix.no_grad() or set mpc.he_linear=False"
        )

    x = _to_base_precision(x)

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
    from prix.diagnostics.cost_model import _MetaShare
    from prix.diagnostics.cost_model import is_symbolic_mode

    if is_symbolic_mode() or isinstance(x.share, _MetaShare):
        from prix.communicator.communicator import payload_nbytes

        n = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
        plan = plan_matmul(n, in_features, out_features, he_params, weight_bits)
        # Exact steady-state client->server payload size (`pk` already cached).
        L, N = int(he_params.num_primes), int(he_params.poly_degree)
        n_in_ct = plan.n_rb * plan.n_kc
        header_bytes = payload_nbytes(
            {
                "c0": np.empty((0,), dtype=np.uint32),
                "c1_seed": bytes(32),
                "shape": (plan.n, plan.d, plan.m),
                "pk": None,
                "fp": bytes(16),
            }
        )
        query_bytes = header_bytes + n_in_ct * L * N * 4
        c.send_obj(None, dst=1, nbytes=query_bytes)
        c.recv_obj(src=1)
        out_sh = orig_shape[:-1] + (out_features,)
        # Share lift Z_t -> Z_{2^64}: one comparison of `plain_bits + 2` bits.
        _lift_ltz(
            Array.from_shares(_MetaShare(out_sh, np.int64), precision=0),
            he_params.plain_bits,
        )
        res = Array.from_shares(
            _MetaShare(out_sh, np.int64), precision=x.precision, device=x.device
        )
        if f_w > 0:
            res = res.trunc_pr(62, f_w)
        if bias is not None:
            res = res + bias
        return res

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
            pk = query["pk"]
            expected_fp = hashlib.sha256(
                np.asarray(pk["p0"], dtype=np.uint32).tobytes()
                + bytes(pk["a_seed"])
            ).digest()[:16]
            if query.get("fp") != expected_fp:
                raise ValueError("HE client public key fingerprint mismatch")
            tmp = BFVLinearServer(
                np.zeros((1, 1), dtype=np.int64),
                he_params,
                pk=pk,
                weight_bits=1,
            )
            cache[expected_fp] = (he_params, tmp._pk_ntt)
        if query["fp"] not in cache or cache[query["fp"]][0] != he_params:
            raise RuntimeError(
                "HE server has no public key for this client session"
            )
        server = BFVLinearServer(W_int, he_params, weight_bits=weight_bits)
        server.set_public_key_ntt(cache[query["fp"]][1])
        reply, share_t = server.evaluate(query, x1_mod_t=x_mod_t, plan=plan)
        c.send_obj(reply, dst=0)

    y = _lift_mod_t(share_t, rank, he_params.plain_bits, x)
    res = Array.from_shares(
        jnp.asarray(
            y.reshape(orig_shape[:-1] + (out_features,)), dtype=x.share.dtype
        ),
        precision=x.precision,
        device=x.device,
    )
    if f_w > 0:
        res = res.trunc_pr(62, f_w)
    if bias is not None:
        res = res.add(bias)
    return res

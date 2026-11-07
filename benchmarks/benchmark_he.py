"""Hybrid HE-MPC linear layer benchmark (secure RNS-BFV backend, prix.he.bfv).

Part 1: direct client/server micro-benchmark of one (n x d) @ (d x m) product:
client encrypt, server evaluate (plaintext products + full masking +
re-randomization + flooding), client decrypt, and wire sizes.
Part 2: end-to-end 2PC `nn.Linear` with `mpc.he_linear=True` (weights owned by
rank 1) against the ordinary MPC matmul.

Usage:
    python benchmarks/benchmark_he.py [--n 16] [--d 768] [--m 768] [--skip-2pc]
"""

import argparse
import time

import numpy as np

import prix
import prix.he as he
import prix.nn as nn


def micro(n, d, m, f=16):
    """Benchmark single-matrix RNS-BFV client/server operations."""
    params = he.BFVParams()
    t = params.plain_modulus
    rng = np.random.default_rng()
    x = np.round(rng.normal(0, 1, size=(n, d)) * 2**f).astype(np.int64)
    W = np.round(rng.normal(0, 0.05, size=(d, m)) * 2**f).astype(np.int64)
    x0 = rng.integers(-(2**63), 2**63, size=(n, d), dtype=np.int64)
    x1 = x - x0
    wb = f + 4
    plan = he.plan_matmul(n, d, m, params, wb)

    t0 = time.perf_counter()
    client = he.BFVLinearClient(params)
    t_keygen = time.perf_counter() - t0
    server = he.BFVLinearServer(
        W, params, pk=client.public_key_wire(), weight_bits=wb
    )

    t0 = time.perf_counter()
    query = client.encrypt_matrix(x0 & (t - 1), plan)
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    reply, r = server.evaluate(query, x1 & (t - 1), plan)
    t_eval = time.perf_counter() - t0
    t0 = time.perf_counter()
    a = client.decrypt_shares(reply, plan)
    t_dec = time.perf_counter() - t0

    y = (a + r) & (t - 1)
    y = np.where(y >= t // 2, y - t, y)
    assert np.array_equal(y, x @ W), "HE matmul mismatch"
    up = query["c0"].nbytes + len(query["c1_seed"])
    down = reply["c0"].nbytes + reply["c1"].nbytes
    print(
        f"params: N={params.poly_degree} log2q={params.log_q:.1f} "
        f"t=2^{params.plain_bits} flood_bits={params.flood_bits}"
    )
    print(
        f"plan:   n_r={plan.n_r} d_c={plan.d_c} m_c={plan.m_c} "
        f"in_cts={plan.n_rb * plan.n_kc} out_cts={plan.n_rb * plan.n_jb} "
        f"log2(B)={np.log2(he.honest_noise_bound(plan, wb)):.1f} "
        f"flood=2^{he.flood_log_bound(params, plan, wb)}"
    )
    print(
        f"keygen {t_keygen * 1e3:.1f} ms | encrypt {t_enc * 1e3:.1f} ms | "
        f"evaluate {t_eval * 1e3:.1f} ms | decrypt {t_dec * 1e3:.1f} ms"
    )
    print(f"upload {up / 2**20:.2f} MiB | download {down / 2**20:.2f} MiB")


def two_party(n, d, m):
    """Benchmark end-to-end 2PC linear layer with HE vs MPC matmul."""
    import jax.numpy as jnp

    rng = np.random.default_rng()
    W = rng.normal(0, 0.05, size=(m, d)).astype(np.float32)
    X = rng.normal(0, 1, size=(n, d)).astype(np.float32)

    def bench(he_linear):
        from prix.config import cfg

        cfg.mpc.he_linear = he_linear
        try:
            lin = nn.Linear(d, m, bias=False)
            lin.weight = jnp.asarray(W)
            lin.make_private(src=1)
            x = prix.array(X, src=0)
            lin(x)  # warm-up (keys, jit)
            t0 = time.perf_counter()
            y = lin(x)
            dt = time.perf_counter() - t0
            return dt, np.asarray(y.reconstruct())
        finally:
            cfg.mpc.he_linear = False

    ref = X @ W.T
    for name, flag in (("MPC matmul", False), ("HE linear", True)):
        dt, out = prix.run(bench, flag, world_size=2)
        print(
            f"{name:<12} {dt * 1e3:9.1f} ms   "
            f"max|err| = {np.abs(out - ref).max():.2e}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--m", type=int, default=768)
    ap.add_argument("--skip-2pc", action="store_true")
    args = ap.parse_args()
    import provenance

    # Cost benchmark: explicit opt-in (the lift's DCF keys).
    provenance.use_simulated_dealer()
    print(
        f"--- [1] micro-benchmark ({args.n}x{args.d}) @ ({args.d}x{args.m}) ---"
    )
    micro(args.n, args.d, args.m)
    if not args.skip_2pc:
        print("--- [2] end-to-end 2PC nn.Linear ---")
        two_party(args.n, args.d, args.m)

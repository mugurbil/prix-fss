import time
import numpy as np
import jax.numpy as jnp
import prix
import prix.nn as nn
import prix.he as he

print("================================================================================")
print("PRI-X HYBRID HE-MPC BENCHMARK SUITE: LEVEL 1 vs LEVEL 2/3 vs LEVEL 4 (SEAL)")
print("================================================================================")

# -----------------------------------------------------------------------------
# Part 1: Microbenchmark on (128, 128) Linear Projection
# -----------------------------------------------------------------------------
Din, Dout = 128, 128
rng = np.random.default_rng(42)
W = rng.integers(-20, 20, size=(Din, Dout), dtype=np.int64)
x = rng.integers(-50, 50, size=Din, dtype=np.int64)

print(f"\n--- [1] Microbenchmark: D_in={Din}, D_out={Dout} ---")

# --- Level 1: Scalar BFV ---
params_l1 = he.BFVParams(poly_degree=1024, plain_modulus=65536, seed=42)
client_l1 = he.BFVLinearClient(params_l1)
server_l1 = he.BFVLinearServer(W, params_l1)

t0 = time.perf_counter()
cts_l1 = client_l1.encrypt_vector(x, packing="scalar")
t_enc_l1 = (time.perf_counter() - t0) * 1000
wire_l1_kb = sum(ct.c0.nbytes + ct.c1.nbytes for ct in cts_l1) / 1024

t0 = time.perf_counter()
masked_cts_l1, server_r_l1 = server_l1.evaluate_linear(cts_l1, packing="scalar")
t_eval_l1 = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
client_shares_l1 = client_l1.decrypt_shares(masked_cts_l1, packing="scalar")
t_dec_l1 = (time.perf_counter() - t0) * 1000
t_total_l1 = t_enc_l1 + t_eval_l1 + t_dec_l1

# --- Level 2/3: Cheetah SIMD + Negacyclic NTT (Python/NumPy) ---
params_l2 = he.BFVParams(poly_degree=1024, plain_modulus=65536, packing="coefficient", seed=42)
client_l2 = he.BFVLinearClient(params_l2)
server_l2 = he.BFVLinearServer(W, params_l2)

t0 = time.perf_counter()
cts_l2 = client_l2.encrypt_vector(x, packing="coefficient")
t_enc_l2 = (time.perf_counter() - t0) * 1000
wire_l2_kb = sum(ct.c0.nbytes + ct.c1.nbytes for ct in cts_l2) / 1024

t0 = time.perf_counter()
masked_cts_l2, server_r_l2 = server_l2.evaluate_linear(cts_l2, packing="coefficient")
t_eval_l2 = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
client_shares_l2 = client_l2.decrypt_shares(masked_cts_l2, packing="coefficient")
t_dec_l2 = (time.perf_counter() - t0) * 1000
t_total_l2 = t_enc_l2 + t_eval_l2 + t_dec_l2

# --- Level 4: Microsoft SEAL C++ (TenSEAL AVX-512) ---
params_l4 = he.SEALParams(poly_modulus_degree=4096, plain_modulus=1073750017, seed=42)
client_l4 = he.SEALLinearClient(params_l4)
pub_ctx_bytes = client_l4.export_public_context()
server_l4 = he.SEALLinearServer(W, pub_ctx_bytes, params_l4)

t0 = time.perf_counter()
ct_bytes_l4 = client_l4.encrypt(x)
t_enc_l4 = (time.perf_counter() - t0) * 1000
wire_l4_kb = len(ct_bytes_l4) / 1024

t0 = time.perf_counter()
masked_bytes_l4, server_r_l4 = server_l4.evaluate_linear(ct_bytes_l4, is_1d=True)
t_eval_l4 = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
client_shares_l4 = client_l4.decrypt_shares(masked_bytes_l4, is_1d=True)
t_dec_l4 = (time.perf_counter() - t0) * 1000
t_total_l4 = t_enc_l4 + t_eval_l4 + t_dec_l4

print(f"{'Metric':<25} | {'Level 1 (Scalar)':<18} | {'Level 2/3 (Cheetah)':<20} | {'Level 4 (SEAL C++)':<20}")
print("-" * 90)
print(f"{'Ciphertexts (Client->Srv)':<25} | {len(cts_l1):<18} | {len(cts_l2):<20} | {'1 (tensor)':<20}")
print(f"{'Upload Size (KB)':<25} | {wire_l1_kb:<18.1f} | {wire_l2_kb:<20.1f} | {wire_l4_kb:<20.1f}")
print(f"{'Client Encrypt (ms)':<25} | {t_enc_l1:<18.2f} | {t_enc_l2:<20.2f} | {t_enc_l4:<20.2f}")
print(f"{'Server Evaluate (ms)':<25} | {t_eval_l1:<18.2f} | {t_eval_l2:<20.2f} | {t_eval_l4:<20.2f}")
print(f"{'Client Decrypt (ms)':<25} | {t_dec_l1:<18.2f} | {t_dec_l2:<20.2f} | {t_dec_l4:<20.2f}")
print(f"{'Total Compute (ms)':<25} | {t_total_l1:<18.2f} | {t_total_l2:<20.2f} | {t_total_l4:<20.2f}")
print(f"{'Upload Comm Reduction':<25} | {'1.0x (baseline)':<18} | {wire_l1_kb/wire_l2_kb:<20.1f}x | {wire_l1_kb/wire_l4_kb:<20.1f}x")
print(f"{'Encrypt Speedup':<25} | {'1.0x (baseline)':<18} | {t_enc_l1/t_enc_l2:<20.1f}x | {t_enc_l1/t_enc_l4:<20.1f}x")

# -----------------------------------------------------------------------------
# Part 2: End-to-End 2PC Distributed Linear Layer Evaluation
# -----------------------------------------------------------------------------
print("\n--- [2] End-to-End 2PC Distributed Evaluation (prix.run, world_size=2) ---")

# Realistic neural network range: activations in [-1, 1], weights in [-2, 2]
rng_2pc = np.random.default_rng(123)
W_nn = rng_2pc.integers(-2, 3, size=(Din, Dout), dtype=np.int64)
x_nn = rng_2pc.uniform(-1.0, 1.0, size=(1, Din)).astype(np.float32)

def bench_2pc(backend_name):
    from prix.config import cfg
    import prix.communicator as comm

    def _worker():
        c = comm.get()
        cfg.mpc.he_linear = True
        cfg.mpc.he_backend = backend_name
        cfg.mpc.he_packing = "coefficient"

        linear = nn.Linear(Din, Dout, bias=False)
        linear._plaintext_weight = jnp.asarray(W_nn.T, dtype=jnp.float32)
        linear.weight = jnp.asarray(W_nn.T, dtype=jnp.float32)
        linear.encrypt()

        x_enc = prix.array(x_nn, src=0)

        # Warmup
        _ = linear(x_enc)

        # Benchmark 5 iterations
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            y = linear(x_enc)
        t_elapsed = (time.perf_counter() - t0) / iters * 1000

        rec = y.reconstruct()
        cfg.mpc.he_linear = False
        return t_elapsed, np.asarray(rec)

    times_and_res = prix.run(_worker, world_size=2)
    return times_and_res[0], times_and_res[1]

# Baseline standard MPC (Beaver triples / Secret sharing)
def bench_2pc_standard():
    from prix.config import cfg
    def _worker():
        cfg.mpc.he_linear = False
        linear = nn.Linear(Din, Dout, bias=False)
        linear._plaintext_weight = jnp.asarray(W_nn.T, dtype=jnp.float32)
        linear.weight = jnp.asarray(W_nn.T, dtype=jnp.float32)
        linear.encrypt()

        x_enc = prix.array(x_nn, src=0)

        # Warmup
        _ = linear(x_enc)

        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            y = linear(x_enc)
        t_elapsed = (time.perf_counter() - t0) / iters * 1000
        rec = y.reconstruct()
        return t_elapsed, np.asarray(rec)

    return prix.run(_worker, world_size=2)

t_std, res_std = bench_2pc_standard()
t_seal, res_seal = bench_2pc("seal")
t_bfv, res_bfv = bench_2pc("bfv")

expected = x_nn @ W_nn.astype(np.float32)

print(f"{'Evaluation Mode':<35} | {'2PC Latency (ms)':<20} | {'Max Abs Error':<15}")
print("-" * 75)
print(f"{'Standard MPC (Beaver triples/FSS)':<35} | {t_std:<20.2f} | {np.max(np.abs(res_std - expected)):<15.2e}")
print(f"{'Hybrid HE Level 4 (Microsoft SEAL C++)':<35} | {t_seal:<20.2f} | {np.max(np.abs(res_seal - expected)):<15.2e}")
print(f"{'Hybrid HE Level 2/3 (Cheetah NTT)':<35} | {t_bfv:<20.2f} | {np.max(np.abs(res_bfv - expected)):<15.2e}")

print("\n================================================================================")
print("BENCHMARK COMPLETED SUCCESSFULLY!")
print("================================================================================")

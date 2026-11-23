# PriX API Reference

## 1. Top-Level Functions (`import prix`)

### Execution & Initialization
- **`@prix.mpc.run_multiprocess(world_size=2, mode=None, device=None, cfg_file=None, start_method=None, transport=None, tls=None)`** *(also `@prix.run_multiprocess`)*
  Decorator that spawns `world_size` MPC processes (plus the online dealer process of the default `"online"` dealer mode), initializes PriX with the specified `mode` (see [Modes](modes_and_configuration.md)), executes the decorated function, and returns Party 0's return value to the caller.
- **`prix.run(fn, *args, world_size=2, mode=None, device=None, cfg_file=None, timeout=None, start_method=None, transport=None, tls=None, network=None, dealer=None, pin_cores=None, **kwargs)`**
  Functional equivalent of `@prix.mpc.run_multiprocess`: runs `fn(*args, **kwargs)` across `world_size` MPC parties and returns Party 0's result.
  - With the default dealer (`mpc.dealer: "online"`) and two or more parties it also starts the online dealer process (rank `world_size`); with `mpc.dealer: "files"` or `"simulated"` it does not; with `dealer=prix.dealer.Job(...)` it sets `mpc.dealer: "offline"` and runs `OfflineDealerServer` at rank `world_size`.
  - `network="lan" | "wan" | (latency_ms, bandwidth_mbps)` emulates a network between the local processes (`"lan"`: 0.1 ms one-way, 10 Gbit/s; `"wan"`: 20 ms, 100 Mbit/s; see [Transports](transports.md#emulating-lan-and-wan-on-one-machine)).
  - `dealer=prix.dealer.Job(trace, n)` runs an offline dealer process ([Dealers](dealer.md)).
  - `pin_cores=True` (or `PRIX_PIN_CORES=1`) gives every local process a disjoint CPU set and sizes its thread pools; `prix.runtime.runtime_env()` reports the placement.
  - If a process fails, `prix.run` terminates the others and raises the original exception, with the process's traceback as `__cause__`. Exception types other than common builtins, and processes that die without reporting (such as `os._exit` or being killed), raise `RuntimeError`.
  - The child processes never reuse a PriX session of the parent (an inherited or imported session is dropped), so `prix.run(..., world_size=2)` after `prix.init()` in the same process still runs two parties.
- **Process start method (`start_method=`)**: accepted by `prix.run`, `@prix.mpc.run_multiprocess` and `MultiProcessLauncher`; can also be set with the `PRIX_START_METHOD` environment variable.
  - `"auto"` (the default) **forks** the MPC parties. Forking is fast and works with functions defined in notebooks.
  - If JAX has already run computations in the calling process, forking can deadlock the children. In that case `"auto"` switches to **`spawn`**: the function and its arguments are serialized with `cloudpickle`, and the parent's `prix.cfg` settings (including `temp_override`) are copied to the children. This adds about 2 s of startup per run.
  - `"fork"`, `"spawn"` and `"forkserver"` force a specific method.
  - Plain scripts that use `spawn` must put their top-level code under `if __name__ == "__main__":`.
- **Transport (`transport=`, `tls=`)**: accepted by `prix.run`, `@prix.mpc.run_multiprocess` and `MultiProcessLauncher`; the default can be set with `PRIX_TRANSPORT`.
  - `"tcp"` (default): direct peer-to-peer TCP over loopback, the same code path as a multi-host deployment, authenticated with a random per-run session secret. `tls={"certfile", "keyfile", "cafile"}` enables mutual TLS with certificates bound to ranks (CN/SAN `prix-rank-{rank}` or pinned `fingerprints`); use `{rank}` in `certfile`/`keyfile`, since every process, including the dealer, needs its own certificate. See [Transports](transports.md).
  - `"shm"`: shared memory between local processes, a single-host simulation shortcut.
- **`prix.set_mode(mode, device=None, overrides=None)`**
  Switches PriX's active configuration preset (`"spline"`, `"sigma"`, `"fusefss"`, `"wave"`, `"grotto"`, `"curl"`, `"poly"`, `"shaft"`, `"crypten"`), applies `overrides`, and refreshes the lookup tables if already initialized. Inside a running session it keeps the session's `mpc.dealer` and `mpc.simulated_dealer` (the randomness source is fixed at `prix.init`).
- **`prix.init(rank=0, world_size=1, mailbox=None, barrier=None, device=None, cfg_file=None, mode=None, overrides=None, transport=None, peers=None, tls=None, session=None, network=None, timeout=None)`**
  Initializes the communicator, PRNG streams, lookup tables, and the `OnlineDealer` client for a single worker process. For multi-host runs pass `transport="tcp"`, `peers` (one `"host:port"` per process in rank order: parties, then the dealer if `mpc.dealer in ("online", "offline")`) and a shared `session` secret of at least 16 characters (or `PRIX_SESSION`).
  - Raises for the simulated dealer (`mpc.dealer: "simulated"`) with two or more parties unless `mpc.simulated_dealer` or `PRIX_SIMULATED_DEALER=1` opts in; a single party (`world_size=1`) silently uses `SimulatedDealer`.
  - Raises for an unknown or non-cryptographic PRG (only `auto`, `aes128-ni`, `chacha12` and `siphash24` are accepted), or if the parties' resolved PRG tags disagree (unless all asked for `"auto"`, in which case they fall back to ChaCha).
  - Raises for the removed insecure local truncations (`encoder.truncation: "crypten"`, `encoder.truncation: "local"`, `encoder.lut_indexing: "crypten"`).
  - If PriX is already initialized in this process with a different `rank`/`world_size`, it raises (call `prix.uninit()` first); with the same values it is a no-op.
- **`prix.security_profile()`**
  The security-relevant settings of the current session as a dict: `dealer`, `simulated_dealer`, `plaintext_transport`, `tls_verify_rank`, `he_linear`, `he_insecure_toy`, `ring_probe`, `range_probe`, `debug_mode`, `secure`, `prng`, `prng_effective`, `fss_prg`, `fss_prg_effective`, `fss_prg_rounds`, `seed_bits`, `world_size`, `aes`, `runtime` (= `prix.runtime.runtime_env()`). See [Security](security.md#prixsecurity_profile).
- **`prix.runtime.runtime_env()`**
  Process placement of the calling process: `pinned`, `pinned_cpus`, `affinity`, `n_cpus`, `intra_op_threads`, `XLA_FLAGS`, `OMP_NUM_THREADS`, `transport`, `net_latency_ms`, `net_bandwidth_mbps`.
- **`prix.serve(rank, world_size, cfg_file=None, mode=None, dealer=None, **transport_kwargs)`**
  Runs a dealer helper process in a multi-host deployment and returns when the parties shut down: the online dealer (`mpc.dealer: "online"`, rank `world_size`) or the offline dealer (`mpc.dealer: "offline"`, rank `world_size` with `dealer=prix.dealer.Job(...)`).
- **`prix.uninit()`**
  Tears down active communicator and client connections.

### Tensor Creation & Manipulation
- **`prix.array(array, src=0, precision=None, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shares `array` from party `src` across all parties.
- **`prix.is_private_array(obj)`**
  Returns `True` if `obj` is a secret-shared `prix.Array`.
- **`prix.zeros(*sizes, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared tensor of zeros.
- **`prix.ones(*sizes, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared tensor of ones.
- **`prix.full(size, fill_value, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared tensor filled with `fill_value`.
- **`prix.arange(*args, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared 1-D range tensor.
- **`prix.eye(n, m=None, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared 2-D identity matrix.
- **`prix.rand(*sizes, device=None, ptype=prix.mpc.arithmetic)`**
  Secret-shared uniform random tensor in $[0, 1)$.
- **`prix.randn(*sizes, device=None)`**
  Secret-shared standard normal $\mathcal{N}(0, 1)$ random tensor (Box–Muller).
- **`prix.cat(tensors, dim=0)`** / **`prix.stack(tensors, dim=0)`**
  Concatenates or stacks a list of `prix.Array` tensors along `dim`.
- **`prix.where(condition, input_tensor, other)`**
  Private multiplexer selecting `input_tensor` where `condition == 1` and `other` where `condition == 0`.

---

## 2. Secret-Shared Tensor (`prix.Array`)

### Reconstruction & Conversion
- **`tensor.reconstruct(dst=None)`**: Reconstructs and decodes the fixed-point secret-shared tensor (decoded in float64, so values with $|x| < 2^{53-f}$ are exact).
- **`tensor.reveal(dst=None)`**: Reveals the raw 64-bit integer ring element without fixed-point downscaling.
- **`tensor.to(ptype, ...)`**: Converts between `prix.mpc.arithmetic` ($\mathbb{Z}_{2^{64}}$) and `prix.mpc.binary` ($\mathbb{Z}_2^{64}$) secret shares (`A2B` / `B2A`).

### Arithmetic & Matrix Operations
- **`+`, `-`, `*`, `@` (`matmul`), `/`, `**` (`pow`), `square()`**: Private and mixed public-private arithmetic and matrix multiplication.
- **`sum(dim=None, keepdim=False)`**, **`mean(dim=None, keepdim=False)`**, **`var(dim=None, unbiased=True, keepdim=False)`**: Reductions along any axis.
- **`cumsum(dim=0)`**, **`trace()`**, **`dot(y)`**, **`ger(y)`**: Linear algebra utilities.

### Nonlinear Activations & Math Functions
- **Elementwise Math**: `exp()`, `log()`, `reciprocal()`, `sqrt()`, `inv_sqrt()`, `abs()`, `sign()`, `cos()`, `sin()`, `cossin()`, `erf()`, `polynomial(coeffs)`
- **Activations**: `relu()`, `gelu()`, `silu()`, `sigmoid()`, `tanh()`, `hardtanh(min_value=-1, max_value=1)`, `softmax(dim=-1)`, `log_softmax(dim=-1)`
- **Normalizations**: `layernorm(weight=None, bias=None, eps=1e-5)` (for RMSNorm use `nn.RMSNorm`)
- **Comparisons & Extremes**: `>`, `>=`, `<`, `<=`, `==`, `!=`, `max(dim=None, keepdim=False)`, `min(dim=None, keepdim=False)`, `argmax(dim=None, keepdim=False)`, `argmin(dim=None, keepdim=False)`

### Shape & Indexing Operations
- `reshape(*shape)`, `view(*shape)`, `transpose(dim0, dim1)`, `permute(*dims)`, `T`, `squeeze(dim=None)`, `unsqueeze(dim)`, `flatten(start_dim=0, end_dim=-1)`, `expand(*sizes)`, `repeat(*sizes)`, `roll(shifts, dims=None)`, `flip(dims)`, `pad(pad, mode="constant", value=0)`, `split(split_size, dim=0)`, `chunk(chunks, dim=0)`, `gather(dim, index)`, `take(index, dimension=None)`, `narrow(dim, start, length)`
- **`evaluate_embed(embed, method=None)`**: Embedding lookup at secret-shared indices on a public (`jax.Array` / `np.ndarray`, 1 online round) or secret-shared (`prix.Array`, 2 online rounds) `(vocab_size, embed_dim)` table. `method` (`None` / `"auto"` | `"fss"` | `"arithmetic"`) selects between 2-party FSS full-domain arithmetic DPF ($O(N \log V)$ keys) and $n$-party arithmetic one-hot Beaver lookup ($O(NV)$ preprocessing).

---

## 3. Neural Network Modules (`import prix.nn as nn`)

All modules inherit from `prix.nn.Module` and support `.make_private(src=0)`, `.make_public()`, `.state_dict()`, `.load_state_dict(state_dict)`, `.parameters()`, and `__call__(*args, **kwargs)`. `src` names the party that owns the weights (0 or 1; under the real dealers static weights cost a one-time opening of $W - b$ per weight, see [Offline dealer](dealer.md#static-weights)); HE linear layers (`mpc.he_linear: True`) require `.make_private(src=1)` (the HE server owns the weights).

- **Containers**: `nn.Module`, `nn.Sequential`, `nn.ModuleList`, `nn.ModuleDict`
- **Linear & Embeddings**: `nn.Linear(in_features, out_features, bias=True)`, `nn.Embedding(vocab_size, embed_dim, method=None)` (supports both 2-party FSS DPF and arithmetic one-hot lookups on public or `.make_private()` tables)
- **Convolutions & Pooling**: `nn.Conv1d`, `nn.Conv2d`, `nn.AvgPool2d`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, `nn.AdaptiveMaxPool2d`
- **Normalizations**: `nn.LayerNorm(normalized_shape, eps=1e-5, bias=True)`, `nn.RMSNorm(dim, eps=1e-5)`
- **Attention**: `nn.MultiheadAttention(embed_dim, num_heads, bias=True)`: `forward(query, key=None, value=None, attn_mask=None)` takes `(batch, seq, embed_dim)` inputs and returns only the attention output; `attn_mask` is a public additive mask. Inference only (no attention dropout).
- **Activations**: `nn.ReLU`, `nn.ReLU6`, `nn.GELU`, `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.Hardtanh`, `nn.Softmax(dim=-1)`, `nn.LogSoftmax(dim=-1)`
- **Other**: `nn.Identity`, `nn.Dropout`, `nn.MatMul`, `nn.Parameter`

Layers also accept plaintext NumPy/JAX arrays (computed exactly), which gives a plaintext reference for checking MPC accuracy with the same weights. Losses, `Flatten` and `BatchNorm` are not provided.

---

## 4. Communication-Computation Overlap & Pipelining (`import prix.distributed.pipeline`)

- **`prix.communicator.AsyncCommHandle`**: Non-blocking handle returned by communicators when `async_op=True`. Exposes `.wait()` (blocks until transfer is complete and returns the payload) and `.is_completed()` (returns boolean completion status without blocking).
- **`tensor.reveal(dst=None, async_op=False)` / `tensor.reconstruct(dst=None, async_op=False)`**: Asynchronous reveal and reconstruction primitives returning an `AsyncCommHandle`.
- **`prix.distributed.pipeline.pipelined_linear(x_microbatches, weight, bias=None)`**: Double-buffered linear layer evaluation ($x W^T + b$). Launches the Beaver difference network exchange for micro-batch $k$ concurrently while the local accelerator computes the matrix multiplication and combine operations for micro-batch $k-1$.
- **`prix.distributed.pipeline.MicroBatchPipeline(num_microbatches=2, dim=0)`**: High-level pipeline scheduler (`pipeline.run(fn, x, dim=0)` or context manager `with MicroBatchPipeline(num_microbatches=4):`) that splits batches into micro-batches across `nn.Linear`, `coalesced_linear`, and `LoRALinear` in both inference and reverse-mode autograd (`loss.backward()`), while keeping elementwise nonlinearities batch-fused.
- **`prix.distributed.pipeline.execute_with_pipeline(pipe, x, weight, bias=None)`**: Executes a secret-shared linear projection under `pipe` with reverse-mode autograd support.
- **`prix.distributed.pipeline.benchmark_overlap(fn_sync, fn_pipelined, warmup=2, repeat=5)`**: Utility to measure and report wall-clock speedup and time saved from communication-computation overlap.

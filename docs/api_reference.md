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
  - `device=` places local parties on `"cpu"`, `"cuda"`, `"rocm"`, `"tpu"`, `"metal"` (or `"mps"` on Apple Silicon), or an explicit per-party list such as `["tpu:0", "cpu"]`, `["rocm:0", "rocm:1"]`, or `["metal", "cpu"]`; `None` auto-places parties on TPU chips when present (else uses `PRIX_DEVICE` or the default JAX backend). See [Supported hardware](hardware.md).
  - If a process fails, `prix.run` terminates the others and raises the original exception, with the process's traceback as `__cause__`. Exception types other than common builtins, and processes that die without reporting (such as `os._exit` or being killed), raise `RuntimeError`.
  - The child processes never reuse a PriX session of the parent (an inherited or imported session is dropped), so `prix.run(..., world_size=2)` after `prix.init()` in the same process still runs two parties.
- **`prix.simulate(fn, *args, world_size=2, mode=None, overrides=None, dealer=None, seed=None, trace_comm=False, timeout=None, return_all=False, **kwargs)`**
  Single-process multi-threaded MPC simulator for fast local development, closures/lambdas, and notebooks (sub-second startup, no `spawn` overhead). Each party runs in its own thread with thread-local config, PRNG, dealer, and communicator isolation; when `dealer="online"` (default), `OnlineDealerServer` also runs in a thread. `seed=int` derives reproducible debug seeds; `trace_comm=True` enables `prix.RankDesyncError` callsite/shape mismatch and deadlock diagnostics. **Debug only:** `prix.security_profile()` always reports `inproc_transport=True` and `secure=False`. Use `prix.run()` for benchmarks and real process isolation.
- **`prix.register_approximation(fn_name, method_name, handler=None, *, params=(), defaults=None, backward=None, two_party_only=False, overwrite=False)`** / **`prix.unregister_approximation(fn_name, method_name)`** / **`prix.list_approximations(fn_name=None)`**
  Register, remove, or inspect custom nonlinearity methods without modifying PriX internals (see [Extending PriX](extending_prix.md)).
- **`prix.register_preset(name, config_or_path=None, *, base="default", overwrite=False)`** / **`prix.unregister_preset(name)`** / **`prix.list_presets()`**
  Register, remove, or list named presets (built-in and user-registered).
- **`prix.dealer.register_correlation(name, fn=None, *, key_bits=None, two_party_only=False, overwrite=False)`** / **`prix.dealer.unregister_correlation(name)`** / **`prix.dealer.list_correlations()`**
  Register a custom correlated-randomness primitive automatically available on `OnlineDealerServer`, `OnlineDealer`, `SimulatedDealer`, `ReplayDealer`, offline bundle record/replay, and `estimate_cost()` via `getattr(prix.get_dealer(), name)(...)` (for example, `name="generate_cube_triple"`). Plugins can compose over PriX's shared accelerated primitives in `prix.fss` (`dpf_gen_jit`/`dpf_eval_lt_jit`, `dcf_gen_arith_jit`/`dcf_eval_arith_jit`, `vdcf_gen_jit`/`vdcf_eval_jit`, `dpf_one_hot_gen_jit`/`dpf_one_hot_eval_jit`), `prix.protocols` (`lut_dot`, `bior_lut_dot`), and `prix.step` (see [Extending PriX](extending_prix.md#3b-accelerated-primitives--custom-kernel-boundaries)).
- **`prix.RankDesyncError`**
  Raised when parties diverge in collective op type, payload shape/dtype, or deadlock under `debug.trace_comm` / `prix.simulate(..., trace_comm=True)`.
- **Process start method (`start_method=`)**: accepted by `prix.run`, `@prix.mpc.run_multiprocess` and `MultiProcessLauncher`; can also be set with the `PRIX_START_METHOD` environment variable.
  - `"auto"` (the default) **forks** the MPC parties. Forking is fast and works with functions defined in notebooks.
  - If JAX has already run computations in the calling process, forking can deadlock the children. In that case `"auto"` switches to **`spawn`**: the function and its arguments are serialized with `cloudpickle`, and the parent's `prix.cfg` settings (including `temp_override`) are copied to the children. This adds about 2 s of startup per run.
  - `"fork"`, `"spawn"` and `"forkserver"` force a specific method.
  - Plain scripts that use `spawn` must put their top-level code under `if __name__ == "__main__":`.
- **Transport (`transport=`, `tls=`)**: accepted by `prix.run`, `@prix.mpc.run_multiprocess` and `MultiProcessLauncher`; the default can be set with `PRIX_TRANSPORT`.
  - `"tcp"` (default): direct peer-to-peer TCP over loopback, the same code path as a multi-host deployment, authenticated with a random per-run session secret. `tls={"certfile", "keyfile", "cafile"}` enables mutual TLS with certificates bound to ranks (CN/SAN `prix-rank-{rank}` or pinned `fingerprints`); use `{rank}` in `certfile`/`keyfile`, since every process, including the dealer, needs its own certificate. See [Transports](transports.md).
  - `"shm"`: shared memory between local processes, a single-host simulation shortcut.
- **`prix.set_mode(mode, device=None, overrides=None)`**
  Switches PriX's active configuration preset (`"spline"`, `"sigma"`, `"fusefss"`, `"wave"`, `"grotto"`, `"step"`, `"curl"`, `"poly"`, `"shaft"`, `"crypten"`), applies `overrides`, and refreshes the lookup tables if already initialized. Inside a running session it keeps the session's `mpc.dealer` and `mpc.simulated_dealer` (the randomness source is fixed at `prix.init`).
- **`prix.init(rank=0, world_size=1, mailbox=None, barrier=None, device=None, cfg_file=None, mode=None, overrides=None, transport=None, peers=None, tls=None, session=None, network=None, timeout=None)`**
  Initializes the communicator, PRNG streams, lookup tables, and the `OnlineDealer` client for a single worker process. For multi-host runs pass `transport="tcp"`, `peers` (one `"host:port"` per process in rank order: parties, then the dealer if `mpc.dealer in ("online", "offline")`) and a shared `session` secret of at least 16 characters (or `PRIX_SESSION`).
  - Raises for the simulated dealer (`mpc.dealer: "simulated"`) with two or more parties unless `mpc.simulated_dealer` or `PRIX_SIMULATED_DEALER=1` opts in; a single party (`world_size=1`) silently uses `SimulatedDealer`.
  - Raises for an unknown or non-cryptographic PRG (only `auto`, `aes128-ni`, `chacha12` and `siphash24` are accepted), or if the parties' resolved PRG tags disagree (unless all asked for `"auto"`, in which case they fall back to ChaCha).
  - Raises for the removed insecure local truncations (`encoder.truncation: "crypten"`, `encoder.truncation: "local"`, `encoder.lut_indexing: "crypten"`).
  - If PriX is already initialized in this process with a different `rank`/`world_size`, it raises (call `prix.uninit()` first); with the same values it is a no-op.
- **`prix.security_profile()`**
  The security-relevant settings of the current session as a dict: `dealer`, `simulated_dealer`, `plaintext_transport`, `tls_verify_rank`, `he_linear`, `he_insecure_toy`, `inproc_transport`, `deterministic_seed`, `plaintext_diff`, `trace_comm`, `ring_probe`, `range_probe`, `debug_mode`, `secure`, `prng`, `prng_effective`, `fss_prg`, `fss_prg_effective`, `fss_prg_rounds`, `seed_bits`, `world_size`, `aes`, `metal`, `runtime` (= `prix.runtime.runtime_env()`). See [Security](security.md#prixsecurity_profile).
- **`prix.runtime.runtime_env()`**
  Process placement of the calling process: `pinned`, `pinned_cpus`, `affinity`, `n_cpus`, `intra_op_threads`, `XLA_FLAGS`, `OMP_NUM_THREADS`, `transport`, `net_latency_ms`, `net_bandwidth_mbps`, `accelerator`.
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
- **`evaluate_lut(lut)`** / **`evaluate_bior_lut(luts, scale, bias)`**: Evaluate 1D Haar or Biorthogonal `(5,3)` wavelet lookup tables on secret-shared indices (backed by `prix.protocols.lut_dot` / `bior_lut_dot` and Wave/SIGMA FSS paths when active).
- **`evaluate_embed(embed, method=None)`**: Embedding lookup at secret-shared indices on a public (`jax.Array` / `np.ndarray`) or secret-shared (`prix.Array`) `(vocab_size, embed_dim)` table. `method` (`None` / `"auto"` | `"fss"` | `"f2"` | `"arithmetic"`) selects among 2-party FSS full-domain arithmetic DPF ($O(N \log V)$ keys, 1 round public / 2 rounds private), $N$-party perfectly secure $\mathbb{F}_2$ 1-bit one-hot with output-only B2A (default for non-FSS modes and $N \ge 3$; controlled by `mpc.embed_int_bits` and `mpc.embed_b2a`), and $N$-party 64-bit arithmetic one-hot Beaver lookup ($O(NV)$ preprocessing).

---

## 3. Neural Network Modules (`import prix.nn as nn`)

All modules inherit from `prix.nn.Module` and support `.make_private(src=0)`, `.make_public()`, `.state_dict()`, `.load_state_dict(state_dict)`, `.parameters()`, and `__call__(*args, **kwargs)`. `src` names the party that owns the weights (0 or 1; under the real dealers static weights cost a one-time opening of $W - b$ per weight, see [Offline dealer](dealer.md#static-weights)); HE linear layers (`mpc.he_linear: True`) require `.make_private(src=1)` (the HE server owns the weights).

- **Containers**: `nn.Module`, `nn.Sequential`, `nn.ModuleList`, `nn.ModuleDict`
- **Linear & Embeddings**: `nn.Linear(in_features, out_features, bias=True)`, `nn.Embedding(vocab_size, embed_dim, method=None)` (supports 2-party FSS DPF, $N$-party $\mathbb{F}_2$ one-hot, and arithmetic one-hot lookups on public or `.make_private()` tables)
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
- **`prix.distributed.pipeline.pipelined_linear(x_microbatches, weight, bias=None)`**: Double-buffered linear layer evaluation ($x W^T + b$). Launches the Beaver difference network exchange for micro-batch $k$ concurrently while the local accelerator computes the matrix multiplication, combine, and interactive truncation (`sigma_ars`, `step_ars`, `prob`) for micro-batch $k-1$. Dynamic weights share one Beaver difference opening $\delta = W^T - b$ across all micro-batches.
- **`prix.distributed.pipeline.MicroBatchPipeline(num_microbatches=2, dim=0)`**: Whole-model staggered micro-batch pipeline scheduler. `pipeline.run(fn, x, dim=0)` and `with MicroBatchPipeline(num_microbatches=4):` (during inference) run `num_microbatches` deterministic lanes so every layer—linear projections, attention, LayerNorm, Softmax, activations, and truncations—overlaps network round-trips with local compute without changing dealer call order or security semantics. `pipeline.run_training_step(model, loss_fn, x, y, optimizer=None, dim=0)` staggers full forward + backward training steps across micro-batches, sharing one dynamic-weight opening $\delta = W - b$ per layer and truncating accumulated weight gradients `dW` once across all micro-batches.
- **`prix.distributed.pipeline.execute_with_pipeline(pipe, x, weight, bias=None)`**: Executes a secret-shared linear projection under `pipe` with reverse-mode autograd support.
- **`prix.distributed.pipeline.benchmark_overlap(fn_sync, fn_pipelined, warmup=2, repeat=5)`**: Utility to measure and report wall-clock speedup and time saved from communication-computation overlap.

---

## 5. Research Diagnostics (`import prix.diagnostics`)

- **`prix.diagnostics.breakdown(root=None, *, sync=False)`**: Context manager that attributes exact communication rounds, online bytes, preprocessing key bytes (`preproc_bytes_l128`), and wall-clock time hierarchically across `prix.nn.Module` trees and protocol primitives (`matmul`, `trunc`, `gelu`, `softmax`, `cmp.*`, `lut`, etc.). The resulting `CostBreakdown` (`bd.result`) supports `.summary(by="op"|"module"|"tree", fmt="text"|"markdown")`, `.to_latex()`, `.to_dict()`, and `.to_json()`.
- **`prix.diagnostics.cost_scope(name)`**: Context manager to add custom scopes inside `breakdown()`.
- **`prix.diagnostics.estimate_cost(fn_or_model, *input_specs, world_size=2, mode=None, modes=None, overrides=None, network=None, hardware=None, masked_weights=None, weight_src=None)`**: Zero-compute symbolic cost estimator executing real `nn.Module`s, presets, overrides, and custom plugins on 0-byte `_MetaShare` descriptors. Matches real online rounds, online bytes, and preprocessing key bytes with exact parity; accepts `modes=[...]` for a side-by-side `MultiModeCostReport` and `network="lan"|"wan"|(rtt_ms, bandwidth_mbps)` for analytical communication latency.
- **`prix.diagnostics.meta_init()`**: Context manager that allocates 0-byte `_MetaShare` parameters during `nn.Module` instantiation so billion-parameter models can be passed to `estimate_cost()` in milliseconds.
- **`prix.diagnostics.diff_plaintext(model_fn, input_fn, *, mode=None, world_size=2, overrides=None, reference_dtype="float64", seed=0)`**: Runs a plaintext reference (`"float64"` default or `"float32"`) and a `prix.simulate()` MPC pass, returning a `PlaintextDiffReport` with per-layer `MAE`, `RMSE`, `MaxAbs`, `RelL2`, `CosSim`, `max_ulp`, value ranges, `.summary(fmt="text"|"markdown")`, `.first_divergence(max_abs=..., rel_l2=..., min_cos=...)`, `.to_dict()`, and `.to_json()`.
- **`prix.diagnostics.compare_plaintext(private_model, plain_model=None, *, reference_dtype="float64")`**: Context manager for in-session layer-by-layer plaintext comparison (debug-only: reveals intermediate shares and sets `security_profile()["plaintext_diff"] = True`, `secure = False`).
- **`prix.register_comparison(name, ltz=None, *, eqz=None, relu=None, ltz_and_abs_lt=None, lt_multi=None, max_pairwise=None, two_party_only=False, overwrite=False)`** / **`unregister_comparison`** / **`list_comparisons`**: Register a custom `mpc.cmp` comparison protocol (synthesizes omitted secondary ops from `ltz`).
- **`prix.register_truncation(name, handler=None, *, batch_handler=None, two_party_only=False, overwrite=False)`** / **`unregister_truncation`** / **`list_truncations`**: Register a custom `encoder.truncation` interactive truncation protocol (rejects forbidden local-truncation names).
- **`prix.autograd.register_rule(op_name, backward=None, *, forward=None, overwrite=False)`** / **`unregister_rule`**: Register or replace an autograd rule on `prix.Array`; `@prix.register_approximation(..., backward=...)` also attaches a method-specific derivative `backward(x, y, grad_out) -> grad_x`.
- **`prix.override_mode(mode=None, *, overrides=None)`** & **`Module.set_mode(mode=None, *, overrides=None)` / `clear_mode()`**: Scoped and per-module mixed-protocol overrides tracked automatically by `breakdown()` and `estimate_cost()`.
- **`prix.open_all(arrays, *, decode=True, raw=False)`**, **`prix.batch_open()`**, **`prix.batch_trunc(items, m=None)`**, **`prix.batch_ltz(arrays)`**, **`prix.batch_relu(arrays)`**: Round-coalescing batching primitives (real and symbolic modes).
- **`prix.diagnostics.audit_ranges(...)`** & **`prix.diagnostics.audit_model_ranges(model, *inputs, ...)`**: Thread-safe range, LUT domain, truncation wrap-around, and ring-width survivability auditor (`RangeAuditReport`).
- **`prix.diagnostics.calibrate(model, *inputs, *, mode=None, target_max_err=None, ...)`**: Auto-calibrates norm prescales, activation gate widths, and minimum `precision_bits` (`CalibrationReport`).
- **`prix.diagnostics.calibrate_hardware()`** & **`estimate_cost(..., hardware=...)`**: Compute + communication roofline latency predictor (`HardwareProfile`, `HARDWARE_PROFILES`, `est_compute_ms`, `est_total_ms`, `bottleneck`).
- **`prix.diagnostics.sweep(model, sample_input, configs, *, network="wan", hardware=None, ...)`**: Multi-stage Pareto sweep across presets/overrides exporting `.pareto_frontier()`, `.summary()`, `.to_latex()`, `.to_csv()`, and `.to_json()` (`SweepReport`).
- **`prix.testing.verify_approximation(...)`**, **`verify_comparison(...)`**, **`verify_truncation(...)`**, **`verify_preset(...)`**: Automated verification harness checking accuracy vs. `float64`, dealer parity, symbolic cost parity, autograd gradients, and a statistical view-independence smoke test (`VerificationReport`).
- **`prix.diagnostics.estimate_training_cost(model, *input_specs, *, loss_fn=None, optimizer="sgd", ...)`** & **`diff_gradients(model_fn, input_fn, loss_fn=None, ...)`**: Zero-compute symbolic forward/backward/optimizer training cost model and parameter-by-parameter gradient divergence vs. `float64` JAX autodiff.
- **`prix.diagnostics.estimate_generation_cost(model, *, prompt_len, gen_len, ..., draft_model=None, gamma=4, accept_rate=0.7)`**: Symbolic autoregressive LLM generation cost model (TTFT prefill, TPOT decode, tokens/s, KV-cache memory, and private speculative decoding speedups).
- **`prix.diagnostics.optimize_protocols(model, sample_input, *, base_mode="spline", candidate_modes=..., objective=..., max_abs_err=...)`**: Automated per-layer mixed-protocol search producing a `ProtocolPlan` applied via `Module.set_mode()`.
- **`prix.nn.from_torch_export(torch_module, example_inputs)`** (and automatic fallback in `prix.nn.from_pytorch(..., backend="auto")`): PyTorch 2.x `torch.export` ATen importer supporting `scaled_dot_product_attention`, `RMSNorm`, GQA, RoPE slicing, and modern Transformer layers.

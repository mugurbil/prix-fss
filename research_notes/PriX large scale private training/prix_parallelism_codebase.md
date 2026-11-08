# PriX codebase inventory: large-scale, multi-device, multi-node private training

Scope: what the PriX repo at `/home/memo/prix` (branch `security`, HEAD 74eaa4b, 2026-11-07) has today for training large models privately (data and model privacy) across many GPUs/TPUs on a fast LAN, and what is missing. Every finding below comes from reading the code; sources are `file:line` links into the repo, not web URLs. Committed benchmark results are mostly **pre-audit** (AGENTS.md); the only training result is flagged as such below.

## 1. Data parallelism (multiple party-groups / per-party DP meshes, gradient all-reduce)

### Takeaway
No data parallelism exists for training. The intra-party mesh can be built with a `('dp','tp')` shape, but nothing outside `prix/sharding.py` uses the `dp` axis. No code reduces gradients across party groups or across DP replicas. The protocol makes this cheap, because summing additive shares is linear and needs no MPC, but nobody has built it.

### Cited Findings
- `init_device_mesh(tp_degree, dp_degree)` builds a 1-D `Mesh(..., ("tp",))`, or a 2-D `Mesh(..., ("dp","tp"))` when `dp_degree > 1`. It is a process-global `_CURRENT_MESH`, one per party — [prix/sharding.py:92-114](file:///home/memo/prix/prix/sharding.py)
- `get_party_devices` slices `jax.local_devices()` per party: `[rank*K:(rank+1)*K]` when several parties share one host, or all local devices when `PRIX_DEDICATED_HOST=1` (one VM per party). It uses only *local* devices — [prix/sharding.py:39-89](file:///home/memo/prix/prix/sharding.py)
- `batch_sharded()` is the only helper that targets the `dp` axis (it shards batch dim 0 along `dp`, else `tp`). A grep across `prix/`, `benchmarks/` and `tests/` finds no caller of `batch_sharded` and no `dp_degree` use outside `sharding.py` — [prix/sharding.py:188-193](file:///home/memo/prix/prix/sharding.py)
- The module docstring says that because additive sharing over Z_2^64 is linear, intra-party reductions (`psum`) run locally inside each party over NVLink/ICI, with zero inter-party rounds — [prix/sharding.py:14-19](file:///home/memo/prix/prix/sharding.py)
- The optimizers (`SGD` with momentum/Nesterov/weight decay, `Adam`) consume `.grad` on each parameter directly. They have no gradient-reduction or bucketing hook — [prix/optim/__init__.py:59-187](file:///home/memo/prix/prix/optim/__init__.py)
- Autograd is a Python tape over `prix.Array` method wrappers. `backward()` walks the tape in reverse, accumulates `.grad` on leaves and frees nodes as it goes (no `retain_graph`) — [prix/autograd.py:8-26](file:///home/memo/prix/prix/autograd.py), [prix/autograd.py:213-247](file:///home/memo/prix/prix/autograd.py)
- `MicroBatchPipeline.split_batch`/`merge_batch` split along the batch dimension, but only so that one party group can overlap communication and compute. They are not used for gradient accumulation across steps — [prix/pipeline.py:350-401](file:///home/memo/prix/prix/pipeline.py)

### Inferences
- Within one party, sharding the batch on `dp` would make XLA GSPMD emit local `psum`s for the weight gradient `X^T dY`. That is free in MPC terms. But nothing tests or exercises backward on sharded modules: `tests/test_sharded.py` only builds meshes and runs forward passes (grep finds no `backward`/`grad` there).
- Running G independent party groups (G copies of {P0, P1, dealer}) and summing each party's gradient shares across its replicas (P0 replicas with each other, P1 replicas with each other) would be local and secure. It needs a per-party intra-role collective (NCCL/ICI or `jax.distributed` within party *i*'s hosts). None exists.
- Gradients are fixed-point shares at scale 2^f. Summing G replicas is exact, provided the sum stays inside the ring headroom and the division by G is folded into the learning rate or done by public truncation (EGK).

### Gaps
- No test or benchmark exercises DP or TP during `backward()`. Whether GSPMD sharding propagates correctly through the autograd tape and the Beaver triple shapes is unverified.

## 2. Model / tensor / pipeline parallelism, multi-host JAX

### Takeaway
Megatron-style tensor parallelism exists inside each party, for forward inference only: `ColumnParallelLinear`, `RowParallelLinear`, `ParallelMultiheadAttention`, `ParallelFFN`, `ShardedMoE` and `shard_model_tp`, all built on `NamedSharding` and GSPMD (no `shard_map`/`pjit`). "Pipelining" means micro-batch overlap of communication and compute within one linear layer. There is no layer-wise pipeline parallelism across devices or hosts, and no multi-host JAX inside one party.

### Cited Findings
- Tensor-parallel modules and `shard_model_tp(model, mesh)` are defined in [prix/nn/sharded.py:56-460](file:///home/memo/prix/prix/nn/sharded.py) (ColumnParallel:56, RowParallel:120, ParallelMHA:180, ParallelFFN:239, ShardedMoE:308, shard_model_tp:380). Cross-shard reductions are GSPMD `psum` over `tp` ([prix/nn/sharded.py:18](file:///home/memo/prix/prix/nn/sharded.py)).
- Beaver triples follow the operands' sharding. `infer_triple_devices` derives `NamedSharding`s for a, b, c, and `infer_matmul_sharding` mirrors the GSPMD output rules — [prix/sharding.py:218-286](file:///home/memo/prix/prix/sharding.py); used in `_beaver_protocol` — [prix/protocols.py:212-237](file:///home/memo/prix/prix/protocols.py)
- `docs/gcp_multidevice.md` describes "orthogonal 2-tier parallelism" (inter-party TCP, intra-party `Mesh`/GSPMD) for inference, with a forward-only quick start — [docs/gcp_multidevice.md:1-60](file:///home/memo/prix/docs/gcp_multidevice.md)
- The paper's sharding claim covers SPMD tensor parallelism with "zero extra cross-party network rounds", and mentions `Mesh(devices, ("dp","tp"))` — [paper/prix.tex:537-545](file:///home/memo/prix/paper/prix.tex)
- `PipelinedLinearExecutor` double-buffers within a linear layer. For each micro-batch it launches the async Beaver opening (`all_reduce(..., async_op=True)`), runs the GEMM of the previous micro-batch, then launches async EGK truncation — [prix/pipeline.py:63-340](file:///home/memo/prix/prix/pipeline.py) (async calls at ~:153-176 and :263-285 in file numbering). It is activated from `Linear.forward` ([prix/nn/module.py:670-672](file:///home/memo/prix/prix/nn/module.py)) and flash attention ([prix/nn/flash_attention.py:149-153](file:///home/memo/prix/prix/nn/flash_attention.py)). Nonlinearities stay batch-fused ([prix/pipeline.py:385-389](file:///home/memo/prix/prix/pipeline.py)).
- `benchmarks/benchmark_multidevice.py` runs a TP transformer block forward over `--tp-degrees` (inference timing only, no training) — [benchmarks/benchmark_multidevice.py:1-25,124-187](file:///home/memo/prix/benchmarks/benchmark_multidevice.py)
- `jax.distributed` appears only as an inter-party transport: `DistributedCommunicator` routes messages through the coordinator KV store, and the code itself warns that this store is unencrypted — [prix/communicator/distributed_communicator.py:8-15,62-98](file:///home/memo/prix/prix/communicator/distributed_communicator.py). The code never uses it to give one party several hosts (no global mesh across a party's hosts).
- Launcher device planning: `_plan_devices` handles only TPU (one chip per party via `TPU_VISIBLE_CHIPS`) and CPU. GPU strings such as `"cuda:0"` pass through unchanged as legacy behaviour; there is no `CUDA_VISIBLE_DEVICES` planning — [prix/launcher.py:146-280](file:///home/memo/prix/prix/launcher.py). Core pinning (`PRIX_PIN_CORES`, `sched_setaffinity`, disjoint CPU sets per process) is in [prix/launcher.py:295-391](file:///home/memo/prix/prix/launcher.py). The launcher sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` ([prix/launcher.py:539](file:///home/memo/prix/prix/launcher.py)).

### Inferences
- TP lowers per-device memory and compute for weights and nonlinearities, but every cross-party message still funnels through the one host process per party (see §3). TP therefore does not scale network bandwidth.
- For a model that does not fit in one host's accelerators, each party would need a multi-host JAX runtime (`jax.distributed.initialize` among that party's own hosts, a global `Mesh`), plus a sharded inter-party transport. Neither exists.
- Pipeline parallelism (layers on different device groups with 1F1B scheduling) is absent. PriX's very round-heavy nonlinearities (hundreds of rounds per BERT-base layer, see §4) would make cross-stage bubbles very costly unless micro-batches are numerous.

### Gaps
- No multi-device result files exist. `grep tp_degree benchmarks/results/*.json` returns nothing, and `docs/gcp_multidevice.md` refers to `benchmarks/results/multidevice_party0.json`, which is not committed. Commit 7de77d8 is titled "...multi-GPU/TPU training results", yet its diff (README, docs/benchmarks.md, results) contains no multi-device or training-on-accelerator data that I could find.

## 3. Communication layer

### Takeaway
Inter-party traffic goes through host memory. Each party is one Python process that runs `jax.device_get` on the whole (possibly sharded) share, encodes it with a pickle-free framing, and writes it to one TCP socket per peer through a single-threaded selector loop (optionally TLS). The `num_streams` / `PRIX_TCP_STREAMS` option is stored but never used: there is effectively one socket per peer. There is no NCCL, RDMA or GPUDirect, no multi-NIC support, and no device-i-to-device-i channel.

### Cited Findings
- `TCPCommunicator.__init__` reads `num_streams` (default `PRIX_TCP_STREAMS=1`) into `self.num_streams` — [prix/communicator/tcp_communicator.py:446-463](file:///home/memo/prix/prix/communicator/tcp_communicator.py). A grep of `prix/` shows `num_streams` is never read again. `_connect_all` opens exactly one connection per rank pair (it connects to lower ranks and accepts from higher ones) — [prix/communicator/tcp_communicator.py:542-583](file:///home/memo/prix/prix/communicator/tcp_communicator.py). Yet `docs/gcp_multidevice.md:6` advertises "configurable multi-stream TCP sockets (`num_streams`, `PRIX_TCP_STREAMS`)" — [docs/gcp_multidevice.md:6](file:///home/memo/prix/docs/gcp_multidevice.md). The docs and the code disagree.
- Payloads are staged on the host. `_host_payload` calls `jax.device_get` and then `np.asarray`, and after reduction `_device_put` puts the result back on the original device or sharding — [prix/communicator/tcp_communicator.py:844-858](file:///home/memo/prix/prix/communicator/tcp_communicator.py)
- `all_reduce` sends the full payload to every other party and sums the replies with NumPy (`_np_reduce`). The async variant returns an `AsyncCommHandle`, which makes progress only when polled (`_pump_once`) — [prix/communicator/tcp_communicator.py:860-905](file:///home/memo/prix/prix/communicator/tcp_communicator.py). Progress comes from a `selectors` loop that calls `flush_some`/`read_some` on each peer in the caller's thread. TCP has no background I/O thread — [prix/communicator/tcp_communicator.py:697-723](file:///home/memo/prix/prix/communicator/tcp_communicator.py)
- `_kv_put` frames data as length plus `wire.encode` parts (zero-copy memoryviews). Any buffer still queued is copied to `bytes`, so that the caller cannot later mutate the aliased data — [prix/communicator/tcp_communicator.py:725-753](file:///home/memo/prix/prix/communicator/tcp_communicator.py)
- The wire format is pickle-free: only plain data and numeric arrays, 8-byte-aligned, and decoding never runs code — [prix/communicator/wire.py:8-60](file:///home/memo/prix/prix/communicator/wire.py)
- Security: multi-host runs require a session secret of at least 16 characters, used in an HMAC-SHA256 challenge-response on every connection. TLS (≥1.2, mutual, with rank-bound certificate checks) is optional, and running without it logs a warning — [prix/communicator/tcp_communicator.py:170-253,485-529,599-665](file:///home/memo/prix/prix/communicator/tcp_communicator.py). Python `ssl` encrypts in the same single thread, so TLS throughput is bounded by one core.
- Single-host "shm" transport: each party writes into its own slots in a shared-memory buffer, small notifications travel over a pipe, and a reader thread copies the data out and ACKs — [prix/communicator/process_communicator.py:19-60](file:///home/memo/prix/prix/communicator/process_communicator.py)
- The network emulator (`network=(latency_ms, bandwidth_mbps)`) uses LAN profiles of 0.1 ms / 10 Gbit/s and 0.5 ms / 1 Gbit/s. It works only when every peer is on the same host — [docs/transports.md:230-257](file:///home/memo/prix/docs/transports.md), [prix/communicator/tcp_communicator.py:494-501](file:///home/memo/prix/prix/communicator/tcp_communicator.py)

### Inferences
- On a 100–400 Gbit/s LAN, the ceiling is one Python thread per party doing device-to-host copies, framing, (TLS,) `send` and `recv`, then host-to-device copies. That most likely caps throughput far below line rate. The repo contains no throughput measurement of the TCP path at high bandwidth.
- To scale, PriX would need sharded transport: device *i* of P0 paired with device *i* of P1 (shard-wise openings are independent, as `sharding.py` notes), several sockets or threads per peer, multi-NIC support, and ideally NCCL/UCX/RDMA or GPUDirect so data does not stage through the host. Encryption would then need to be offloaded (kTLS / IPsec / NIC crypto) or be per-stream AES-GCM.

### Gaps
- There is no measured bytes/s for `TCPCommunicator` at 10+ Gbit/s, and no profile of how much time the per-message `device_get` takes.

## 4. Dealer / correlated randomness at scale

### Takeaway
The TTP dealer is a single CPU process that serves synchronous RPCs from party 0 alone. It computes every triple in full (for matmul triples it multiplies `a@b` at full size on CPU) and sends only party 0's correction term. The other parties expand their shares from a 128-bit seed (PRG compression), and the network is not the bottleneck there. The offline dealer instead records one bundle per step and marks it single-use. Masked-weight correlations apply only to *static* weights: after the first optimizer step, PriX turns off masked-weight handling for every updated parameter and falls back to ordinary Beaver triples. This keeps training secure, but the dealer then generates full matmul triples, `a@b`, for every weight product in every step.

### Cited Findings
- `TTPServer` runs one loop: `recv_obj(0)`, dispatch through an allow-list, `send(result, 0)`. It sets `self.device = "cpu"` and keeps per-party PRGs seeded with 128-bit OS entropy (`_setup_generators`) — [prix/provider/ttp.py:858-936](file:///home/memo/prix/prix/provider/ttp.py)
- PRG compression: `additive()` derives a, b from all parties' PRGs, computes `c = op(a,b)` with `_eval_ring_op` (a full matmul for `op="matmul"`), and returns `c0 = c − Σ_{i≥1} PRG_i` for party 0 only — [prix/provider/ttp.py:1010-1016](file:///home/memo/prix/prix/provider/ttp.py). Other correlations (`square`, `binary`, `wraps`, `b2a`, one-hot, DCF/DPF correction words) follow the same pattern ([prix/provider/ttp.py:1018-1060,1181-1417](file:///home/memo/prix/prix/provider/ttp.py)).
- `TTPClient.ttp_request` asserts that only rank 0 talks to the TTP, and does a blocking `send_obj` then `recv` per request, on the online critical path — [prix/provider/ttp.py:795-830](file:///home/memo/prix/prix/provider/ttp.py)
- Masked weights: `mpc.masked_weights` defaults to `"auto"`, which means on under the FSS protocol only. The weight mask is opened once per model — [prix/protocols.py:506-529](file:///home/memo/prix/prix/protocols.py). Parameters are registered with weight IDs in `make_private`, and the owner keeps `_plain_encoded` — [prix/nn/module.py:315-345](file:///home/memo/prix/prix/nn/module.py), [prix/provider/base.py:420-446](file:///home/memo/prix/prix/provider/base.py)
- **Training disables masked weights.** The in-place update `_assign_` sets `_is_parameter=False`, `_plain_encoded=None` and `_wview=None`, commented "The weights changed: static-weight preprocessing ... no longer applies" — [prix/nn/module.py:569-578](file:///home/memo/prix/prix/nn/module.py); `optim._assign_` at [prix/optim/__init__.py:29](file:///home/memo/prix/prix/optim/__init__.py)
- Offline dealer: `trace` → `generate(trace, n)` → per-party setup and n bundles. The dealer replays the trace through `TrustedFirstParty` generators with OS-entropy seeds, each bundle carries a random `bundle_id`, and a persistent consumed-bundle ledger enforces single use. Static weights use masked weights, so the dealer sees only shapes — [prix/dealer.py:8-52](file:///home/memo/prix/prix/dealer.py). The bundles are full material. The dealer computes `key_bytes_1p` only as a statistic of "what a seed-compressed dealer would send", so offline bundles are not seed-compressed today — [prix/dealer.py:437-455](file:///home/memo/prix/prix/dealer.py). `write_bundles(..., compress=False)` is in [prix/dealer.py:466-488](file:///home/memo/prix/prix/dealer.py).
- Training under record/replay is tested: `TestTrainingReplay.test_record_replay_training_step` — [tests/test_training.py:228-234](file:///home/memo/prix/tests/test_training.py)
- Scale of the key material, from current docs (generated tables; not checked against the pre-audit caveat): one BERT-base forward pass (L=128, CPU, f=16) needs 20.5 GB of keys (λ=128) and 1,044 rounds under `default`, 12.2 GB and 744 rounds under `fss`, and 0.95 GB of online traffic — [docs/benchmarks.md, generated:fss_bert_base block](file:///home/memo/prix/docs/benchmarks.md) (from the commit 7de77d8 diff)

### Inferences
- In training, every forward and backward weight product needs a fresh full-size Beaver matmul triple. The TTP computes these as full `a@b` GEMMs on CPU in one process, which at LLM scale costs as much as the training compute itself and runs on the critical path. The dealer has to be sharded, run on accelerators, and pipelined ahead of the parties (asynchronous prefetch), or else be replaced by an offline phase that parties generate themselves (OT/HE) to get rid of the trust assumption.
- A dynamic masked-weight scheme for training (keep `W − B` open and update the mask as `W` changes, as SecureML/ABY-style "reuse masks across iterations" does) is not implemented. A naive version would leak `ΔW`, so new protocol work and a security argument would be needed.
- Offline bundles for training would be per-step (n = number of steps), each tens of GB or more for transformer-scale models. They would need seed compression (implemented only for the TTP path), streaming, and storage management.

### Gaps
- The TTP's throughput has not been measured at training scale. `benchmarks/results/dealer_cpu.json` was deleted in 7de77d8 (see its diff stat).

## 5. Training-specific: fixed-point, modes, results, memory

### Takeaway
Secret-shared reverse-mode autograd covers linear, conv, pooling, softmax/log-softmax, cross-entropy, GeLU/SiLU/ReLU, exp/log/reciprocal/sqrt/inv_sqrt and the tensor-view operations. SGD and Adam are implemented. The training tests run small models in most modes. The only committed training result is MNIST (LogReg/MLP/LeNet), 2 parties on one CPU host, under the **insecure simulated dealer (TFP)**, `mode="crypten"`, from a dirty git tree. No transformer or LLM training results exist, and no GPU/TPU or multi-device training results exist.

### Cited Findings
- Backward rules are composed from PriX operations, so each mode's approximations apply to the backward pass as well. Gradients through LUT evaluation (`evaluate_lut`, `evaluate_bior_lut`, `evaluate_embed`), `take`, trig functions and `__setitem__` are unsupported; in-place ops raise — [prix/gradients.py:8-62](file:///home/memo/prix/prix/gradients.py). The rule list (matmul, softmax, log_softmax, gelu, silu, relu, conv2d/1d via im2col, max/avg pool, xent) is in [prix/gradients.py:150-918](file:///home/memo/prix/prix/gradients.py).
- Paper: linear backward packs the openings for dX and dW into one round; Softmax' uses one product round; CrossEntropy clamps p below 1e-4 — [paper/prix.tex:518-527](file:///home/memo/prix/paper/prix.tex)
- Fixed-point precision: Adam's second moment can underflow at 16-bit resolution (~1.5e-5). Adam therefore defaults to eps = 1e-2 and uses a range-scaled `inv_sqrt`, and SGD with momentum is "the robust choice". Optimizer state is a secret-shared `prix.Array` at the same precision — [prix/optim/__init__.py:8-56](file:///home/memo/prix/prix/optim/__init__.py)
- Modes tested for training: `crypten` (default helper), `default`, and in the slow test `wave`, `sigma`, `curl`, `poly`, `shaft` and `fission`, each asserting that loss falls by 20% in 10 SGD steps. `fss` and `fusefss` are not in that list. A transformer block backward test exists — [tests/test_training.py:64-105,184-200](file:///home/memo/prix/tests/test_training.py)
- Committed training result `benchmarks/results/training_mnist_cpu.json`: batch 64, 3 epochs, lr 0.05. LogReg 91.89% at 0.273 s/step, MLP 96.94% at 0.398 s/step, LeNet 97.94% at 2.118 s/step (these numbers are in the paper table `paper/tables/training.tex`). Its `_env` records `provider: TFP, simulated_dealer: True, secure: False`, `mode: crypten`, git `08627437e9b9-dirty`, 12 pinned CPUs, TCP loopback, prix 0.4.0, timestamp 2026-11-05 — [benchmarks/results/training_mnist_cpu.json](file:///home/memo/prix/benchmarks/results/training_mnist_cpu.json); [paper/prix.tex:606-621](file:///home/memo/prix/paper/prix.tex)
- `benchmark_training.py` uses `provenance.use_simulated_dealer()` and `prix.run(..., world_size=2)`. Its "transformer" path is a single d=128 block — [benchmarks/benchmark_training.py:701-760,1265-1267](file:///home/memo/prix/benchmarks/benchmark_training.py)
- The default config has an `nn.dpsmpc` block (`protocol: layer_estimation`, ...), and the training result `_env.cfg` records it, but a grep finds no Python code in `prix/` that reads `dpsmpc` (it looks like a dead key) — training_mnist_cpu.json `_env.cfg.nn`.

### Inferences
- Memory per party: the tape keeps forward shares for backward, each 8 bytes per element (int64 ring). Beaver triples (a, b, c) add about three operand-size tensors per product, and optimizer state is int64 too. This is roughly 4x the bf16 footprint for weights and activations before any triples. PriX has no activation checkpointing/rematerialisation, no ZeRO-style optimizer state sharding, and no offloading.
- Training with real gradient magnitudes at f=16 is fragile beyond toy models (the Adam underflow note). LLM-scale training would likely need larger `precision_bits` for gradients and optimizer state, mixed precision per tensor, or loss scaling. None of these exist.

### Gaps
- No secure-dealer (TTP) training timings exist. No accelerator training timings exist. No convergence result exists for any transformer.

## 6. Fault tolerance, checkpointing, elasticity

### Takeaway
Basic per-party checkpointing of secret shares exists (`prix.save_shares` / `prix.load_shares`, bound to rank and world size), and so does `Module.state_dict`. There is no automatic checkpoint/resume of training, optimizer state, PRG state or dealer state. There is also no failure detection beyond timeouts, and no elasticity.

### Cited Findings
- `save_shares(obj, f)` writes this party's raw shares with their precision. `load_shares` checks that the file's `rank` and `world_size` match the session — [prix/io.py:170-215](file:///home/memo/prix/prix/io.py). The plaintext `save` refuses Arrays — [prix/io.py:85-112](file:///home/memo/prix/prix/io.py)
- `Module.state_dict`/`load_state_dict` — [prix/nn/module.py:215-240](file:///home/memo/prix/prix/nn/module.py)
- TCP connect and wait timeouts raise `TimeoutError`. The launcher only joins or terminates processes; there is no retry or recovery path — [prix/communicator/tcp_communicator.py:556-563,712-716](file:///home/memo/prix/prix/communicator/tcp_communicator.py), [prix/launcher.py:874-945](file:///home/memo/prix/prix/launcher.py)

### Inferences
- Resuming training needs consistent checkpoints for all parties: shares, optimizer state, step counter, data order, PRG counters, and the dealer's position or consumed-bundle ledger. Restored shares should also be re-randomised before reuse. None of this coordination exists.

### Gaps
- I did not check whether `save_shares` handles `NamedSharding` arrays without gathering them to the host. It calls `np.asarray(leaf.share)`, which suggests a full host gather.

## 7. What would need to be built (concrete list)

### Takeaway
Scaling PriX to large private training needs, in order of importance: (1) a sharded, multi-stream, device-aware inter-party transport; (2) a scalable dealer: sharded, on accelerators, prefetching, seed-compressed, with an optional dealer-free offline phase; (3) data parallelism through local share all-reduce within each party; (4) multi-host JAX inside each party, plus pipeline parallelism; (5) training-grade fixed-point (precision, mixed precision, a masked-weight analogue for changing weights); (6) memory reductions (remat, sharded optimizer state); (7) checkpoint/resume and fault tolerance; (8) secure-dealer benchmarks on accelerators.

### Cited Findings (anchors for each item)
- Transport: `num_streams` is unused and there is one socket per peer ([prix/communicator/tcp_communicator.py:461-463,542-583](file:///home/memo/prix/prix/communicator/tcp_communicator.py)); traffic is host-staged through `device_get` ([prix/communicator/tcp_communicator.py:854-858](file:///home/memo/prix/prix/communicator/tcp_communicator.py)). To build: per-shard channels (device i ↔ device i), threads or multiple sockets per peer, NCCL/UCX/RDMA or GPUDirect, kTLS or NIC crypto offload, and a background progress thread.
- Dealer: one CPU process with synchronous RPC from rank 0 only ([prix/provider/ttp.py:795-830,858-923](file:///home/memo/prix/prix/provider/ttp.py)); bundles are not seed-compressed ([prix/dealer.py:443-455](file:///home/memo/prix/prix/dealer.py)). To build: N dealer shards matched to the parties' meshes, generation on GPU/TPU, an asynchronous prefetch queue, seed-only shares for parties ≥1 in bundles, and optionally OT/HE-based triple generation (the `prix/he/` BFV code is used only for linear layers today).
- Training masks: masked weights are dropped after an update ([prix/nn/module.py:569-578](file:///home/memo/prix/prix/nn/module.py)). To build: a secure scheme for refreshing correlations when weights change, or accept full matmul triples and budget the dealer for them.
- DP: the `dp` axis is unused ([prix/sharding.py:188-193](file:///home/memo/prix/prix/sharding.py)). To build: DP sharding through autograd, cross-replica share all-reduce among same-role parties, gradient accumulation, and folding the 1/G scale into a public truncation.
- Multi-host per party: devices are `jax.local_devices()` only ([prix/sharding.py:52](file:///home/memo/prix/prix/sharding.py)); the launcher plans only TPU and CPU, one chip per party ([prix/launcher.py:186-280](file:///home/memo/prix/prix/launcher.py)). To build: per-party `jax.distributed` with a global mesh, GPU device planning, and pipeline-stage scheduling that is aware of the many rounds MPC needs.
- Optimizer and numerics: Adam underflow workaround ([prix/optim/__init__.py:17-22](file:///home/memo/prix/prix/optim/__init__.py)); unsupported gradients through LUTs ([prix/gradients.py:37-48](file:///home/memo/prix/prix/gradients.py)).
- Checkpointing: only manual `save_shares` exists ([prix/io.py:170-215](file:///home/memo/prix/prix/io.py)).
- Evidence: the only training result is TFP/insecure on CPU ([benchmarks/results/training_mnist_cpu.json](file:///home/memo/prix/benchmarks/results/training_mnist_cpu.json)); there are no multi-device results (no `tp_degree` in `benchmarks/results/`).

### Inferences
- Linearity makes items (3) and the TP part of (4) cheap from a protocol standpoint. Most of the engineering risk is in (1) and (2): PriX's rounds and bytes per layer are already high (about 1,000 rounds and about 1 GB online, 12–20 GB of keys per BERT-base forward), and training multiplies that by roughly 3 for the backward pass and by the number of steps.

### Gaps
- No upstream design documents for multi-node training were found in `docs/`. `research_notes/` was not surveyed beyond this assignment.

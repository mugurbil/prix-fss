# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one.

> [!NOTE]
> Generate or refresh benchmark results with `bash benchmarks/run_studies.sh <stage>` (`SMOKE=1` for a quick check, `DEVICE=cuda` for GPU stages; stages `fss_main`, `modern`, `throughput`, `dealer`, `glue_subset1000`, `training_finetune`, `real_weights`, `baselines`, `fss_baselines`, `network`, `crypten`, `multihost`, `multidevice`, `tables`) and `make tables`.

CPU runner for §1: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_studies.sh crypten`; GPU runs use `DEVICE=cuda bash benchmarks/run_studies.sh fss_main fss_baselines throughput crypten` (see [GCP multi-device setup](gcp_multidevice.md); interactive GPU demos in Colabs [06](../examples/06_colab_protocols_gpu.ipynb) and [07](../examples/07_colab_prix_vs_crypten_gpu.ipynb)).

### How results are produced

- **Simulated dealer, explicitly.** Cost benchmarks opt in to the simulated dealer (`benchmarks/provenance.py: use_simulated_dealer()`, which sets `mpc.dealer: "simulated"`, `mpc.simulated_dealer: True` and `PRIX_SIMULATED_DEALER=1`; loading a preset with `prix.run(mode=...)` keeps it). Its online rounds, bytes and computation equal a real dealer's (a test checks this across `"simulated"`, `"online"`, `"offline"`, and `"files"`); preprocessing (key) sizes are reported separately, and `key_transfer_s*` gives the time a real dealer would need to ship them (not included in `time_s`). A real dealer also adds a one-time opening of $W - b$ per static weight (a setup cost, e.g. 8 KB for a 64×16 embedding). **These are cost measurements, not secure executions.**
- **Provenance per variant.** Every variant result stores `_env` ([provenance](provenance.md)): git version, resolved config hash, the PRG that actually ran, `simulated_dealer`, `prix.security_profile()`, `prix.runtime.runtime_env()` and the host (CPU model, load).
- **PRG.** `run_studies.sh` passes `--fss-prg auto --prng aes128` on CPU and `--fss-prg auto --prng auto` on GPU/TPU, and `run_network.sh` passes `--fss-prg auto --prng auto` (`auto` = AES-128 with AES-NI on CPU, ChaCha12 elsewhere); every table must state its PRG, and `make_tables.py` refuses results whose effective PRG is not cryptographic.
- **Timing.** Default 10 repeats after warm-up, medians with IQR / p10–p90; `check_load` aborts if the 1-minute load average exceeds `--max-load` (default 2); full `run_studies.sh` CPU runs pin cores on Linux (`PRIX_PIN_CORES=1`; pinning needs `os.sched_setaffinity`, so other platforms run unpinned and record `PRIX_PIN_CORES` as unset). Under network emulation every timed run starts at a common `time.monotonic()` instant across parties (the barrier alone can release them one link delay apart), and under `--online-only` the timer starts inside `dealer.replay` after its bundle-pairing check, so latency scales with rounds. Totals computed from one block are labelled `*_extrapolated`; `<model>_full` variants measure every layer.
- **Rounds and bytes** follow the [counter definitions](transports.md#communication-counters): synchronous wait points, and bytes per destination at their true dtype size.

> [!NOTE]
> **How to read these numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication. In §1, following standard MPC evaluation practice, PriX times only the **online phase** (`prix.dealer` records the simulated dealer's correlated randomness before each timed run and replays it under `prix_online`; pass `--prix-inline` to measure inline generation under `prix`), whereas CrypTen's `TFP` provider lacks an offline/online separation and generates triples inline. In §2, unless `--online-only` is passed to `benchmark_fss_modes.py`, timings include inline generation of correlated randomness by `mpc.dealer: "simulated"`. Each primitive in §1 is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. PyTorch CrypTen / Curl / SHAFT

Section 1 compares all four non-FSS protocol families (`curl`, `shaft`, `poly`, `crypten`) in PriX (3-round $\Pi^{(3)}_{\mathsf{Cmp}}$ comparisons by default) against their PyTorch CrypTen counterparts (8-round GMW carry-lookahead comparisons). PriX runs each family's `<preset>_prob` variant, whose `[EGK+20]` `TruncPr` matches the upstream truncation (the presets themselves use Step-ARS): `curl` runs official [jimouris/curl](https://github.com/jimouris/curl) (`configs/default.yaml`), `shaft` runs official [andeskyl/SHAFT](https://github.com/andeskyl/SHAFT), `poly` runs PUMA/Nimbus piecewise polynomials via an in-memory shim on `jimouris/curl`, and `crypten` runs `jimouris/curl`'s shipped `configs/approximations.yaml`. PyTorch communicates through `gloo`, PriX through its own peer-to-peer TCP transport. Consistent with standard MPC benchmarking practice, PriX reports online-phase latency (`prix.dealer` replay), while PyTorch runs with inline `TFP` triple generation because `TFP` does not separate an offline phase. Pure equal-round, inline-to-inline compiler isolation against official Curl is separately measured in the external decomposition (`stage_fss_baselines`) via `curl_gmw` (`curl_prob` with `mpc.cmp: "gmw"`).


### 1.1 Communication

- **Comparison and truncation differences.** PriX's non-FSS presets default to 3-round $\Pi^{(3)}_{\mathsf{Cmp}}$ comparisons, and the `<preset>_prob` variants compared here use interactive `[EGK+20]` `TruncPr` everywhere, including `shaft`, whereas the PyTorch baselines use 8-round GMW carry-lookahead comparisons (and 0-round local truncation in upstream SHAFT). Equal-round GMW isolation is available via `curl_gmw` (`mpc.cmp: "gmw"`).

### 1.2 CPU

<!-- generated:cpu_env:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:cpu_ops:end -->

### 1.3 GPU

<!-- generated:gpu_env:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:gpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:gpu_llm_latency:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:gpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:gpu_llm_speedup:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:gpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:gpu_ops:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:gpu_ops:end -->

## 2. Protocol presets: FuseFSS, Wave, Grotto, SIGMA, Curl, SHAFT, Poly

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`mpc.dealer: "simulated"`, explicitly opted in by the benchmark drivers; PriX refuses it otherwise): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.dealer`). This is analogous to CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.dealer.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_bert_base:end -->

<!-- generated:fss_claim:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** A LUT mode's Transformer-block error is dominated by inputs outside its tables, not by table accuracy: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ leaves a fixed reciprocal domain whenever attention is near-uniform, and LayerNorm's `inv_sqrt` sees row variances far above 16. PriX sizes the inverse table from the softmax length (as SIGMA §5.2.3 does), and the `sigma` preset implements SIGMA's 13-bit float table that covers every positive input.

### 2.3 FSS modes on a GPU

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. SIGMA's published GPU figures include host-to-device key transfer and use custom CUDA kernels, so they are not directly comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_gpu:end -->

### 2.4 Wave LUT indexing

`wave` reduces a LUT input to its bin index with Wave's Grotto DPF + DCF (`lut_indexing="wave"`, 2 rounds).

### 2.5 FSS tree PRG comparison (CPU)

`benchmark_fss_modes.py --fss-prg` isolates the CPU cost of expanding DPF/DCF trees under 4-way AES-128 MMO (AES-NI) vs. software ChaCha12.

<!-- generated:fss_prg:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_prg:end -->

### 2.6 Network: local, LAN and WAN

`bash benchmarks/run_network.sh` runs one `BERT-base` block ($L=128$, 2 parties) per variant with the TCP transport's built-in network emulation (`PRIX_NET_LATENCY_MS` one-way delay, `PRIX_NET_BANDWIDTH_MBPS` per direction): now local (no emulation), `lan` (0.1 ms one-way / 10 Gbit/s, 0.2 ms RTT), `lan1g` (0.5 ms / 1 Gbit/s) and WAN (20 ms / 100 Mbit/s), 10 repeats, for `bert_base` ($L=128$) and `bert_base_16`; emulation details in [Transports](transports.md#emulating-lan-and-wan-on-one-machine). Rounds and online bytes are per block and per party; key bytes at $\lambda = 128$.

<!-- generated:fss_net:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `prix/models/modern.py` (registered in `benchmarks/model_registry.py`; released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`prix/models/hf.py` and `benchmarks/model_registry.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude.

<!-- generated:real_weights:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:real_weights:end -->

### 2.9 Sparse Mixture-of-Experts (`Moonlight-16B-A3B`)

`prix.nn.MoE` supports DeepSeek-V3 / Moonlight-style fine-grained Mixture-of-Experts layers ($E_{\text{routed}} = 64, E_{\text{shared}} = 2, k = 6$, sigmoid affinity with group-normalized top-$k$ weights and `routed_scaling_factor`) along two orthogonal axes:
- **Routing privacy (`moe_routing`):** `oblivious` evaluates all 64 experts on stacked tensor contractions and selects the active outputs via secret-shared top-$k$ indicator masks (hiding expert choice); `revealed` reconstructs only the top-$k$ expert indices per token and runs only the $k = 6$ selected experts (less online traffic and key material, at the cost of revealing load-balance patterns).
- **Top-$k$ selection (`moe_topk`):** `pairwise` compares all $\binom{E}{2}$ pairs in 1 round and compares each rank against $E - k$ in 1 round (2 comparison rounds total); `argmax` runs $k$ sequential tournament trees ($k \lceil \log_2 E \rceil$ comparison rounds, $O(kE)$ comparisons).

`Moonlight-16B-A3B` has **27 layers: 1 dense (layer 0) + 26 MoE**. The block benchmarked here is one MoE layer; the "26L" totals are extrapolated over the 26 MoE layers only (labelled `*_extrapolated` in new results), while `--models moonlight_moe_full` measures all 27 layers end to end. The tables include a WAN floor column (rounds × 40 ms).

#### 26 MoE layers of `Moonlight-16B-A3B`: routing comparison ($L = 32$, `sigma` preset, online phase)
<!-- generated:moe_routing:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:moe_routing:end -->

#### Real checkpoint: `moonshotai/Moonlight-16B-A3B-Instruct` layer 1 ($L = 32$, $\max|x| = 0.25$)
<!-- generated:real_weights_moe:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:real_weights_moe:end -->

`prix/models/inkling.py` also implements Thinking Machines Lab's looped sparse-MoE architecture (`Inkling-2-Mini`: 24 physical / 48 logical looped layers, 128 routed experts with top-8 sigmoid routing, soft-capped SwiGLU, Block Attention Residuals, static/dynamic short causal convolutions, learned relative position bias, per-token attention sinks, and L2 head clipping) and registers `inkling2_mini`, `inkling2_mini_full_attn`, and `inkling2_tiny_loop` under `benchmark_fss_modes.py` (`bash benchmarks/run_studies.sh inkling`; `SMOKE=1` runs `inkling2_tiny_loop`).

### 2.10 Sustained Throughput (`tokens/min`) & Pipelining

Single-request latency (`batch_size = 1`) leaves both XLA GEMM units and link bandwidth underutilized, especially during autoregressive token-by-token generation where linear projections shrink to matrix-vector products and stall on network RTT. `benchmarks/benchmark_throughput.py` (`run_studies.sh throughput`) sweeps batch size $B$ and `prix.distributed.pipeline.MicroBatchPipeline(num_microbatches=M)` across `local`, `lan` (10 Gbit/s, 0.2 ms RTT), `lan1g` (1 Gbit/s, 1 ms RTT), and `wan` (100 Mbit/s, 40 ms RTT) for:
- **Prefill / Encoder blocks** (`bert_base`, `smollm2_135m`): parallel sequence evaluation over $(B, L, d)$, overlapping Beaver openings, local GEMMs, and interactive probabilistic `TruncPr` openings across micro-batches while preserving `coalesced_linear` wire coalescing.
- **KV-cached autoregressive decode** (`CachedDecoderLM` + secret-shared `KVCache`, without speculative decoding): prompt prefill $(B, L_{\text{prompt}}, d)$ followed by incremental cached decode steps $(B, 1, d)$, reporting both `s/tok` at $B = 1$ and sustained `tokens/min` at peak $(B, M)$.

#### Prefill / Encoder throughput (`tokens/min`)
<!-- generated:throughput_prefill:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:throughput_prefill:end -->

#### KV-cached autoregressive decode throughput (`tokens/min`)
<!-- generated:throughput_decode:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:throughput_decode:end -->

## 3. Private Training & Fine-Tuning

### 3.1 PriX vs. CrypTen (MNIST & TinyBERT)

`benchmarks/benchmark_training.py` benchmarks end-to-end secret-shared forward + backward (`prix.value_and_grad`) + SGD parameter update steps on CPU (2 parties, batch size 64, `mode="crypten"` so both frameworks execute the same polynomial/limit approximations), alongside a 1-block `TinyBERT` Transformer training step ($L = 32, d = 128$).

<!-- generated:training:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:training:end -->

### 3.2 Private Transformer Fine-Tuning: LoRA vs. Full & Presets

`benchmarks/benchmark_finetuning.py` (`run_studies.sh training_finetune`) benchmarks 2-party Transformer sequence-classification fine-tuning across adaptation regimes (`lora` via `prix.nn.inject_lora` with frozen public base weights vs. `full` private fine-tuning), MPC presets (`sigma`, `crypten`) matched against float32 plaintext JAX from identical initial weights and batch order, and `MicroBatchPipeline` training throughput (`tokens/min`).

<!-- generated:training_finetune:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:training_finetune:end -->

## 4. GLUE accuracy and external baselines

`benchmarks/benchmark_glue.py` evaluates PriX presets on GLUE (SST-2, MRPC, MNLI; ViT reports agreement with plaintext, not accuracy) with seeded `head` / `random` / `stratified` sampling, Wilson confidence intervals and exact McNemar tests (`merge_glue_shards.py`); `run_studies.sh glue_full` runs RTE, MRPC, SST-2, and MNLI-m in full for `spline` and `step` at $L = 128$ (set `MODEL_MAX_SAMPLES=bert_base_mnli=1000` to cap MNLI-m), and `run_studies.sh glue_subset1000` drives the 1000-example runs. `--length-bucket N` (32 in `run_glue_full.sh`) runs each shard's batches in token-length order and trims each batch to the next multiple of $N$ tokens; only right padding, which the attention mask already excludes, is dropped, and logits are returned in row order. The batch's sequence length is a public shape, as it is without bucketing. To compare against the official SHAFT, PUMA and SIGMA artifacts in [`baselines/`](../baselines/), evaluate exactly the same examples:

```bash
python benchmarks/benchmark_glue.py --subset-file baselines/subsets/mnli_stratified_n1000_s0.json ...
```

A subset file (`baselines/subsets/<name>.json`, written by `baselines/make_subsets.py`) records the row indices, the split file's sha256 and sha256 digests of the tokenized batch; `benchmark_glue.py` re-tokenizes and refuses to run if the token digest differs, so every system sees the same token ids. Committed subsets include `{sst2,mrpc,mnli}_head_n128`, `*_head_nfull` and `mnli_stratified_n1000_s0`. See `baselines/README.md` for the baselines' threat models and comparability limits (e.g. official SHAFT reveals $x$ to within one period and its TFP mode is not secure against party 0; PUMA is 3-party ABY3 with 18 fractional bits).


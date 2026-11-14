# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one.

> [!NOTE]
> No results have been generated with the current code yet; each block below is pending. Generate them with `bash benchmarks/run_studies.sh <stage>` (`SMOKE=1` for a quick check, `DEVICE=cuda` for GPU stages; stages `fss_main`, `modern`, `throughput`, `dealer`, `ablation`, `glue_full`, `glue_subset1000`, `prg`, `training_finetune`, `trunc_failure`, `real_weights`, `range`, `llm_fidelity`, `baselines`, `fss_baselines`, `network`, `crypten`, `multihost`, `multidevice`, `tables`) and `make tables`.

CPU runner for §1: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_studies.sh crypten`; GPU runs use `DEVICE=cuda bash benchmarks/run_studies.sh fss_main fss_baselines throughput crypten` (see [GCP multi-device setup](gcp_multidevice.md); interactive GPU demos in Colabs [05](../examples/05_prix_vs_crypten_gpu.ipynb) and [06](../examples/06_protocols_gpu.ipynb)).

### How results are produced

- **Simulated dealer, explicitly.** Cost benchmarks opt in to the simulated dealer (`benchmarks/provenance.py: use_simulated_dealer()`, which sets `mpc.dealer: "simulated"`, `mpc.simulated_dealer: True` and `PRIX_SIMULATED_DEALER=1`; loading a preset with `prix.run(mode=...)` keeps it). Its online rounds, bytes and computation equal a real dealer's (a test checks this across `"simulated"`, `"online"`, `"offline"`, and `"files"`); preprocessing (key) sizes are reported separately, and `key_transfer_s*` gives the time a real dealer would need to ship them (not included in `time_s`). A real dealer also adds a one-time opening of $W - b$ per static weight (a setup cost, e.g. 8 KB for a 64×16 embedding). **These are cost measurements, not secure executions.**
- **Provenance per variant.** Every variant result stores `_env` ([provenance](provenance.md)): git version, resolved config hash, the PRG that actually ran, `simulated_dealer`, `prix.security_profile()`, `prix.launcher.runtime_env()` and the host (CPU model, load).
- **PRG.** `run_studies.sh` passes `--fss-prg auto --prng aes128` on CPU and `--fss-prg auto --prng auto` on GPU/TPU, and `run_network.sh` passes `--fss-prg auto --prng auto` (`auto` = AES-128 with AES-NI on CPU, ChaCha12 elsewhere); every table must state its PRG, and `make_tables.py` refuses results whose effective PRG is not cryptographic.
- **Timing.** Default 10 repeats after warm-up, medians with IQR / p10–p90; `check_load` aborts if the 1-minute load average exceeds `--max-load` (default 2); full `run_studies.sh` runs pin cores (`PRIX_PIN_CORES=1`). Totals computed from one block are labelled `*_extrapolated`; `<model>_full` variants measure every layer.
- **Rounds and bytes** follow the [counter definitions](transports.md#communication-counters): synchronous wait points, and bytes per destination at their true dtype size.

> [!NOTE]
> **How to read these numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication. In §1, following standard MPC evaluation practice, PriX times only the **online phase** (`prix.dealer` records the simulated dealer's correlated randomness before each timed run and replays it under `prix_online`; pass `--prix-inline` to measure inline generation under `prix`), whereas CrypTen's `TFP` provider lacks an offline/online separation and generates triples inline. In §2, unless `--online-only` is passed to `benchmark_fss_modes.py`, timings include inline generation of correlated randomness by `mpc.dealer: "simulated"`. Each primitive in §1 is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. PyTorch Curl (CrypTen)

The PyTorch baseline is the official Curl reference implementation ([jimouris/curl](https://github.com/jimouris/curl), a CrypTen fork) running its published configuration (`configs/default.yaml`: PyWavelets bior2.2 wavelet one-hot LUTs, interactive `[EGK+20]` `TruncPr`, 8-round GMW carry-lookahead comparisons, and standard Beaver triples). Both frameworks run `curl` with identical table sizes, domains, and protocol choices; PyTorch Curl communicates through `gloo`, PriX through its own peer-to-peer TCP transport. Focusing §1 on `curl` avoids security and round-count confounds from CrypTen/SHAFT's 0-round local share truncation and isolates XLA kernel fusion and pruned limb GEMMs on an equal-round, upstream PyTorch baseline. Consistent with standard MPC benchmarking practice, PriX reports online-phase latency (`prix.dealer` replay), while CrypTen runs with inline `TFP` triple generation because `TFP` does not separate an offline phase.


### 1.1 Communication

- **Communication matches.** Both frameworks run the same wavelet LUTs, interactive `[EGK+20]` truncation, 8-round GMW carry-lookahead comparisons, and standard Beaver triples; PriX opens the shared operand of each carry-lookahead AND once instead of twice (a TODO in CrypTen).

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · python_version: `3.13.15` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `5e6a5f90928bdaecb45e37d15239ab0d8a2484cd` · timestamp_utc: `2026-11-12T22:49:39Z` · loadavg_1m_at_start: `6.44189453125`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs |
|---|---:|---:|
| BertTiny (2-Block, seq=16) | 1032.95 | 318.62 |
| BertBase (1-Block, seq=16) | 3552.84 | 875.75 |
| GPT2 (1-Block, seq=16) | 4837.58 | 811.95 |
| Llama (1-Block, d=768, seq=16) | 3462.75 | 1076.64 |
| ModernBert (1-Block, seq=16) | 2366.48 | 583.68 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | Curl LUTs |
|---|---:|
| BertTiny (2-Block, seq=16) | **3.24x** |
| BertBase (1-Block, seq=16) | **4.06x** |
| GPT2 (1-Block, seq=16) | **5.96x** |
| Llama (1-Block, d=768, seq=16) | **3.22x** |
| ModernBert (1-Block, seq=16) | **4.05x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | Curl LUTs |
|---|---:|
| Private MatMul (128x128) | 34.34 / 7.08 (**4.85x**) |
| Private Mul (128x128) | 13.29 / 6.21 (**2.14x**) |
| Comparison / ReLU (32x64) | 28.48 / 9.23 (**3.08x**) |
| Exp (32x64) | 54.56 / 15.10 (**3.61x**) |
| Reciprocal (32x64) | 38.99 / 9.65 (**4.04x**) |
| InvSqrt (32x64) | 213.30 / 22.64 (**9.42x**) |
| GeLU (32x64) | 27.94 / 6.71 (**4.17x**) |
| SiLU (32x64) | 20.38 / 7.38 (**2.76x**) |
| Softmax (4x32x32) | 363.65 / 87.14 (**4.17x**) |
| LayerNorm (4x32x64) | 57.54 / 16.41 (**3.51x**) |
<!-- generated:cpu_ops:end -->

### 1.3 GPU (NVIDIA Tesla T4)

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

### 1.4 GPU (NVIDIA A100-SXM4-40GB)

<!-- generated:a100_env:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:a100_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:a100_llm_latency:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:a100_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:a100_llm_speedup:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:a100_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:a100_ops:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:a100_ops:end -->

## 2. Protocol presets: spline, FuseFSS, Wave, SIGMA, Curl, SHAFT, Poly

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`mpc.dealer: "simulated"`, explicitly opted in by the benchmark drivers; PriX refuses it otherwise): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.dealer`). This is analogous to CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.dealer.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `fusefss` | FuseFSS 2-round spline gates (Ma et al., ICML 2026) | **648** | **0.47 GB** | 20.2 GB | 77.5 s | **0.0003** |
| `wave` | 2-round Wave (Grotto DPF + DCF) | 732 | 0.76 GB | 10.5 GB | 66.9 s | 0.0028 |
| `sigma` | SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt | 900 | 0.95 GB | 24.8 GB | 117.5 s | 0.0014 |
| `curl` | Curl wavelet LUTs (one-hot) + `[EGK+20]` | 1,464 | 2.45 GB | **5.3 GB** | 62.2 s | 0.0085 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 2,700 | 5.66 GB | 9.1 GB | 52.6 s | 0.0011 |
<!-- generated:fss_bert_base:end -->

<!-- generated:fss_claim:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **FuseFSS** | **Wave** | **SIGMA** | **Curl** | **SHAFT** | **Poly** |
|---|---|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 2 / 6.3 MB | 2 / 15.7 MB | 6 / 22.1 MB | 4 / 15.7 MB | 12 / 217.1 MB | 15 / 235.9 MB |
| | key 1P (λ=128) / time / MAE | 418 MB / 1.57 s / 5.4e-04 | 302 MB / 3.29 s / 2.0e-03 | 548 MB / 3.39 s / 7.6e-04 | 119 MB / 0.32 s / 2.5e-03 | 396 MB / 2.02 s / 9.8e-04 | 374 MB / 1.57 s / 9.1e-04 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 20 / 7.9 MB | 24 / 17.4 MB | 28 / 26.8 MB | 81 / 102.2 MB | 74 / 224.9 MB | 135 / 107.7 MB |
| | key 1P (λ=128) / time / MAE | 549 MB / 2.03 s / 9.0e-06 | 527 MB / 2.51 s / 7.6e-05 | 671 MB / 3.13 s / 1.7e-05 | 217 MB / 0.87 s / 3.6e-03 | 319 MB / 1.53 s / 3.0e-04 | 169 MB / 0.81 s / 1.7e-04 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 10 / 4.7 MB | 11 / 4.8 MB | 14 / 4.7 MB | 12 / 4.7 MB | 63 / 4.8 MB | 49 / 4.8 MB |
| | key 1P (λ=128) / time / MAE | 128 MB / 0.37 s / 9.2e-06 | 8 MB / 0.30 s / 2.8e-05 | 128 MB / 0.40 s / 5.6e-04 | 8 MB / 0.07 s / 2.2e-05 | 7 MB / 0.18 s / 9.9e-06 | 7 MB / 0.15 s / 8.8e-04 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 648 / 0.473 GB | 732 / 0.757 GB | 900 / 0.946 GB | 1,464 / 2.454 GB | 2,700 / 5.664 GB | 3,132 / 4.484 GB |
| | key 1P (λ=128) / time / block MAE | 20.19 GB / 77.5 s / 0.0003 | 10.49 GB / 66.9 s / 0.0028 | 24.79 GB / 117.5 s / 0.0014 | 5.27 GB / 62.2 s / 0.0085 | 9.11 GB / 52.6 s / 0.0011 | 7.05 GB / 45.4 s / 0.0023 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,296 / 1.260 GB | 1,464 / 2.019 GB | 1,800 / 2.523 GB | 2,928 / 7.148 GB | 5,400 / 15.103 GB | 6,264 / 11.955 GB |
| | key 1P (λ=128) / time / block MAE | 53.83 GB / 224.0 s / 0.0003 | 27.96 GB / 179.1 s / 0.0028 | 66.10 GB / 349.4 s / 0.0014 | 14.64 GB / 122.4 s / 0.0085 | 24.29 GB / 156.9 s / 0.0011 | 18.80 GB / 134.5 s / 0.0022 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 624 / 0.198 GB | 708 / 0.312 GB | 876 / 0.379 GB | 1,452 / 1.220 GB | 2,700 / 2.143 GB | 3,120 / 1.881 GB |
| | key 1P (λ=128) / time / block MAE | 7.73 GB / 34.8 s / 0.0003 | 3.64 GB / 29.9 s / 0.0028 | 9.88 GB / 50.6 s / 0.0014 | 2.26 GB / 22.1 s / 0.0105 | 3.58 GB / 26.3 s / 0.0011 | 2.96 GB / 42.6 s / 0.0013 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 648 / 0.473 GB | 732 / 0.757 GB | 900 / 0.946 GB | 1,464 / 2.454 GB | 2,700 / 5.664 GB | 3,132 / 4.484 GB |
| | key 1P (λ=128) / time / block MAE | 20.19 GB / 77.8 s / 0.0003 | 10.49 GB / 65.7 s / 0.0028 | 24.79 GB / 120.5 s / 0.0013 | 5.27 GB / 37.9 s / 0.0085 | 9.11 GB / 54.9 s / 0.0011 | 7.05 GB / 57.4 s / 0.0023 |
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** A LUT mode's Transformer-block error is dominated by inputs outside its tables, not by table accuracy: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ leaves a fixed reciprocal domain whenever attention is near-uniform, and LayerNorm's `inv_sqrt` sees row variances far above 16. PriX sizes the inverse table from the softmax length (as SIGMA §5.2.3 does), and the `spline` preset's `inv_sqrt` is a spline gate on the exact fixed-point grid (accurate on $[2^{-16}, 2^{16})$, saturating above). The `sigma` preset implements SIGMA's own `rsqrt`, a 13-bit float table that covers every positive input. See Section 6.3 of the paper.

### 2.3 FSS modes on a GPU (NVIDIA A100)

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. SIGMA's published GPU figures include host-to-device key transfer and use custom CUDA kernels, so they are not directly comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_gpu:end -->

### 2.4 Wave LUT indexing

`wave` reduces a LUT input to its bin index with Wave's Grotto DPF + DCF (`lut_indexing="wave"`, 2 rounds).

### 2.5 Ring width: could PriX use $\mathbb{Z}_{2^{32}}$?

`benchmarks/ring_sweep.py` runs one `BERT-base`-shaped block ($L=128$, random weights) per mode at fixed-point precision $f \in \{16, 12, 10, 8\}$ with the ring probe on (`PRIX_RING_PROBE=1`, `prix/ringprobe.py`). The probe reconstructs every value where a 32-bit ring would first break and counts violations: TruncPr inputs $\ge 2^{29}$, comparison inputs $\ge 2^{30}$, LUT / Truncate-Reduce inputs $\ge 2^{31}$, and the *expected* number of catastrophic local (SecureML-style) truncations, $\sum |x| / 2^{31}$. When both are zero, the 64-bit result at precision $f$ is what a 32-bit ring would compute. Cells show block MAE; ✗ marks a configuration that would be wrong in 32 bits.

<!-- generated:ring_sweep:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:ring_sweep:end -->

### 2.6 Network: local, LAN and WAN

`bash benchmarks/run_network.sh` runs one `BERT-base` block ($L=128$, 2 parties) per variant with the TCP transport's built-in network emulation (`PRIX_NET_LATENCY_MS` one-way delay, `PRIX_NET_BANDWIDTH_MBPS` per direction): now local (no emulation), `lan` (0.1 ms one-way / 10 Gbit/s, 0.2 ms RTT), `lan1g` (0.5 ms / 1 Gbit/s) and WAN (20 ms / 100 Mbit/s), 10 repeats, for `bert_base` ($L=128$) and `bert_base_16`; emulation details in [Transports](transports.md#emulating-lan-and-wan-on-one-machine). Rounds and online bytes are per block and per party; key bytes at $\lambda = 128$.

<!-- generated:fss_net:begin -->
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FuseFSS | 54 | 39 | 1.68 | 6.25 | 6.16 | 10.01 | 0.00034 |
| Wave | 61 | 63 | 0.87 | 5.46 | 5.68 | 11.22 | 0.0028 |
| SIGMA | 75 | 79 | 2.07 | 9.73 | 9.83 | 16.97 | 0.0014 |
| Curl | 122 | 205 | 0.44 | 2.98 | 2.95 | 21.30 | 0.0085 |
| SHAFT | 225 | 472 | 0.76 | 4.37 | 4.32 | 45.72 | 0.0011 |
| Poly | 261 | 374 | 0.59 | 3.71 | 3.83 | 37.80 | 0.0023 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `examples/llms/models/modern.py` (released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`examples/llms/models/hf_weights.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude. `benchmarks/real_weights_attribution.py` changes one setting at a time to attribute failures (so far: SIGMA's LayerNorm range, ViT's GeLU tails, SIGMA on Gemma 2's zeroth-order tanh).

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | FuseFSS | Wave | SIGMA | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.0008 | 0.0087 | 0.0041 | **0.19** | **0.21** | **0.23** | **0.23** |
| SmolLM2 135M | 747 | 0.0036 | 0.049 | 0.0086 | **0.36** | 0.041 | 0.034 | 0.004 |
| Gemma 3 270M | 42175 | 0.098 | **1.9** | 0.18 | **6.7** | 0.72 | **2.8** | **4e+08** |
| Gemma 2 2B | 834 | 0.0042 | 0.02 | **0.34** | **0.33** | **0.17** | **0.34** | **0.34** |
| ViT-B/16 | 990 | 0.0022 | **0.33** | 0.0061 | **3.4** | 0.045 | 0.085 | **7e+05** |
<!-- generated:real_weights:end -->

### 2.9 Sparse Mixture-of-Experts (`Moonlight-16B-A3B`)

`prix.nn.MoE` supports DeepSeek-V3 / Moonlight-style fine-grained Mixture-of-Experts layers ($E_{\text{routed}} = 64, E_{\text{shared}} = 2, k = 6$, sigmoid affinity with group-normalized top-$k$ weights and `routed_scaling_factor`) along two orthogonal axes:
- **Routing privacy (`moe_routing`):** `oblivious` evaluates all 64 experts on stacked tensor contractions and selects the active outputs via secret-shared top-$k$ indicator masks (hiding expert choice); `revealed` reconstructs only the top-$k$ expert indices per token and runs only the $k = 6$ selected experts (less online traffic and key material, at the cost of revealing load-balance patterns).
- **Top-$k$ selection (`moe_topk`):** `pairwise` compares all $\binom{E}{2}$ pairs in 1 round and compares each rank against $E - k$ in 1 round (2 comparison rounds total); `argmax` runs $k$ sequential tournament trees ($k \lceil \log_2 E \rceil$ comparison rounds, $O(kE)$ comparisons).

`Moonlight-16B-A3B` has **27 layers: 1 dense (layer 0) + 26 MoE**. The block benchmarked here is one MoE layer; the "26L" totals are extrapolated over the 26 MoE layers only (labelled `*_extrapolated` in new results), while `--models moonlight_moe_full` measures all 27 layers end to end. The tables include a WAN floor column (rounds × 40 ms).

#### 26 MoE layers of `Moonlight-16B-A3B`: routing comparison ($L = 32$, `spline` preset, online phase)
<!-- generated:moe_routing:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:moe_routing:end -->

#### Real checkpoint: `moonshotai/Moonlight-16B-A3B-Instruct` layer 1 ($L = 32$, $\max|x| = 0.25$)
<!-- generated:real_weights_moe:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:real_weights_moe:end -->

### 2.10 Sustained Throughput (`tokens/min`) & Pipelining

Single-request latency (`batch_size = 1`) leaves both XLA GEMM units and link bandwidth underutilized, especially during autoregressive token-by-token generation where linear projections shrink to matrix-vector products and stall on network RTT. `benchmarks/benchmark_throughput.py` (`run_studies.sh throughput`) sweeps batch size $B$ and `prix.pipeline.MicroBatchPipeline(num_microbatches=M)` across `local`, `lan` (10 Gbit/s, 0.2 ms RTT), `lan1g` (1 Gbit/s, 1 ms RTT), and `wan` (100 Mbit/s, 40 ms RTT) for:
- **Prefill / Encoder blocks** (`bert_base`, `smollm2_135m`): parallel sequence evaluation over $(B, L, d)$, overlapping Beaver openings, local GEMMs, and interactive EGK `TruncPr` openings across micro-batches while preserving `coalesced_linear` wire coalescing.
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

`benchmarks/benchmark_finetuning.py` (`run_studies.sh training_finetune`) benchmarks 2-party Transformer sequence-classification fine-tuning across adaptation regimes (`lora` via `prix.nn.inject_lora` with frozen public base weights vs. `full` private fine-tuning), MPC presets (`spline`, `sigma`, `crypten`) matched against float32 plaintext JAX from identical initial weights and batch order, and `MicroBatchPipeline` training throughput (`tokens/min`).

<!-- generated:training_finetune:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:training_finetune:end -->

## 4. GLUE accuracy and external baselines

`benchmarks/benchmark_glue.py` evaluates PriX presets on GLUE (SST-2, MRPC, MNLI; ViT reports agreement with plaintext, not accuracy) with seeded `head` / `random` / `stratified` sampling, Wilson confidence intervals and exact McNemar tests (`merge_glue_shards.py`); `run_studies.sh glue_full` and `glue_subset1000` drive the full and 1000-example runs. To compare against the official SHAFT, PUMA and SIGMA artifacts in [`baselines/`](../baselines/), evaluate exactly the same examples:

```bash
python benchmarks/benchmark_glue.py --subset-file baselines/subsets/mnli_stratified_n1000_s0.json ...
```

A subset file (`baselines/subsets/<name>.json`, written by `baselines/make_subsets.py`) records the row indices, the split file's sha256 and sha256 digests of the tokenized batch; `benchmark_glue.py` re-tokenizes and refuses to run if the token digest differs, so every system sees the same token ids. Committed subsets include `{sst2,mrpc,mnli}_head_n128`, `*_head_nfull` and `mnli_stratified_n1000_s0`. See `baselines/README.md` for the baselines' threat models and comparability limits (e.g. official SHAFT reveals $x$ to within one period and its TFP mode is not secure against party 0; PUMA is 3-party ABY3 with 18 fractional bits).


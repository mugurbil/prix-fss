# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one.

> [!NOTE]
> These numbers have not yet been regenerated with the current code. Regenerate them with `bash benchmarks/run_studies.sh <stage>` (`SMOKE=1` for a quick check; stages `fss_main`, `modern`, `moe`, `dealer`, `ablation`, `glue_full`, `glue_subset1000`, `prg`, `training_mnist`, `trunc_failure`, `real_weights`, `accuracy`, `ring_sweep`, `network`, `crypten`, `multihost`, `tables`) and `make tables`.

CPU runner for §1: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_studies.sh crypten`; GPU numbers come from the two Colab notebooks ([05](../examples/05_prix_vs_crypten_gpu.ipynb), [06](../examples/06_protocols_gpu.ipynb)).

### How results are produced

- **Simulated dealer, explicitly.** Cost benchmarks opt in to the simulated dealer (`benchmarks/provenance.py: use_simulated_dealer()`, which sets `mpc.dealer: "simulated"`, `mpc.simulated_dealer: True` and `PRIX_SIMULATED_DEALER=1`; loading a preset with `prix.run(mode=...)` keeps it). Its online rounds, bytes and computation equal a real dealer's (a test checks this across `"simulated"`, `"online"`, `"offline"`, and `"files"`); preprocessing (key) sizes are reported separately, and `key_transfer_s*` gives the time a real dealer would need to ship them (not included in `time_s`). A real dealer also adds a one-time opening of $W - b$ per static weight (a setup cost, e.g. 8 KB for a 64×16 embedding). **These are cost measurements, not secure executions.**
- **Provenance per variant.** Every variant result stores `_env` ([provenance](provenance.md)): git version, resolved config hash, the PRG that actually ran, `simulated_dealer`, `prix.security_profile()`, `prix.launcher.runtime_env()` and the host (CPU model, load).
- **PRG.** `run_studies.sh` passes `--fss-prg auto --prng aes128` and `run_network.sh` `--fss-prg auto --prng auto` (`auto` = AES-128 with AES-NI on CPU, ChaCha12 elsewhere); every table must state its PRG, and `make_tables.py` refuses results whose effective PRG is not cryptographic.
- **Timing.** Default 10 repeats after warm-up, medians with IQR / p10–p90; `check_load` aborts if the 1-minute load average exceeds `--max-load` (default 2); full `run_studies.sh` runs pin cores (`PRIX_PIN_CORES=1`). Totals computed from one block are labelled `*_extrapolated`; `<model>_full` variants measure every layer.
- **Rounds and bytes** follow the [counter definitions](transports.md#communication-counters): synchronous wait points, and bytes per destination at their true dtype size.

> [!NOTE]
> **How to read these numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication. In §1, following standard MPC evaluation practice, PriX times only the **online phase** (`prix.dealer` records the simulated dealer's correlated randomness before each timed run and replays it under `prix_online`; pass `--prix-inline` to measure inline generation under `prix`), whereas CrypTen's `TFP` provider lacks an offline/online separation and generates triples inline. In §2, unless `--online-only` is passed to `benchmark_fss_modes.py`, timings include inline generation of correlated randomness by `mpc.dealer: "simulated"`. Each primitive in §1 is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. PyTorch Curl (CrypTen)

The PyTorch baseline is the official Curl reference implementation ([jimouris/curl](https://github.com/jimouris/curl), a CrypTen fork) running its published configuration (`configs/default.yaml`: PyWavelets bior2.2 wavelet one-hot LUTs, interactive `[EGK+20]` `TruncPr`, 8-round GMW carry-lookahead comparisons, and standard Beaver triples). Both frameworks run `curl` with identical table sizes, domains, and protocol choices; PyTorch Curl communicates through `gloo`, PriX through its own peer-to-peer TCP transport. Focusing §1 on `curl` avoids security and round-count confounds from CrypTen/SHAFT's 0-round local share truncation and isolates XLA kernel fusion and pruned limb GEMMs on an equal-round, upstream PyTorch baseline. Consistent with standard MPC benchmarking practice, PriX reports online-phase latency (`prix.dealer` replay), while CrypTen runs with inline `TFP` triple generation because `TFP` does not separate an offline phase.

<p align="center"><img src="figures/llm_latency.png" alt="GPT-2 block latency, PyTorch Curl vs PriX, CPU and GPU" width="95%"/></p>
<p align="center"><img src="figures/llm_speedup.png" alt="PriX speedup over PyTorch Curl on five Transformer blocks" width="95%"/></p>
<p align="center"><img src="figures/primitive_speedup.png" alt="PriX speedup over PyTorch Curl on ten primitives" width="95%"/></p>

### 1.1 Communication

- **Communication matches.** Both frameworks run the same wavelet LUTs, interactive `[EGK+20]` truncation, 8-round GMW carry-lookahead comparisons, and standard Beaver triples; PriX opens the shared operand of each carry-lookahead AND once instead of twice (a TODO in CrypTen).

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · python_version: `3.13.15` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `8b2f2d3f12373ab72cc852273fa56847cd40bf39` · timestamp_utc: `2026-11-10T15:30:46Z` · loadavg_1m_at_start: `8.87548828125`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs |
|---|---:|---:|
| BertTiny (2-Block, seq=16) | 868.65 | 240.54 |
| BertBase (1-Block, seq=16) | 3233.60 | 367.04 |
| GPT2 (1-Block, seq=16) | 4980.01 | 376.10 |
| Llama (1-Block, d=768, seq=16) | 2527.47 | 398.86 |
| ModernBert (1-Block, seq=16) | 2012.09 | 303.68 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | Curl LUTs |
|---|---:|
| BertTiny (2-Block, seq=16) | **3.61x** |
| BertBase (1-Block, seq=16) | **8.81x** |
| GPT2 (1-Block, seq=16) | **13.24x** |
| Llama (1-Block, d=768, seq=16) | **6.34x** |
| ModernBert (1-Block, seq=16) | **6.63x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | Curl LUTs |
|---|---:|
| Private MatMul (128x128) | 28.18 / 5.42 (**5.20x**) |
| Private Mul (128x128) | 12.33 / 3.05 (**4.04x**) |
| Comparison / ReLU (32x64) | 22.30 / 6.66 (**3.35x**) |
| Exp (32x64) | 53.14 / 13.05 (**4.07x**) |
| Reciprocal (32x64) | 37.07 / 8.03 (**4.62x**) |
| InvSqrt (32x64) | 129.35 / 16.72 (**7.74x**) |
| GeLU (32x64) | 33.03 / 5.89 (**5.61x**) |
| SiLU (32x64) | 24.64 / 5.82 (**4.23x**) |
| Softmax (4x32x32) | 277.08 / 71.52 (**3.87x**) |
| LayerNorm (4x32x64) | 57.58 / 13.55 (**4.25x**) |
<!-- generated:cpu_ops:end -->

### 1.3 GPU (NVIDIA Tesla T4, Google Colab)

<!-- generated:gpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.00GHz` · gpu_model: `Tesla T4` · python_version: `3.13.16` · jax_version: `0.11.1` · torch_version: `2.14.1+cu130` · prix_commit: `eb906f0613365ddba149859272af8f28b90ee48c` · timestamp_utc: `2026-11-10T00:11:33Z` · loadavg_1m_at_start: `2.51611328125`
<!-- generated:gpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:gpu_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs |
|---|---:|---:|
| BertTiny (2-Block, seq=16) | 1908.11 | 639.93 |
| BertBase (1-Block, seq=16) | 1681.20 | 716.23 |
| GPT2 (1-Block, seq=16) | 1716.08 | 647.17 |
| Llama (1-Block, d=768, seq=16) | 1711.18 | 692.79 |
| ModernBert (1-Block, seq=16) | 1547.55 | 683.10 |
<!-- generated:gpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:gpu_llm_speedup:begin -->
| Model | Curl LUTs |
|---|---:|
| BertTiny (2-Block, seq=16) | **2.98x** |
| BertBase (1-Block, seq=16) | **2.35x** |
| GPT2 (1-Block, seq=16) | **2.65x** |
| Llama (1-Block, d=768, seq=16) | **2.47x** |
| ModernBert (1-Block, seq=16) | **2.27x** |
<!-- generated:gpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:gpu_ops:begin -->
| Benchmark | Curl LUTs |
|---|---:|
| Private MatMul (128x128) | 20.11 / 7.12 (**2.83x**) |
| Private Mul (128x128) | 11.74 / 6.29 (**1.87x**) |
| Comparison / ReLU (32x64) | 45.76 / 14.82 (**3.09x**) |
| Exp (32x64) | 72.41 / 30.92 (**2.34x**) |
| Reciprocal (32x64) | 36.77 / 16.03 (**2.29x**) |
| InvSqrt (32x64) | 133.21 / 28.65 (**4.65x**) |
| GeLU (32x64) | 23.56 / 17.54 (**1.34x**) |
| SiLU (32x64) | 23.88 / 15.89 (**1.50x**) |
| Softmax (4x32x32) | 494.31 / 163.58 (**3.02x**) |
| LayerNorm (4x32x64) | 201.75 / 56.66 (**3.56x**) |
<!-- generated:gpu_ops:end -->

### 1.4 GPU (NVIDIA A100-SXM4-40GB, Google Colab)

<!-- generated:a100_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · gpu_model: `NVIDIA A100-SXM4-40GB` · python_version: `3.13.16` · jax_version: `0.11.1` · torch_version: `2.14.1+cu130` · prix_commit: `eb906f0613365ddba149859272af8f28b90ee48c` · timestamp_utc: `2026-11-10T00:24:00Z` · loadavg_1m_at_start: `3.12548828125`
<!-- generated:a100_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:a100_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs |
|---|---:|---:|
| BertTiny (2-Block, seq=16) | 1131.79 | 423.14 |
| BertBase (1-Block, seq=16) | 633.03 | 383.45 |
| GPT2 (1-Block, seq=16) | 603.38 | 377.37 |
| Llama (1-Block, d=768, seq=16) | 696.49 | 414.78 |
| ModernBert (1-Block, seq=16) | 610.70 | 335.92 |
<!-- generated:a100_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:a100_llm_speedup:begin -->
| Model | Curl LUTs |
|---|---:|
| BertTiny (2-Block, seq=16) | **2.67x** |
| BertBase (1-Block, seq=16) | **1.65x** |
| GPT2 (1-Block, seq=16) | **1.60x** |
| Llama (1-Block, d=768, seq=16) | **1.68x** |
| ModernBert (1-Block, seq=16) | **1.82x** |
<!-- generated:a100_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:a100_ops:begin -->
| Benchmark | Curl LUTs |
|---|---:|
| Private MatMul (128x128) | 11.96 / 4.68 (**2.56x**) |
| Private Mul (128x128) | 7.52 / 4.63 (**1.62x**) |
| Comparison / ReLU (32x64) | 26.19 / 12.10 (**2.16x**) |
| Exp (32x64) | 40.65 / 22.20 (**1.83x**) |
| Reciprocal (32x64) | 20.04 / 10.94 (**1.83x**) |
| InvSqrt (32x64) | 68.07 / 10.81 (**6.30x**) |
| GeLU (32x64) | 16.10 / 10.61 (**1.52x**) |
| SiLU (32x64) | 15.95 / 11.57 (**1.38x**) |
| Softmax (4x32x32) | 302.91 / 113.94 (**2.66x**) |
| LayerNorm (4x32x64) | 79.67 / 22.71 (**3.51x**) |
<!-- generated:a100_ops:end -->

## 2. FSS and wavelet modes: default, Wave, SIGMA, Curl, SHAFT

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2, which PriX's `sigma` mode reproduces within 3–4 % for GeLU/SiLU/`inv_sqrt` (11 % for the reciprocal's online bytes). `sigma_ext` is SIGMA with the default preset's range-extended `inv_sqrt`, so that the block-error gap between `sigma` and `default` can be attributed to LayerNorm input range rather than protocol. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`mpc.dealer: "simulated"`, explicitly opted in by the benchmark drivers; PriX refuses it otherwise): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.dealer`). This is analogous to CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.dealer.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `default` | first-order spline FSS tables + SIGMA Truncate-Reduce + `[EGK+20]` | 948 | 0.95 GB | 20.5 GB | 40.2 s | 0.0002 |
| `fss` | PriX FSS (1-round FuseFSS spline gates + Wave-indexed spline LUTs) | **660** | **0.42 GB** | 6.9 GB | 30.0 s | **0.0001** |
| `wave` | 2-round Wave (Grotto DPF + DCF) | 732 | 0.76 GB | 10.5 GB | 30.8 s | 0.0028 |
| `sigma` | SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt | 900 | 0.95 GB | 24.8 GB | 52.6 s | 0.0014 |
| `fusefss` | FuseFSS 2-round spline gates (Ma et al., ICML 2026) | 756 | 0.47 GB | 20.1 GB | 34.6 s | 0.0008 |
| `curl` | Curl wavelet LUTs (one-hot) + `[EGK+20]` | 1,464 | 2.45 GB | **5.3 GB** | **18.6 s** | 0.0084 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 2,532 | 2.44 GB | 18.8 GB | 43.2 s | 0.0011 |
<!-- generated:fss_bert_base:end -->

<!-- generated:default_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 3% (Tables 2/5 of their paper). Against `sigma`, whose `float_lut` inverse square root covers every positive input, the `default` preset needs **5% more rounds, 0% more online traffic, 17% smaller keys and 1.3× less CPU time** (block MAE 0.00021 vs. 0.0014: first-order vs. zeroth-order tables). SIGMA's C++/CUDA build remains faster per PRG call (AES-NI; PriX is Python/XLA) and ships a cryptographic PRG (PriX: `fss_prg="chacha"`).
<!-- generated:default_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **PriX default** | **PriX FSS** | **Wave** | **SIGMA** | **FuseFSS** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 7 / 29.8 MB | 1 / 3.1 MB | 2 / 15.7 MB | 6 / 22.1 MB | 2 / 6.3 MB | 4 / 15.7 MB | 5 / 17.1 MB |
| | key 1P (λ=128) / time / MAE | 1041 MB / 1.82 s / 1.3e-04 | 236 MB / 0.65 s / 1.3e-04 | 302 MB / 0.85 s / 2.0e-03 | 548 MB / 1.58 s / 7.6e-04 | 418 MB / 0.72 s / 5.4e-04 | 119 MB / 0.18 s / 2.5e-03 | 846 MB / 1.44 s / 9.8e-04 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 29 / 19.5 MB | 20 / 6.4 MB | 24 / 17.4 MB | 28 / 26.8 MB | 21 / 7.9 MB | 81 / 102.2 MB | 67 / 156.2 MB |
| | key 1P (λ=128) / time / MAE | 588 MB / 1.05 s / 7.9e-06 | 296 MB / 0.81 s / 8.3e-06 | 527 MB / 1.04 s / 7.6e-05 | 671 MB / 1.42 s / 1.7e-05 | 545 MB / 0.90 s / 1.6e-05 | 221 MB / 0.50 s / 3.6e-03 | 680 MB / 1.47 s / 3.0e-04 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 15 / 4.8 MB | 11 / 4.7 MB | 11 / 4.8 MB | 14 / 4.7 MB | 14 / 4.7 MB | 12 / 4.7 MB | 63 / 4.8 MB |
| | key 1P (λ=128) / time / MAE | 24 MB / 0.09 s / 1.1e-05 | 7 MB / 0.33 s / 8.6e-06 | 8 MB / 0.15 s / 2.8e-05 | 128 MB / 0.20 s / 5.6e-04 | 128 MB / 0.20 s / 5.6e-04 | 8 MB / 0.05 s / 2.3e-05 | 7 MB / 0.14 s / 9.9e-06 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 948 / 0.951 GB | 660 / 0.417 GB | 732 / 0.757 GB | 900 / 0.946 GB | 756 / 0.473 GB | 1,464 / 2.454 GB | 2,532 / 2.439 GB |
| | key 1P (λ=128) / time / block MAE | 20.49 GB / 40.2 s / 0.0002 | 6.86 GB / 30.0 s / 0.0001 | 10.49 GB / 30.8 s / 0.0028 | 24.79 GB / 52.6 s / 0.0014 | 20.15 GB / 34.6 s / 0.0008 | 5.31 GB / 18.6 s / 0.0084 | 18.84 GB / 43.2 s / 0.0011 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,896 / 2.534 GB | 1,320 / 1.112 GB | 1,464 / 2.019 GB | 1,800 / 2.523 GB | 1,512 / 1.261 GB | 2,928 / 7.148 GB | 5,064 / 6.502 GB |
| | key 1P (λ=128) / time / block MAE | 54.36 GB / 107.7 s / 0.0002 | 18.29 GB / 77.1 s / 0.0001 | 27.96 GB / 82.8 s / 0.0028 | 66.10 GB / 139.7 s / 0.0014 | 53.71 GB / 94.3 s / 0.0008 | 14.76 GB / 57.5 s / 0.0084 | 50.25 GB / 116.7 s / 0.0011 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 924 / 0.403 GB | 636 / 0.175 GB | 708 / 0.312 GB | 876 / 0.379 GB | 732 / 0.199 GB | 1,452 / 1.220 GB | 2,532 / 0.737 GB |
| | key 1P (λ=128) / time / block MAE | 8.46 GB / 19.2 s / 0.0002 | 2.53 GB / 15.1 s / 0.0001 | 3.64 GB / 14.2 s / 0.0028 | 9.88 GB / 23.3 s / 0.0014 | 7.71 GB / 16.3 s / 0.0008 | 2.27 GB / 11.0 s / 0.0103 | 7.36 GB / 20.9 s / 0.0011 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 948 / 0.951 GB | 660 / 0.417 GB | 732 / 0.757 GB | 900 / 0.946 GB | 756 / 0.473 GB | 1,464 / 2.454 GB | 2,532 / 2.439 GB |
| | key 1P (λ=128) / time / block MAE | 20.49 GB / 39.3 s / 0.0002 | 6.86 GB / 30.6 s / 0.0001 | 10.49 GB / 30.6 s / 0.0028 | 24.79 GB / 52.2 s / 0.0014 | 20.15 GB / 35.2 s / 0.0009 | 5.31 GB / 17.8 s / 0.0084 | 18.84 GB / 43.1 s / 0.0011 |
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** A LUT mode's Transformer-block error is dominated by inputs outside its tables, not by table accuracy: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ leaves a fixed reciprocal domain whenever attention is near-uniform, and LayerNorm's `inv_sqrt` sees row variances far above 16. PriX sizes the inverse table from the softmax length (as SIGMA §5.2.3 does), and the `default` preset uses a range-extended `inv_sqrt` (variances in $[2^{-16}, 2^{16})$, saturating outside); the faithful `wave` preset has no extension. The `sigma` preset implements SIGMA's own `rsqrt`, a 13-bit float table that covers every positive input, and the `sigma_ext` variant adds PriX's range extension. See Section 6.3 of the paper.

### 2.3 FSS modes on a GPU (NVIDIA A100)

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. With both parties sharing one `NVIDIA A100-SXM4-40GB` (full-rate FP64 Tensor Cores for PriX's FP64-limb matrix multiplication and vectorized DPF/DCF tree expansion), every FSS variant is **4.7× to 16× faster on the A100 than on the 24-vCPU CPU host** (e.g. `default` on `BERT-base` drops from 31.9 s inline / 20.0 s online on CPU to 5.5 s inline / 4.3 s online on A100, and `sigma_ext` drops from 85.0 s / 57.2 s on CPU to 5.5 s / 5.3 s on A100). SIGMA's published GPU figures include host-to-device key transfer and use custom CUDA kernels, so they are not directly comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
GPU session: `NVIDIA A100-SXM4-40GB` (Google Colab), JAX `0.11.1`, commit `5b408f4`, 3 repeats, both parties on one GPU. T4 session: `Tesla T4` (commit `764c49b`). CPU column: the session of §2.1/§2.2.

| Model | Metric | **PriX default** | **SIGMA** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|
| **`BERT-base` (12L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 40.2 s | 52.6 s | 18.6 s | 43.2 s |
| | online time, CPU | 16.7 s | 27.8 s | 10.3 s | 18.8 s |
| | time, GPU (Tesla T4) | 10.1 s | 17.6 s | 20.0 s | 29.5 s |
| | online time, GPU (Tesla T4) | 8.3 s | 14.0 s | 18.0 s | 25.9 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 5.9 s | 6.9 s | 13.6 s | 18.4 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 5.6 s | 5.7 s | 12.5 s | 19.8 s |
| | block MAE (GPU) | 0.0009 | 0.0016 | 0.0179 | 0.0015 |
| **`BERT-large` (24L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 107.7 s | 139.7 s | 57.5 s | 116.7 s |
| | online time, CPU | 45.8 s | 71.2 s | 34.6 s | 94.7 s |
| | time, GPU (Tesla T4) | 27.8 s | 46.6 s | 54.6 s | 79.8 s |
| | online time, GPU (Tesla T4) | 19.7 s | 34.2 s | 49.8 s | 73.7 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 13.1 s | 16.3 s | 31.1 s | 55.5 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 10.8 s | 12.4 s | 29.7 s | 52.6 s |
| | block MAE (GPU) | 0.0010 | 0.0015 | 0.0177 | 0.0015 |
| **`GPT-2` (12L, L=64)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 19.2 s | 23.3 s | 11.0 s | 20.9 s |
| | online time, CPU | 8.6 s | 24.8 s | 6.6 s | 18.8 s |
| | time, GPU (Tesla T4) | 6.9 s | 8.9 s | 11.4 s | 14.1 s |
| | online time, GPU (Tesla T4) | 5.5 s | 7.2 s | 10.3 s | 12.0 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 3.3 s | 3.7 s | 7.1 s | 9.8 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 2.9 s | 2.7 s | 6.7 s | 9.6 s |
| | block MAE (GPU) | 0.0010 | 0.0017 | 0.0180 | 0.0015 |
<!-- generated:fss_gpu:end -->

### 2.4 Wave LUT indexing

`wave` reduces a LUT input to its bin index with Wave's Grotto DPF + DCF (`lut_indexing="wave"`, 2 rounds). `lut_indexing="sigma"` uses SIGMA's 1-round Truncate-Reduce and a $J$-level DPF instead: the same accuracy for one more round per lookup, with smaller keys and less local compute (on a GPU, 0.49 s vs. 0.81 s per `BERT-base` block). Wave's probabilistic variant (`lut_indexing="wave_prob"`), where each party shifts its own share of the index, is local share truncation and is rejected, like `truncation="crypten"`; it cost the same rounds and bytes as `wave` at 7× the block error.

### 2.5 Ring width: could PriX use $\mathbb{Z}_{2^{32}}$?

`benchmarks/ring_sweep.py` runs one `BERT-base`-shaped block ($L=128$, random weights) per mode at fixed-point precision $f \in \{16, 12, 10, 8\}$ with the ring probe on (`PRIX_RING_PROBE=1`, `prix/ringprobe.py`). The probe reconstructs every value where a 32-bit ring would first break and counts violations: TruncPr inputs $\ge 2^{29}$, comparison inputs $\ge 2^{30}$, LUT / Truncate-Reduce inputs $\ge 2^{31}$, and the *expected* number of catastrophic local (SecureML-style) truncations, $\sum |x| / 2^{31}$. When both are zero, the 64-bit result at precision $f$ is what a 32-bit ring would compute. Cells show block MAE; ✗ marks a configuration that would be wrong in 32 bits.

<!-- generated:ring_sweep:begin -->
| Mode | $f=16$ | $f=12$ | $f=10$ | $f=8$ |
|---|---:|---:|---:|---:|
| PriX default | 0.00021 ✗ | 0.0013 ✗ | 0.0051 ✗ | 0.021 ✗ |
| PriX FSS | 0.0001 ✗ | 0.0013 ✗ | 0.0051 ✗ | 0.02 ✗ |
| Wave | 0.0028 ✗ | 0.0031 ✗ | 0.0059 ✗ | 0.021 ✗ |
| SIGMA | 0.0014 ✗ | 0.002 ✗ | 0.0066 ✗ | 0.025 ✗ |
| Curl | 0.0085 ✗ | 0.0085 ✗ | 0.0099 ✗ | n/a |
| SHAFT | 0.0011 ✗ | 0.0019 ✗ | 0.0064 ✗ | diverges ✗ |
| Piecewise poly | 0.0023 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
| CrypTen approx. | 0.0023 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
<!-- generated:ring_sweep:end -->

Reading: only `wave` fits a 32-bit ring (at $f \le 12$, with block MAE 2–3× higher than at $f=16$ and little headroom); the range-extended LayerNorm of `default` and `sigma_ext` needs more than 32 bits at every $f$ (see the ✗ cells above). SHAFT and the CrypTen-style modes rely on local share truncation, which in 32 bits fails catastrophically with probability $|x|/2^{31}$ per element (thousands of failures per block); the iterative `exp`/`reciprocal` of `poly` and `crypten` also diverge below $f=16$ even in 64 bits. Curl's wavelet LUT products reach $2^{47}$ at $f=16$ and need $f \le 8$.

### 2.6 Network: local, LAN and WAN

`bash benchmarks/run_network.sh` runs one `BERT-base` block ($L=128$, 2 parties) per variant with the TCP transport's built-in network emulation (`PRIX_NET_LATENCY_MS` one-way delay, `PRIX_NET_BANDWIDTH_MBPS` per direction): now local (no emulation), `lan` (0.1 ms one-way / 10 Gbit/s, 0.2 ms RTT), `lan1g` (0.5 ms / 1 Gbit/s) and WAN (20 ms / 100 Mbit/s), 10 repeats, for `bert_base` ($L=128$) and `bert_base_16`; emulation details in [Transports](transports.md#emulating-lan-and-wan-on-one-machine). Rounds and online bytes are per block and per party; key bytes at $\lambda = 128$.

<!-- generated:fss_net:begin -->
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PriX default | 87 | 79 | 1.71 | 3.60 | 3.42 | 3.54 | 0.00021 |
| PriX FSS | 62 | 73 | 1.02 | 3.45 | 3.42 | 3.47 | 0.00021 |
| SIGMA | 75 | 79 | 2.07 | 4.73 | 4.75 | 8.23 | 0.0014 |
| FuseFSS | 64 | 44 | 1.81 | 3.34 | 3.27 | 6.46 | 0.00082 |
| Curl | 72 | 66 | 0.72 | 1.89 | 1.79 | 3.29 | 0.019 |
| SHAFT | 211 | 203 | 1.57 | 3.86 | 3.87 | 8.44 | 0.0011 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `examples/llms/models/modern.py` (released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
| Model | PriX default | PriX FSS | Wave | SIGMA | FuseFSS | Curl | SHAFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 3 270M | 2.61 / 0.0017 | 3.16 / 0.0012 | 2.51 / 0.019 | 3.65 / 0.0076 | 3.03 / 0.0051 | 2.60 / 0.5 | 2.98 / 0.22 |
| Gemma 2 2B | 10.50 / 0.0023 | 7.33 / 0.014 | 8.33 / 0.02 | 13.52 / 0.41 | 10.30 / 0.017 | 19.32 / 0.83 | 14.58 / 0.39 |
| Qwen3 0.6B | 5.32 / 0.00011 | 4.61 / 8.2e-05 | 5.29 / 0.0047 | 8.33 / 0.00081 | 5.69 / 0.00071 | 2.91 / 0.044 | 5.16 / 0.0031 |
| SmolLM2 135M | 2.37 / 9.7e-05 | 3.56 / 6.6e-05 | 1.59 / 0.0046 | 3.73 / 0.00051 | 2.11 / 0.00048 | 1.01 / 0.035 | 2.70 / 0.00088 |
| ViT-B/16 | 5.76 / 0.00021 | 7.41 / 0.00011 | 4.40 / 0.0029 | 8.06 / 0.0012 | 5.07 / 0.00038 | 2.48 / 0.013 | 7.80 / 0.0011 |
| SmolLM2 135M, 30 layers | 2.40 / 0.0011 | 1.94 / 0.00075 | 1.67 / 0.035 | 3.88 / 0.01 | 2.26 / 0.01 | 1.11 / 2.2e+07 | 2.68 / 0.0066 |
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`examples/llms/models/hf_weights.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude. `benchmarks/real_weights_attribution.py` changes one setting at a time to attribute failures (so far: SIGMA's LayerNorm range, ViT's GeLU tails, SIGMA on Gemma 2's zeroth-order tanh).

> [!NOTE]
> Even with the causal attention mask set to $-128$ (within CrypTen's `limit` exp domain), `shaft`, `poly`, and `crypten` diverge (`2e+09`) on all five dense checkpoints below (including non-causal `ViT-B/16`): massive activations ($\max|x| \in [747, 42175]$) push LayerNorm/RMSNorm variances outside Newton-Raphson `inv_sqrt`'s initial-guess range and trigger local-truncation wrap-around. On `Moonlight-16B-A3B` layer 1 (§2.9), where $\max|x| = 0.25$, `crypten` stays in range and achieves MAE 0.026.

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | PriX default | PriX FSS | FuseFSS | SIGMA | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.00056 | 0.00069 | 0.006 | 0.0041 | **4.4** | **5e+08** | **5e+08** | **8e+08** |
| SmolLM2 135M | 747 | 0.0017 | 0.0017 | 0.0081 | 0.0086 | **1e+04** | **8e+08** | **8e+08** | **8e+08** |
| Gemma 3 270M | 42175 | 0.031 | 0.068 | 0.12 | 0.18 | **90** | **8e+08** | **7e+08** | **8e+08** |
| Gemma 2 2B | 834 | 0.0024 | 0.0023 | 0.0072 | **0.34** | **3** | **8e+08** | **8e+08** | **8e+08** |
| ViT-B/16 | 990 | 0.0013 | 0.0013 | 0.0047 | 0.0061 | **28** | **7e+08** | **8e+08** | **8e+08** |
<!-- generated:real_weights:end -->

### 2.9 Sparse Mixture-of-Experts (`Moonlight-16B-A3B`)

`prix.nn.MoE` supports DeepSeek-V3 / Moonlight-style fine-grained Mixture-of-Experts layers ($E_{\text{routed}} = 64, E_{\text{shared}} = 2, k = 6$, sigmoid affinity with group-normalized top-$k$ weights and `routed_scaling_factor`) along two orthogonal axes:
- **Routing privacy (`moe_routing`):** `oblivious` evaluates all 64 experts on stacked tensor contractions and selects the active outputs via secret-shared top-$k$ indicator masks (hiding expert choice); `revealed` reconstructs only the top-$k$ expert indices per token and runs only the $k = 6$ selected experts (`6×` less online traffic and key material, at the cost of revealing load-balance patterns).
- **Top-$k$ selection (`moe_topk`):** `pairwise` compares all $\binom{E}{2}$ pairs in 1 round and compares each rank against $E - k$ in 1 round (2 comparison rounds total); `argmax` runs $k$ sequential tournament trees ($k \lceil \log_2 E \rceil$ comparison rounds, $O(kE)$ comparisons).

`Moonlight-16B-A3B` has **27 layers: 1 dense (layer 0) + 26 MoE**. The block benchmarked here is one MoE layer; the "26L" totals are extrapolated over the 26 MoE layers only (labelled `*_extrapolated` in new results), while `--models moonlight_moe_full` measures all 27 layers end to end. The "Revealed indices" rows reveal routing and need about 6× more rounds than oblivious routing (1,093 vs 180 per block); new tables add a WAN floor column (rounds × 40 ms).

#### 26 MoE layers of `Moonlight-16B-A3B`: routing comparison ($L = 32$, `default` preset, online phase)
<!-- generated:moe_routing:begin -->
| Routing | Top-k method | Rounds / blk | 26 MoE-layer rounds (extrap.) | Online 1P (26L) | Key 1P (λ=128, 26L) | Online time / blk | 26L online time (extrap.) | WAN latency floor / blk | Block MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oblivious | Pairwise tournament | 199 | 5,174 | 12.24 GB | 675.6 GB | 17.69 s | 459.8 s | 8.0 s | 0.0002 |
| Oblivious | Iterated argmax | 303 | 7,878 | 12.22 GB | 671.5 GB | 18.68 s | 485.6 s | 12.1 s | 0.0002 |
| Revealed indices | Pairwise tournament | 1,169 | 30,394 | 2.06 GB | 91.2 GB | 8.76 s | 227.8 s | 46.8 s | 0.0002 |
| Revealed indices | Iterated argmax | 1,273 | 33,098 | 2.04 GB | 87.1 GB | 8.71 s | 226.5 s | 50.9 s | 0.0002 |
<!-- generated:moe_routing:end -->

#### Real checkpoint: `moonshotai/Moonlight-16B-A3B-Instruct` layer 1 ($L = 32$, $\max|x| = 0.25$)
<!-- generated:real_weights_moe:begin -->
| Mode | Block MAE | Max error | NMAE | Rounds | Online 1P | CPU time |
|---|---:|---:|---:|---:|---:|---:|
| PriX default | 0.0004 | 0.015 | 0.011 | 228 | 569 MB | 22.8 s |
| PriX FSS | 0.0004 | 0.018 | 0.011 | 155 | 436 MB | 37.8 s |
| SIGMA | **0.0018** | 0.066 | 0.053 | 184 | 413 MB | 31.7 s |
| Curl | **0.529** | 12.160 | 15.307 | 181 | 365 MB | 12.2 s |
| CrypTen | **0.026** | 0.879 | 0.738 | 589 | 1203 MB | 16.7 s |
<!-- generated:real_weights_moe:end -->

## 3. Private Training: PriX vs. CrypTen

`benchmarks/benchmark_training.py` benchmarks end-to-end secret-shared forward + backward (`prix.value_and_grad`) + SGD parameter update steps on CPU (2 parties, batch size 64, `mode="crypten"` so both frameworks execute the same polynomial/limit approximations), alongside a 1-block `TinyBERT` Transformer training step ($L = 32, d = 128$).

<!-- generated:training:begin -->
| Model | PriX acc (%) | Plaintext acc (%) | CrypTen acc (%) | PriX s/step | CrypTen s/step | Speedup (CrypTen / PriX) |
|---|---:|---:|---:|---:|---:|---:|
| LogReg (784→10) | 91.89 | 91.89 | -- | 0.273 | -- | n/a |
| MLP (784→128→128→10) | 96.94 | 96.95 | -- | 0.398 | -- | n/a |
| LeNet 1×28×28→10 | 97.94 | 98.00 | -- | 2.118 | -- | n/a |
<!-- generated:training:end -->

## 4. GLUE accuracy and external baselines

`benchmarks/benchmark_glue.py` evaluates PriX presets on GLUE (SST-2, MRPC, MNLI; ViT reports agreement with plaintext, not accuracy) with seeded `head` / `random` / `stratified` sampling, Wilson confidence intervals and exact McNemar tests (`merge_glue_shards.py`); `run_studies.sh glue_full` and `glue_subset1000` drive the full and 1000-example runs. To compare against the official SHAFT, PUMA and SIGMA artifacts in [`baselines/`](../baselines/), evaluate exactly the same examples:

```bash
python benchmarks/benchmark_glue.py --subset-file baselines/subsets/mnli_stratified_n1000_s0.json ...
```

A subset file (`baselines/subsets/<name>.json`, written by `baselines/make_subsets.py`) records the row indices, the split file's sha256 and sha256 digests of the tokenized batch; `benchmark_glue.py` re-tokenizes and refuses to run if the token digest differs, so every system sees the same token ids. Committed subsets include `{sst2,mrpc,mnli}_head_n128`, `*_head_nfull` and `mnli_stratified_n1000_s0`. See `baselines/README.md` for the baselines' threat models and comparability limits (e.g. official SHAFT reveals $x$ to within one period and its TFP mode is not secure against party 0; PUMA is 3-party ABY3 with 18 fractional bits).


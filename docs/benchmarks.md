# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one. To refresh everything on a CPU host: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_all.sh`; GPU numbers come from the two Colab notebooks ([04](../examples/prix_vs_curl_gpu_colab.ipynb), [05](../examples/prix_fss_wave_sigma_gpu_colab.ipynb)).

> [!NOTE]
> **How to read these numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication, **including inline generation of correlated randomness by the simulated dealer** (both frameworks, both use `TFP`; run `benchmark_fss_modes.py --online-only` for online-phase-only timings, see `prix.preprocessing`). Each primitive is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. CrypTen (PyTorch)

The PyTorch baseline is [jimouris/curl](https://github.com/jimouris/curl) (the CrypTen fork that is the reference implementation of Curl and Fission) augmented with the [SHAFT](https://github.com/andeskyl/SHAFT) reference functions; the `poly` functions (PUMA has no CrypTen version) are ports of PriX's algorithms. Both frameworks run the same five modes with identical configuration; CrypTen communicates through `gloo`, PriX through its own peer-to-peer TCP transport (see §1.1).

<p align="center"><img src="figures/llm_latency.png" alt="GPT-2 block latency, CrypTen vs PriX, CPU and GPU, five modes" width="95%"/></p>
<p align="center"><img src="figures/llm_speedup.png" alt="PriX speedup over CrypTen on five Transformer blocks" width="95%"/></p>
<p align="center"><img src="figures/primitive_speedup.png" alt="PriX speedup over CrypTen on ten primitives" width="95%"/></p>

### 1.1 How much does the transport matter?

PriX was also run over CrypTen's own `torch.distributed`/`gloo` transport (its 2-party `all_reduce` routed through gloo) and over shared memory, in the same sessions. Nothing else changes.

<p align="center"><img src="figures/transport_ablation.png" alt="Transport ablation" width="95%"/></p>

<!-- generated:transport:begin -->
| PriX speedup over CrypTen (geomean) | PriX over TCP (default) | PriX over gloo (CrypTen's transport) | PriX over shared memory |
|---|---:|---:|---:|
| CPU · Transformer blocks (25 configs) | **4.02x** | 3.39x | 4.42x |
| CPU · Primitives (50 configs) | **2.81x** | 2.16x | 3.53x |
| GPU · Transformer blocks (25 configs) | **2.26x** | 2.23x | 2.46x |
| GPU · Primitives (50 configs) | **2.66x** | 2.34x | 2.98x |

- **CPU:** over CrypTen's own `gloo` transport PriX is still 3.39x faster on Transformer blocks (2.16x on primitives); PriX's TCP transport is 1.19x faster than `gloo` on blocks (1.30x on primitives); shared memory adds 10% on blocks and 26% on small, round-bound primitives.
- **GPU:** over CrypTen's own `gloo` transport PriX is still 2.23x faster on Transformer blocks (2.34x on primitives); PriX's TCP transport is 1.01x faster than `gloo` on blocks (1.14x on primitives); shared memory adds 9% on blocks and 12% on small, round-bound primitives.
<!-- generated:transport:end -->

- **Communication is similar but not identical.** In `crypten` mode, rounds agree within one and bytes within 5 %. Two PriX protocol changes explain most other differences: its comparisons open the shared operand of each carry-lookahead AND once instead of twice (a TODO in CrypTen), and in `shaft` mode it batches GeLU/SiLU's two comparisons into one. Shared memory falls back to pickled queues above 16 MiB per opening, which is why TCP is the default.

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `AMD EPYC 7B12` · python_version: `3.13.15` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `56a6672c0151c0f9decab07b8951d45a63052bb8` · timestamp_utc: `2026-10-24T02:49:33Z` · loadavg_1m_at_start: `9.27`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1321.25 | 856.40 | 1603.67 | 492.42 | 1424.65 | 390.16 | 969.74 | 416.80 | 311.25 | 136.21 |
| BertBase (1-Block, seq=16) | 2882.67 | 1122.40 | 2873.30 | 646.21 | 2985.11 | 545.46 | 2233.01 | 548.13 | 1627.21 | 345.32 |
| GPT2 (1-Block, seq=16) | 3601.80 | 883.03 | 3432.13 | 606.49 | 3389.43 | 510.91 | 2753.30 | 494.45 | 2052.97 | 335.22 |
| Llama (1-Block, d=768, seq=16) | 2270.18 | 639.89 | 2574.41 | 517.22 | 2662.41 | 495.31 | 2097.84 | 485.81 | 1628.23 | 341.82 |
| ModernBert (1-Block, seq=16) | 1730.70 | 523.73 | 2078.42 | 502.62 | 1990.67 | 408.75 | 1552.91 | 400.21 | 1147.84 | 272.87 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.54x** | **3.26x** | **3.65x** | **2.33x** | **2.29x** |
| BertBase (1-Block, seq=16) | **2.57x** | **4.45x** | **5.47x** | **4.07x** | **4.71x** |
| GPT2 (1-Block, seq=16) | **4.08x** | **5.66x** | **6.63x** | **5.57x** | **6.12x** |
| Llama (1-Block, d=768, seq=16) | **3.55x** | **4.98x** | **5.38x** | **4.32x** | **4.76x** |
| ModernBert (1-Block, seq=16) | **3.30x** | **4.14x** | **4.87x** | **3.88x** | **4.21x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 23.39 / 7.71 (**3.03x**) | 28.73 / 6.99 (**4.11x**) | 27.91 / 5.47 (**5.10x**) | 29.27 / 7.06 (**4.15x**) | 23.00 / 7.04 (**3.26x**) |
| Private Mul (128x128) | 4.68 / 4.83 (**0.97x**) | 7.63 / 3.70 (**2.06x**) | 10.25 / 3.54 (**2.90x**) | 9.87 / 5.31 (**1.86x**) | 5.21 / 3.70 (**1.41x**) |
| Comparison / ReLU (32x64) | 31.85 / 12.52 (**2.54x**) | 26.98 / 6.76 (**3.99x**) | 28.05 / 13.62 (**2.06x**) | 24.39 / 8.65 (**2.82x**) | 33.79 / 9.28 (**3.64x**) |
| Exp (32x64) | 17.49 / 14.23 (**1.23x**) | 65.25 / 23.83 (**2.74x**) | 17.41 / 10.05 (**1.73x**) | 54.63 / 17.19 (**3.18x**) | 6.62 / 1.78 (**3.72x**) |
| Reciprocal (32x64) | 84.18 / 67.68 (**1.24x**) | 118.36 / 40.42 (**2.93x**) | 125.13 / 42.48 (**2.95x**) | 54.59 / 11.17 (**4.89x**) | 15.27 / 1.84 (**8.31x**) |
| InvSqrt (32x64) | 61.61 / 42.25 (**1.46x**) | 80.66 / 27.22 (**2.96x**) | 72.14 / 32.33 (**2.23x**) | 98.04 / 22.25 (**4.41x**) | 12.78 / 1.63 (**7.83x**) |
| GeLU (32x64) | 99.95 / 94.32 (**1.06x**) | 59.69 / 17.24 (**3.46x**) | 73.07 / 16.91 (**4.32x**) | 29.65 / 7.37 (**4.03x**) | 6.85 / 5.55 (**1.23x**) |
| SiLU (32x64) | 78.15 / 59.42 (**1.32x**) | 56.59 / 21.18 (**2.67x**) | 78.37 / 20.11 (**3.90x**) | 28.16 / 6.90 (**4.08x**) | 7.59 / 2.93 (**2.59x**) |
| Softmax (4x32x32) | 372.66 / 220.91 (**1.69x**) | 422.02 / 153.77 (**2.74x**) | 252.02 / 87.37 (**2.88x**) | 358.12 / 141.21 (**2.54x**) | 15.63 / 4.67 (**3.35x**) |
| LayerNorm (4x32x64) | 67.55 / 40.53 (**1.67x**) | 77.46 / 24.79 (**3.12x**) | 100.27 / 29.37 (**3.41x**) | 68.58 / 16.00 (**4.29x**) | 18.44 / 1.80 (**10.27x**) |
<!-- generated:cpu_ops:end -->

### 1.3 GPU (NVIDIA Tesla T4, Google Colab)

<!-- generated:gpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.00GHz` · gpu_model: `Tesla T4` · python_version: `3.13.16` · jax_version: `0.12.0.1` · torch_version: `2.11.0+cu130` · prix_commit: `f6194ab94d6347b7ce784816072504e080e1485a` · timestamp_utc: `2026-10-24T20:13:57Z` · loadavg_1m_at_start: `2.34326171875`
<!-- generated:gpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:gpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 2025.75 | 1066.40 | 2350.60 | 1012.24 | 2015.59 | 668.24 | 2050.49 | 788.97 | 416.14 | 195.42 |
| BertBase (1-Block, seq=16) | 1753.74 | 880.04 | 1933.84 | 877.54 | 1742.98 | 751.37 | 1767.11 | 692.53 | 932.82 | 401.84 |
| GPT2 (1-Block, seq=16) | 1693.46 | 904.82 | 1911.50 | 869.61 | 1666.38 | 695.62 | 1720.13 | 690.03 | 874.10 | 414.40 |
| Llama (1-Block, d=768, seq=16) | 1686.48 | 860.40 | 1929.48 | 865.08 | 1748.71 | 697.39 | 1801.39 | 741.53 | 1019.88 | 469.27 |
| ModernBert (1-Block, seq=16) | 1494.21 | 771.50 | 1705.33 | 783.20 | 1507.36 | 584.68 | 1562.69 | 631.61 | 716.10 | 341.34 |
<!-- generated:gpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:gpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.90x** | **2.32x** | **3.02x** | **2.60x** | **2.13x** |
| BertBase (1-Block, seq=16) | **1.99x** | **2.20x** | **2.32x** | **2.55x** | **2.32x** |
| GPT2 (1-Block, seq=16) | **1.87x** | **2.20x** | **2.40x** | **2.49x** | **2.11x** |
| Llama (1-Block, d=768, seq=16) | **1.96x** | **2.23x** | **2.51x** | **2.43x** | **2.17x** |
| ModernBert (1-Block, seq=16) | **1.94x** | **2.18x** | **2.58x** | **2.47x** | **2.10x** |
<!-- generated:gpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:gpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 12.58 / 5.50 (**2.29x**) | 16.42 / 3.89 (**4.22x**) | 16.72 / 4.00 (**4.18x**) | 16.83 / 8.30 (**2.03x**) | 15.27 / 4.44 (**3.44x**) |
| Private Mul (128x128) | 4.61 / 3.64 (**1.27x**) | 9.89 / 3.44 (**2.87x**) | 10.03 / 6.36 (**1.58x**) | 9.48 / 6.80 (**1.39x**) | 4.76 / 4.66 (**1.02x**) |
| Comparison / ReLU (32x64) | 50.91 / 20.02 (**2.54x**) | 47.59 / 18.19 (**2.62x**) | 48.09 / 17.84 (**2.70x**) | 51.17 / 18.77 (**2.73x**) | 50.32 / 16.99 (**2.96x**) |
| Exp (32x64) | 30.94 / 21.18 (**1.46x**) | 127.25 / 36.12 (**3.52x**) | 28.69 / 21.20 (**1.35x**) | 68.97 / 39.11 (**1.76x**) | 7.57 / 2.05 (**3.69x**) |
| Reciprocal (32x64) | 141.16 / 79.62 (**1.77x**) | 193.31 / 80.54 (**2.40x**) | 188.26 / 77.65 (**2.42x**) | 62.47 / 15.71 (**3.98x**) | 18.63 / 2.09 (**8.93x**) |
| InvSqrt (32x64) | 96.69 / 46.95 (**2.06x**) | 132.69 / 49.69 (**2.67x**) | 132.08 / 49.10 (**2.69x**) | 149.15 / 16.40 (**9.10x**) | 18.42 / 2.06 (**8.96x**) |
| GeLU (32x64) | 152.80 / 98.46 (**1.55x**) | 86.97 / 41.21 (**2.11x**) | 110.17 / 32.73 (**3.37x**) | 26.95 / 16.41 (**1.64x**) | 8.67 / 2.18 (**3.98x**) |
| SiLU (32x64) | 139.03 / 63.97 (**2.17x**) | 84.09 / 42.77 (**1.97x**) | 112.45 / 34.77 (**3.23x**) | 28.91 / 15.44 (**1.87x**) | 8.31 / 1.74 (**4.77x**) |
| Softmax (4x32x32) | 571.75 / 290.44 (**1.97x**) | 678.85 / 323.40 (**2.10x**) | 417.51 / 130.10 (**3.21x**) | 553.46 / 249.28 (**2.22x**) | 7.68 / 1.68 (**4.57x**) |
| LayerNorm (4x32x64) | 101.50 / 57.47 (**1.77x**) | 156.68 / 59.39 (**2.64x**) | 144.26 / 59.70 (**2.42x**) | 176.03 / 30.35 (**5.80x**) | 9.50 / 2.72 (**3.49x**) |
<!-- generated:gpu_ops:end -->

## 2. FSS and wavelet modes: default, Wave, SIGMA, Curl, SHAFT

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2, which PriX's `sigma` mode reproduces within 3–4 % for GeLU/SiLU/`inv_sqrt` (11 % for the reciprocal's online bytes). `sigma_ext` is SIGMA with the default preset's range-extended `inv_sqrt`, so that the block-error gap between `sigma` and `default` can be attributed to LayerNorm input range rather than protocol. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`provider=TFP`): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.preprocessing`). This is the convention of CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.provider.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `default` | Wave bior(5,3) FSS tables + SIGMA Truncate-Reduce + `[EGK+20]` | 864 | 0.95 GB | 11.8 GB | 38.3 s | 0.0008 |
| `wave` | 2-round Wave (Grotto DPF + DCF) | **768** | **0.78 GB** | 11.0 GB | 65.8 s | 0.0028 |
| `wave`, `lut_indexing="sigma"` | Wave tables, SIGMA Truncate-Reduce indexing (3 rounds) | 828 | 0.83 GB | 9.3 GB | 27.9 s | 0.0028 |
| `wave`, `lut_indexing="wave_prob"` | Wave tables, probabilistic indexing | **768** | **0.78 GB** | 6.6 GB | 17.9 s | 0.0191 |
| `sigma` | SIGMA 0th-order Haar FSS LUTs | 1,032 | 0.98 GB | 13.9 GB | 61.0 s | 0.0017 |
| `sigma` + wide `inv_sqrt` | SIGMA with the default preset's LayerNorm domain | 936 | 0.98 GB | 13.9 GB | 59.6 s | **0.0006** |
| `curl` | Curl wavelet LUTs (one-hot) + `[EGK+20]` | 1,668 | 3.12 GB | **6.4 GB** | **16.9 s** | 0.0191 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 1,200 | 5.51 GB | 9.1 GB | 20.3 s | 0.0015 |
<!-- generated:fss_bert_base:end -->

<!-- generated:default_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 4% (Tables 2/5 of their paper). Against SIGMA with the default preset's range-extended LayerNorm (`sigma_ext`, equal robustness), the `default` preset needs **8% fewer rounds, 4% less online traffic, 15% smaller keys and 1.6× less CPU time** (block MAE 0.00078 vs. 0.00056; SIGMA's published configuration gives 0.0017 on random weights and fails on real checkpoints, §2.8). SIGMA's C++/CUDA build remains faster per PRG call (AES-NI; PriX is Python/XLA) and ships a cryptographic PRG (PriX: `fss_prg="chacha"`).
<!-- generated:default_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **PriX default** | **Wave** | **Wave + SIGMA TR** | **Wave-Prob** | **SIGMA** | **SIGMA + ext. LN** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 6 / 28.4 MB | 2 / 15.7 MB | 3 / 18.9 MB | 2 / 15.7 MB | 6 / 22.1 MB | 6 / 22.1 MB | 4 / 15.7 MB | 11 / 213.9 MB |
| | key 1P (λ=128) / time / MAE | 519 MB / 1.25 s / 4.7e-04 | 302 MB / 1.86 s / 1.9e-03 | 211 MB / 0.54 s / 1.9e-03 | 60 MB / 0.20 s / 9.8e-03 | 585 MB / 2.41 s / 3.8e-04 | 585 MB / 2.35 s / 3.8e-04 | 119 MB / 0.12 s / 9.8e-03 | 403 MB / 0.52 s / 9.8e-04 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 25 / 19.0 MB | 23 / 17.4 MB | 25 / 19.0 MB | 23 / 17.4 MB | 31 / 28.4 MB | 31 / 28.4 MB | 98 / 155.9 MB | 41 / 173.0 MB |
| | key 1P (λ=128) / time / MAE | 418 MB / 0.92 s / 6.9e-05 | 564 MB / 2.24 s / 6.9e-05 | 518 MB / 1.14 s / 6.9e-05 | 442 MB / 0.76 s / 2.8e-04 | 526 MB / 2.16 s / 1.1e-05 | 526 MB / 2.04 s / 1.1e-05 | 312 MB / 0.63 s / 2.8e-04 | 271 MB / 0.58 s / 3.0e-04 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 12 / 4.8 MB | 11 / 4.7 MB | 12 / 4.7 MB | 11 / 4.7 MB | 16 / 4.7 MB | 12 / 4.8 MB | 10 / 4.7 MB | 20 / 2.4 MB |
| | key 1P (λ=128) / time / MAE | 8 MB / 0.14 s / 4.3e-05 | 8 MB / 0.42 s / 4.3e-05 | 8 MB / 0.12 s / 4.4e-05 | 7 MB / 0.07 s / 1.5e-04 | 7 MB / 0.06 s / 9.3e-04 | 8 MB / 0.09 s / 4.3e-05 | 8 MB / 0.04 s / 4.3e-05 | 5 MB / 0.04 s / 9.0e-04 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 864 / 0.947 GB | 768 / 0.776 GB | 828 / 0.833 GB | 768 / 0.776 GB | 1,032 / 0.984 GB | 936 / 0.985 GB | 1,668 / 3.117 GB | 1,200 / 5.512 GB |
| | key 1P (λ=128) / time / block MAE | 11.81 GB / 38.3 s / 0.0008 | 10.96 GB / 65.8 s / 0.0028 | 9.31 GB / 27.9 s / 0.0028 | 6.58 GB / 17.9 s / 0.0191 | 13.89 GB / 61.0 s / 0.0017 | 13.90 GB / 59.6 s / 0.0006 | 6.43 GB / 16.9 s / 0.0191 | 9.12 GB / 20.3 s / 0.0015 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,728 / 2.525 GB | 1,536 / 2.068 GB | 1,656 / 2.220 GB | 1,536 / 2.068 GB | 2,064 / 2.624 GB | 1,872 / 2.625 GB | 3,336 / 8.916 GB | 2,400 / 15.302 GB |
| | key 1P (λ=128) / time / block MAE | 31.48 GB / 108.0 s / 0.0008 | 29.21 GB / 175.4 s / 0.0028 | 24.81 GB / 66.1 s / 0.0028 | 17.54 GB / 52.4 s / 0.0189 | 37.03 GB / 179.8 s / 0.0019 | 37.06 GB / 183.2 s / 0.0006 | 17.74 GB / 51.0 s / 0.0193 | 24.92 GB / 65.9 s / 0.0015 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 840 / 0.403 GB | 744 / 0.322 GB | 804 / 0.345 GB | 744 / 0.322 GB | 1,008 / 0.393 GB | 912 / 0.393 GB | 1,656 / 1.391 GB | 1,200 / 2.572 GB |
| | key 1P (λ=128) / time / block MAE | 4.63 GB / 18.9 s / 0.0008 | 3.77 GB / 37.2 s / 0.0028 | 3.08 GB / 11.0 s / 0.0028 | 1.94 GB / 8.7 s / 0.0188 | 5.34 GB / 26.1 s / 0.0017 | 5.35 GB / 29.3 s / 0.0006 | 2.56 GB / 10.4 s / 0.0195 | 4.08 GB / 11.4 s / 0.0015 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 864 / 0.947 GB | 768 / 0.776 GB | 828 / 0.833 GB | 768 / 0.776 GB | 1,032 / 0.984 GB | 936 / 0.985 GB | 1,668 / 3.117 GB | 1,200 / 5.512 GB |
| | key 1P (λ=128) / time / block MAE | 11.81 GB / 38.5 s / 0.0008 | 10.96 GB / 66.6 s / 0.0028 | 9.31 GB / 23.5 s / 0.0028 | 6.58 GB / 18.1 s / 0.0192 | 13.89 GB / 62.0 s / 0.0016 | 13.90 GB / 59.2 s / 0.0006 | 6.43 GB / 16.9 s / 0.0195 | 9.12 GB / 20.9 s / 0.0015 |
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** Before v0.2.1 every LUT mode (Curl, SIGMA, Wave) had a Transformer-block MAE of 0.045–0.051 regardless of how accurate its primitives were: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ exceeded the reciprocal table's $[0, 64)$ domain whenever attention was near-uniform, and LayerNorm's `inv_sqrt` table stopped at variance 16. PriX now sizes the inverse table from the softmax length (as SIGMA §5.2.3 does) and the `default`/`wave` presets use a range-extended `inv_sqrt` (variances in $[2^{-8}, 2^{16})$). The `sigma_ext` column shows the same fix applied to SIGMA: its block MAE drops from 0.0017 to 0.0006, i.e. SIGMA's and Wave's protocols are equally accurate once both see in-range inputs. See Section 6.3 of the paper.

### 2.3 FSS modes on a GPU (Tesla T4)

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. With both parties sharing one T4 and PriX's FP64-limb matrix multiplication (the T4 has 1/32-rate FP64), every FSS variant is **slower on the T4 than on the 24-vCPU CPU host**; the ranking between variants is the same. SIGMA's published GPU figures include key transfer and use AES-NI/CUTLASS kernels, so they are not comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
GPU session: `Tesla T4` (Google Colab), JAX `0.12.0.1`, commit `5ee61bc`, 3 repeats, both parties on one GPU. CPU column: the session of §2.1/§2.2.

| Model | Metric | **Wave** | **Wave + SIGMA TR** | **Wave-Prob** | **SIGMA** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`BERT-base` (12L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 65.8 s | 27.9 s | 17.9 s | 61.0 s | 16.9 s | 20.3 s |
| | time, GPU (Tesla T4) | 167.5 s | 61.9 s | 59.1 s | 297.1 s | 75.4 s | 80.0 s |
| | block MAE (GPU) | 0.0028 | 0.0028 | 0.0192 | 0.0016 | 0.0191 | 0.0015 |
| **`BERT-large` (24L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 175.4 s | 66.1 s | 52.4 s | 179.8 s | 51.0 s | 65.9 s |
| | time, GPU (Tesla T4) | 456.3 s | 188.1 s | 177.5 s | 844.5 s | 254.3 s | 265.0 s |
| | block MAE (GPU) | 0.0028 | 0.0028 | 0.0193 | 0.0018 | 0.0188 | 0.0015 |
| **`GPT-2` (12L, L=64)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 37.2 s | 11.0 s | 8.7 s | 26.1 s | 10.4 s | 11.4 s |
| | time, GPU (Tesla T4) | 74.0 s | 35.5 s | 30.2 s | 114.2 s | 46.2 s | 50.9 s |
| | block MAE (GPU) | 0.0028 | 0.0028 | 0.0193 | 0.0019 | 0.0188 | 0.0015 |
<!-- generated:fss_gpu:end -->

### 2.4 Deterministic vs. probabilistic truncation (2-round Wave)

`benchmarks/benchmark_fss_modes.py --ablation` runs the four combinations of `lut_indexing ∈ {wave, wave_prob}` × `truncation ∈ {egk, crypten}`; the paper's Section 6.4 discusses them. In short: probabilistic LUT indexing (`wave_prob`) is ~3× faster locally and needs 40 % less key but raises block MAE from 0.0028 to 0.019 (Curl's level); local product truncation (`crypten`) saves 25 % of the rounds with no measurable accuracy change on these blocks, but is not a secure protocol in general (Section 6.4 of the paper explains the wrap-around failure modes).

### 2.5 Ring width: could PriX use $\mathbb{Z}_{2^{32}}$?

`benchmarks/ring_sweep.py` runs one `BERT-base`-shaped block ($L=128$, random weights) per mode at fixed-point precision $f \in \{16, 12, 10, 8\}$ with the ring probe on (`PRIX_RING_PROBE=1`, `prix/ringprobe.py`). The probe reconstructs every value where a 32-bit ring would first break and counts violations: TruncPr inputs $\ge 2^{29}$, comparison inputs $\ge 2^{30}$, LUT / Truncate-Reduce inputs $\ge 2^{31}$, and the *expected* number of catastrophic local (SecureML-style) truncations, $\sum |x| / 2^{31}$. When both are zero, the 64-bit result at precision $f$ is what a 32-bit ring would compute. Cells show block MAE; ✗ marks a configuration that would be wrong in 32 bits.

<!-- generated:ring_sweep:begin -->
| Mode | $f=16$ | $f=12$ | $f=10$ | $f=8$ |
|---|---:|---:|---:|---:|
| PriX default | 0.00078 ✗ | 0.0017 ✗ | 0.0061 ✗ | 0.025 ✗ |
| Wave | 0.0028 ✗ | 0.0032 ✓ | 0.0067 ✓ | 0.025 ✓ |
| SIGMA + ext. LN | 0.00056 ✗ | 0.0015 ✗ | 0.0057 ✗ | 0.02 ✗ |
| Curl | 0.019 ✗ | 0.019 ✗ | 0.02 ✗ | 0.029 ✓ |
| SHAFT | 0.0015 ✗ | 0.0027 ✗ | 0.031 ✗ | 7.2e+02 ✗ |
| Piecewise poly | 0.0023 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
| CrypTen approx. | 0.0022 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
<!-- generated:ring_sweep:end -->

Reading: only `wave` fits a 32-bit ring (at $f \le 12$, with block MAE 2–3× higher than at $f=16$ and little headroom); the range-extended LayerNorm of `default` and `sigma_ext` needs more than 32 bits at every $f$ (see the ✗ cells above). SHAFT and the CrypTen-style modes rely on local share truncation, which in 32 bits fails catastrophically with probability $|x|/2^{31}$ per element (thousands of failures per block); the iterative `exp`/`reciprocal` of `poly` and `crypten` also diverge below $f=16$ even in 64 bits. Curl's wavelet LUT products reach $2^{47}$ at $f=16$ and need $f \le 8$.

### 2.6 Network: local, LAN and WAN

`bash benchmarks/run_network.sh` runs one `BERT-base` block ($L=128$, 2 parties) per variant with the TCP transport's built-in network emulation (`PRIX_NET_LATENCY_MS` one-way delay, `PRIX_NET_BANDWIDTH_MBPS` per direction): local (no emulation), LAN (0.5 ms, 1 Gbps) and WAN (20 ms, 100 Mbps). Rounds and online bytes are per block and per party; key bytes at $\lambda = 128$.

<!-- generated:fss_net:begin -->
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PriX default | 72 | 79 | 0.98 | 2.62 | 3.38 | 10.49 | 0.00077 |
| Wave + SIGMA TR | 69 | 69 | 0.78 | 1.97 | 2.49 | 8.83 | 0.0028 |
| Wave | 64 | 65 | 0.91 | 4.30 | 4.79 | 10.86 | 0.0028 |
| SIGMA (ext. LN) | 78 | 82 | 1.16 | 5.34 | 5.97 | 13.35 | 0.00056 |
| Curl | 139 | 260 | 0.54 | 1.52 | 3.79 | 25.05 | 0.019 |
| SHAFT | 100 | 459 | 0.76 | 1.81 | 5.85 | 40.59 | 0.0015 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `examples/llms/models/modern.py` (released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
| Model | PriX default | Wave | SIGMA (ext. LN) | Curl | SHAFT |
|---|---:|---:|---:|---:|---:|
| Gemma 3 270M | 2.36 / 0.012 | 6.60 / 0.019 | 3.70 / 0.0046 | 1.19 / 3.3 | 1.12 / 0.65 |
| Gemma 2 2B | 9.08 / 0.014 | 13.86 / 0.02 | 13.45 / 0.71 | 6.69 / 3.2 | 7.91 / 0.77 |
| Qwen3 0.6B | 6.09 / 0.0014 | 10.03 / 0.0047 | 14.41 / 0.00042 | 2.40 / 0.028 | 2.67 / 0.012 |
| SmolLM2 135M | 2.34 / 0.0014 | 3.32 / 0.0047 | 5.63 / 0.00032 | 1.06 / 0.028 | 1.45 / 0.0077 |
| ViT-B/16 | 5.81 / 0.00081 | 6.92 / 0.0029 | 9.16 / 0.00056 | 2.11 / 0.02 | 3.62 / 0.0011 |
| SmolLM2 135M, 30 layers | 62.66 / 0.012 | 97.93 / 0.037 | 171.15 / 0.017 | 30.89 / 0.24 | 43.27 / 0.63 |
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`examples/llms/models/hf_weights.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude. `benchmarks/real_weights_attribution.py` changes one setting at a time to attribute failures (so far: SIGMA's LayerNorm range, ViT's GeLU tails, SIGMA on Gemma 2's zeroth-order tanh).

> [!WARNING]
> The `crypten` column for the causal decoders (Qwen3, SmolLM2, Gemma) was measured with a causal-mask value (−1024) that broke CrypTen's `limit` exp; this is fixed (−128 under that exp) and the column will be re-measured. The `sigma` / `sigma_ext` columns predate faithful SIGMA truncation (`sigma_ars`).

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | PriX default | default, LUT-only act. | Wave | SIGMA | SIGMA (ext. LN) | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.0026 | 0.0024 | 0.0086 | **4.8** | 0.0036 | **4.5** | **2e+09** | **2e+09** | **2e+09** |
| SmolLM2 135M | 747 | 0.014 | 0.012 | 0.048 | **5.9e+02** | 0.0041 | **2e+04** | **2e+09** | **2e+09** | **2e+09** |
| Gemma 3 270M | 42175 | 0.08 | **1.8** | **3.8** | **3e+04** | 0.068 | **1.1e+02** | **2e+09** | **2e+09** | **2e+09** |
| Gemma 2 2B | 834 | 0.0063 | 0.0057 | 0.042 | **0.62** | **0.69** | **2.9** | **2e+09** | **2e+09** | **2e+09** |
| ViT-B/16 | 990 | 0.0032 | **0.33** | **0.33** | **3.2e+02** | 0.0028 | **27** | **2e+09** | **2e+09** | **2e+09** |
<!-- generated:real_weights:end -->

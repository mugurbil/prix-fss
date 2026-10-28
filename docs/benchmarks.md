# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one. To refresh everything on a CPU host: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_night.sh`; GPU numbers come from the two Colab notebooks ([05](../examples/05_prix_vs_crypten_gpu.ipynb), [06](../examples/06_fss_modes_gpu.ipynb)).

> [!NOTE]
> **How to read these numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication, **including inline generation of correlated randomness by the simulated dealer** (both frameworks, both use `TFP`; run `benchmark_fss_modes.py --online-only` for online-phase-only timings, see `prix.preprocessing`). Each primitive is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. CrypTen (PyTorch)

The PyTorch baseline is [jimouris/curl](https://github.com/jimouris/curl) (the CrypTen fork that is the reference implementation of Curl and Fission) augmented with the [SHAFT](https://github.com/andeskyl/SHAFT) reference functions; the `poly` functions (PUMA has no CrypTen version) are ports of PriX's algorithms. Both frameworks run the same five modes with identical configuration; CrypTen communicates through `gloo`, PriX through its own peer-to-peer TCP transport.

<p align="center"><img src="figures/llm_latency.png" alt="GPT-2 block latency, CrypTen vs PriX, CPU and GPU, five modes" width="95%"/></p>
<p align="center"><img src="figures/llm_speedup.png" alt="PriX speedup over CrypTen on five Transformer blocks" width="95%"/></p>
<p align="center"><img src="figures/primitive_speedup.png" alt="PriX speedup over CrypTen on ten primitives" width="95%"/></p>

### 1.1 Communication

- **Communication is similar but not identical.** In `crypten` mode, rounds agree within one and bytes within 5 %. Two PriX protocol changes explain most other differences: its comparisons open the shared operand of each carry-lookahead AND once instead of twice (a TODO in CrypTen), and in `shaft` mode it batches GeLU/SiLU's two comparisons into one.

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `AMD EPYC 7B12` · python_version: `3.13.15` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `9623656b8baaa06e2f22f47944cd8ac2f1bba12f` · timestamp_utc: `2026-10-27T01:14:43Z` · loadavg_1m_at_start: `6.77783203125`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1400.85 | 745.46 | 1691.51 | 628.10 | 1389.67 | 442.72 | 944.67 | 542.94 | 288.77 | 139.22 |
| BertBase (1-Block, seq=16) | 2519.45 | 811.65 | 2755.82 | 713.86 | 2624.51 | 565.61 | 2159.57 | 662.59 | 1587.55 | 341.38 |
| GPT2 (1-Block, seq=16) | 3047.14 | 841.51 | 3327.28 | 694.51 | 3117.08 | 527.36 | 2757.27 | 575.84 | 2087.27 | 341.84 |
| Llama (1-Block, d=768, seq=16) | 2245.94 | 619.34 | 2435.55 | 678.94 | 2537.11 | 559.02 | 2054.11 | 662.35 | 1615.64 | 441.26 |
| ModernBert (1-Block, seq=16) | 1794.71 | 523.79 | 1837.69 | 573.40 | 1973.94 | 419.54 | 1508.56 | 495.55 | 1097.84 | 296.82 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.88x** | **2.69x** | **3.14x** | **1.74x** | **2.07x** |
| BertBase (1-Block, seq=16) | **3.10x** | **3.86x** | **4.64x** | **3.26x** | **4.65x** |
| GPT2 (1-Block, seq=16) | **3.62x** | **4.79x** | **5.91x** | **4.79x** | **6.11x** |
| Llama (1-Block, d=768, seq=16) | **3.63x** | **3.59x** | **4.54x** | **3.10x** | **3.66x** |
| ModernBert (1-Block, seq=16) | **3.43x** | **3.20x** | **4.71x** | **3.04x** | **3.70x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 23.87 / 6.38 (**3.74x**) | 29.13 / 6.01 (**4.85x**) | 26.42 / 6.52 (**4.06x**) | 28.79 / 8.64 (**3.33x**) | 22.30 / 6.99 (**3.19x**) |
| Private Mul (128x128) | 5.38 / 4.38 (**1.23x**) | 12.10 / 3.40 (**3.56x**) | 10.78 / 3.76 (**2.86x**) | 9.59 / 8.60 (**1.12x**) | 4.01 / 5.34 (**0.75x**) |
| Comparison / ReLU (32x64) | 33.19 / 10.88 (**3.05x**) | 27.80 / 7.83 (**3.55x**) | 32.04 / 10.45 (**3.07x**) | 32.42 / 12.87 (**2.52x**) | 23.52 / 10.50 (**2.24x**) |
| Exp (32x64) | 21.17 / 12.37 (**1.71x**) | 73.88 / 23.94 (**3.09x**) | 17.38 / 15.25 (**1.14x**) | 61.77 / 18.65 (**3.31x**) | 8.21 / 1.88 (**4.38x**) |
| Reciprocal (32x64) | 99.39 / 45.67 (**2.18x**) | 117.23 / 56.23 (**2.08x**) | 120.39 / 65.78 (**1.83x**) | 40.31 / 13.74 (**2.93x**) | 13.59 / 1.77 (**7.69x**) |
| InvSqrt (32x64) | 67.19 / 37.04 (**1.81x**) | 90.32 / 29.88 (**3.02x**) | 80.28 / 34.85 (**2.30x**) | 114.35 / 21.57 (**5.30x**) | 12.94 / 1.94 (**6.67x**) |
| GeLU (32x64) | 115.09 / 81.50 (**1.41x**) | 58.16 / 24.62 (**2.36x**) | 97.84 / 25.97 (**3.77x**) | 21.59 / 9.22 (**2.34x**) | 7.96 / 1.79 (**4.45x**) |
| SiLU (32x64) | 95.92 / 41.66 (**2.30x**) | 64.02 / 23.51 (**2.72x**) | 83.21 / 23.23 (**3.58x**) | 21.24 / 8.13 (**2.61x**) | 7.41 / 1.25 (**5.92x**) |
| Softmax (4x32x32) | 375.65 / 156.31 (**2.40x**) | 450.84 / 171.39 (**2.63x**) | 273.73 / 89.32 (**3.06x**) | 339.13 / 166.30 (**2.04x**) | 11.26 / 1.18 (**9.55x**) |
| LayerNorm (4x32x64) | 65.20 / 31.88 (**2.05x**) | 83.63 / 28.89 (**2.89x**) | 88.17 / 22.10 (**3.99x**) | 49.74 / 21.74 (**2.29x**) | 12.29 / 1.85 (**6.63x**) |
<!-- generated:cpu_ops:end -->

### 1.3 GPU (NVIDIA Tesla T4, Google Colab)

<!-- generated:gpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.00GHz` · gpu_model: `Tesla T4` · python_version: `3.13.16` · jax_version: `0.12.0.1` · torch_version: `2.11.0+cu130` · prix_commit: `3f63145659c79f0b32dba3461641bf1f427b0570` · timestamp_utc: `2026-10-26T22:44:04Z` · loadavg_1m_at_start: `2.3994140625`
<!-- generated:gpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:gpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1968.85 | 1069.61 | 2276.08 | 1019.92 | 1856.53 | 652.86 | 2062.44 | 755.15 | 415.94 | 180.41 |
| BertBase (1-Block, seq=16) | 1739.28 | 847.37 | 1872.80 | 866.54 | 1670.25 | 694.74 | 1730.00 | 664.60 | 921.34 | 390.41 |
| GPT2 (1-Block, seq=16) | 1667.61 | 868.61 | 1869.60 | 819.68 | 1640.22 | 703.27 | 1673.21 | 678.18 | 858.27 | 351.60 |
| Llama (1-Block, d=768, seq=16) | 1649.95 | 826.80 | 1869.73 | 828.38 | 1665.00 | 707.39 | 1732.52 | 707.19 | 1020.41 | 484.10 |
| ModernBert (1-Block, seq=16) | 1466.39 | 736.42 | 1620.80 | 713.29 | 1465.07 | 542.51 | 1517.05 | 601.09 | 705.07 | 321.41 |
<!-- generated:gpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:gpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.84x** | **2.23x** | **2.84x** | **2.73x** | **2.31x** |
| BertBase (1-Block, seq=16) | **2.05x** | **2.16x** | **2.40x** | **2.60x** | **2.36x** |
| GPT2 (1-Block, seq=16) | **1.92x** | **2.28x** | **2.33x** | **2.47x** | **2.44x** |
| Llama (1-Block, d=768, seq=16) | **2.00x** | **2.26x** | **2.35x** | **2.45x** | **2.11x** |
| ModernBert (1-Block, seq=16) | **1.99x** | **2.27x** | **2.70x** | **2.52x** | **2.19x** |
<!-- generated:gpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:gpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 12.32 / 4.29 (**2.87x**) | 15.90 / 4.30 (**3.70x**) | 17.11 / 4.17 (**4.10x**) | 17.22 / 7.56 (**2.28x**) | 12.16 / 4.39 (**2.77x**) |
| Private Mul (128x128) | 4.22 / 3.27 (**1.29x**) | 10.25 / 2.97 (**3.45x**) | 10.15 / 3.33 (**3.05x**) | 10.09 / 6.63 (**1.52x**) | 4.09 / 3.38 (**1.21x**) |
| Comparison / ReLU (32x64) | 46.68 / 16.63 (**2.81x**) | 46.50 / 16.79 (**2.77x**) | 40.75 / 16.61 (**2.45x**) | 48.23 / 17.92 (**2.69x**) | 45.18 / 16.87 (**2.68x**) |
| Exp (32x64) | 28.21 / 20.32 (**1.39x**) | 120.68 / 34.96 (**3.45x**) | 28.78 / 20.92 (**1.38x**) | 67.72 / 31.47 (**2.15x**) | 11.86 / 1.99 (**5.97x**) |
| Reciprocal (32x64) | 133.40 / 82.86 (**1.61x**) | 183.01 / 78.35 (**2.34x**) | 186.97 / 76.35 (**2.45x**) | 62.21 / 14.79 (**4.21x**) | 20.88 / 1.94 (**10.77x**) |
| InvSqrt (32x64) | 87.55 / 46.88 (**1.87x**) | 125.76 / 48.23 (**2.61x**) | 126.81 / 48.43 (**2.62x**) | 154.94 / 14.51 (**10.68x**) | 33.03 / 1.89 (**17.50x**) |
| GeLU (32x64) | 145.57 / 100.44 (**1.45x**) | 80.62 / 41.37 (**1.95x**) | 117.83 / 31.38 (**3.75x**) | 27.13 / 16.50 (**1.64x**) | 7.66 / 1.83 (**4.19x**) |
| SiLU (32x64) | 136.09 / 95.44 (**1.43x**) | 77.22 / 39.79 (**1.94x**) | 109.62 / 31.33 (**3.50x**) | 25.93 / 14.56 (**1.78x**) | 7.57 / 2.11 (**3.58x**) |
| Softmax (4x32x32) | 557.02 / 277.49 (**2.01x**) | 645.31 / 283.61 (**2.28x**) | 377.51 / 135.79 (**2.78x**) | 532.91 / 241.28 (**2.21x**) | 9.24 / 1.63 (**5.67x**) |
| LayerNorm (4x32x64) | 102.02 / 55.77 (**1.83x**) | 135.70 / 54.61 (**2.49x**) | 145.89 / 64.52 (**2.26x**) | 178.69 / 29.63 (**6.03x**) | 10.74 / 2.65 (**4.05x**) |
<!-- generated:gpu_ops:end -->

### 1.4 GPU (NVIDIA A100-SXM4-40GB, Google Colab)

<!-- generated:a100_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · gpu_model: `NVIDIA A100-SXM4-40GB` · python_version: `3.13.16` · jax_version: `0.12.0.1` · torch_version: `2.11.0+cu130` · prix_commit: `3f63145659c79f0b32dba3461641bf1f427b0570` · timestamp_utc: `2026-10-26T23:13:33Z` · loadavg_1m_at_start: `2.2626953125`
<!-- generated:a100_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:a100_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1239.86 | 711.37 | 1484.47 | 670.47 | 1244.71 | 432.69 | 1206.92 | 489.86 | 266.09 | 115.86 |
| BertBase (1-Block, seq=16) | 691.71 | 547.08 | 813.79 | 568.04 | 710.48 | 461.72 | 665.62 | 414.51 | 202.06 | 231.97 |
| GPT2 (1-Block, seq=16) | 665.99 | 579.37 | 798.14 | 504.97 | 676.27 | 420.20 | 662.30 | 390.18 | 166.90 | 224.21 |
| Llama (1-Block, d=768, seq=16) | 688.56 | 503.22 | 861.93 | 509.74 | 753.97 | 421.17 | 715.57 | 419.81 | 302.06 | 268.15 |
| ModernBert (1-Block, seq=16) | 666.94 | 469.82 | 785.51 | 446.93 | 676.66 | 333.81 | 646.18 | 359.12 | 178.73 | 183.39 |
<!-- generated:a100_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:a100_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.74x** | **2.21x** | **2.88x** | **2.46x** | **2.30x** |
| BertBase (1-Block, seq=16) | **1.26x** | **1.43x** | **1.54x** | **1.61x** | **0.87x** |
| GPT2 (1-Block, seq=16) | **1.15x** | **1.58x** | **1.61x** | **1.70x** | **0.74x** |
| Llama (1-Block, d=768, seq=16) | **1.37x** | **1.69x** | **1.79x** | **1.70x** | **1.13x** |
| ModernBert (1-Block, seq=16) | **1.42x** | **1.76x** | **2.03x** | **1.80x** | **0.97x** |
<!-- generated:a100_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:a100_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 7.51 / 3.07 (**2.44x**) | 11.23 / 2.61 (**4.30x**) | 11.72 / 2.79 (**4.20x**) | 11.25 / 5.40 (**2.08x**) | 7.87 / 2.84 (**2.77x**) |
| Private Mul (128x128) | 2.72 / 2.92 (**0.93x**) | 6.64 / 2.73 (**2.43x**) | 6.43 / 2.82 (**2.28x**) | 6.14 / 4.82 (**1.28x**) | 3.03 / 2.56 (**1.18x**) |
| Comparison / ReLU (32x64) | 26.03 / 12.59 (**2.07x**) | 26.43 / 12.24 (**2.16x**) | 26.37 / 12.62 (**2.09x**) | 27.31 / 12.79 (**2.13x**) | 26.69 / 12.95 (**2.06x**) |
| Exp (32x64) | 17.27 / 15.94 (**1.08x**) | 78.21 / 23.63 (**3.31x**) | 16.96 / 15.87 (**1.07x**) | 39.68 / 22.23 (**1.79x**) | 4.52 / 1.51 (**3.00x**) |
| Reciprocal (32x64) | 82.24 / 55.59 (**1.48x**) | 121.89 / 52.52 (**2.32x**) | 119.78 / 53.78 (**2.23x**) | 33.18 / 10.45 (**3.18x**) | 10.38 / 1.49 (**6.97x**) |
| InvSqrt (32x64) | 54.56 / 32.69 (**1.67x**) | 81.87 / 32.47 (**2.52x**) | 80.99 / 32.54 (**2.49x**) | 72.82 / 10.03 (**7.26x**) | 10.44 / 1.49 (**7.01x**) |
| GeLU (32x64) | 96.68 / 64.14 (**1.51x**) | 50.73 / 24.17 (**2.10x**) | 67.51 / 21.62 (**3.12x**) | 15.39 / 10.30 (**1.49x**) | 4.86 / 1.51 (**3.22x**) |
| SiLU (32x64) | 82.49 / 41.24 (**2.00x**) | 49.39 / 24.16 (**2.04x**) | 68.75 / 21.72 (**3.16x**) | 15.88 / 10.07 (**1.58x**) | 4.61 / 1.42 (**3.24x**) |
| Softmax (4x32x32) | 347.14 / 189.05 (**1.84x**) | 417.00 / 189.07 (**2.21x**) | 242.91 / 85.43 (**2.84x**) | 327.73 / 153.91 (**2.13x**) | 4.68 / 1.30 (**3.59x**) |
| LayerNorm (4x32x64) | 64.08 / 37.85 (**1.69x**) | 93.37 / 37.96 (**2.46x**) | 92.18 / 37.29 (**2.47x**) | 98.74 / 21.05 (**4.69x**) | 6.22 / 2.05 (**3.03x**) |
<!-- generated:a100_ops:end -->

## 2. FSS and wavelet modes: default, Wave, SIGMA, Curl, SHAFT

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2, which PriX's `sigma` mode reproduces within 3–4 % for GeLU/SiLU/`inv_sqrt` (11 % for the reciprocal's online bytes). `sigma_ext` is SIGMA with the default preset's range-extended `inv_sqrt`, so that the block-error gap between `sigma` and `default` can be attributed to LayerNorm input range rather than protocol. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`provider=TFP`): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.preprocessing`). This is the convention of CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.provider.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `default` | Wave bior(5,3) FSS tables + SIGMA Truncate-Reduce + `[EGK+20]` | 864 | 0.95 GB | 11.8 GB | 32.1 s | 0.0010 |
| `wave` | 2-round Wave (Grotto DPF + DCF) | **768** | **0.78 GB** | 11.0 GB | 90.4 s | 0.0028 |
| `wave`, `lut_indexing="sigma"` | Wave tables, SIGMA Truncate-Reduce indexing (3 rounds) | 828 | 0.83 GB | 9.3 GB | 49.1 s | 0.0028 |
| `wave`, `lut_indexing="wave_prob"` | Wave tables, probabilistic indexing | **768** | **0.78 GB** | 6.6 GB | **27.9 s** | 0.0191 |
| `sigma` | SIGMA 0th-order Haar FSS LUTs | 1,032 | 0.98 GB | 25.7 GB | 126.6 s | 0.0017 |
| `sigma` + wide `inv_sqrt` | SIGMA with the default preset's LayerNorm domain | 936 | 0.98 GB | 25.7 GB | 64.8 s | **0.0006** |
| `curl` | Curl wavelet LUTs (one-hot) + `[EGK+20]` | 1,668 | 3.12 GB | **6.4 GB** | 52.3 s | 0.0179 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 1,200 | 5.51 GB | 9.1 GB | 38.8 s | 0.0015 |
<!-- generated:fss_bert_base:end -->

<!-- generated:default_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 4% (Tables 2/5 of their paper). Against SIGMA with the default preset's range-extended LayerNorm (`sigma_ext`, equal robustness), the `default` preset needs **8% fewer rounds, 4% less online traffic, 54% smaller keys and 2.0× less CPU time** (block MAE 0.001 vs. 0.00056; SIGMA's published configuration gives 0.0017 on random weights and fails on real checkpoints, §2.8). SIGMA's C++/CUDA build remains faster per PRG call (AES-NI; PriX is Python/XLA) and ships a cryptographic PRG (PriX: `fss_prg="chacha"`).
<!-- generated:default_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **PriX default** | **Wave** | **Wave + SIGMA TR** | **Wave-Prob** | **SIGMA** | **SIGMA + ext. LN** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 6 / 28.4 MB | 2 / 15.7 MB | 3 / 18.9 MB | 2 / 15.7 MB | 6 / 22.1 MB | 6 / 22.1 MB | 4 / 15.7 MB | 11 / 213.9 MB |
| | key 1P (λ=128) / time / MAE | 519 MB / 1.89 s / 5.1e-04 | 302 MB / 2.96 s / 1.9e-03 | 211 MB / 0.86 s / 1.9e-03 | 60 MB / 0.37 s / 9.8e-03 | 585 MB / 3.21 s / 3.8e-04 | 585 MB / 2.60 s / 3.8e-04 | 119 MB / 0.39 s / 9.3e-03 | 403 MB / 1.34 s / 9.8e-04 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 25 / 19.0 MB | 23 / 17.4 MB | 25 / 19.0 MB | 23 / 17.4 MB | 31 / 28.4 MB | 31 / 28.4 MB | 98 / 155.9 MB | 41 / 173.0 MB |
| | key 1P (λ=128) / time / MAE | 418 MB / 0.78 s / 6.8e-05 | 564 MB / 1.95 s / 6.9e-05 | 518 MB / 1.09 s / 6.9e-05 | 442 MB / 1.14 s / 2.8e-04 | 710 MB / 2.42 s / 1.3e-05 | 710 MB / 2.47 s / 1.3e-05 | 312 MB / 1.65 s / 2.5e-04 | 271 MB / 1.03 s / 3.0e-04 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 12 / 4.8 MB | 11 / 4.7 MB | 12 / 4.7 MB | 11 / 4.7 MB | 16 / 4.7 MB | 12 / 4.8 MB | 10 / 4.7 MB | 20 / 2.4 MB |
| | key 1P (λ=128) / time / MAE | 8 MB / 0.08 s / 5.2e-04 | 8 MB / 0.18 s / 4.4e-05 | 8 MB / 0.10 s / 4.3e-05 | 7 MB / 0.09 s / 2.6e-04 | 128 MB / 0.31 s / 9.3e-04 | 128 MB / 0.24 s / 4.9e-05 | 8 MB / 0.18 s / 3.1e-05 | 5 MB / 0.08 s / 9.0e-04 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 864 / 0.947 GB | 768 / 0.776 GB | 828 / 0.833 GB | 768 / 0.776 GB | 1,032 / 0.984 GB | 936 / 0.985 GB | 1,668 / 3.117 GB | 1,200 / 5.512 GB |
| | key 1P (λ=128) / time / block MAE | 11.81 GB / 32.1 s / 0.0010 | 10.96 GB / 90.4 s / 0.0028 | 9.31 GB / 49.1 s / 0.0028 | 6.58 GB / 27.9 s / 0.0191 | 25.73 GB / 126.6 s / 0.0017 | 25.74 GB / 64.8 s / 0.0006 | 6.43 GB / 52.3 s / 0.0179 | 9.12 GB / 38.8 s / 0.0015 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,728 / 2.525 GB | 1,536 / 2.068 GB | 1,656 / 2.220 GB | 1,536 / 2.068 GB | 2,064 / 2.624 GB | 1,872 / 2.625 GB | 3,336 / 8.916 GB | 2,400 / 15.302 GB |
| | key 1P (λ=128) / time / block MAE | 31.48 GB / 132.7 s / 0.0010 | 29.21 GB / 326.8 s / 0.0028 | 24.81 GB / 171.3 s / 0.0028 | 17.54 GB / 65.5 s / 0.0190 | 68.60 GB / 303.6 s / 0.0019 | 68.62 GB / 239.0 s / 0.0006 | 17.74 GB / 193.6 s / 0.0181 | 24.92 GB / 124.7 s / 0.0015 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 840 / 0.403 GB | 744 / 0.322 GB | 804 / 0.345 GB | 744 / 0.322 GB | 1,008 / 0.393 GB | 912 / 0.393 GB | 1,656 / 1.391 GB | 1,200 / 2.572 GB |
| | key 1P (λ=128) / time / block MAE | 4.63 GB / 23.8 s / 0.0010 | 3.77 GB / 47.2 s / 0.0028 | 3.08 GB / 13.5 s / 0.0028 | 1.94 GB / 15.9 s / 0.0189 | 10.23 GB / 43.0 s / 0.0017 | 10.24 GB / 33.8 s / 0.0006 | 2.56 GB / 27.6 s / 0.0181 | 4.08 GB / 13.1 s / 0.0015 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 864 / 0.947 GB | 768 / 0.776 GB | 828 / 0.833 GB | 768 / 0.776 GB | 1,032 / 0.984 GB | 936 / 0.985 GB | 1,668 / 3.117 GB | 1,200 / 5.512 GB |
| | key 1P (λ=128) / time / block MAE | 11.81 GB / 36.2 s / 0.0010 | 10.96 GB / 105.0 s / 0.0028 | 9.31 GB / 31.8 s / 0.0028 | 6.58 GB / 33.4 s / 0.0193 | 25.73 GB / 111.0 s / 0.0016 | 25.74 GB / 68.3 s / 0.0006 | 6.43 GB / 42.5 s / 0.0181 | 9.12 GB / 40.6 s / 0.0015 |
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** Before v0.2.1 every LUT mode (Curl, SIGMA, Wave) had a Transformer-block MAE of 0.045–0.051 regardless of how accurate its primitives were: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ exceeded the reciprocal table's $[0, 64)$ domain whenever attention was near-uniform, and LayerNorm's `inv_sqrt` table stopped at variance 16. PriX now sizes the inverse table from the softmax length (as SIGMA §5.2.3 does) and the `default`/`wave` presets use a range-extended `inv_sqrt` (variances in $[2^{-8}, 2^{16})$). The `sigma_ext` column shows the same fix applied to SIGMA: its block MAE drops from 0.0017 to 0.0006, i.e. SIGMA's and Wave's protocols are equally accurate once both see in-range inputs. See Section 6.3 of the paper.

### 2.3 FSS modes on a GPU (NVIDIA A100)

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. With both parties sharing one `NVIDIA A100-SXM4-40GB` (full-rate FP64 Tensor Cores for PriX's FP64-limb matrix multiplication and vectorized DPF/DCF tree expansion), every FSS variant is **4.7× to 16× faster on the A100 than on the 24-vCPU CPU host** (e.g. `default` on `BERT-base` drops from 31.9 s inline / 20.0 s online on CPU to 5.5 s inline / 4.3 s online on A100, and `sigma_ext` drops from 85.0 s / 57.2 s on CPU to 5.5 s / 5.3 s on A100). SIGMA's published GPU figures include host-to-device key transfer and use custom CUDA kernels, so they are not directly comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
GPU session: `NVIDIA A100-SXM4-40GB` (Google Colab), JAX `0.12.0.1`, commit `1b3273b`, 3 repeats, both parties on one GPU. CPU column: the session of §2.1/§2.2.

| Model | Metric | **PriX default** | **Wave** | **Wave + SIGMA TR** | **Wave-Prob** | **SIGMA** | **SIGMA + ext. LN** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BERT-base` (12L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 32.1 s | 90.4 s | 49.1 s | 27.9 s | 126.6 s | 64.8 s | 52.3 s | 38.8 s |
| | online time, CPU | 14.7 s | 59.2 s | 18.2 s | 21.7 s | 36.7 s | 47.8 s | 12.6 s | 24.6 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 5.5 s | 5.4 s | 4.4 s | 4.7 s | 6.8 s | 5.5 s | 11.0 s | 17.5 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 4.3 s | 4.7 s | 3.9 s | 3.4 s | 5.5 s | 5.3 s | 10.0 s | 18.3 s |
| | block MAE (GPU) | 0.0008 | 0.0028 | 0.0028 | 0.0191 | 0.0017 | 0.0006 | 0.0191 | 0.0015 |
| **`BERT-large` (24L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 132.7 s | 326.8 s | 171.3 s | 65.5 s | 303.6 s | 239.0 s | 193.6 s | 124.7 s |
| | online time, CPU | 42.4 s | 180.9 s | 58.0 s | 45.9 s | 79.6 s | 84.5 s | 46.7 s | 71.1 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 13.8 s | 11.9 s | 10.6 s | 10.1 s | 14.8 s | 14.1 s | 33.5 s | 54.7 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 10.3 s | 10.4 s | 8.9 s | 8.3 s | 12.6 s | 12.6 s | 28.9 s | 45.8 s |
| | block MAE (GPU) | 0.0008 | 0.0028 | 0.0028 | 0.0192 | 0.0015 | 0.0006 | 0.0189 | 0.0015 |
| **`GPT-2` (12L, L=64)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 23.8 s | 47.2 s | 13.5 s | 15.9 s | 43.0 s | 33.8 s | 27.6 s | 13.1 s |
| | online time, CPU | 9.9 s | 32.6 s | 11.1 s | 9.0 s | 13.5 s | 13.0 s | 8.5 s | 18.3 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 3.3 s | 3.0 s | 2.9 s | 2.6 s | 3.9 s | 3.4 s | 6.2 s | 9.2 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 3.1 s | 2.5 s | 2.5 s | 2.4 s | 3.3 s | 3.0 s | 5.4 s | 7.7 s |
| | block MAE (GPU) | 0.0008 | 0.0028 | 0.0028 | 0.0195 | 0.0017 | 0.0006 | 0.0192 | 0.0015 |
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
| SIGMA + ext. LN | 0.00056 ✗ | 0.0016 ✗ | 0.0065 ✗ | 0.025 ✗ |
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
| PriX default | 72 | 79 | 0.98 | 2.58 | 3.19 | 10.27 | 0.00077 |
| Wave + SIGMA TR | 69 | 69 | 0.78 | 1.72 | 2.36 | 8.90 | 0.0028 |
| Wave | 64 | 65 | 0.91 | 4.48 | 4.90 | 10.71 | 0.0028 |
| SIGMA (ext. LN) | 78 | 82 | 2.14 | 6.26 | 7.33 | 14.45 | 0.00056 |
| Curl | 139 | 260 | 0.54 | 1.52 | 3.74 | 25.62 | 0.019 |
| SHAFT | 100 | 459 | 0.76 | 1.72 | 5.43 | 41.30 | 0.0015 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `examples/llms/models/modern.py` (released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
| Model | PriX default | Wave | SIGMA (ext. LN) | Curl | SHAFT |
|---|---:|---:|---:|---:|---:|
| Gemma 3 270M | 3.66 / 0.015 | 4.72 / 0.019 | 8.03 / 0.0047 | 1.58 / 0.21 | 2.41 / 0.62 |
| Gemma 2 2B | 12.99 / 0.014 | 16.52 / 0.02 | 23.62 / 0.71 | 10.84 / 0.26 | 14.11 / 0.75 |
| Qwen3 0.6B | 8.22 / 0.0015 | 9.99 / 0.0047 | 12.89 / 0.00042 | 3.08 / 0.026 | 4.93 / 0.0031 |
| SmolLM2 135M | 2.18 / 0.0014 | 2.66 / 0.0047 | 4.08 / 0.00032 | 1.26 / 0.026 | 2.04 / 0.00087 |
| ViT-B/16 | 9.84 / 0.00082 | 7.40 / 0.0029 | 9.12 / 0.00057 | 3.14 / 0.018 | 6.84 / 0.0011 |
| SmolLM2 135M, 30 layers | 85.89 / 0.012 | 86.22 / 0.037 | 124.36 / 0.017 | 49.03 / 0.22 | 51.57 / 0.0069 |
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`examples/llms/models/hf_weights.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude. `benchmarks/real_weights_attribution.py` changes one setting at a time to attribute failures (so far: SIGMA's LayerNorm range, ViT's GeLU tails, SIGMA on Gemma 2's zeroth-order tanh).

> [!NOTE]
> Even with the causal attention mask set to $-128$ (within CrypTen's `limit` exp domain), `shaft`, `poly`, and `crypten` diverge (`2e+09`) on all five dense checkpoints below (including non-causal `ViT-B/16`): massive activations ($\max|x| \in [747, 42175]$) push LayerNorm/RMSNorm variances outside Newton-Raphson `inv_sqrt`'s initial-guess range and trigger local-truncation wrap-around. On `Moonlight-16B-A3B` layer 1 (§2.9), where $\max|x| = 0.25$, `crypten` stays in range and achieves MAE 0.026.

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | PriX default | Wave | SIGMA | SIGMA (ext. LN) | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.0026 | 0.0086 | **4.8** | 0.0036 | **4.4** | **2e+09** | **2e+09** | **2e+09** |
| SmolLM2 135M | 747 | 0.014 | 0.048 | **5.9e+02** | 0.0042 | **2e+04** | **2e+09** | **2e+09** | **2e+09** |
| Gemma 3 270M | 42175 | 0.13 | **4** | **1e+04** | 0.12 | **1.1e+02** | **2e+09** | **2e+09** | **2e+09** |
| Gemma 2 2B | 834 | 0.0063 | 0.042 | **0.62** | **0.27** | **2.9** | **2e+09** | **2e+09** | **2e+09** |
| ViT-B/16 | 990 | 0.0032 | **0.33** | **3.2e+02** | 0.0029 | **27** | **2e+09** | **2e+09** | **2e+09** |
<!-- generated:real_weights:end -->

### 2.9 Sparse Mixture-of-Experts (`Moonlight-16B-A3B`)

`prix.nn.MoE` supports DeepSeek-V3 / Moonlight-style fine-grained Mixture-of-Experts layers ($E_{\text{routed}} = 64, E_{\text{shared}} = 2, k = 6$, sigmoid affinity with group-normalized top-$k$ weights and `routed_scaling_factor`) along two orthogonal axes:
- **Routing privacy (`moe_routing`):** `oblivious` evaluates all 64 experts on stacked tensor contractions and selects the active outputs via secret-shared top-$k$ indicator masks (hiding expert choice); `revealed` reconstructs only the top-$k$ expert indices per token and runs only the $k = 6$ selected experts (`6×` less online traffic and key material, at the cost of revealing load-balance patterns).
- **Top-$k$ selection (`moe_topk`):** `pairwise` compares all $\binom{E}{2}$ pairs in 1 round and compares each rank against $E - k$ in 1 round (2 comparison rounds total); `argmax` runs $k$ sequential tournament trees ($k \lceil \log_2 E \rceil$ comparison rounds, $O(kE)$ comparisons).

#### 26-Layer `Moonlight-16B-A3B` MoE routing comparison ($L = 32$, `default` preset, online phase)
<!-- generated:moe_routing:begin -->
| Routing | Top-k method | Rounds / blk | 26L Rounds | Online 1P (26L) | Key 1P (λ=128, 26L) | Online time / blk | 26L Online time | Block MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Oblivious | Pairwise tournament | 180 | 4,680 | 11.99 GB | 117.4 GB | 11.99 s | 311.7 s | 0.0020 |
| Oblivious | Iterated argmax | 314 | 8,164 | 12.00 GB | 115.3 GB | 11.65 s | 303.0 s | 0.0020 |
| Revealed indices | Pairwise tournament | 1,093 | 28,418 | 2.05 GB | 18.1 GB | 7.99 s | 207.8 s | 0.0020 |
| Revealed indices | Iterated argmax | 1,227 | 31,902 | 2.06 GB | 16.0 GB | 9.89 s | 257.2 s | 0.0020 |
<!-- generated:moe_routing:end -->

#### Real checkpoint: `moonshotai/Moonlight-16B-A3B-Instruct` layer 1 ($L = 32$, $\max|x| = 0.25$)
<!-- generated:real_weights_moe:begin -->
| Mode | Block MAE | Max error | NMAE | Rounds | Online 1P | CPU time |
|---|---:|---:|---:|---:|---:|---:|
| PriX default | 0.0012 | 0.019 | 0.033 | 181 | 462 MB | 49.9 s |
| SIGMA (ext. LN) | 0.0012 | 0.025 | 0.033 | 187 | 415 MB | 112.4 s |
| CrypTen | **0.026** | 0.879 | 0.738 | 393 | 5867 MB | 74.8 s |
| Curl | **0.553** | 12.019 | 15.992 | 252 | 5078 MB | 63.0 s |
<!-- generated:real_weights_moe:end -->

## 3. Private Training: PriX vs. CrypTen

`benchmarks/benchmark_training.py` benchmarks end-to-end secret-shared forward + backward (`prix.value_and_grad`) + SGD parameter update steps on CPU (2 parties, batch size 64, `mode="crypten"` so both frameworks execute the same polynomial/limit approximations), alongside a 1-block `TinyBERT` Transformer training step ($L = 32, d = 128$).

<!-- generated:training:begin -->
| Model | CrypTen step | PriX step (inline) | PriX step (online) | Speedup (inline / online) | Train acc (PriX / plain) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (batch=64, d=64→2) | 0.890 s | 0.230 s | 0.168 s | **3.87x** / **5.28x** | 1.000 / 1.000 |
| 2-Layer MLP (batch=64, 64→32→4) | 1.779 s | 0.246 s | 0.162 s | **7.22x** / **10.95x** | 0.375 / 0.375 |
| LeNet-style CNN (batch=64, 1×8×8→4) | 2.130 s | 0.492 s | 0.361 s | **4.33x** / **5.89x** | 0.125 / 0.125 |
| Tiny BERT Block (seq=32, d=128) | n/a | 0.758 s | n/a | n/a | n/a |
<!-- generated:training:end -->

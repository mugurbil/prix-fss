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

Section 1 compares all four non-FSS protocol families (`curl`, `shaft`, `poly`, `crypten`) in PriX (2-round weighted chunk-sum $\Pi^{\mathsf{sum}}_{\mathsf{Cmp}}$ Step comparisons) against their PyTorch CrypTen counterparts (8-round GMW carry-lookahead comparisons). PriX runs each family's `<preset>_prob` variant, whose 1-round interactive `[EGK+20]` `TruncPr` matches PyTorch `curl` and `poly` and replaces the 0-round local CrypTen truncation used by PyTorch `shaft` and `crypten` (the presets themselves use Step-ARS; PriX rejects local truncation unconditionally): `curl` runs official [jimouris/curl](https://github.com/jimouris/curl) (`configs/default.yaml`), `shaft` runs official [andeskyl/SHAFT](https://github.com/andeskyl/SHAFT), `poly` runs PUMA/Nimbus piecewise polynomials via an in-memory shim on `jimouris/curl` (inheriting `default.yaml`'s `egk` `TruncPr`), and `crypten` runs `jimouris/curl`'s shipped `configs/approximations.yaml` (`trunc_method.prod: "crypten"`). PyTorch communicates through `gloo`, PriX through its own peer-to-peer TCP transport. Consistent with standard MPC benchmarking practice, PriX reports online-phase latency (`prix.dealer` replay), while PyTorch runs with inline `TFP` triple generation because `TFP` does not separate an offline phase. Pure equal-round, inline-to-inline compiler isolation against official Curl is separately measured in the external decomposition (`stage_fss_baselines`) via `curl_gmw` (`curl_prob` with `mpc.cmp: "gmw"`).


### 1.1 Communication

- **Comparison and truncation differences.** PriX's non-FSS presets default to `mpc.cmp: "step_sum"` (2-round weighted chunk-sum $\Pi^{\mathsf{sum}}_{\mathsf{Cmp}}$) and `encoder.truncation: "step_ars_sum"` (2-round $\Pi^{\mathsf{sum}}_{\mathsf{Trunc}}$), and the `<preset>_prob` variants compared here use interactive 1-round `[EGK+20]` `TruncPr` everywhere (including `shaft` and `crypten`), whereas the PyTorch baselines use 8-round GMW carry-lookahead comparisons (and 0-round local CrypTen truncation in upstream SHAFT and `approximations.yaml` CrypTen). Equal-round GMW isolation is available via `curl_gmw` (`mpc.cmp: "gmw"`).

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `AMD EPYC 7B13` · python_version: `3.13.18` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `10df9f5fa4385b92f524dc85fce6ad96265ecee7` · timestamp_utc: `2026-12-07T21:36:42Z` · loadavg_1m_at_start: `14.16064453125`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · CrypTen approx. | PriX · CrypTen approx. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 794.08 | 258.38 | 826.90 | 605.38 | 1704.65 | 612.92 | 993.71 | 620.41 |
| BertBase (1-Block, seq=16) | 2133.27 | 195.40 | 2880.35 | 459.61 | 2974.94 | 346.15 | 2818.83 | 379.73 |
| GPT2 (1-Block, seq=16) | 2571.91 | 185.03 | 3096.98 | 321.60 | 3443.14 | 432.27 | 3016.90 | 373.71 |
| Llama (1-Block, d=768, seq=16) | 1956.12 | 181.24 | 2201.16 | 466.36 | 2769.19 | 501.96 | 2118.54 | 407.00 |
| ModernBert (1-Block, seq=16) | 1441.68 | 172.66 | 1747.56 | 333.24 | 2017.43 | 334.73 | 1657.88 | 332.47 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | Curl LUTs | SHAFT (Fourier + ODE) | Piecewise poly | CrypTen approx. |
|---|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **3.07x** | **1.37x** | **2.78x** | **1.60x** |
| BertBase (1-Block, seq=16) | **10.92x** | **6.27x** | **8.59x** | **7.42x** |
| GPT2 (1-Block, seq=16) | **13.90x** | **9.63x** | **7.97x** | **8.07x** |
| Llama (1-Block, d=768, seq=16) | **10.79x** | **4.72x** | **5.52x** | **5.21x** |
| ModernBert (1-Block, seq=16) | **8.35x** | **5.24x** | **6.03x** | **4.99x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | Curl LUTs | SHAFT (Fourier + ODE) | Piecewise poly | CrypTen approx. |
|---|---:|---:|---:|---:|
| Private MatMul (128x128) | 24.05 / 7.35 (**3.27x**) | 21.19 / 6.69 (**3.17x**) | 24.93 / 5.27 (**4.73x**) | 21.27 / 5.61 (**3.79x**) |
| Private Mul (128x128) | 7.93 / 4.79 (**1.66x**) | 3.37 / 7.06 (**0.48x**) | 9.80 / 4.20 (**2.34x**) | 3.65 / 3.61 (**1.01x**) |
| Comparison / ReLU (32x64) | 20.39 / 4.86 (**4.19x**) | 18.45 / 4.38 (**4.22x**) | 21.16 / 4.79 (**4.42x**) | 18.88 / 3.68 (**5.13x**) |
| Exp (32x64) | 43.81 / 16.26 (**2.70x**) | 11.76 / 22.17 (**0.53x**) | 53.56 / 17.43 (**3.07x**) | 15.17 / 21.02 (**0.72x**) |
| Reciprocal (32x64) | 25.20 / 13.87 (**1.82x**) | 56.66 / 81.15 (**0.70x**) | 125.53 / 79.64 (**1.58x**) | 79.19 / 79.17 (**1.00x**) |
| InvSqrt (32x64) | 82.71 / 13.43 (**6.16x**) | 45.36 / 66.94 (**0.68x**) | 84.14 / 49.96 (**1.68x**) | 31.41 / 67.37 (**0.47x**) |
| GeLU (32x64) | 28.01 / 11.52 (**2.43x**) | 54.64 / 11.34 (**4.82x**) | 37.26 / 17.23 (**2.16x**) | 70.14 / 29.04 (**2.42x**) |
| SiLU (32x64) | 40.85 / 9.79 (**4.17x**) | 51.53 / 12.78 (**4.03x**) | 36.60 / 19.11 (**1.92x**) | 56.94 / 54.37 (**1.05x**) |
| Softmax (4x32x32) | 245.64 / 64.09 (**3.83x**) | 115.88 / 113.18 (**1.02x**) | 300.36 / 120.89 (**2.48x**) | 223.30 / 137.24 (**1.63x**) |
| LayerNorm (4x32x64) | 44.56 / 20.89 (**2.13x**) | 53.85 / 78.15 (**0.69x**) | 80.67 / 66.24 (**1.22x**) | 45.10 / 54.77 (**0.82x**) |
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
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block NMAE |
|---|---|---:|---:|---:|---:|---:|
| `spline` | SplineX (single-DCF spline gates + Wave-indexed spline LUTs) | **564** | **0.43 GB** | 19.5 GB | **20.7 s** | 0.0013 |
| `fusefss` | FuseFSS DMPF piecewise-polynomial gates (Ma et al., ICML 2026) | 576 | 0.49 GB | 151.8 GB | 116.3 s | 0.0005 |
| `wave` | 2-round Wave (Grotto DPF + DCF) | 672 | 0.78 GB | 25.0 GB | 31.9 s | 0.0027 |
| `grotto` | Grotto one-DPF prefix-parity spline gates | 636 | 0.72 GB | 22.1 GB | 27.6 s | **0.0003** |
| `sigma` | SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt | 816 | 0.91 GB | 23.3 GB | 32.2 s | 0.0057 |
| `step` | PriX Step (bior one-hot LUTs + exact tails, Step comparisons and Step-ARS, any N) | 1,020 | 0.94 GB | 15.4 GB | 25.5 s | 0.0012 |
| `curl` | Curl wavelet LUTs (one-hot) + Step-ARS truncation | 1,080 | 0.79 GB | **11.2 GB** | 21.9 s | 1.10 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 3,480 | 2.14 GB | 21.4 GB | 46.5 s | 0.039 |
| `poly` | PUMA / Nimbus-style piecewise polynomials | 3,324 | 1.09 GB | 17.8 GB | 39.3 s | 0.018 |
<!-- generated:fss_bert_base:end -->

<!-- generated:fss_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 4% (Tables 2/5 of their paper). Against `sigma`, SplineX (`spline`) needs **31% fewer rounds, 52% less online traffic, 16% smaller keys and 1.6× less CPU time** (block NMAE 0.0013 vs. 0.0057).
<!-- generated:fss_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **SplineX** | **FuseFSS** | **Wave** | **Grotto** | **SIGMA** | **PriX Step** | **Curl** | **SHAFT** | **Poly** | **CrypTen** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 1 / 3.1 MB | 2 / 6.3 MB | 2 / 18.9 MB | 3 / 18.9 MB | 6 / 22.1 MB | 7 / 32.4 MB | 6 / 16.0 MB | 6 / 17.9 MB | 11 / 37.3 MB | 24 / 109.2 MB |
| | key 1P (λ=128) / time / NMAE | 425 MB / 0.35 s / 0.0051 | 7191 MB / 5.28 s / 0.0011 | 560 MB / 1.08 s / 0.0005 | 522 MB / 0.86 s / 0.0007 | 541 MB / 0.96 s / 0.0079 | 488 MB / 0.59 s / 0.0011 | 189 MB / 0.25 s / 1.22 | 628 MB / 1.07 s / 0.0100 | 748 MB / 1.32 s / 0.0086 | 871 MB / 1.33 s / 2.0e4 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 20 / 6.4 MB | 20 / 7.9 MB | 24 / 17.4 MB | 22 / 14.3 MB | 28 / 26.8 MB | 30 / 18.3 MB | 34 / 20.6 MB | 100 / 132.6 MB | 118 / 26.2 MB | 133 / 35.6 MB |
| | key 1P (λ=128) / time / NMAE | 498 MB / 0.60 s / 0.0025 | 4699 MB / 3.49 s / 0.0009 | 677 MB / 0.74 s / 0.013 | 645 MB / 0.86 s / 0.0014 | 659 MB / 1.06 s / 0.020 | 492 MB / 0.85 s / 0.0052 | 465 MB / 0.88 s / 0.13 | 885 MB / 1.68 s / 0.15 | 466 MB / 1.10 s / 0.081 | 481 MB / 1.14 s / 0.0091 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 7 / 3.9 MB | 7 / 3.9 MB | 9 / 4.8 MB | 8 / 3.9 MB | 11 / 3.9 MB | 15 / 4.1 MB | 16 / 4.9 MB | 83 / 4.1 MB | 65 / 4.1 MB | 65 / 4.1 MB |
| | key 1P (λ=128) / time / NMAE | 84 MB / 0.10 s / 0.0000 | 129 MB / 0.11 s / 0.0003 | 161 MB / 0.15 s / 0.0000 | 84 MB / 0.09 s / 0.0000 | 117 MB / 0.12 s / 0.0008 | 64 MB / 0.15 s / 0.0000 | 53 MB / 0.12 s / 0.0000 | 48 MB / 0.28 s / 0.0000 | 48 MB / 0.24 s / 0.0001 | 48 MB / 0.23 s / 0.0001 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 564 / 0.435 GB | 576 / 0.491 GB | 672 / 0.776 GB | 636 / 0.719 GB | 816 / 0.909 GB | 1,020 / 0.939 GB | 1,080 / 0.789 GB | 3,480 / 2.138 GB | 3,324 / 1.092 GB | 3,660 / 2.068 GB |
| | key 1P (λ=128) / time / block NMAE | 19.54 GB / 20.7 s / 0.0013 | 151.83 GB / 116.3 s / 0.0005 | 24.99 GB / 31.9 s / 0.0027 | 22.08 GB / 27.6 s / 0.0003 | 23.26 GB / 32.2 s / 0.0057 | 15.38 GB / 25.5 s / 0.0012 | 11.19 GB / 21.9 s / 1.10 | 21.37 GB / 46.5 s / 0.039 | 17.78 GB / 39.3 s / 0.018 | 19.45 GB / 40.7 s / 1.2e5 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,128 / 1.160 GB | 1,152 / 1.310 GB | 1,296 / 2.019 GB | 1,272 / 1.916 GB | 1,632 / 2.423 GB | 2,040 / 2.500 GB | 2,112 / 2.075 GB | 6,960 / 5.698 GB | 6,648 / 2.908 GB | 7,320 / 5.512 GB |
| | key 1P (λ=128) / time / block NMAE | 52.11 GB / 52.5 s / 0.0014 | 402.57 GB / 305.5 s / 0.0005 | 64.12 GB / 84.1 s / 0.0036 | 58.87 GB / 76.9 s / 0.0003 | 59.91 GB / 81.8 s / 0.0055 | 39.62 GB / 65.6 s / 0.0016 | 28.56 GB / 57.5 s / 1.28 | 55.88 GB / 116.1 s / 0.043 | 46.30 GB / 97.2 s / 0.026 | 50.76 GB / 101.7 s / div. |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 540 / 0.184 GB | 552 / 0.206 GB | 648 / 0.306 GB | 612 / 0.291 GB | 792 / 0.330 GB | 996 / 0.383 GB | 1,068 / 0.297 GB | 3,528 / 0.672 GB | 3,360 / 0.437 GB | 3,696 / 0.883 GB |
| | key 1P (λ=128) / time / block NMAE | 7.47 GB / 9.4 s / 0.0015 | 55.36 GB / 38.4 s / 0.0009 | 9.46 GB / 14.2 s / 0.0019 | 8.15 GB / 12.1 s / 0.0005 | 8.67 GB / 13.5 s / 0.0053 | 5.70 GB / 12.5 s / 0.0008 | 3.66 GB / 10.8 s / 3.02 | 8.00 GB / 24.8 s / 0.046 | 7.02 GB / 23.6 s / 0.13 | 7.78 GB / 24.4 s / 555.21 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 564 / 0.416 GB | 576 / 0.463 GB | 672 / 0.692 GB | 636 / 0.653 GB | 816 / 0.768 GB | 1,020 / 0.851 GB | 1,080 / 0.701 GB | 3,528 / 2.158 GB | 3,372 / 0.995 GB | 3,708 / 1.915 GB |
| | key 1P (λ=128) / time / block NMAE | 17.41 GB / 17.8 s / 0.0015 | 125.62 GB / 97.2 s / 0.0010 | 22.07 GB / 28.4 s / 0.0022 | 19.35 GB / 25.8 s / 0.0005 | 20.44 GB / 26.2 s / 0.0054 | 13.70 GB / 24.7 s / 0.0009 | 9.72 GB / 19.5 s / 3.20 | 21.49 GB / 46.1 s / 0.062 | 16.40 GB / 41.4 s / 0.14 | 17.97 GB / 39.8 s / 285.32 |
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
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block NMAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| SplineX | 47 | 36 | 1.63 | 0.53 | 0.54 | 4.40 | 0.0013 |
| FuseFSS | 48 | 41 | 12.65 | 2.07 | 2.09 | 6.27 | 0.0005 |
| Wave | 56 | 65 | 2.08 | 1.14 | 1.23 | 7.52 | 0.0027 |
| Grotto | 53 | 60 | 1.84 | 1.09 | 1.11 | 6.97 | 0.0003 |
| SIGMA | 68 | 76 | 1.94 | 1.28 | 1.45 | 8.79 | 0.0057 |
| PriX Step | 85 | 78 | 1.28 | 0.70 | 0.73 | 8.51 | 0.0012 |
| Curl | 90 | 66 | 0.93 | 0.65 | 0.61 | 7.67 | 1.10 |
| SHAFT | 290 | 178 | 1.78 | 1.62 | 1.64 | 21.55 | 0.039 |
| Poly | 277 | 91 | 1.48 | 1.41 | 1.42 | 14.07 | 0.018 |
| CrypTen | 305 | 172 | 1.62 | 1.27 | 1.28 | 20.99 | 1.2e5 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `prix/models/modern.py` (registered in `benchmarks/model_registry.py`; real Hugging Face Layer-6 checkpoints cached via `benchmarks/model_registry.py`, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block NMAE against float32.

<!-- generated:fss_modern:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`prix/models/hf.py` and `benchmarks/model_registry.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude.

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | SplineX | FuseFSS | Wave | Grotto | SIGMA | PriX Step | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.0004 | 0.00056 | 0.0016 | 0.00014 | 0.0041 | 0.0005 | **0.17** | **0.21** | **0.23** | **0.23** |
| SmolLM2 135M | 747 | 0.0017 | 0.0037 | 0.0043 | 0.0005 | 0.0087 | 0.0016 | 0.083 | 0.041 | 0.034 | 0.0038 |
| Gemma 3 270M | 42175 | 0.032 | 0.21 | 0.053 | 0.016 | 0.11 | 0.024 | **12** | 1.1 | **3.6** | **5e+04** |
| Gemma 2 2B | 834 | 0.0059 | 0.019 | 0.0044 | 0.0024 | 0.012 | 0.0031 | **0.74** | **0.24** | **0.39** | **0.39** |
| ViT-B/16 | 990 | 0.0021 | 0.0013 | 0.0039 | 0.00035 | 0.0061 | 0.0012 | **4.2** | 0.045 | **0.16** | **1e+06** |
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
| Model | Preset | Link | B=1 ms/tok | B=1 tok/min | Peak (B, M) | Peak tok/min | Batch speedup | Pipe speedup | BW (Mbps / util) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bert_base` | SplineX | LAN (10G) | 13.06 | 4,594.5 | (8, 2) | **5,736.1** | 1.25x | 1.04x | 216.6 (2%) |
| `smollm2_135m` | SplineX | LAN (10G) | 8.83 | 6,791.7 | (8, 2) | **8,232.5** | 1.21x | 1.06x | 256.8 (3%) |
| `bert_base` | SplineX | WAN (100M) | 42.89 | 1,398.8 | (16, 4) | **2,535.5** | 1.81x | 1.41x | 95.7 (96%) |
| `smollm2_135m` | SplineX | WAN (100M) | 34.75 | 1,726.4 | (16, 4) | **3,096.0** | 1.79x | 1.35x | 96.6 (97%) |
| `bert_base` | PriX Step | LAN (10G) | 17.64 | 3,401.2 | (16, 2) | **5,138.1** | 1.51x | 1.03x | 418.8 (4%) |
| `smollm2_135m` | PriX Step | LAN (10G) | 16.00 | 3,749.3 | (8, 1) | **6,346.5** | 1.69x | 1.00x | 330.2 (3%) |
| `bert_base` | PriX Step | WAN (100M) | 77.43 | 774.8 | (16, 4) | **1,177.7** | 1.52x | 1.15x | 96.0 (96%) |
| `smollm2_135m` | PriX Step | WAN (100M) | 59.80 | 1,003.4 | (16, 4) | **1,732.4** | 1.73x | 1.18x | 90.1 (90%) |
<!-- generated:throughput_prefill:end -->

#### KV-cached autoregressive decode throughput (`tokens/min`)
<!-- generated:throughput_decode:begin -->
| Model | Preset | Link | B=1 s/tok | B=1 decode tok/min | Peak (B, M) | Peak decode tok/min | Prefill tok/min | Batch speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `smollm2_block` | SplineX | LAN (10G) | 0.435 | 137.8 | (16, 1) | **1,391.3** | 8,339.0 | 10.10x |
| `gpt2_block` | SplineX | LAN (10G) | 0.474 | 126.6 | (16, 1) | **1,305.5** | 5,000.4 | 10.31x |
| `smollm2_block` | SplineX | WAN (100M) | 2.433 | 24.7 | (16, 1) | **222.7** | 2,342.5 | 9.03x |
| `gpt2_block` | SplineX | WAN (100M) | 2.484 | 24.2 | (16, 1) | **195.6** | 1,450.7 | 8.10x |
| `smollm2_block` | PriX Step | LAN (10G) | 0.637 | 94.2 | (16, 1) | **928.9** | 7,183.7 | 9.86x |
| `gpt2_block` | PriX Step | LAN (10G) | 0.681 | 88.1 | (16, 1) | **876.5** | 4,278.6 | 9.95x |
| `smollm2_block` | PriX Step | WAN (100M) | 3.437 | 17.5 | (16, 1) | **183.3** | 1,608.3 | 10.50x |
| `gpt2_block` | PriX Step | WAN (100M) | 3.463 | 17.3 | (16, 1) | **161.0** | 915.6 | 9.29x |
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
| Model | Regime | Preset | MPC acc (%) | Plain acc (%) | Rounds | Online MB (1P) | Key GB (1P) | s/step | Peak tok/min | Pipe speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bert_small` | LoRA | SplineX | 92.97 | 92.97 | 964 | 1803.0 | 65.6 | 222.242 | **378.3** | 1.37x |
| `bert_small` | LoRA | SIGMA | 92.97 | 92.97 | 1,118 | 2821.3 | 70.0 | 317.591 | **254.0** | 1.31x |
| `bert_small` | LoRA | PriX Step | 92.97 | 92.97 | 1,722 | 2784.3 | 43.2 | 304.740 | **237.1** | 1.18x |
| `bert_small` | Full | SplineX | 91.41 | 91.41 | 791 | 1693.0 | 57.0 | 200.144 | **409.3** | 1.33x |
| `bert_small` | Full | SIGMA | 81.25 | 91.41 | 945 | 2711.3 | 61.0 | 299.273 | **264.9** | 1.29x |
| `bert_small` | Full | PriX Step | 91.41 | 91.41 | 1,440 | 2665.7 | 40.4 | 281.894 | **250.5** | 1.15x |
<!-- generated:training_finetune:end -->

## 4. GLUE accuracy and external baselines

`benchmarks/benchmark_glue.py` evaluates PriX presets on GLUE (SST-2, MRPC, MNLI; ViT reports agreement with plaintext, not accuracy) with seeded `head` / `random` / `stratified` sampling, Wilson confidence intervals and exact McNemar tests (`merge_glue_shards.py`); `run_studies.sh glue_full` runs RTE, MRPC, SST-2, and MNLI-m in full for `spline` and `step` at $L = 128$ (set `MODEL_MAX_SAMPLES=bert_base_mnli=1000` to cap MNLI-m), and `run_studies.sh glue_subset1000` drives the 1000-example runs. `--length-bucket N` (32 in `run_glue_full.sh`) runs each shard's batches in token-length order and trims each batch to the next multiple of $N$ tokens; only right padding, which the attention mask already excludes, is dropped, and logits are returned in row order. The batch's sequence length is a public shape, as it is without bucketing. To compare against the official SHAFT, PUMA and SIGMA artifacts in [`baselines/`](../baselines/), evaluate exactly the same examples:

```bash
python benchmarks/benchmark_glue.py --subset-file baselines/subsets/mnli_stratified_n1000_s0.json ...
```

A subset file (`baselines/subsets/<name>.json`, written by `baselines/make_subsets.py`) records the row indices, the split file's sha256 and sha256 digests of the tokenized batch; `benchmark_glue.py` re-tokenizes and refuses to run if the token digest differs, so every system sees the same token ids. Committed subsets include `{sst2,mrpc,mnli}_head_n128`, `*_head_nfull` and `mnli_stratified_n1000_s0`. See `baselines/README.md` for the baselines' threat models and comparability limits (e.g. official SHAFT reveals $x$ to within one period and its TFP mode is not secure against party 0; PUMA is 3-party ABY3 with 18 fractional bits).

### 4.1 12-Layer BERT-base ($L = 128$): Plaintext, PriX, and Official External Artifacts

`bash benchmarks/run_external_bert128.sh` evaluates full 12-layer `BERT-base` ($L = 128$, `textattack/bert-base-uncased-SST-2`) across PriX (`spline`, `spline_prob`, `step`, `step_prob`) and unmodified official external 2PC+dealer artifacts (`SIGMA`, `FuseFSS`, `Curl`, `SHAFT`, `CrypTen`) under matched Linux `tc netem` shaping (`local`, `lan` at 0.2 ms RTT / 10 Gbps per direction, `wan` at 40 ms RTT / 100 Mbps per direction), alongside FP32 plaintext baselines from `benchmarks/benchmark_plaintext_bert128.py` (PyTorch HuggingFace `BertEncoder` and JIT-compiled JAX PriX module on single-party core pinning). PyTorch baselines (`benchmark_external_bert128.py` and `benchmark_prix_vs_crypten.py`) default to CrypTen `TupleProvider` offline trace/fill + cached online replay (pass `--inline` / `--crypten-inline` or `PYTORCH_INLINE=1` for inline `TFP`).

<!-- generated:ext128_cpu:begin -->
| System | Key (GB) | Off. (s) | Rounds | Comm (GB) | LAN (s) | vs. Plain | 12L NMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plaintext (PyTorch FP32) | — | — | — | — | 0.046 | 1.0x | 7e-7 |
| Plaintext (JAX JIT FP32) | — | — | — | — | 0.053 | 1.2x | 2e-6 |
| SplineX | 19.54 | 14.55 | 564 | 0.435 | 6.34 | 139x | 5e-3 |
| SplineX (prob) | 7.51 | 3.50 | 540 | 0.378 | 4.11 | 90x | 6e-3 |
| PriX Step | 14.40 | 5.60 | 1,020 | 0.917 | 4.94 | 108x | 4e-3 |
| PriX Step (prob) | 11.28 | 5.11 | 804 | 0.902 | 4.51 | 99x | 4e-3 |
| SIGMA | 23.29 | 183.3 | 7,056 | 0.825 | 152.4 | 3,336x | 0.038 |
| Curl* | — | — | 1,644 | 3.488 | 253.1 | 5,542x | **7.1e8** |
| SHAFT* | — | — | 1,440 | 5.399 | 253.6 | 5,553x | **2.9e9** |
| CrypTen* | — | — | 2,388 | 4.474 | 256.7 | 5,620x | **2.9e9** |
<!-- generated:ext128_cpu:end -->


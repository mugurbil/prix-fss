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

Section 1 compares all four non-FSS protocol families (`curl`, `shaft`, `poly`, `crypten`) in PriX (2-round Step comparisons: $\Pi^{\mathsf{sum}}_{\mathsf{Cmp}}$ on $\ge 32$-bit widths and $\Pi_{\mathsf{Cmp}}$ on narrow tail gates by default) against their PyTorch CrypTen counterparts (8-round GMW carry-lookahead comparisons). PriX runs each family's `<preset>_prob` variant, whose 1-round interactive `[EGK+20]` `TruncPr` matches PyTorch `curl` and `poly` and replaces the 0-round local CrypTen truncation used by PyTorch `shaft` and `crypten` (the presets themselves use Step-ARS; PriX rejects local truncation unconditionally): `curl` runs official [jimouris/curl](https://github.com/jimouris/curl) (`configs/default.yaml`), `shaft` runs official [andeskyl/SHAFT](https://github.com/andeskyl/SHAFT), `poly` runs PUMA/Nimbus piecewise polynomials via an in-memory shim on `jimouris/curl` (inheriting `default.yaml`'s `egk` `TruncPr`), and `crypten` runs `jimouris/curl`'s shipped `configs/approximations.yaml` (`trunc_method.prod: "crypten"`). PyTorch communicates through `gloo`, PriX through its own peer-to-peer TCP transport. Consistent with standard MPC benchmarking practice, PriX reports online-phase latency (`prix.dealer` replay), while PyTorch runs with inline `TFP` triple generation because `TFP` does not separate an offline phase. Pure equal-round, inline-to-inline compiler isolation against official Curl is separately measured in the external decomposition (`stage_fss_baselines`) via `curl_gmw` (`curl_prob` with `mpc.cmp: "gmw"`).


### 1.1 Communication

- **Comparison and truncation differences.** PriX's non-FSS presets default to `mpc.cmp: "step_auto"` (2-round $\Pi^{\mathsf{sum}}_{\mathsf{Cmp}}$ on $\ge 32$-bit widths and $\Pi_{\mathsf{Cmp}}$ on narrowed $< 32$-bit gates), and the `<preset>_prob` variants compared here use interactive 1-round `[EGK+20]` `TruncPr` everywhere (including `shaft` and `crypten`), whereas the PyTorch baselines use 8-round GMW carry-lookahead comparisons (and 0-round local CrypTen truncation in upstream SHAFT and `approximations.yaml` CrypTen). Equal-round GMW isolation is available via `curl_gmw` (`mpc.cmp: "gmw"`).

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `AMD EPYC 7B13` · python_version: `3.13.18` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `604e7f96c2cf23d3f2551b582bb1b8200fe01693` · timestamp_utc: `2026-12-02T18:44:55Z` · loadavg_1m_at_start: `21.64453125`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · CrypTen approx. | PriX · CrypTen approx. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 690.33 | 211.86 | 694.62 | 527.09 | 1312.50 | 616.28 | 873.99 | 709.44 |
| BertBase (1-Block, seq=16) | 1922.91 | 188.74 | 2229.70 | 373.65 | 2645.57 | 411.89 | 2307.97 | 498.41 |
| GPT2 (1-Block, seq=16) | 2224.71 | 169.75 | 2588.18 | 364.01 | 2947.36 | 393.17 | 2675.62 | 449.91 |
| Llama (1-Block, d=768, seq=16) | 1719.91 | 190.99 | 1855.74 | 372.33 | 2340.28 | 426.05 | 2006.98 | 392.37 |
| ModernBert (1-Block, seq=16) | 1346.67 | 156.38 | 1393.17 | 325.55 | 1709.10 | 370.43 | 1579.93 | 479.69 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | Curl LUTs | SHAFT (Fourier + ODE) | Piecewise poly | CrypTen approx. |
|---|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **3.26x** | **1.32x** | **2.13x** | **1.23x** |
| BertBase (1-Block, seq=16) | **10.19x** | **5.97x** | **6.42x** | **4.63x** |
| GPT2 (1-Block, seq=16) | **13.11x** | **7.11x** | **7.50x** | **5.95x** |
| Llama (1-Block, d=768, seq=16) | **9.01x** | **4.98x** | **5.49x** | **5.12x** |
| ModernBert (1-Block, seq=16) | **8.61x** | **4.28x** | **4.61x** | **3.29x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | Curl LUTs | SHAFT (Fourier + ODE) | Piecewise poly | CrypTen approx. |
|---|---:|---:|---:|---:|
| Private MatMul (128x128) | 23.84 / 4.75 (**5.02x**) | 21.00 / 4.57 (**4.59x**) | 23.62 / 4.84 (**4.88x**) | 21.56 / 4.39 (**4.92x**) |
| Private Mul (128x128) | 6.42 / 3.20 (**2.00x**) | 3.50 / 3.42 (**1.02x**) | 6.47 / 3.22 (**2.01x**) | 2.93 / 3.40 (**0.86x**) |
| Comparison / ReLU (32x64) | 17.91 / 4.54 (**3.94x**) | 17.69 / 4.74 (**3.73x**) | 17.76 / 4.74 (**3.75x**) | 17.45 / 4.68 (**3.73x**) |
| Exp (32x64) | 38.77 / 13.17 (**2.94x**) | 10.48 / 25.50 (**0.41x**) | 54.57 / 16.20 (**3.37x**) | 10.57 / 22.89 (**0.46x**) |
| Reciprocal (32x64) | 29.72 / 8.62 (**3.45x**) | 54.69 / 68.32 (**0.80x**) | 100.32 / 69.15 (**1.45x**) | 78.03 / 72.19 (**1.08x**) |
| InvSqrt (32x64) | 83.68 / 13.85 (**6.04x**) | 42.23 / 68.97 (**0.61x**) | 77.41 / 54.27 (**1.43x**) | 30.60 / 52.01 (**0.59x**) |
| GeLU (32x64) | 18.18 / 7.66 (**2.38x**) | 51.53 / 12.23 (**4.21x**) | 36.74 / 19.03 (**1.93x**) | 63.67 / 96.05 (**0.66x**) |
| SiLU (32x64) | 23.93 / 9.82 (**2.44x**) | 65.64 / 11.11 (**5.91x**) | 46.34 / 18.39 (**2.52x**) | 56.79 / 45.86 (**1.24x**) |
| Softmax (4x32x32) | 211.73 / 47.12 (**4.49x**) | 113.49 / 94.08 (**1.21x**) | 283.37 / 132.69 (**2.14x**) | 216.66 / 117.09 (**1.85x**) |
| LayerNorm (4x32x64) | 36.88 / 12.57 (**2.93x**) | 42.56 / 66.55 (**0.64x**) | 73.97 / 63.34 (**1.17x**) | 38.77 / 62.50 (**0.62x**) |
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
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `spline` | SplineX (single-DCF spline gates + Wave-indexed spline LUTs) | **564** | **0.43 GB** | 19.0 GB | **21.3 s** | 0.0003 |
| `fusefss` | FuseFSS DMPF piecewise-polynomial gates (Ma et al., ICML 2026) | 576 | 0.49 GB | 151.3 GB | 101.5 s | 0.0003 |
| `wave` | 2-round Wave (Grotto DPF + DCF) | 672 | 0.78 GB | 25.5 GB | 31.1 s | 0.0002 |
| `grotto` | Grotto one-DPF prefix-parity spline gates | 636 | 0.72 GB | 22.5 GB | 29.6 s | **0.0001** |
| `sigma` | SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt | 816 | 0.91 GB | 23.8 GB | 30.5 s | 0.0012 |
| `step` | PriX Step (bior one-hot LUTs + exact tails, Step comparisons and Step-ARS, any N) | 1,044 | 0.94 GB | 17.0 GB | 27.9 s | 0.0002 |
| `curl` | Curl wavelet LUTs (one-hot) + Step-ARS truncation | 1,056 | 0.77 GB | **13.0 GB** | 23.1 s | 0.0012 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 3,768 | 2.44 GB | 31.3 GB | 55.7 s | 0.0011 |
| `poly` | PUMA / Nimbus-style piecewise polynomials | 3,516 | 1.08 GB | 22.9 GB | 43.4 s | 0.0016 |
<!-- generated:fss_bert_base:end -->

<!-- generated:fss_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 3% (Tables 2/5 of their paper). Against `sigma`, SplineX (`spline`) needs **31% fewer rounds, 52% less online traffic, 20% smaller keys and 1.4× less CPU time** (block MAE 0.00027 vs. 0.0012).
<!-- generated:fss_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **SplineX** | **FuseFSS** | **Wave** | **Grotto** | **SIGMA** | **PriX Step** | **Curl** | **SHAFT** | **Poly** | **CrypTen** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 1 / 3.1 MB | 2 / 6.3 MB | 2 / 18.9 MB | 3 / 18.9 MB | 6 / 22.1 MB | 7 / 32.4 MB | 6 / 16.0 MB | 6 / 17.2 MB | 11 / 36.5 MB | 127 / 305.5 MB |
| | key 1P (λ=128) / time / MAE | 374 MB / 0.48 s / 5.0e-04 | 7141 MB / 3.39 s / 9.9e-05 | 566 MB / 1.04 s / 4.4e-05 | 528 MB / 0.88 s / 6.2e-05 | 548 MB / 0.82 s / 7.6e-04 | 488 MB / 0.65 s / 1.1e-04 | 189 MB / 0.25 s / 4.4e-04 | 893 MB / 1.35 s / 9.8e-04 | 1013 MB / 1.48 s / 9.1e-04 | 2548 MB / 4.14 s / 6.8e-01 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 20 / 6.4 MB | 20 / 7.9 MB | 24 / 17.4 MB | 22 / 14.3 MB | 28 / 26.8 MB | 32 / 18.0 MB | 36 / 20.5 MB | 100 / 158.5 MB | 118 / 26.1 MB | 133 / 35.6 MB |
| | key 1P (λ=128) / time / MAE | 476 MB / 0.59 s / 7.4e-06 | 4676 MB / 3.23 s / 1.0e-05 | 683 MB / 0.66 s / 7.5e-05 | 652 MB / 0.81 s / 4.0e-06 | 671 MB / 0.94 s / 1.6e-05 | 628 MB / 0.95 s / 6.6e-06 | 624 MB / 0.95 s / 1.3e-03 | 1444 MB / 2.20 s / 3.0e-04 | 625 MB / 1.16 s / 1.7e-04 | 584 MB / 1.10 s / 3.6e-05 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 7 / 3.9 MB | 7 / 3.9 MB | 9 / 4.8 MB | 8 / 3.9 MB | 11 / 3.9 MB | 15 / 4.1 MB | 14 / 4.1 MB | 95 / 4.1 MB | 73 / 4.1 MB | 73 / 4.1 MB |
| | key 1P (λ=128) / time / MAE | 87 MB / 0.09 s / 9.8e-06 | 132 MB / 0.11 s / 2.0e-04 | 166 MB / 0.16 s / 2.4e-05 | 87 MB / 0.09 s / 9.8e-06 | 120 MB / 0.13 s / 5.1e-04 | 65 MB / 0.14 s / 9.3e-06 | 48 MB / 0.11 s / 9.3e-06 | 48 MB / 0.32 s / 1.1e-05 | 48 MB / 0.24 s / 2.0e-04 | 48 MB / 0.26 s / 2.0e-04 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 564 / 0.435 GB | 576 / 0.491 GB | 672 / 0.776 GB | 636 / 0.719 GB | 816 / 0.909 GB | 1,044 / 0.936 GB | 1,056 / 0.768 GB | 3,768 / 2.440 GB | 3,516 / 1.082 GB | 5,088 / 4.425 GB |
| | key 1P (λ=128) / time / block MAE | 18.97 GB / 21.3 s / 0.0003 | 151.26 GB / 101.5 s / 0.0003 | 25.49 GB / 31.1 s / 0.0002 | 22.53 GB / 29.6 s / 0.0001 | 23.79 GB / 30.5 s / 0.0012 | 17.01 GB / 27.9 s / 0.0002 | 12.99 GB / 23.1 s / 0.0012 | 31.27 GB / 55.7 s / 0.0011 | 22.88 GB / 43.4 s / 0.0016 | 40.81 GB / 75.9 s / 0.0014 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 1,128 / 1.160 GB | 1,152 / 1.310 GB | 1,296 / 2.019 GB | 1,272 / 1.916 GB | 1,632 / 2.423 GB | 2,088 / 2.493 GB | 2,112 / 2.046 GB | 7,536 / 6.503 GB | 7,032 / 2.881 GB | 10,176 / 11.795 GB |
| | key 1P (λ=128) / time / block MAE | 50.59 GB / 57.9 s / 0.0003 | 401.04 GB / 282.6 s / 0.0002 | 65.33 GB / 82.1 s / 0.0002 | 60.08 GB / 81.5 s / 0.0001 | 61.32 GB / 81.3 s / 0.0014 | 43.97 GB / 73.2 s / 0.0002 | 33.51 GB / 59.7 s / 0.0012 | 82.27 GB / 141.3 s / 0.0011 | 59.89 GB / 107.7 s / 0.0017 | 107.71 GB / 180.5 s / 0.0017 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 540 / 0.184 GB | 552 / 0.206 GB | 648 / 0.306 GB | 612 / 0.291 GB | 792 / 0.330 GB | 1,020 / 0.383 GB | 1,044 / 0.288 GB | 3,768 / 0.735 GB | 3,504 / 0.424 GB | 5,076 / 2.052 GB |
| | key 1P (λ=128) / time / block MAE | 7.28 GB / 10.2 s / 0.0003 | 55.17 GB / 30.7 s / 0.0002 | 9.66 GB / 13.8 s / 0.0007 | 8.33 GB / 13.4 s / 0.0001 | 8.87 GB / 13.3 s / 0.0013 | 6.02 GB / 12.9 s / 0.0002 | 3.95 GB / 9.8 s / 0.0076 | 11.21 GB / 27.2 s / 0.0012 | 8.91 GB / 23.3 s / 0.0008 | 18.05 GB / 36.7 s / 0.0002 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 564 / 0.416 GB | 576 / 0.463 GB | 672 / 0.692 GB | 636 / 0.653 GB | 816 / 0.768 GB | 1,044 / 0.849 GB | 1,056 / 0.681 GB | 3,768 / 2.440 GB | 3,516 / 0.966 GB | 5,088 / 4.252 GB |
| | key 1P (λ=128) / time / block MAE | 16.97 GB / 18.8 s / 0.0003 | 125.18 GB / 74.1 s / 0.0002 | 22.53 GB / 28.0 s / 0.0005 | 19.77 GB / 25.9 s / 0.0001 | 20.90 GB / 26.3 s / 0.0012 | 14.99 GB / 26.2 s / 0.0002 | 11.16 GB / 20.5 s / 0.0055 | 31.27 GB / 55.0 s / 0.0011 | 21.04 GB / 41.1 s / 0.0008 | 39.22 GB / 71.8 s / 0.0003 |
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
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| SplineX | 47 | 36 | 1.58 | 0.72 | 0.75 | 4.44 | 0.00027 |
| FuseFSS | 48 | 41 | 12.60 | 1.67 | 1.62 | 5.75 | 0.00027 |
| Wave | 56 | 65 | 2.12 | 1.15 | 1.15 | 7.29 | 0.00017 |
| Grotto | 53 | 60 | 1.88 | 1.18 | 1.21 | 6.95 | 8.6e-05 |
| SIGMA | 68 | 76 | 1.98 | 1.25 | 1.30 | 8.57 | 0.0012 |
| PriX Step | 87 | 78 | 1.42 | 0.95 | 0.94 | 8.72 | 0.00019 |
| Curl | 88 | 64 | 1.08 | 0.74 | 0.74 | 7.52 | 0.0012 |
| SHAFT | 314 | 203 | 2.61 | 2.01 | 2.05 | 24.37 | 0.0011 |
| Poly | 293 | 90 | 1.91 | 1.63 | 1.61 | 14.56 | 0.0015 |
| CrypTen | 424 | 369 | 3.40 | 2.23 | 2.30 | 39.79 | 0.0014 |
<!-- generated:fss_net:end -->

### 2.7 Modern architectures

`benchmark_fss_modes.py --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full` runs one block of each model from `prix/models/modern.py` (registered in `benchmarks/model_registry.py`; released dimensions, random weights, $L = 128$; ViT $L = 197$) and, for SmolLM2, all 30 layers end to end. Cells: seconds per block (local, 24 vCPUs) / block MAE against float64.

<!-- generated:fss_modern:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`prix/models/hf.py` and `benchmarks/model_registry.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude.

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | SplineX | FuseFSS | Wave | Grotto | SIGMA | PriX Step | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.0004 | 0.00056 | 0.0016 | 0.00014 | 0.0041 | 0.0005 | **0.17** | **0.21** | **0.23** | **0.23** |
| SmolLM2 135M | 747 | 0.0017 | 0.0037 | 0.0043 | 0.0005 | 0.0087 | 0.0016 | 0.083 | 0.041 | 0.034 | 0.0037 |
| Gemma 3 270M | 42175 | 0.032 | 0.21 | 0.053 | 0.016 | 0.11 | 0.024 | **12** | 1.1 | **3.6** | **5e+04** |
| Gemma 2 2B | 834 | 0.0059 | 0.019 | 0.0044 | 0.0024 | **0.34** | 0.0031 | **0.74** | **0.24** | **0.39** | **0.39** |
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
| `bert_base` | SplineX | LAN (10G) | 14.23 | 4,217.4 | (16, 4) | **5,003.5** | 1.19x | 1.05x | 188.9 (2%) |
| `smollm2_135m` | SplineX | LAN (10G) | 9.67 | 6,207.0 | (16, 2) | **7,366.8** | 1.19x | 1.07x | 229.8 (2%) |
| `bert_base` | SplineX | WAN (100M) | 43.85 | 1,368.2 | (16, 4) | **2,501.0** | 1.83x | 1.44x | 94.4 (94%) |
| `smollm2_135m` | SplineX | WAN (100M) | 35.45 | 1,692.5 | (16, 4) | **3,088.6** | 1.82x | 1.38x | 96.4 (96%) |
| `bert_base` | PriX Step | LAN (10G) | 19.81 | 3,029.5 | (16, 2) | **3,989.0** | 1.32x | 1.04x | 324.2 (3%) |
| `smollm2_135m` | PriX Step | LAN (10G) | 15.84 | 3,787.7 | (16, 1) | **5,117.0** | 1.35x | 1.00x | 265.5 (3%) |
| `bert_base` | PriX Step | WAN (100M) | 77.30 | 776.2 | (16, 4) | **1,149.1** | 1.48x | 1.20x | 93.4 (93%) |
| `smollm2_135m` | PriX Step | WAN (100M) | 58.71 | 1,022.0 | (16, 4) | **1,676.4** | 1.64x | 1.20x | 87.0 (87%) |
<!-- generated:throughput_prefill:end -->

#### KV-cached autoregressive decode throughput (`tokens/min`)
<!-- generated:throughput_decode:begin -->
| Model | Preset | Link | B=1 s/tok | B=1 decode tok/min | Peak (B, M) | Peak decode tok/min | Prefill tok/min | Batch speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `smollm2_block` | SplineX | LAN (10G) | 0.450 | 133.3 | (16, 1) | **1,378.5** | 7,694.7 | 10.34x |
| `gpt2_block` | SplineX | LAN (10G) | 0.549 | 109.2 | (16, 1) | **1,151.4** | 4,511.4 | 10.54x |
| `smollm2_block` | SplineX | WAN (100M) | 2.389 | 25.1 | (16, 2) | **225.7** | 2,479.4 | 8.99x |
| `gpt2_block` | SplineX | WAN (100M) | 2.475 | 24.2 | (16, 1) | **197.7** | 1,408.0 | 8.16x |
| `smollm2_block` | PriX Step | LAN (10G) | 0.532 | 112.7 | (16, 1) | **975.5** | 5,181.0 | 8.66x |
| `gpt2_block` | PriX Step | LAN (10G) | 0.632 | 94.9 | (16, 1) | **766.1** | 3,029.9 | 8.07x |
| `smollm2_block` | PriX Step | WAN (100M) | 3.336 | 18.0 | (16, 2) | **185.9** | 1,548.4 | 10.34x |
| `gpt2_block` | PriX Step | WAN (100M) | 3.448 | 17.4 | (16, 2) | **160.3** | 955.3 | 9.21x |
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
| `bert_small` | LoRA | SplineX | 92.97 | 92.97 | 964 | 1803.0 | 65.7 | 220.367 | **384.6** | 1.38x |
| `bert_small` | LoRA | SIGMA | 92.97 | 92.97 | 1,118 | 2821.3 | 72.3 | 323.942 | **252.1** | 1.33x |
| `bert_small` | LoRA | PriX Step | 92.97 | 92.97 | 1,742 | 2780.6 | 45.1 | 319.593 | **232.6** | 1.21x |
| `bert_small` | Full | SplineX | 91.41 | 91.41 | 791 | 1693.0 | 56.7 | 201.639 | **405.1** | 1.33x |
| `bert_small` | Full | SIGMA | 81.25 | 91.41 | 945 | 2711.3 | 62.9 | 308.704 | **262.6** | 1.32x |
| `bert_small` | Full | PriX Step | 91.41 | 91.41 | 1,460 | 2662.1 | 42.3 | 300.753 | **245.1** | 1.20x |
<!-- generated:training_finetune:end -->

## 4. GLUE accuracy and external baselines

`benchmarks/benchmark_glue.py` evaluates PriX presets on GLUE (SST-2, MRPC, MNLI; ViT reports agreement with plaintext, not accuracy) with seeded `head` / `random` / `stratified` sampling, Wilson confidence intervals and exact McNemar tests (`merge_glue_shards.py`); `run_studies.sh glue_full` runs RTE, MRPC, SST-2, and MNLI-m in full for `spline` and `step` at $L = 128$ (set `MODEL_MAX_SAMPLES=bert_base_mnli=1000` to cap MNLI-m), and `run_studies.sh glue_subset1000` drives the 1000-example runs. `--length-bucket N` (32 in `run_glue_full.sh`) runs each shard's batches in token-length order and trims each batch to the next multiple of $N$ tokens; only right padding, which the attention mask already excludes, is dropped, and logits are returned in row order. The batch's sequence length is a public shape, as it is without bucketing. To compare against the official SHAFT, PUMA and SIGMA artifacts in [`baselines/`](../baselines/), evaluate exactly the same examples:

```bash
python benchmarks/benchmark_glue.py --subset-file baselines/subsets/mnli_stratified_n1000_s0.json ...
```

A subset file (`baselines/subsets/<name>.json`, written by `baselines/make_subsets.py`) records the row indices, the split file's sha256 and sha256 digests of the tokenized batch; `benchmark_glue.py` re-tokenizes and refuses to run if the token digest differs, so every system sees the same token ids. Committed subsets include `{sst2,mrpc,mnli}_head_n128`, `*_head_nfull` and `mnli_stratified_n1000_s0`. See `baselines/README.md` for the baselines' threat models and comparability limits (e.g. official SHAFT reveals $x$ to within one period and its TFP mode is not secure against party 0; PUMA is 3-party ABY3 with 18 fractional bits).


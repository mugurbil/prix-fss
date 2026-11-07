# PriX Benchmarks

Every table on this page is generated from `benchmarks/results/*.json` by `python benchmarks/make_tables.py`; the same files feed the paper. [`docs/provenance.md`](provenance.md) lists which script and commit produced each one.

> [!CAUTION]
> **All numbers currently on this page are pre-audit (legacy).** They were produced before the 2027 audit, with the simulated dealer, the non-cryptographic SplitMix64 FSS PRG, the old LAN profile (0.5 ms one-way, 1 Gbit/s), single-shot or few-repeat timings, and the old presets (e.g. bin-mean Haar tables and a bounded `inv_sqrt` in `sigma`, PriX splines in `curl`, range extension in `wave`, local truncation in `poly` and in every `.div(int)`). Their rounds, bytes, key sizes, errors and times do **not** describe the current code. They must be regenerated with the new runners, **`bash benchmarks/run_studies.sh <stage>`** (`SMOKE=1` for a quick check; stages `fss_main`, `ablation`, `glue_full`, `glue_subset1000`, `prg`, `training_mnist`, `trunc_failure`, `real_weights`, `network`, `multihost`, `tables`), followed by `python benchmarks/make_tables.py`, whose provenance guard refuses these legacy results unless `--allow-insecure-prg --allow-legacy` is given (drafts only). The CrypTen comparison (§1), accuracy ranges, ring sweep and dealer costs have their own scripts (`benchmark_prix_vs_crypten.py`, `accuracy_sweep.py`, `ring_sweep.py`, `benchmark_dealer.py`). Descriptions of the new methodology below refer to the regenerated results.

Legacy refresh path for §1 on a CPU host: `CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_night.sh`; GPU numbers come from the two Colab notebooks ([05](../examples/05_prix_vs_crypten_gpu.ipynb), [06](../examples/06_fss_modes_gpu.ipynb)).

### How results are produced now

- **Simulated dealer, explicitly.** Cost benchmarks opt in to the simulated dealer (`benchmarks/provenance.py: use_simulated_dealer()`, which sets `mpc.provider: TFP`, `mpc.simulated_dealer: True` and `PRIX_SIMULATED_DEALER=1`). Its online rounds, bytes and computation equal a real dealer's (a test checks this for TFP, TTP and offline-dealer bundles); preprocessing (key) sizes are reported separately, and `key_transfer_s*` gives the time a real dealer would need to ship them (not included in `time_s`). A real dealer also adds a one-time opening of $W - b$ per static weight (a setup cost, e.g. 8 KB for a 64×16 embedding). **These are cost measurements, not secure executions.**
- **Provenance per variant.** Every variant result stores `_env` ([provenance](provenance.md)): git version, resolved config hash, the PRG that actually ran, `simulated_dealer`, `prix.security_profile()`, `prix.launcher.runtime_env()` and the host (CPU model, load).
- **PRG.** `run_studies.sh` passes `--fss-prg auto --prng aes128` and `run_network.sh` `--fss-prg auto --prng auto` (`auto` = AES-128 with AES-NI on CPU, ChaCha12 elsewhere); every table must state its PRG, and `make_tables.py` refuses results whose effective PRG is not cryptographic unless `--allow-insecure-prg`.
- **Timing.** Default 10 repeats after warm-up, medians with IQR / p10–p90; `check_load` aborts if the 1-minute load average exceeds `--max-load` (default 2); full `run_studies.sh` runs pin cores (`PRIX_PIN_CORES=1`). Totals computed from one block are labelled `*_extrapolated`; `<model>_full` variants measure every layer.
- **Rounds and bytes** follow the [counter definitions](transports.md#communication-counters): synchronous wait points, and bytes per destination at their true dtype size.

> [!NOTE]
> **How to read these (legacy) numbers.** All parties run as processes on **one host**; there is no network emulation, so latencies measure computation plus loopback communication, **including inline generation of correlated randomness by the simulated dealer** (both frameworks, both use `TFP`; run `benchmark_fss_modes.py --online-only` for online-phase-only timings, see `prix.preprocessing`). Each primitive is the median of 5 timed runs after 2 warm-ups, each Transformer block the median of 5 runs after 1 warm-up. The CPU host is a shared cloud VM with an ambient load of 8–12; absolute latencies vary by 10–30 % between sessions, so compare numbers within one session (one results file) and treat differences below ~15 % as noise. Rounds, bytes, key sizes and errors are deterministic.

## 1. PriX (JAX) vs. CrypTen (PyTorch)

The PyTorch baseline is [jimouris/curl](https://github.com/jimouris/curl) (the CrypTen fork that is the reference implementation of Curl and Fission) augmented with the [SHAFT](https://github.com/andeskyl/SHAFT) reference functions (the SHAFT shim is faithful to upstream, including its trigonometric-triple mask $t \in [0, P)$: opening $x - t$ reveals $x$ to within one period $P$, and under TFP rank 0 learns $x$ exactly; a secure mask has the same online cost, so the timings stand, and PriX's own `shaft` mode draws $t$ over the whole ring); the `poly` functions (PUMA has no CrypTen version) are ports of PriX's algorithms. Both frameworks run the same five modes with identical configuration; CrypTen communicates through `gloo`, PriX through its own peer-to-peer TCP transport.

<p align="center"><img src="figures/llm_latency.png" alt="GPT-2 block latency, CrypTen vs PriX, CPU and GPU, five modes" width="95%"/></p>
<p align="center"><img src="figures/llm_speedup.png" alt="PriX speedup over CrypTen on five Transformer blocks" width="95%"/></p>
<p align="center"><img src="figures/primitive_speedup.png" alt="PriX speedup over CrypTen on ten primitives" width="95%"/></p>

### 1.1 Communication

- **Communication is similar but not identical.** In `crypten` mode, rounds agree within one and bytes within 5 %. Two PriX protocol changes explain most other differences: its comparisons open the shared operand of each carry-lookahead AND once instead of twice (a TODO in CrypTen), and in `shaft` mode it batches GeLU/SiLU's two comparisons into one.

### 1.2 CPU

<!-- generated:cpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · python_version: `3.13.15` · jax_version: `0.12.0` · torch_version: `2.14.1+cpu` · prix_commit: `c30460f26eaf1371cedc34fe31f854417f666420` · timestamp_utc: `2026-11-02T05:51:40Z` · loadavg_1m_at_start: `5.3740234375`
<!-- generated:cpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:cpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 2511.52 | 639.70 | 1357.65 | 988.59 | 1191.78 | 444.74 | 850.71 | 491.10 | 285.45 | 142.71 |
| BertBase (1-Block, seq=16) | 6937.52 | 1570.32 | 3719.26 | 994.66 | 3650.65 | 691.05 | 3106.70 | 642.61 | 2604.27 | 467.00 |
| GPT2 (1-Block, seq=16) | 9239.78 | 1422.28 | 4790.46 | 959.56 | 4824.38 | 640.42 | 4375.48 | 642.95 | 3930.27 | 405.89 |
| Llama (1-Block, d=768, seq=16) | 5066.34 | 1463.42 | 2910.43 | 932.16 | 2910.48 | 641.12 | 2545.27 | 635.72 | 2238.07 | 461.18 |
| ModernBert (1-Block, seq=16) | 4134.13 | 1210.91 | 2222.81 | 774.90 | 2151.48 | 488.40 | 1933.20 | 512.73 | 1576.81 | 324.89 |
<!-- generated:cpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:cpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **3.93x** | **1.37x** | **2.68x** | **1.73x** | **2.00x** |
| BertBase (1-Block, seq=16) | **4.42x** | **3.74x** | **5.28x** | **4.83x** | **5.58x** |
| GPT2 (1-Block, seq=16) | **6.50x** | **4.99x** | **7.53x** | **6.81x** | **9.68x** |
| Llama (1-Block, d=768, seq=16) | **3.46x** | **3.12x** | **4.54x** | **4.00x** | **4.85x** |
| ModernBert (1-Block, seq=16) | **3.41x** | **2.87x** | **4.41x** | **3.77x** | **4.85x** |
<!-- generated:cpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:cpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 44.59 / 7.68 (**5.81x**) | 27.79 / 8.99 (**3.09x**) | 27.54 / 6.48 (**4.25x**) | 27.89 / 8.04 (**3.47x**) | 24.03 / 6.90 (**3.49x**) |
| Private Mul (128x128) | 9.54 / 3.09 (**3.08x**) | 7.98 / 5.37 (**1.49x**) | 8.20 / 2.69 (**3.05x**) | 7.99 / 5.26 (**1.52x**) | 4.20 / 2.78 (**1.51x**) |
| Comparison / ReLU (32x64) | 50.36 / 10.19 (**4.94x**) | 20.36 / 11.57 (**1.76x**) | 22.16 / 9.94 (**2.23x**) | 21.28 / 10.93 (**1.95x**) | 20.08 / 10.23 (**1.96x**) |
| Exp (32x64) | 32.55 / 11.86 (**2.74x**) | 58.87 / 26.85 (**2.19x**) | 17.09 / 12.33 (**1.39x**) | 48.39 / 24.92 (**1.94x**) | 5.19 / 1.60 (**3.24x**) |
| Reciprocal (32x64) | 250.20 / 63.45 (**3.94x**) | 92.49 / 107.99 (**0.86x**) | 96.27 / 47.69 (**2.02x**) | 52.94 / 17.41 (**3.04x**) | 12.19 / 1.42 (**8.60x**) |
| InvSqrt (32x64) | 109.22 / 29.21 (**3.74x**) | 59.39 / 78.59 (**0.76x**) | 67.70 / 29.66 (**2.28x**) | 121.57 / 34.59 (**3.51x**) | 11.85 / 1.51 (**7.85x**) |
| GeLU (32x64) | 200.11 / 58.32 (**3.43x**) | 49.64 / 29.23 (**1.70x**) | 68.75 / 21.37 (**3.22x**) | 26.43 / 11.42 (**2.31x**) | 5.27 / 1.51 (**3.50x**) |
| SiLU (32x64) | 174.01 / 40.84 (**4.26x**) | 47.49 / 29.68 (**1.60x**) | 81.81 / 21.94 (**3.73x**) | 20.65 / 11.34 (**1.82x**) | 5.31 / 1.44 (**3.69x**) |
| Softmax (4x32x32) | 655.89 / 172.11 (**3.81x**) | 336.52 / 232.15 (**1.45x**) | 211.34 / 87.43 (**2.42x**) | 276.10 / 154.11 (**1.79x**) | 11.84 / 2.21 (**5.36x**) |
| LayerNorm (4x32x64) | 125.82 / 34.76 (**3.62x**) | 71.99 / 84.87 (**0.85x**) | 73.82 / 31.58 (**2.34x**) | 53.44 / 26.96 (**1.98x**) | 11.14 / 3.14 (**3.55x**) |
<!-- generated:cpu_ops:end -->

### 1.3 GPU (NVIDIA Tesla T4, Google Colab)

<!-- generated:gpu_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.00GHz` · gpu_model: `Tesla T4` · python_version: `3.13.16` · jax_version: `0.11.1` · torch_version: `2.11.0+cu130` · prix_commit: `764c49b19eda6429ec1674f4854d4a0c38cebabd` · timestamp_utc: `2026-10-29T03:02:44Z` · loadavg_1m_at_start: `2.43896484375`
<!-- generated:gpu_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:gpu_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1899.40 | 971.55 | 2307.39 | 912.52 | 1871.91 | 594.68 | 1942.06 | 690.05 | 395.88 | 176.50 |
| BertBase (1-Block, seq=16) | 1686.26 | 850.64 | 1881.81 | 821.12 | 1667.09 | 673.83 | 1703.06 | 637.35 | 903.45 | 384.54 |
| GPT2 (1-Block, seq=16) | 1628.36 | 844.05 | 1858.70 | 856.25 | 1614.92 | 666.01 | 1658.70 | 661.63 | 847.13 | 356.98 |
| Llama (1-Block, d=768, seq=16) | 1596.43 | 820.51 | 1863.23 | 847.56 | 1682.68 | 680.40 | 1694.36 | 694.05 | 995.86 | 450.14 |
| ModernBert (1-Block, seq=16) | 1428.32 | 752.48 | 1649.84 | 682.79 | 1431.70 | 485.37 | 1483.83 | 581.73 | 714.26 | 315.62 |
<!-- generated:gpu_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:gpu_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.96x** | **2.53x** | **3.15x** | **2.81x** | **2.24x** |
| BertBase (1-Block, seq=16) | **1.98x** | **2.29x** | **2.47x** | **2.67x** | **2.35x** |
| GPT2 (1-Block, seq=16) | **1.93x** | **2.17x** | **2.42x** | **2.51x** | **2.37x** |
| Llama (1-Block, d=768, seq=16) | **1.95x** | **2.20x** | **2.47x** | **2.44x** | **2.21x** |
| ModernBert (1-Block, seq=16) | **1.90x** | **2.42x** | **2.95x** | **2.55x** | **2.26x** |
<!-- generated:gpu_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:gpu_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 12.70 / 4.51 (**2.81x**) | 16.59 / 4.34 (**3.82x**) | 16.34 / 3.64 (**4.49x**) | 16.91 / 8.02 (**2.11x**) | 11.55 / 3.47 (**3.33x**) |
| Private Mul (128x128) | 4.46 / 3.41 (**1.31x**) | 8.80 / 3.58 (**2.46x**) | 9.42 / 3.36 (**2.80x**) | 8.82 / 6.32 (**1.40x**) | 3.73 / 3.44 (**1.08x**) |
| Comparison / ReLU (32x64) | 48.08 / 15.93 (**3.02x**) | 45.20 / 16.46 (**2.75x**) | 44.84 / 15.98 (**2.81x**) | 48.06 / 15.89 (**3.03x**) | 43.77 / 16.15 (**2.71x**) |
| Exp (32x64) | 27.82 / 19.93 (**1.40x**) | 122.14 / 33.32 (**3.67x**) | 29.72 / 19.96 (**1.49x**) | 63.02 / 29.87 (**2.11x**) | 8.05 / 1.93 (**4.18x**) |
| Reciprocal (32x64) | 134.57 / 76.32 (**1.76x**) | 177.60 / 73.95 (**2.40x**) | 190.07 / 72.26 (**2.63x**) | 62.40 / 13.82 (**4.51x**) | 19.66 / 1.87 (**10.51x**) |
| InvSqrt (32x64) | 85.35 / 46.16 (**1.85x**) | 117.67 / 49.62 (**2.37x**) | 117.47 / 44.12 (**2.66x**) | 140.05 / 12.98 (**10.79x**) | 17.88 / 2.00 (**8.94x**) |
| GeLU (32x64) | 143.62 / 91.95 (**1.56x**) | 84.71 / 38.55 (**2.20x**) | 110.06 / 30.22 (**3.64x**) | 24.14 / 14.27 (**1.69x**) | 8.08 / 3.90 (**2.07x**) |
| SiLU (32x64) | 129.43 / 59.88 (**2.16x**) | 80.50 / 35.09 (**2.29x**) | 111.86 / 52.08 (**2.15x**) | 23.72 / 14.75 (**1.61x**) | 8.26 / 3.51 (**2.36x**) |
| Softmax (4x32x32) | 542.21 / 260.06 (**2.08x**) | 638.40 / 276.66 (**2.31x**) | 359.70 / 119.19 (**3.02x**) | 516.79 / 237.45 (**2.18x**) | 8.52 / 3.32 (**2.57x**) |
| LayerNorm (4x32x64) | 98.19 / 56.48 (**1.74x**) | 137.32 / 52.14 (**2.63x**) | 144.45 / 54.53 (**2.65x**) | 158.67 / 27.79 (**5.71x**) | 9.48 / 2.93 (**3.24x**) |
<!-- generated:gpu_ops:end -->

### 1.4 GPU (NVIDIA A100-SXM4-40GB, Google Colab)

<!-- generated:a100_env:begin -->
cpu_model: `Intel(R) Xeon(R) CPU @ 2.20GHz` · gpu_model: `NVIDIA A100-SXM4-40GB` · python_version: `3.13.16` · jax_version: `0.11.1` · torch_version: `2.11.0+cu130` · prix_commit: `764c49b19eda6429ec1674f4854d4a0c38cebabd` · timestamp_utc: `2026-10-29T03:32:20Z` · loadavg_1m_at_start: `2.03369140625`
<!-- generated:a100_env:end -->

#### Transformer blocks: latency (ms)
<!-- generated:a100_llm_latency:begin -->
| Model | CrypTen · CrypTen approx. | PriX · CrypTen approx. | CrypTen · Piecewise poly | PriX · Piecewise poly | CrypTen · SHAFT (Fourier + ODE) | PriX · SHAFT (Fourier + ODE) | CrypTen · Curl LUTs | PriX · Curl LUTs | CrypTen · Fission | PriX · Fission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | 1224.18 | 688.91 | 1464.00 | 626.25 | 1228.93 | 428.94 | 1220.24 | 469.22 | 263.21 | 115.66 |
| BertBase (1-Block, seq=16) | 685.57 | 564.50 | 809.30 | 537.21 | 691.33 | 462.38 | 671.50 | 393.53 | 200.08 | 225.94 |
| GPT2 (1-Block, seq=16) | 664.15 | 542.69 | 786.62 | 564.31 | 669.18 | 443.91 | 641.24 | 373.79 | 176.63 | 210.04 |
| Llama (1-Block, d=768, seq=16) | 694.10 | 527.83 | 864.29 | 547.53 | 746.26 | 431.16 | 720.14 | 436.17 | 305.83 | 266.43 |
| ModernBert (1-Block, seq=16) | 652.10 | 461.56 | 779.23 | 454.69 | 668.02 | 318.31 | 656.76 | 343.90 | 177.17 | 179.33 |
<!-- generated:a100_llm_latency:end -->

#### Transformer blocks: PriX speedup over CrypTen
<!-- generated:a100_llm_speedup:begin -->
| Model | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| BertTiny (2-Block, seq=16) | **1.78x** | **2.34x** | **2.87x** | **2.60x** | **2.28x** |
| BertBase (1-Block, seq=16) | **1.21x** | **1.51x** | **1.50x** | **1.71x** | **0.89x** |
| GPT2 (1-Block, seq=16) | **1.22x** | **1.39x** | **1.51x** | **1.72x** | **0.84x** |
| Llama (1-Block, d=768, seq=16) | **1.31x** | **1.58x** | **1.73x** | **1.65x** | **1.15x** |
| ModernBert (1-Block, seq=16) | **1.41x** | **1.71x** | **2.10x** | **1.91x** | **0.99x** |
<!-- generated:a100_llm_speedup:end -->

#### Primitives and nonlinearities (ms, CrypTen / PriX)
<!-- generated:a100_ops:begin -->
| Benchmark | CrypTen approx. | Piecewise poly | SHAFT (Fourier + ODE) | Curl LUTs | Fission |
|---|---:|---:|---:|---:|---:|
| Private MatMul (128x128) | 7.50 / 2.99 (**2.51x**) | 10.86 / 2.52 (**4.31x**) | 11.25 / 2.82 (**3.99x**) | 11.25 / 5.10 (**2.21x**) | 7.40 / 2.59 (**2.85x**) |
| Private Mul (128x128) | 2.77 / 2.81 (**0.99x**) | 6.00 / 2.48 (**2.42x**) | 6.02 / 2.68 (**2.25x**) | 6.17 / 4.91 (**1.26x**) | 2.76 / 2.71 (**1.02x**) |
| Comparison / ReLU (32x64) | 25.75 / 12.34 (**2.09x**) | 25.68 / 12.62 (**2.04x**) | 26.35 / 12.48 (**2.11x**) | 26.59 / 12.10 (**2.20x**) | 25.62 / 12.10 (**2.12x**) |
| Exp (32x64) | 18.56 / 15.06 (**1.23x**) | 78.22 / 22.77 (**3.44x**) | 17.59 / 15.25 (**1.15x**) | 41.29 / 21.75 (**1.90x**) | 5.79 / 1.53 (**3.77x**) |
| Reciprocal (32x64) | 84.15 / 55.70 (**1.51x**) | 116.32 / 55.91 (**2.08x**) | 121.73 / 54.75 (**2.22x**) | 33.95 / 10.04 (**3.38x**) | 10.98 / 1.49 (**7.35x**) |
| InvSqrt (32x64) | 53.68 / 31.89 (**1.68x**) | 78.38 / 32.08 (**2.44x**) | 79.07 / 32.06 (**2.47x**) | 75.31 / 10.16 (**7.41x**) | 10.45 / 1.68 (**6.21x**) |
| GeLU (32x64) | 94.30 / 63.25 (**1.49x**) | 49.37 / 26.50 (**1.86x**) | 67.82 / 21.66 (**3.13x**) | 16.07 / 10.18 (**1.58x**) | 4.75 / 1.88 (**2.53x**) |
| SiLU (32x64) | 82.17 / 41.39 (**1.99x**) | 49.44 / 25.71 (**1.92x**) | 69.63 / 20.92 (**3.33x**) | 16.00 / 9.93 (**1.61x**) | 4.61 / 1.70 (**2.71x**) |
| Softmax (4x32x32) | 343.84 / 191.36 (**1.80x**) | 414.54 / 194.94 (**2.13x**) | 243.42 / 82.61 (**2.95x**) | 333.74 / 155.17 (**2.15x**) | 4.70 / 1.42 (**3.31x**) |
| LayerNorm (4x32x64) | 62.24 / 37.16 (**1.68x**) | 92.71 / 37.01 (**2.51x**) | 94.96 / 37.39 (**2.54x**) | 88.65 / 19.32 (**4.59x**) | 6.10 / 2.19 (**2.79x**) |
<!-- generated:a100_ops:end -->

## 2. FSS and wavelet modes: default, Wave, SIGMA, Curl, SHAFT

Two parties, CPU, $f=16$, `BERT-base` shapes ($L=128$). Online bytes and preprocessing key bytes are **per party**; key bytes count seed correction words at $\lambda=128$ (16 B per DPF level, as SIGMA/Orca do) so they are comparable with SIGMA's Table 2, which PriX's `sigma` mode reproduces within 3–4 % for GeLU/SiLU/`inv_sqrt` (11 % for the reciprocal's online bytes). `sigma_ext` is SIGMA with the default preset's range-extended `inv_sqrt`, so that the block-error gap between `sigma` and `default` can be attributed to LayerNorm input range rather than protocol. Script: `benchmarks/benchmark_fss_modes.py`.

> [!WARNING]
> Latencies use a **simulated dealer** (`provider=TFP`, explicitly opted in by the benchmark drivers; PriX refuses it otherwise): both parties expand the same PRG seeds, so FSS correction words, Beaver tuples and masks are derived locally and **no key material is transmitted**. Key *generation* runs inline and **is included** in the times (key *transfer* is not); `--online-only` times only the online phase (record & replay, `prix.preprocessing`). This is the convention of CrypTen's `TrustedFirstParty`; it is **not a secure deployment**, and SIGMA's published *GPU* latencies include host→device key transfer; do not compare device-local PriX timings against them. The key column is what a real dealer would have to send (`prix.provider.get_preproc_stats()`), and it exceeds the online traffic by 8–14× for every FSS scheme.

### 2.1 `BERT-base`, per party
<!-- generated:fss_bert_base:begin -->
| `mode` | Nonlinearities | Rounds | Online | Key (λ=128) | CPU time | Block MAE |
|---|---|---:|---:|---:|---:|---:|
| `default` | first-order spline FSS tables + SIGMA Truncate-Reduce + `[EGK+20]` | 1,044 | 0.95 GB | 20.5 GB | 59.3 s | **0.0002** |
| `fss` | PriX FSS (3-round symmetric wave/spline LUTs + single-key comparisons) | 744 | 0.87 GB | 12.2 GB | 54.1 s | 0.0002 |
| `wave` | 2-round Wave (Grotto DPF + DCF) | **732** | 0.76 GB | 10.5 GB | 40.3 s | 0.0028 |
| `sigma` | SIGMA 0th-order Haar FSS LUTs + float_lut inv_sqrt | 900 | 0.95 GB | 24.8 GB | 73.3 s | 0.0014 |
| `fusefss` | FuseFSS 2-round spline gates (Ma et al., ICML 2026) | 768 | **0.53 GB** | 21.7 GB | 51.1 s | 0.0008 |
| `curl` | Curl wavelet LUTs (one-hot) + `[EGK+20]` | 864 | 0.79 GB | **8.7 GB** | **28.3 s** | 0.0192 |
| `shaft` | SHAFT Fourier activations + ODE Softmax | 2,532 | 2.44 GB | 18.8 GB | 95.5 s | 0.0011 |
<!-- generated:fss_bert_base:end -->

<!-- generated:default_claim:begin -->
- **vs. SIGMA**: PriX's `sigma` mode reproduces SIGMA's communication and key sizes within 3% (Tables 2/5 of their paper). Against SIGMA with the default preset's range-extended LayerNorm (`sigma_ext`, equal robustness), the `default` preset needs **16% more rounds, 0% more online traffic, 17% smaller keys and 1.2× less CPU time** (block MAE 0.00021 vs. 0.0014; SIGMA's published configuration gives 0.0014 on random weights and fails on real checkpoints, §2.8). SIGMA's C++/CUDA build remains faster per PRG call (AES-NI; PriX is Python/XLA) and ships a cryptographic PRG (PriX: `fss_prg="chacha"`).
<!-- generated:default_claim:end -->

### 2.2 Sublayers and models
<!-- generated:fss_sublayers:begin -->
| Benchmark | Metric | **PriX default** | **PriX FSS** | **Wave** | **SIGMA** | **FuseFSS** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GeLU `(1,128,3072)`** | rounds / online 1P | 9 / 29.8 MB | 3 / 25.3 MB | 2 / 15.7 MB | 6 / 22.1 MB | 2 / 6.3 MB | 4 / 15.7 MB | 5 / 17.1 MB |
| | key 1P (λ=128) / time / MAE | 1041 MB / 1.94 s / 1.3e-04 | 557 MB / 3.06 s / 1.3e-04 | 302 MB / 0.93 s / 2.0e-03 | 548 MB / 2.05 s / 7.6e-04 | 418 MB / 1.03 s / 5.4e-04 | 119 MB / 0.19 s / 9.8e-03 | 846 MB / 2.68 s / 9.8e-04 |
| **Softmax `(1,12,128,128)`** | rounds / online 1P | 31 / 19.5 MB | 24 / 17.4 MB | 24 / 17.4 MB | 28 / 26.8 MB | 21 / 7.9 MB | 31 / 20.2 MB | 67 / 156.2 MB |
| | key 1P (λ=128) / time / MAE | 588 MB / 1.21 s / 7.9e-06 | 414 MB / 2.80 s / 7.9e-06 | 527 MB / 1.33 s / 7.6e-05 | 671 MB / 1.89 s / 1.7e-05 | 545 MB / 1.21 s / 1.6e-05 | 556 MB / 1.27 s / 2.8e-04 | 680 MB / 3.29 s / 3.0e-04 |
| **LayerNorm `(1,128,768)`** | rounds / online 1P | 17 / 4.8 MB | 11 / 4.8 MB | 11 / 4.8 MB | 14 / 4.7 MB | 14 / 4.7 MB | 12 / 4.7 MB | 63 / 4.8 MB |
| | key 1P (λ=128) / time / MAE | 24 MB / 0.11 s / 1.1e-05 | 8 MB / 0.26 s / 1.0e-05 | 8 MB / 0.20 s / 2.8e-05 | 128 MB / 0.31 s / 5.6e-04 | 128 MB / 0.33 s / 5.6e-04 | 8 MB / 0.07 s / 4.4e-05 | 7 MB / 0.39 s / 1.0e-05 |
| **`BERT-base` (12L, L=128)** | rounds / online 1P | 1,044 / 0.951 GB | 744 / 0.872 GB | 732 / 0.757 GB | 900 / 0.946 GB | 768 / 0.530 GB | 864 / 0.790 GB | 2,532 / 2.439 GB |
| | key 1P (λ=128) / time / block MAE | 20.49 GB / 59.3 s / 0.0002 | 12.19 GB / 54.1 s / 0.0002 | 10.49 GB / 40.3 s / 0.0028 | 24.79 GB / 73.3 s / 0.0014 | 21.73 GB / 51.1 s / 0.0008 | 8.66 GB / 28.3 s / 0.0192 | 18.84 GB / 95.5 s / 0.0011 |
| **`BERT-large` (24L, L=128)** | rounds / online 1P | 2,088 / 2.534 GB | 1,488 / 2.324 GB | 1,464 / 2.019 GB | 1,800 / 2.523 GB | 1,536 / 1.412 GB | 1,728 / 2.106 GB | 5,064 / 6.502 GB |
| | key 1P (λ=128) / time / block MAE | 54.37 GB / 231.5 s / 0.0002 | 32.50 GB / 131.1 s / 0.0002 | 27.96 GB / 104.8 s / 0.0028 | 66.10 GB / 157.0 s / 0.0014 | 57.94 GB / 140.2 s / 0.0008 | 23.07 GB / 138.1 s / 0.0191 | 50.25 GB / 268.9 s / 0.0011 |
| **`GPT-2` (12L, L=64)** | rounds / online 1P | 1,020 / 0.403 GB | 720 / 0.370 GB | 708 / 0.312 GB | 876 / 0.379 GB | 744 / 0.227 GB | 852 / 0.317 GB | 2,532 / 0.737 GB |
| | key 1P (λ=128) / time / block MAE | 8.46 GB / 41.0 s / 0.0002 | 4.84 GB / 22.2 s / 0.0002 | 3.64 GB / 19.2 s / 0.0028 | 9.88 GB / 25.7 s / 0.0014 | 8.73 GB / 25.0 s / 0.0008 | 2.51 GB / 23.6 s / 0.0192 | 7.36 GB / 51.7 s / 0.0011 |
| **`GPT-2` (12L, L=128)** | rounds / online 1P | 1,044 / 0.951 GB | 744 / 0.872 GB | 732 / 0.757 GB | 900 / 0.946 GB | 768 / 0.530 GB | 864 / 0.790 GB | 2,532 / 2.439 GB |
| | key 1P (λ=128) / time / block MAE | 20.49 GB / 91.9 s / 0.0002 | 12.19 GB / 48.7 s / 0.0002 | 10.49 GB / 41.3 s / 0.0028 | 24.79 GB / 68.7 s / 0.0014 | 21.73 GB / 51.5 s / 0.0009 | 8.66 GB / 47.5 s / 0.0191 | 18.84 GB / 62.4 s / 0.0011 |
<!-- generated:fss_sublayers:end -->

> [!IMPORTANT]
> **Input range matters more than table resolution.** Before v0.2.1 every LUT mode (Curl, SIGMA, Wave) had a Transformer-block MAE of 0.045–0.051 regardless of how accurate its primitives were: the softmax denominator $\sum_j e^{x_j-\max} \in [1, L]$ exceeded the reciprocal table's $[0, 64)$ domain whenever attention was near-uniform, and LayerNorm's `inv_sqrt` table stopped at variance 16. PriX now sizes the inverse table from the softmax length (as SIGMA §5.2.3 does) and the `default` preset uses a range-extended `inv_sqrt` (now variances in $[2^{-16}, 2^{16})$, saturating outside; the faithful `wave` preset no longer has the extension, `wave_ext` does). SIGMA's own `rsqrt` is a 13-bit float table that covers every positive input, which the current `sigma` preset implements; the bounded table measured here as `sigma` is now the `sigma_bounded_ln` variant. The `sigma_ext` column shows the same fix applied to SIGMA: its block MAE drops from 0.0017 to 0.0006, i.e. SIGMA's and Wave's protocols are equally accurate once both see in-range inputs. See Section 6.3 of the paper.

### 2.3 FSS modes on a GPU (NVIDIA A100)

Rounds, bytes, key sizes and errors are identical to the CPU session (the protocols do not change); only the local compute does. With both parties sharing one `NVIDIA A100-SXM4-40GB` (full-rate FP64 Tensor Cores for PriX's FP64-limb matrix multiplication and vectorized DPF/DCF tree expansion), every FSS variant is **4.7× to 16× faster on the A100 than on the 24-vCPU CPU host** (e.g. `default` on `BERT-base` drops from 31.9 s inline / 20.0 s online on CPU to 5.5 s inline / 4.3 s online on A100, and `sigma_ext` drops from 85.0 s / 57.2 s on CPU to 5.5 s / 5.3 s on A100). SIGMA's published GPU figures include host-to-device key transfer and use custom CUDA kernels, so they are not directly comparable with this column (see the warning above).

<!-- generated:fss_gpu:begin -->
GPU session: `NVIDIA A100-SXM4-40GB` (Google Colab), JAX `0.11.1`, commit `5b408f4`, 3 repeats, both parties on one GPU. T4 session: `Tesla T4` (commit `764c49b`). CPU column: the session of §2.1/§2.2.

| Model | Metric | **PriX default** | **Wave** | **SIGMA** | **Curl** | **SHAFT** |
|---|---|---:|---:|---:|---:|---:|
| **`BERT-base` (12L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 59.3 s | 40.3 s | 73.3 s | 28.3 s | 95.5 s |
| | online time, CPU | 18.3 s | 19.6 s | 52.6 s | 9.3 s | 20.1 s |
| | time, GPU (Tesla T4) | 10.1 s | 10.9 s | 17.6 s | 20.0 s | 29.5 s |
| | online time, GPU (Tesla T4) | 8.3 s | 8.4 s | 14.0 s | 18.0 s | 25.9 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 5.9 s | 5.3 s | 6.9 s | 13.6 s | 18.4 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 5.6 s | 4.5 s | 5.7 s | 12.5 s | 19.8 s |
| | block MAE (GPU) | 0.0009 | 0.0028 | 0.0016 | 0.0179 | 0.0015 |
| **`BERT-large` (24L)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 231.5 s | 104.8 s | 157.0 s | 138.1 s | 268.9 s |
| | online time, CPU | 49.4 s | 91.9 s | 73.7 s | 26.5 s | 56.9 s |
| | time, GPU (Tesla T4) | 27.8 s | 29.9 s | 46.6 s | 54.6 s | 79.8 s |
| | online time, GPU (Tesla T4) | 19.7 s | 22.8 s | 34.2 s | 49.8 s | 73.7 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 13.1 s | 11.8 s | 16.3 s | 31.1 s | 55.5 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 10.8 s | 11.3 s | 12.4 s | 29.7 s | 52.6 s |
| | block MAE (GPU) | 0.0010 | 0.0028 | 0.0015 | 0.0177 | 0.0015 |
| **`GPT-2` (12L, L=64)** | time, CPU (AMD EPYC 7B12, 24 vCPU) | 41.0 s | 19.2 s | 25.7 s | 23.6 s | 51.7 s |
| | online time, CPU | 9.4 s | 17.4 s | 13.3 s | 4.7 s | 10.1 s |
| | time, GPU (Tesla T4) | 6.9 s | 6.3 s | 8.9 s | 11.4 s | 14.1 s |
| | online time, GPU (Tesla T4) | 5.5 s | 4.9 s | 7.2 s | 10.3 s | 12.0 s |
| | time, GPU (NVIDIA A100-SXM4-40GB) | 3.3 s | 3.1 s | 3.7 s | 7.1 s | 9.8 s |
| | online time, GPU (NVIDIA A100-SXM4-40GB) | 2.9 s | 2.7 s | 2.7 s | 6.7 s | 9.6 s |
| | block MAE (GPU) | 0.0010 | 0.0028 | 0.0017 | 0.0180 | 0.0015 |
<!-- generated:fss_gpu:end -->

### 2.4 Deterministic vs. probabilistic truncation (2-round Wave)

`benchmarks/benchmark_fss_modes.py --ablation` runs the four combinations of `lut_indexing ∈ {wave, wave_prob}` × `truncation ∈ {egk, crypten}`; the paper's Section 6.4 discusses them. In short: probabilistic LUT indexing (`wave_prob`) is ~3× faster locally and needs 40 % less key but raises block MAE from 0.0028 to 0.019 (Curl's level); local product truncation (`crypten`) saves 25 % of the rounds with no measurable accuracy change on these blocks, but is not a secure protocol in general (Section 6.4 of the paper explains the wrap-around failure modes).

### 2.5 Ring width: could PriX use $\mathbb{Z}_{2^{32}}$?

`benchmarks/ring_sweep.py` runs one `BERT-base`-shaped block ($L=128$, random weights) per mode at fixed-point precision $f \in \{16, 12, 10, 8\}$ with the ring probe on (`PRIX_RING_PROBE=1`, `prix/ringprobe.py`). The probe reconstructs every value where a 32-bit ring would first break and counts violations: TruncPr inputs $\ge 2^{29}$, comparison inputs $\ge 2^{30}$, LUT / Truncate-Reduce inputs $\ge 2^{31}$, and the *expected* number of catastrophic local (SecureML-style) truncations, $\sum |x| / 2^{31}$. When both are zero, the 64-bit result at precision $f$ is what a 32-bit ring would compute. Cells show block MAE; ✗ marks a configuration that would be wrong in 32 bits.

<!-- generated:ring_sweep:begin -->
| Mode | $f=16$ | $f=12$ | $f=10$ | $f=8$ |
|---|---:|---:|---:|---:|
| PriX default | 0.00021 ✗ | 0.0013 ✗ | 0.0051 ✗ | 0.021 ✗ |
| PriX FSS | 0.00021 ✗ | 0.0013 ✗ | 0.005 ✗ | 0.02 ✗ |
| Wave | 0.0028 ✗ | 0.0031 ✗ | 0.0059 ✗ | 0.021 ✗ |
| SIGMA | 0.0014 ✗ | 0.002 ✗ | 0.0066 ✗ | 0.025 ✗ |
| Curl | 0.019 ✗ | 0.019 ✗ | 0.02 ✗ | 0.029 ✗ |
| SHAFT | 0.0011 ✗ | 0.0019 ✗ | 0.0091 ✗ | diverges ✗ |
| Piecewise poly | 0.0023 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
| CrypTen approx. | 0.0022 ✗ | diverges ✗ | diverges ✗ | diverges ✗ |
<!-- generated:ring_sweep:end -->

Reading: only `wave` fits a 32-bit ring (at $f \le 12$, with block MAE 2–3× higher than at $f=16$ and little headroom); the range-extended LayerNorm of `default` and `sigma_ext` needs more than 32 bits at every $f$ (see the ✗ cells above). SHAFT and the CrypTen-style modes rely on local share truncation, which in 32 bits fails catastrophically with probability $|x|/2^{31}$ per element (thousands of failures per block); the iterative `exp`/`reciprocal` of `poly` and `crypten` also diverge below $f=16$ even in 64 bits. Curl's wavelet LUT products reach $2^{47}$ at $f=16$ and need $f \le 8$.

### 2.6 Network: local, LAN and WAN

`bash benchmarks/run_network.sh` runs one `BERT-base` block ($L=128$, 2 parties) per variant with the TCP transport's built-in network emulation (`PRIX_NET_LATENCY_MS` one-way delay, `PRIX_NET_BANDWIDTH_MBPS` per direction): now local (no emulation), `lan` (0.1 ms one-way / 10 Gbit/s, 0.2 ms RTT), `lan1g` (0.5 ms / 1 Gbit/s) and WAN (20 ms / 100 Mbit/s), 10 repeats, for `bert_base` ($L=128$) and `bert_base_16`; emulation details in [Transports](transports.md#emulating-lan-and-wan-on-one-machine). Rounds and online bytes are per block and per party; key bytes at $\lambda = 128$.

> [!WARNING]
> The legacy table below was measured with the **old** LAN profile (0.5 ms one-way, 1 Gbit/s; today's `lan1g`), SplitMix64 and the old emulator; its "LAN" column is not the current `lan` profile.

<!-- generated:fss_net:begin -->
| Variant | Rounds | Online MB | Key GB | Local s | LAN s | WAN s | Block MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PriX default | 87 | 79 | 1.71 | 3.60 | 3.42 | 3.54 | 0.00021 |
| PriX FSS | 62 | 73 | 1.02 | 3.45 | 3.42 | 3.47 | 0.00021 |
| Wave | 61 | 63 | 0.87 | 2.73 | 2.78 | 4.70 | 0.0028 |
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
| Gemma 3 270M | 2.67 / 0.0018 | 2.53 / 0.0017 | 4.58 / 0.019 | 3.79 / 0.0076 | 3.35 / 0.0051 | 1.25 / 3.4 | 5.70 / 0.22 |
| Gemma 2 2B | 11.11 / 0.0024 | 13.31 / 0.0024 | 9.39 / 0.02 | 13.94 / 0.41 | 11.10 / 0.017 | 7.23 / 3.1 | 30.08 / 0.39 |
| Qwen3 0.6B | 5.53 / 0.00011 | 7.49 / 0.00011 | 5.52 / 0.0047 | 8.30 / 0.00081 | 5.63 / 0.00085 | 2.84 / 0.028 | 5.71 / 0.0031 |
| SmolLM2 135M | 2.55 / 9.6e-05 | 3.08 / 9.9e-05 | 1.68 / 0.0046 | 3.65 / 0.00051 | 2.36 / 0.00062 | 1.29 / 0.028 | 2.78 / 0.00088 |
| ViT-B/16 | 9.26 / 0.00021 | 5.51 / 0.00022 | 4.54 / 0.0029 | 8.27 / 0.0012 | 5.40 / 0.00038 | 4.18 / 0.019 | 6.94 / 0.0011 |
| SmolLM2 135M, 30 layers | 2.49 / 0.001 | 3.93 / 0.001 | 1.71 / 0.035 | 3.71 / 0.01 | 2.39 / 0.029 | 1.34 / 0.23 | 2.83 / 0.0066 |
<!-- generated:fss_modern:end -->

### 2.8 Real checkpoints

`benchmarks/real_weights.py` loads one layer (layer 6) of each released checkpoint (`examples/llms/models/hf_weights.py`; the plaintext PriX block reproduces `transformers` to float32 round-off), feeds it the real hidden states of a fixed English passage (a COCO image for ViT), and compares every mode with the `transformers` output. Real checkpoints carry *massive activations* (residual entries up to several thousand, LayerNorm/RMSNorm input variances above $10^4$), which random-weight blocks never produce. Cells: mean absolute error; bold when it exceeds 5% of the mean output magnitude. `benchmarks/real_weights_attribution.py` changes one setting at a time to attribute failures (so far: SIGMA's LayerNorm range, ViT's GeLU tails, SIGMA on Gemma 2's zeroth-order tanh).

> [!NOTE]
> Even with the causal attention mask set to $-128$ (within CrypTen's `limit` exp domain), `shaft`, `poly`, and `crypten` diverge (`2e+09`) on all five dense checkpoints below (including non-causal `ViT-B/16`): massive activations ($\max|x| \in [747, 42175]$) push LayerNorm/RMSNorm variances outside Newton-Raphson `inv_sqrt`'s initial-guess range and trigger local-truncation wrap-around. On `Moonlight-16B-A3B` layer 1 (§2.9), where $\max|x| = 0.25$, `crypten` stays in range and achieves MAE 0.026.

<!-- generated:real_weights:begin -->
| Model (layer 6) | max \|x\| | PriX default | PriX FSS | FuseFSS | Wave (det.) | SIGMA | Curl | SHAFT | Poly | CrypTen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 6616 | 0.00056 | 0.00069 | 0.006 | 0.0087 | 0.0041 | **4.4** | **5e+08** | **5e+08** | **8e+08** |
| SmolLM2 135M | 747 | 0.0017 | 0.0017 | 0.0081 | 0.049 | 0.0086 | **1e+04** | **8e+08** | **8e+08** | **8e+08** |
| Gemma 3 270M | 42175 | 0.031 | 0.068 | 0.12 | **1.9** | 0.18 | **90** | **8e+08** | **7e+08** | **8e+08** |
| Gemma 2 2B | 834 | 0.0024 | 0.0023 | 0.0072 | 0.02 | **0.34** | **3** | **8e+08** | **8e+08** | **8e+08** |
| ViT-B/16 | 990 | 0.0013 | 0.0013 | 0.0047 | **0.33** | 0.0061 | **28** | **7e+08** | **8e+08** | **8e+08** |
<!-- generated:real_weights:end -->

### 2.9 Sparse Mixture-of-Experts (`Moonlight-16B-A3B`)

`prix.nn.MoE` supports DeepSeek-V3 / Moonlight-style fine-grained Mixture-of-Experts layers ($E_{\text{routed}} = 64, E_{\text{shared}} = 2, k = 6$, sigmoid affinity with group-normalized top-$k$ weights and `routed_scaling_factor`) along two orthogonal axes:
- **Routing privacy (`moe_routing`):** `oblivious` evaluates all 64 experts on stacked tensor contractions and selects the active outputs via secret-shared top-$k$ indicator masks (hiding expert choice); `revealed` reconstructs only the top-$k$ expert indices per token and runs only the $k = 6$ selected experts (`6×` less online traffic and key material, at the cost of revealing load-balance patterns).
- **Top-$k$ selection (`moe_topk`):** `pairwise` compares all $\binom{E}{2}$ pairs in 1 round and compares each rank against $E - k$ in 1 round (2 comparison rounds total); `argmax` runs $k$ sequential tournament trees ($k \lceil \log_2 E \rceil$ comparison rounds, $O(kE)$ comparisons).

`Moonlight-16B-A3B` has **27 layers: 1 dense (layer 0) + 26 MoE**. The block benchmarked here is one MoE layer; the "26L" totals are extrapolated over the 26 MoE layers only (labelled `*_extrapolated` in new results), while `--models moonlight_moe_full` measures all 27 layers end to end. The "Revealed indices" rows reveal routing and need about 6× more rounds than oblivious routing (1,093 vs 180 per block); new tables add a WAN floor column (rounds × 40 ms).

#### 26 MoE layers of `Moonlight-16B-A3B`: routing comparison ($L = 32$, `default` preset, online phase; legacy)
<!-- generated:moe_routing:begin -->
| Routing | Top-k method | Rounds / blk | 26 MoE-layer rounds (extrap.) | Online 1P (26L) | Key 1P (λ=128, 26L) | Online time / blk | 26L online time (extrap.) | WAN latency floor / blk | Block MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oblivious | Pairwise tournament | 217 | 5,642 | 12.24 GB | 675.6 GB | 18.53 s | 481.9 s | 8.7 s | 0.0002 |
| Oblivious | Iterated argmax | 321 | 8,346 | 12.22 GB | 671.5 GB | 33.39 s | 868.2 s | 12.8 s | 0.0002 |
| Revealed indices | Pairwise tournament | 1,301 | 33,826 | 2.06 GB | 91.2 GB | 9.99 s | 259.8 s | 52.0 s | 0.0001 |
| Revealed indices | Iterated argmax | 1,405 | 36,530 | 2.04 GB | 87.2 GB | 9.60 s | 249.7 s | 56.2 s | 0.0002 |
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


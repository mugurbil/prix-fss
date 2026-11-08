# PriX protocol modes for large-scale private training on a fast LAN with many accelerators per party

> [!NOTE]
> **Snapshot vs. `main` (`4791537` + local TCP hardening):** Repo citations below were collected on branch `security` at `74eaa4b` (2026-11-07). Subsequent `main` changes affect two points here:
> - In `346d36a`, `fss`'s `inv_sqrt` config ([`prix/config/fss.yaml`](../../prix/config/fss.yaml)) was upgraded from 10-bit to 12-bit `bior_scaled` (4096 knots, `< 0.1%` error on `[2^-16, 2^16)`).
> - In `d5f441b` / `8f95eaa` and the TCP hardening pass, `splitmix64` provenance/CLI defaults were removed and multi-host TCP requires mutual TLS plus strict loopback validation (`is_local_host` / `PRIX_BIND_HOST`).

Scope and caveats:
- About 20 tool calls. The repo was read directly. ePrint PDFs (SIGMA 2023/1269, Orca 2023/206) returned HTTP 403. The PoPETs and IISc PDFs downloaded, but no PDF text extractor is installed (no poppler, no pypdf), so I verified only their **abstracts**. Literature numbers below are limited to what I could verify; everything else is listed under Gaps.
- **Provenance of the PriX numbers.** Per `docs/provenance.md`, the FSS-mode, key-size, network and training tables were measured on 2026-11-05 to 07 with `aes128-ni` on an Intel Xeon CPU. Their result files record `"simulated_dealer": true` / `provider: TFP`. That is legitimate for cost measurement (AGENTS.md), but it is not a secure run. The CPU/T4/A100 vs CrypTen tables (`cpu_intel_xeon.json`, `gpu_tesla_t4.json`, `gpu_nvidia_a100-sxm4-40gb.json`) are **pre-audit**: their PRG is `splitmix64(legacy,unverified)`. The GPU FSS-mode files (`fss_modes_gpu*.json`) have unknown PRG and CPU ("?"). `paper/tables/dealer.tex` is **not listed in provenance.md**, and its round counts (default BERT block 72) differ from the current ones (87), so treat it as pre-audit. No PriX measurement exists for 100 to 800 Gb/s links or µs RTT. The fastest emulated link is "LAN" at 0.2 ms RTT and 10 Gbps (`paper/prix.tex` l.588).

## Q1. What PriX's own code, docs and paper say about cost per mode (mode-by-mode table)

### Takeaway
PriX publishes per-op and per-block rounds, online bytes and dealer/key bytes for every preset (post-audit, CPU, simulated dealer). On a BERT-base block, LAN (10 Gbps, 0.2 ms) time is within ±5% of local-loopback time for every preset. Even PriX's fastest emulated LAN is therefore already **compute-bound**. Dealer material is 13 to 24x larger than online traffic in every mode, so at high bandwidth the cost that matters is offline/dealer bytes and local compute, not rounds.

### Cited findings

**Per-primitive costs** (per element, 2 parties, f=16; `paper/tables/fss_primitives.tex`, generated from `benchmarks/results/fss_modes_cpu_intel_xeon.json`, post-audit, CPU):

| Primitive | default | fss | wave | sigma | fusefss | curl | shaft |
|---|---|---|---|---|---|---|---|
| GeLU rounds / online B / key B | 9 / 75.8 / 2,648 | 3 / 64.3 / 1,416 | 2 / 40.0 / 768 | 6 / 56.3 / 1,392 | 2 / 16.0 / 1,064 | 4 / 40.0 / 304 | 5 / 43.4 / 2,152 |
| GeLU CPU time (65k elem) / MAE | 30.2 ms / 1.2e-4 | 88.0 ms / 1.2e-4 | 23.8 ms / 1.9e-3 | 31.0 ms / 6.8e-4 | 80.6 ms / 5.6e-4 | 16.4 ms / 9.6e-3 | 38.5 ms / 9.4e-4 |
| Sigmoid/Tanh/Erf rounds / B | 10 / 91.8 | 6 / 80.3 | 6 / 80.3 | 7 / 72.3 | 2 / 16.0 | 8 / 83.4 | 2 / 16.0 |
| nexp rounds / B / key B | 9 / 73.5 / 1,504 | 5 / 64.1 / 1,400 | 5 / 64.1 / 1,720 | 9 / 112.1 / 2,048 | 2 / 16.0 / 1,408 | 7 / 65.1 / 1,168 | 17 / 136 / 199 |
| 1/x rounds / B / key B | 6 / 48.4 / 8,312 | 2 / 40.0 / 728 | 2 / 40.0 / 776 | 3 / 32.0 / 504 | 3 / 32.0 / 504 | 4 / 40.0 / 2,096 | 57 / 536 / 756 |

— [paper/tables/fss_primitives.tex](../../paper/tables/fss_primitives.tex)

**Sublayers and full models** (`paper/tables/fss_keysize.tex`, CPU; rounds / online MB / key GB per party, λ=128):

| Workload | default | fss | wave | sigma | fusefss | curl | shaft |
|---|---|---|---|---|---|---|---|
| GeLU (1,128,3072) | 9 / 29.8 / 1.041 | 3 / 25.3 / 0.557 | 2 / 15.7 / 0.302 | 6 / 22.1 / 0.548 | 2 / 6.3 / 0.418 | 4 / 15.7 / 0.119 | 5 / 17.1 / 0.846 |
| Softmax (1,12,128,128) | 31 / 19.5 / 0.588 | 24 / 17.4 / 0.414 | 24 / 17.4 / 0.527 | 28 / 26.8 / 0.671 | 21 / 7.9 / 0.545 | 31 / 20.2 / 0.556 | 67 / 156.2 / 0.680 |
| LayerNorm (1,128,768) | 17 / 4.8 / 0.024 | 11 / 4.8 / 0.008 | 11 / 4.8 / 0.008 | 14 / 4.7 / 0.128 | 14 / 4.7 / 0.128 | 12 / 4.7 / 0.008 | 63 / 4.8 / 0.007 |
| BERT-base 12L, L=128 | 1,044 / 951 / 20.49 | 744 / 872 / 12.19 | 732 / 757 / 10.49 | 900 / 946 / 24.79 | 768 / 530 / 21.73 | 864 / 790 / 8.66 | 2,532 / 2,439 / 18.84 |
| BERT-large 24L | 2,088 / 2,534 / 54.37 | 1,488 / 2,324 / 32.50 | 1,464 / 2,019 / 27.96 | 1,800 / 2,523 / 66.10 | 1,536 / 1,412 / 57.94 | 1,728 / 2,106 / 23.07 | 5,064 / 6,502 / 50.25 |
| BERT-large CPU time | 231.5 s | 131.1 s | 104.8 s | 157.0 s | 140.2 s | 138.1 s | 268.9 s |
| Block MAE | 0.0002 | 0.0002 | 0.0028 | 0.0014 | 0.0008 | 0.0192 | 0.0011 |

— [paper/tables/fss_keysize.tex](../../paper/tables/fss_keysize.tex)

- **The network sweep shows LAN ≈ local.** One BERT-base block (L=128), Local / LAN (0.2 ms RTT, 10 Gbps) / WAN (40 ms, 100 Mbps) seconds: default 3.60/3.42/3.54; fss 3.45/3.42/3.47; wave 2.73/2.78/4.70; sigma 4.73/4.75/8.23; fusefss 3.34/3.27/6.46; curl 1.89/1.79/3.29; shaft 3.86/3.87/8.44 — [paper/tables/net.tex](../../paper/tables/net.tex); setup in [paper/prix.tex l.588, 651-652](../../paper/prix.tex)
- **Presets the FSS tables omit** (`paper/prix.tex` Table "protocol_landscape", one GeLU over 4,096 elements): poly 8 rounds / 91.4 B; crypten 81 rounds / 760 B; fission 1 round / 8 B to the evaluator. curl, shaft, poly and crypten work for N ≥ 2 parties. fss, wave, sigma and fusefss are 2-party only — [paper/prix.tex l.418-436](../../paper/prix.tex); [docs/modes_and_configuration.md l.5](../../docs/modes_and_configuration.md)
- **Comparisons.** `onehot` (default, any N) costs 2 rounds, 9.125 B/elem and 840 B dealer per element. GMW A2B + carry-lookahead + B2A costs 8 rounds and about 168 B/elem. FSS comparisons are 48-bit DCFs — [docs/modes_and_configuration.md l.122](../../docs/modes_and_configuration.md); [paper/prix.tex l.336-340, 914](../../paper/prix.tex)
- **Truncation.** EGK TruncPr is 1 round. A secure TruncPr shift adds +1 round and +8 B/elem. `sigma_ars` is SIGMA's faithful ARS with larger keys. Wave and fusefss can defer the output shift into the next product's truncation (wave: 2 rounds and 40 B; fusefss: 1 round and 8 B online, 600 B key) — [docs/modes_and_configuration.md l.113-120, 180](../../docs/modes_and_configuration.md)
- **HE linear layers.** `mpc.he_linear: True` evaluates every `nn.Linear` with RNS-BFV (Cheetah/BOLT style), N ≥ 8192, 6 primes, coefficient packing, on top of any 2-party preset. Rank 1 must own the weights. The paper motivates it "for deployments where offline Beaver dealer communication is constrained" — [docs/modes_and_configuration.md l.58-66, 134](../../docs/modes_and_configuration.md); [paper/prix.tex l.958](../../paper/prix.tex). I found no committed PriX HE training or GPU numbers; `benchmarks/benchmark_he.py` exists but was not read.
- **Fission.** Values are permuted, not masked, and revealed to a non-colluding float64 evaluator. Row-wise ops use a per-row column permutation. It costs 1 round and 8 B/elem — [docs/modes_and_configuration.md l.24, 191](../../docs/modes_and_configuration.md). An open permute-and-reveal row-linkage question for Fission remains unresolved, so its security for training is in question.
- **FuseFSS.** PriX's repaired version uses 1,064 B keys per GeLU vs SIGMA's 1,392 B, at 2 rounds and 16 B online (or 1 round and 8 B deferred). Inputs must satisfy |x| < 128 for activations and x > −4096 for exp — [docs/modes_and_configuration.md l.20, 179](../../docs/modes_and_configuration.md)
- **Dealer generation vs online time (pre-audit, provenance unknown).** BERT-base block: default 41.4 s generation / 1,066 MB shipped / 10.8 s online; sigma 103.9 s / 2,235 MB / 22.8 s; wave 39.2 s / 979 MB / 21.4 s; curl 7.4 s / 592 MB / 1.0 s; shaft 7.3 s / 760 MB / 1.1 s; crypten 14.3 s / 557 MB / 1.1 s — [paper/tables/dealer.tex](../../paper/tables/dealer.tex)
- **PRG sensitivity** (BERT-base block, CPU, seconds): AES-128 vs ChaCha12 is default 3.55 vs 3.61 (1.02x); SIGMA 4.82 vs 121.10 (25.1x); Wave 2.70 vs 77.86 (28.9x) — [paper/tables/prg.tex](../../paper/tables/prg.tex). With `mpc.fss_prg: auto`, PriX uses fixed-key AES-128 MMO with AES-NI on the CPU backend, and **ChaCha (12 rounds) otherwise, i.e. on GPU/TPU** — [docs/modes_and_configuration.md l.133](../../docs/modes_and_configuration.md)
- **GPU block online time** (pre-audit or unknown PRG): BERT-base block T4 / A100 online seconds: default 0.693/0.468; wave 0.703/0.374; sigma 1.171/0.474; curl 1.499/1.042; shaft 2.157/1.646. fss and fusefss have no GPU numbers — [paper/tables/fss_bert_base.tex](../../paper/tables/fss_bert_base.tex)

**Synthesized mode comparison for fast-LAN training.** Columns 2 to 4 are cited above; the "bottleneck" and "regime" columns are my inferences.

| Mode | Online rounds (BERT-base 12L) | Online bytes | Dealer/key bytes | Local compute character | Backward/training | Dominant bottleneck at 100-800 Gb/s, µs RTT | Wins when |
|---|---|---|---|---|---|---|---|
| default | 1,044 | 951 MB | 20.5 GB (high; 1/x key 8.3 KB/elem) | Beaver plus one-hot (cheap XLA contractions); no PRG trees; PRG-insensitive | Yes, any N | Ring GEMM compute; then dealer bytes | N > 2 parties; accelerator without fast PRG; most accurate |
| fss | 744 | 872 MB | 12.2 GB | DPF/DCF tree expansion; AES-NI on CPU, ChaCha12 on GPU/TPU | Yes (2PC) | PRG compute (DPF/DCF) on accelerators; GEMM | Latency-bound links; accuracy plus smaller keys |
| wave | 732 | 757 MB | 10.5 GB | Grotto DPF plus DCF (PRG-heavy, 29x slowdown with ChaCha12 on CPU) | Yes, but GeLU/SiLU wrong outside [−8, 8) / [−16, 16) | PRG compute | Fewest rounds; least accuracy-critical |
| sigma | 900 | 946 MB | 24.8 GB (largest) | DCF plus DPF LUTs, faithful ARS (PRG-heavy) | Yes; 0th-order Haar tables are coarse | PRG compute plus dealer bytes | Baseline/reproduction only |
| fusefss | 768 | 530 MB (lowest) | 21.7 GB | vector-DCF, PRG-heavy; online time grows linearly with interval count | Activations limited to \|x\| < 128 | PRG compute plus dealer bytes | Bandwidth-bound links (lowest online bytes) |
| curl | 864 | 790 MB | 8.66 GB (lowest) | Beaver-only wavelet LUT; fastest CPU (28.3 s) | Inaccurate (MAE 0.019; LN wrong at variance ≥ 16) | GEMM compute | Dealer-bandwidth-bound; accuracy not critical |
| shaft | 2,532 | 2,439 MB | 18.8 GB | Beaver plus trig triples; ODE softmax; 211 rounds/block | Softmax clips logits to [−4, 12] | Online bytes (2.6x others) | Never on fast LAN except sigmoid/tanh (2 rounds, 144 B key) |
| crypten | 81 rounds per GeLU | 760 B/GeLU elem | low per-op | Newton–Raphson / limit iterations | GeLU wrong \|x\| > 2.5–3; needs prescale | Rounds and online bytes | Not recommended |
| poly (PUMA) | 137 rounds/block (paper) | 91.4 B/GeLU | — | Polynomials, Beaver | Yes | Online bytes | N ≥ 2 without tables |
| he_linear | (not measured) | HE ciphertexts | removes linear-layer Beaver triples | NTT/RNS-BFV (compute-heavy) | weights must be owned by rank 1; unclear for dW | HE compute | Dealer link is the constraint |
| fission | 1 round per nonlinearity | 8 B/elem | ~none | float64 plaintext at evaluator | Yes (exact) | Evaluator compute/permutation | Only if permute-and-reveal leakage is acceptable |

### Inferences
- **Arithmetic at 100 Gb/s (12.5 GB/s) and 10 µs RTT, BERT-base 12L forward, L=128.**
  - fss: rounds cost 744 × 10 µs ≈ 7.4 ms, online bytes 872 MB ≈ 70 ms, and key material 12.2 GB ≈ 1 s of dealer link. CPU online compute is about 54 s.
  - Communication is at least 50x below compute even before accelerators. The dealer stream is about 14x the online stream.
  - At 800 Gb/s every network term falls 8x further. **Local compute dominates in every mode**, followed by dealer-material generation, transfer and storage.
- **Rounds become nearly irrelevant on a µs-RTT LAN.** The round advantage of fss and wave (≈ 30% fewer rounds than default and sigma) buys well under 1% of wall time there. The key-size advantage (curl 8.7 GB, wave 10.5 GB, fss 12.2 GB vs sigma 24.8 GB, fusefss 21.7 GB) matters more, because every GB must be generated, shipped and stored per step.
- **FSS modes become compute-bound on PRG evaluation on GPU and TPU.** `auto` selects ChaCha12 there, and on CPU ChaCha12 makes SIGMA and Wave about 25 to 29x slower than AES-NI while default is unaffected. The GPU penalty depends on ChaCha's efficiency in XLA, which has not been measured post-audit. Beaver/one-hot modes (default, curl) avoid the PRG trees and are bound by ring GEMMs.
- **Training multiplies dealer material, not just compute.** Backward needs fresh Beaver triples for dX = dY·Wᵀ and dW = Xᵀ·dY. It also needs fresh correlations for the derivative nonlinearities: GeLU' uses the mode's erf and exp, and the softmax VJP uses one product round. My estimate is 3x the forward linear-layer material per step and more than 2x the nonlinear material. This was not measured: training was benchmarked only on MNIST/CPU.

### Gaps
- No PriX measurement at more than 10 Gbps or below 0.2 ms RTT, and no post-audit GPU or TPU block timings, so the compute-vs-network split on accelerators is extrapolated.
- `dealer.tex` (key generation time) has no provenance entry and predates the current presets.
- I did not find HE-linear (`mpc.he_linear`) cost or timing numbers in committed tables.

## Q2. Which bottleneck dominates per op on a fast LAN with accelerators

### Takeaway
On accelerators the ops split as follows:
- **Matmul and its backward:** bound by ring-GEMM compute. Exact 64-bit GEMM costs 6 to 10 FP64 GEMMs or 36 INT8 digit-products per ring GEMM.
- **FSS nonlinearities** (GeLU, softmax-exp, comparisons, LUT indexing, in fss, wave, sigma and fusefss): bound by PRG/DPF/DCF compute, plus per-element key bytes from the dealer.
- **Beaver/one-hot nonlinearities and truncation:** cheap locally, so they are bound by dealer material and, at small batch, by rounds.

### Cited findings
- **Ring matmul paths.** PriX computes Z_{2^64} matmul bit-exactly in three ways:
  - FP64 limbs: 3 × 22-bit limbs (6 GEMMs) for K ≤ 512; 4 × 16-bit limbs (10 GEMMs) for K ≤ 2^21; chunked beyond that. "Instead of CrypTen's 9 / 16."
  - On GPU the limbs are stacked so they run as one `cublasDgemmStridedBatched`.
  - INT8 path: 8 balanced radix-256 digits, 8 GEMMs over K-concatenated diagonals = 36 digit products, int32 accumulation, chunk K ≤ 2^13.
  - `auto` picks int8 on TPU and on GPUs without fast FP64 (T4, L4, L40, A10, RTX). It picks FP64 on V100, A100, H100, H200, GH200, B100, B200 and MI2xx/MI3xx.
  - — [prix/provider/ring.py l.18-60, 79-162, 165-210, 240-275](../../prix/provider/ring.py); `PRIX_MATMUL_IMPL=auto|f64|int8`
- **Paper rationale:** "Modern matrix units (NVIDIA Tensor Cores, TPU MXUs) do not support 64-bit integer arithmetic, and IEEE-754 float64 … corrupts products when inner dimensions exceed 2^5". It also states "chunking at K ≤ 2048" for INT8 — [paper/prix.tex l.504-515](../../paper/prix.tex). **Discrepancy:** the code uses `_MATMUL_MAX_K_INT8 = 1 << 13` (8192), not 2048.
- **Lineage of the limb trick.** CrypTen/CryptGPU split 64-bit values into four 16-bit components (10 products), or three 22-bit components where possible (6 products), to use floating-point GPU kernels — [CrypTen arXiv 2109.00984](https://arxiv.org/pdf/2109.00984). This is per a search summary; the attribution between CrypTen and CryptGPU was not verified from full text. The PriX paper credits CryptGPU for limb-split GEMMs — [paper/prix.tex l.193](../../paper/prix.tex)
- **Measured per-op GPU times** (A100, ms, CrypTen / PriX; pre-audit, SplitMix64): private MatMul 128×128 7.50/2.99; GeLU (32×64) 94.30/63.25 in the first preset column; Softmax (4×32×32) 343.84/191.36 — [paper/tables/a100_ops.tex](../../paper/tables/a100_ops.tex). At these tiny sizes kernel launches dominate, so the numbers say little about large-batch throughput.
- **Intra-party sharding.** Tensor-parallel SPMD (`ColumnParallelLinear`, `RowParallelLinear`, `ShardedMoE`) uses NVLink/ICI collectives. Each cross-party round synchronizes once across the mesh, with "zero extra cross-party network rounds" — [paper/prix.tex l.539-543](../../paper/prix.tex)
- **Orca (S&P 2024)** says the "main performance bottleneck" in GPU-accelerated FSS protocols is **storage** of correlated randomness. Its new protocols reduce storage by up to 5x. On CIFAR-10 training it reports 4% higher accuracy, 98x less communication and 26x faster than Piranha. An earlier version reported 123x and 19x — [ePrint 2023/206](https://eprint.iacr.org/2023/206); [hgpu summary of earlier version](https://hgpu.org/?p=27975)
- **SIGMA (PoPETs 2024):** GPU FSS inference, 11 to 19x latency improvement over prior preprocessing-plus-GPU work, LLaMA2-13B in 44 s, GPT-2 in 1.6 s — [ePrint 2023/1269](https://eprint.iacr.org/2023/1269). Its evaluation used two LAN-connected machines with A6000 GPUs (46 GB), per a search snippet of the paper — [PoPETs PDF](https://petsymposium.org/popets/2024/popets-2024-0107.pdf). A later paper (per search snippet) describes SIGMA as needing "hundreds of gigabytes of FSS keys" per query. This is secondhand — [search result for SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/14B-f2287-Kei.pdf)
- **Piranha (USENIX Security 2022):** a GPU platform for linear secret sharing (2PC SecureML, 3PC Falcon, 4PC FantasticFour). It supplies "integer-based kernels absent in current general-purpose GPU libraries", trains 16 to 48x faster than the CPU implementations, and trains VGG end to end "in a little over one day" — [USENIX](https://www.usenix.org/conference/usenixsecurity22/presentation/watson). It runs VGG16 at batch size 128 where prior work was limited to 32 (search snippet) — [Piranha PDF](https://www.usenix.org/system/files/sec22-watson.pdf)
- **GPU-MPC** (EzPC's Orca + SIGMA code) needs NVIDIA GPUs, CUDA 11.7 and CUTLASS 2.11 — [EzPC GPU-MPC README](https://github.com/mpc-msri/EzPC/blob/master/GPU-MPC/README.md)

### Inferences
- **Per op on a fast LAN with accelerators:**
  - **Matmul forward and backward (dX, dW):** compute-bound on ring GEMMs. Each step needs 3 ring GEMMs per linear layer, each costing 10 DGEMMs (FP64 path) or 36 int8 digit-GEMMs. Online bytes are only the two masked openings. Under the TTP dealer each GEMM needs a fresh triple; masked weights only help inference, because W changes every step. So the dealer must ship matrix triples of size |X| + |W| + |XW| per GEMM, and this is the main dealer-bandwidth term in training.
  - **Truncation (EGK TruncPr, 1 round, 8 B):** negligible compute, latency-bound only at small tensors. It occurs after every product, including the three per linear layer in training.
  - **Comparisons and ReLU:** default/onehot is 2 rounds and 9.1 B, cheap XLA contractions; FSS uses a 48-bit DCF, PRG-bound. Backward reuses the forward mask in Beaver modes; FSS and Fission need one extra comparison.
  - **GeLU/SiLU:** FSS modes are PRG-bound (DPF/DCF, ~1.4 KB key per element). default and curl are table and dealer bound. Backward runs the mode's erf and exp, so GeLU' costs roughly an erf plus an exp plus products per element.
  - **Softmax:** depth comes from the max tree, which needs ⌈log₂ L⌉ comparison rounds. 22 rounds (fss) to 31 (default) per call, about 0.4 to 0.7 GB key per BERT-base layer. Backward is one product round. On a µs LAN it is compute- and key-bound.
  - **LayerNorm:** small keys (8 to 128 MB), compute is minor. Backward has no dedicated rule and runs through the composite mean/inv_sqrt rules, i.e. another inv_sqrt-derived evaluation.
- **Peak-throughput gap of exact ring GEMM.** This is my arithmetic on vendor peak specs that I did not re-verify this session. A100 is commonly quoted at 19.5 TFLOPS FP64 tensor core, 312 TFLOPS BF16 and 624 TOPS INT8 (dense).
  - FP64 path: 19.5 / 10 ≈ 2 T ring-MAC/s.
  - INT8 path: 624 / 36 ≈ 17 T ring-MAC/s.
  - If those specs hold, the INT8 path would be about 8x faster in peak terms even on A100/H100, where `auto` currently selects FP64. Worth benchmarking: memory traffic for 8 digit planes and the K-concatenation may erode this.
  - In either case, exact 64-bit ring GEMM runs one to two orders of magnitude below BF16 plaintext peak, which is why GEMM compute, not the network, dominates on a fast LAN.
- **Future hardware risk.** FP64 rates on newer accelerator generations are uncertain (see Gaps). The int8 path is the more future-proof default for training-scale GEMMs.

### Gaps
- I could not extract SIGMA's or Orca's evaluation tables because the PDFs were blocked or unextractable. Missing: exact LAN bandwidth and RTT, key GB per model or iteration, keygen time, the compute vs communication split, and AES-on-GPU throughput.
- CryptGPU (Tan et al., S&P 2021) training numbers and setup were not retrieved.
- Vendor FP64/INT8 peak specs (A100, H100, B200 and later) were not fetched this session. Whether newer NVIDIA generations reduce FP64 throughput (which would affect `_gpu_has_fast_fp64`) is unverified.
- There are no PriX measurements of ChaCha12 DPF/DCF throughput on GPU or TPU post-audit.

## Q3. Is FSS key generation, size or storage a bottleneck for training?

### Takeaway
Yes, in PriX's own numbers and in the literature. Key material is 13 to 24x the online traffic per forward block, dealer generation takes 4 to 7x the online time (pre-audit), and Orca calls storage of correlated randomness the main bottleneck of GPU FSS. Training at least doubles to triples this per step. Keys are single-use and cannot be amortized across steps.

### Cited findings
- **Key vs online size, BERT-base 12L per party:** fss 12.19 GB key vs 0.872 GB online; sigma 24.79 vs 0.946; fusefss 21.73 vs 0.530 (41x); default 20.49 vs 0.951; curl 8.66 vs 0.790 — [paper/tables/fss_keysize.tex](../../paper/tables/fss_keysize.tex)
- **Dealer generation time vs online time per BERT-base block** (pre-audit): sigma 103.9 s vs 22.8 s; default 41.4 vs 10.8; curl 7.4 vs 1.0 — [paper/tables/dealer.tex](../../paper/tables/dealer.tex)
- **Bundles are single-use.** "Offline bundles are single-use" — [AGENTS.md](../../AGENTS.md). The TTP dealer must never see inputs or weights, and static weights use masked-weight correlations — [AGENTS.md](../../AGENTS.md); [paper/prix.tex l.568-572](../../paper/prix.tex)
- **Orca:** storage is the bottleneck, and its protocols reduce it by up to 5x — [ePrint 2023/206](https://eprint.iacr.org/2023/206)
- **Memory limits on real machines.** Benchmarked `fusefss` sublayers and models at L=128 OOM on a 15 GB machine because of key buffer sizes (see [performance_kernels.md](../prix_codebase_audit_approach/performance_kernels.md)).

### Inferences
- **Dealer link vs online link.** For a BERT-large-scale training step (forward key ≈ 23 to 66 GB per party across modes, plus backward), a 100 Gb/s dealer link needs several seconds to tens of seconds per step just for key transfer. That is far more than the ≈ 0.2 s to move 2.0 to 2.5 GB of online traffic.
- **Placement.** Dealer generation and transfer should be pipelined ahead of the step and sharded across the party's accelerators. It needs a dealer with bandwidth to each party at least equal to the inter-party link.
- **Mode choice for training on a fast LAN:** prefer modes with small keys (curl, wave, fss) over sigma and fusefss, unless accuracy forces otherwise. Among the accurate modes, fss's 12.2 GB vs default's 20.5 GB favours fss for dealer-bound training. default is the choice when there are more than 2 parties or on accelerators where the DPF PRG is slow.
- **HE linear layers** replace matrix triples with HE compute. That makes sense only if the dealer link is the binding constraint. With fast links and GPUs, BFV NTT compute would likely dominate. This is unmeasured.

### Gaps
- I found no published keygen-throughput numbers (GB/s per GPU) for DPF/DCF on GPUs. Orca's and SIGMA's tables were inaccessible.
- PriX has no training-specific dealer measurement, and `benchmark_training.py` covers only MNIST on CPU.

## Q4. Which modes are suitable for training (backward support, precision, stability)?

### Takeaway
Every 2-party and N-party preset can, in principle, train through PriX's tape autograd, whose backward rules reuse each mode's own nonlinearities. Only `default` (and `fss`, which uses the same tables) combines tail-safe ranges with low error at ~1e-4 MAE. Training evidence is MNIST-scale only (LogReg/MLP/LeNet, CPU, simulated dealer).

### Cited findings
- **Autograd backward rules.**
  - Linear backward computes dX = dY·Wᵀ and dW = Xᵀ·dY, and packs both Beaver openings into one round (2 rounds forward plus backward).
  - GeLU' = Φ(x) + xφ(x) via the mode's spline or erf. The softmax VJP needs 1 product round.
  - CrossEntropy fuses log_softmax with a 1e-4 probability clamp.
  - Conv2d backward uses im2col GEMMs.
  - — [paper/prix.tex l.520-526](../../paper/prix.tex)
- **Rules in code.** Rules exist for mul, matmul, div by a public value, square, egk truncation, exp, inv_sqrt, gelu, silu, relu, softmax, log_softmax, cross_entropy, BCE-with-logits, and view/reduction ops. "GeLU'(x) = Phi(x) + x phi(x) uses the mode's erf and exp, and ReLU in Beaver modes reuses the forward comparison". FSS/Fission ReLU backward costs "one extra comparison for the mask". The exp backward clamps at 256 under CrypTen's limit exp — [prix/gradients.py l.23-24, 579-690, 900-950](../../prix/gradients.py)
- **Training results.** MNIST, 3 epochs, batch 64, 2 parties, CPU: LogReg 91.89% (= plaintext), 0.273 s/step; MLP 96.94% vs 96.95%; LeNet 97.94% vs 98.00%, 2.118 s/step. Results are "within 0.06 pp" — [paper/tables/training.tex](../../paper/tables/training.tex). Provenance: `training_mnist_cpu.json`, aes128-ni, `simulated_dealer: true` — [docs/provenance.md](../../docs/provenance.md)
- **Range limits that matter for training** (gradients and activations drift during training):
  - wave and curl GeLU/SiLU are wrong outside [−8, 8) / [−16, 16).
  - curl LayerNorm is wrong for variance ≥ 16.
  - fusefss is wrong for |x| ≥ 128.
  - crypten GeLU is wrong for |x| > 2.5 to 3, and its inv_sqrt is valid only on about 0.15 to 150.
  - shaft clips softmax logits to [−4, 12].
  - default and fss are range-extended and saturating: inv_sqrt on [2^-16, 2^16), with tails exact.
  - "Ranges are not checked at run time."
  - — [docs/modes_and_configuration.md l.170-191](../../docs/modes_and_configuration.md); [AGENTS.md](../../AGENTS.md)
- **fss inv_sqrt precision.** At `74eaa4b`, `fss`'s 10-bit `inv_sqrt` was up to 31% wrong for `x < 2^-14`; **on `main` (`346d36a`), [`prix/config/fss.yaml`](../../prix/config/fss.yaml) upgraded `inv_sqrt` to 12-bit `bior_scaled`**, fixing that error at the same online cost — [docs/modes_and_configuration.md l.178](../../docs/modes_and_configuration.md)
- **Stochastic truncation.** Orca introduced the first secure stochastic truncation for fixed-point training — [ePrint 2023/206](https://eprint.iacr.org/2023/206). PriX's EGK TruncPr is probabilistic (±1 ULP) — [docs/modes_and_configuration.md l.111](../../docs/modes_and_configuration.md)
- **Pipelining and sharding exist.** `prix/pipeline.py` pipelines micro-batches, and the paper describes SPMD dp/tp meshes — [paper/prix.tex l.539-543](../../paper/prix.tex)

### Inferences
- **Suitability for large-scale training:**
  - **default:** any N, accurate, PRG-free, so GEMM- and dealer-bound on accelerators.
  - **fss:** 2PC, accurate, 40% smaller keys than default, but PRG-bound on GPU/TPU. 12-bit `inv_sqrt` (`346d36a`) handles small variances needed in training.
  - **wave and curl:** acceptable only with activation clipping or calibration, given the range failures.
  - **sigma and fusefss:** larger keys; fusefss also has range limits.
  - **shaft and crypten:** poor (rounds and online bytes, and range failures).
  - **fission:** fast but has a different, weaker leakage model.
- **Fixed-point headroom.** At f = 16 in a 64-bit ring with probabilistic truncation, gradients smaller than 2^-16 vanish. Large-model training will likely need loss scaling or a larger f. The wave/fusefss deferred-shift modes already note the headroom constraint 2f + s + k < 61 — [docs/modes_and_configuration.md l.118](../../docs/modes_and_configuration.md). This is my inference; PriX has not studied it beyond MNIST.

### Gaps
- No PriX training run beyond MNIST, and no training on GPU or TPU. Training stability at transformer scale is untested.
- Training numbers for SIGMA-family FSS on transformers (as opposed to Orca's CNNs), and for CrypTen and CryptGPU, were not retrieved this session.
- `mpc.he_linear` backward (dW requires both parties' inputs) was not examined; whether it is supported for training is unknown.

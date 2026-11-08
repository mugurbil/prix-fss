# FSS / dealer-based / GPU 2PC secure Transformer inference, Jan 2025 - Nov 2026

Scope: two-party protocols that rely on function secret sharing (DPF/DCF), dealer-generated correlated randomness, or GPU-accelerated secret sharing. These are the successors of SIGMA (PoPETs 2024), Orca (S&P 2024) and Wave (PoPETs 2025). The research budget was about 20 tool calls, so coverage is broad rather than exhaustive. Several full PDFs could not be fetched (HTTP 403 or binary output), so some details come only from the abstracts.

Baseline context (pre-2025, labelled as such):
- **SIGMA** (Gupta et al., PoPETs 2024, ePrint 2023/1269). It is FSS-based 2PC on GPUs. It replaced local truncation with faithful secure truncation and reported a 12.2-19x latency improvement over the prior state of the art. It also gave the first secure GPT inference. — [PoPETs page](https://petsymposium.org/popets/2024/popets-2024-0107.php); [ePrint](https://eprint.iacr.org/2023/1269.pdf)
  - Reported LLaMA2-13B latency is 44 s according to the [Microsoft Research page summary](https://www.microsoft.com/en-us/research/publication/sigma-secure-gpt-inference-with-function-secret-sharing/), but a search snippet quoting the paper says 38 s (GPT-2: 1.6 s vs 1.5 s). The two numbers probably come from different versions of the paper; this was not resolved.
- **Orca** (Jawalkar et al., S&P 2024, ePrint 2023/206). It provides GPU-accelerated FSS for training and inference and the first secure stochastic truncation protocol. — [ePrint](https://eprint.iacr.org/2023/206)
- **Curl** (ePrint 2024/1127) evaluates DWT-compressed LUTs under arithmetic secret sharing, built on CrypTen. It argues that SIGMA's deterministic truncation is slower than probabilistic truncation. — [ePrint](https://eprint.iacr.org/2024/1127.pdf)

## Q1. Which FSS/dealer-based 2PC Transformer protocols appeared in 2025-2026, and what do they claim over SIGMA/Wave?

### Takeaway
The verified new protocols in scope are:
- **Wave** (PoPETs 2025): DWT-compressed LUTs evaluated with FSS.
- **SHAFT** (NDSS 2025): constant-round softmax and Fourier-based GELU in a CrypTen-style 2PC; reports 1.8-2.4x faster than SIGMA with 62-70% less communication.
- **Shark** (IEEE S&P 2025): the first actively secure FSS-based inference, in the preprocessing model.
- **LightShark** (ePrint 2026/1487, CCS 2026 major revision): an actively secure Grotto-style authenticated DCF; reports 1.49-2.69x over Shark.
- **FuseFSS** (ICML 2026, arXiv 2606.09551): a compiler for FSS nonlinear gates on top of SIGMA; reports 1.24-1.50x end-to-end over SIGMA.

The search did not surface any 2025-2026 work claiming order-of-magnitude gains over SIGMA in the semi-honest GPU setting. Reported gains are incremental, between 1.2x and 2.7x.

### Cited Findings

**Wave — "Wave Hello to Privacy: Efficient Mixed-Mode MPC using Wavelet Transforms"**
- Authors: José Reis, Mehmet Ugurbil, Miguel de Vega (Nillion), Sameer Wagh (SecretBit Ventures), Ryan Henry (U. Calgary). Posted as ePrint 2025/013 on 2025-01-03; published in PoPETs (2025). — [ePrint 2025/013](https://eprint.iacr.org/2025/013)
  - Note for the report writer: Mehmet Ugurbil is also the git user of this PriX repository.
- Uses DWTs to compress LUT evaluations for nonlinear functions over large domains. The authors prove foundational results for DWT-compressed LUTs in MPC and give protocols for 9 common ML activation functions. — [ePrint 2025/013](https://eprint.iacr.org/2025/013)
- Benchmark: 1,000 parallel sigmoid evaluations on 64-bit inputs with error below 2^-24 run in a few hundred milliseconds, with about 29 KiB of online communication (about 40 B per evaluation), measured on LAN and WAN. — [ePrint 2025/013](https://eprint.iacr.org/2025/013)
- The authors' blog says Wave is built from scratch in C++ on FSS. Deterministic truncation fixes the off-by-one errors of local share truncation, and "Grotto segmentation parity" avoids truncation altogether. — [Nillion blog](https://nillion.com/news/from-ripple-and-curl-to-wave/)
- The same blog says Wave beats Pika (FSS without DWT) and Curl (DWT in Python) at every table size: "exponentially faster" than Pika and more than 10x faster than Curl. SIGMA is not compared and no LLM-level numbers are given. — [Nillion blog](https://nillion.com/news/from-ripple-and-curl-to-wave/)
- The ePrint abstract does not state a threat model, and the ePrint page links no code. — [ePrint 2025/013](https://eprint.iacr.org/2025/013)

**SHAFT — "Secure, Handy, Accurate, and Fast Transformer Inference"**
- Authors: Andes Y. L. Kei and Sherman S. M. Chow (CUHK). Published at NDSS 2025 (DOI 10.14722/ndss.2025.242287); mirrored as ePrint 2025/2324 in Dec 2025. — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324)
- Techniques:
  - Softmax: a constant-round protocol (independent of sequence length) using input clipping and an ODE characterization. The paper calls it the first constant-round private softmax.
  - GELU: built on a characterization designed for Fourier-series approximation.
  - — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324); [search summary of NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Claims:
  - vs SIGMA: 62-70% less communication and 1.8-2.4x faster.
  - vs BumbleBee: 2.6-3.7x faster on LAN.
  - Accuracy comparable to plaintext.
  - — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324)
- Code: [github.com/andeskyl/SHAFT](https://github.com/andeskyl/SHAFT), built on CrypTen and Hugging Face Transformers 4.45.0. It includes BERT-base/large, GPT-2 and ViT-base examples and unit tests for private softmax and GELU. The README does not state the threat model or the correlated-randomness provider. — [GitHub](https://github.com/andeskyl/SHAFT)

**Shark — "Actively Secure Inference using Function Secret Sharing"**
- Authors: Kanav Gupta (UMD); Nishanth Chandran, Divya Gupta, Rahul Sharma (MSR); Jonathan Katz (Google). Published at IEEE S&P 2025; ePrint 2025/716 (April 2025). — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [dblp](https://dblp.org/rec/conf/sp/GuptaC0K025)
- Threat model: actively secure (malicious) 2PC ML inference in the preprocessing model, with input-independent correlated randomness generated offline. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Techniques:
  - Mixes Boolean and arithmetic values inside FSS-based protocols.
  - Introduces "interactive FSS".
  - The authors claim less correlated randomness, fewer rounds, and lower communication and computation than the prior state of the art (Escudero et al.).
  - — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Claim: up to 2300x faster than the prior state of the art for actively secure inference. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Code: [github.com/kanav99/shark](https://github.com/kanav99/shark).
  - The README cites the S&P 2025 paper and builds with C++20, Eigen3 and optional OpenMP. It mentions no GPU, so the code appears to be CPU-only.
  - Its scripts reproduce Tables 2-3 and use an MNIST model as the template. Transformer models are not mentioned in the README.
  - — [GitHub](https://github.com/kanav99/shark)

**LightShark — "Actively Secure Machine-Learning Inference Based on Lightweight Authenticated Distributed Comparison Function"**
- Authors: Chenkai Zeng, Qi Feng, Debiao He, Min Luo (Wuhan University). ePrint 2026/1487, received 2026-07-21. Listed as a major revision at ACM CCS 2026, so it is not yet accepted. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Technique: the first actively secure Grotto-style DCF, an authenticated DCF on a correlated GGM tree ("Half-Tree"). It keeps Grotto's key size, which the authors say is half that of a classic DCF. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Nonlinear operations covered: ReLU, splines and truncation. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Results vs Shark: 1.49-2.69x faster, and 66.7% less communication for BERT-base inference. Models: VGG-16, GPT, BERT. For larger LLMs the abstract only says it "works vastly well". No code link. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)

**FuseFSS — "Efficient Secure LLM Inference with Function Secret Sharing"**
- Authors: Yuhan Ma, Yong Li, Stefan Schmid. arXiv 2606.09551 (2026-06-08); accepted at ICML 2026. — [arXiv](https://arxiv.org/abs/2606.09551)
- Code: [github.com/ponyyuhan/FuseFSS](https://github.com/ponyyuhan/FuseFSS), described as "Compiler, CUDA runtime, and Sigma integration". — [GitHub search listing](https://github.com/ponyyuhan/FuseFSS)
- Threat model: two non-colluding servers; semi-honest corruption of at most one; public model architecture and weights; secret client inputs and activations. A conceptual dealer generates masks, FSS keys, Beaver triples, AND and B2A correlations offline, and each gate consumes fresh material. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- Hardware: 2x RTX PRO 6000 Blackwell GPUs (one per party), 2x EPYC 9654 CPUs, CUDA 13.0. Network is projected as LAN (1 GB/s, 0.5 ms) and WAN (400 MB/s, 4 ms). — [arXiv HTML](https://arxiv.org/html/2606.09551)
- Headline claims vs SIGMA:
  - 1.24-1.50x end-to-end speedup.
  - 9-16% less online communication.
  - 14-23% faster key generation.
  - 20-24% smaller keys.
  - — [arXiv](https://arxiv.org/abs/2606.09551)
- Table 1 at sequence length 128 (online time and communication, SIGMA → FuseFSS):

  | Model | Online time | Communication |
  |---|---|---|
  | BERT-base | 1613.8 → 1149.5 ms | 1.062 → 0.891 GB |
  | GPT-2 | 1423.9 → 1072.7 ms | 0.885 → 0.777 GB |
  | BERT-large | 4034.5 → 2997.9 ms | not extracted |
  | GPT-Neo | 6326.2 → 5115.8 ms | 4.326 → 3.917 GB |

  Key size for BERT-base: 18.1 → 13.7 GB. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- BERT-base at sequence length 512: 7694.7 → 5324.1 ms, and 8.553 → 6.325 GB. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- LLaMA-family runs at sequence lengths 16, 32 and 64 (SIGMA → FuseFSS):
  - LLaMA-7B: 6053 → 5567 ms (1.09x), up to 10919 → 8927 ms (1.22x).
  - LLaMA-3.1-8B: 1.05-1.17x.
  - These runs use host-side key buffers with streaming. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- Accuracy: deltas vs PyTorch on GLUE and LAMBADA range from -0.25 to +0.59 points. GPT-2 LAMBADA is 60.59 for FuseFSS vs 60.90 for PyTorch. Microbenchmarks use the same fixed-point operator specifications as SIGMA, so the speedups do not come from coarser approximations. — [arXiv HTML](https://arxiv.org/html/2606.09551)

#### Primary-Source Code & Security Audit of FuseFSS (`github.com/ponyyuhan/FuseFSS`)
Inspection of the official open-source artifact (`ponyyuhan/FuseFSS` @ `6f8dbbe`, ICML 2026) revealed security flaws, correctness issues, and discrepancies between the paper's claims and what its benchmarks execute. Line numbers below were re-checked against `6f8dbbe` on 2026-11-04 (an earlier draft of this note cited line numbers that do not exist in these files).

1. **Mask leak in `DmpfKey::deltas` — CONFIRMED experimentally** (reproduction: [`baselines/fusefss/`](../../baselines/fusefss/README.md), result `baselines/results/fusefss_mask_leak.json`):
   With `mask_aware = true`, `translate_payload_lookup` (`include/suf/operator_spec.hpp:334`) sets each masked interval's payload to the piece polynomial re-expanded at `x_offset = -r_in` (`operator_spec.hpp:394`; degree 2: $(c_0 - c_1 r + c_2 r^2,\ c_1 - 2 c_2 r,\ c_2)$). When `in_bits > 16`, `gen_interval_lut_v2` computes `deltas[i] = payloads[i] - payloads[i+1]` (`src/interval_lut.cpp:91`) and `gen_dmpf_key` stores them unshared in **both** keys (`key.deltas = deltas;`, `src/dmpf.cpp:38`); evaluation multiplies a DCF share by the plaintext delta (`src/dmpf.cpp:78`). A harness calling the artifact's own keygen recovered $r_{\text{in}}$ exactly from party 0's key alone in 4000/4000 trials (degree-2 GeLU, 18 pieces, `in_bits` 24/32/48/64), each with a unique candidate. Scope: `in_bits > 16` and degree ≥ 1, which includes `GpuSecureSufProgram`'s default `in_bits = 64`. With `in_bits <= 16` the direct-table branch secret-shares the table, so this leak does not apply to the Sigma bridge's dense LUTs or to `bench_fusefss_model` (`in_bits = ceil(log2 intervals)`).
2. **Direct table replaces FSS for `in_bits <= 16` (`src/interval_lut.cpp:29-70`):**
   `kDirectTableMaxBits` (env `SUF_DIRECT_LUT_BITS`) defaults to 16. When `in_bits <= 16`, `gen_interval_lut_v2` sets `kIntervalLutFlagDirectTable` and `core_bytes = 0`, and replaces FSS with a secret-shared table of size $2^{\text{in\_bits}}$ indexed by $\hat{x}$. Such a key is only valid for the single mask it was built for. (The claim that GELU uses 8 bits and SiLU 10 bits was not re-checked.)
3. **Single scalar mask reused across a batch (`src/secure_program.cpp:206-210`, `src/bench/bench_fusefss_model.cpp:235`):**
   `GpuSecureSufProgram` accepts per-wire masks only in `PaperStrictSharedX` mode (`ensure(eval_mode_ == SecureEvalMode::PaperStrictSharedX, ...)`). `bench_fusefss_model.cpp:235` masks every element with the same `cfg.mask_in`, so opening $\hat{x}_i = x_i + r_{\text{in}}$ reveals all pairwise differences $x_i - x_j$.
4. **`PaperStrictSharedX` reconstructs $x$ in plaintext (`src/secure_program.cpp:446-467`, `src/bench/bench_fusefss_security_canary.cpp:95-115`):**
   `eval_paper_strict_host` takes the plaintext `mask_vector`, computes $x = \hat{x} - r_{\text{in}}$ (`secure_program.cpp:467`) and evaluates the piece polynomial and Boolean outputs on plaintext $x$. The security canary runs this mode. (How the output shares are split there was not re-checked.)
5. **End-to-end Sigma path uses degree-0 LUTs — partly verified (`src/fusefss_sigma_bridge.cu:604, 2636`):**
   `consume_strict_compiled_operator_key` asserts `degree == 0 && phi_cost.ring_multiplications == 0 ...` ("FuseFSS strict key consume only supports LUT-only builtins", line 2636), but the code comment scopes this to the Sigma key-struct consume hooks for built-in softmax/layernorm. The generic dense-table builder requires `in_bits <= 16` (line 604), and lookups go through Sigma's `gpuDpfLUT<u16, u64>`. Not re-checked: that *every* operator in the Table 1 models is degree 0, the GELU input-wrapping claim (`in_bits = 8`, `scale_in = 12`), and that the microbenchmark key sizes in `scripts/compare_activation_fair.py` are hardcoded formulas.
6. **Non-cryptographic PRNG (`std::mt19937_64`) with fixed seeds:**
   Default `OperatorCompileOptions::seed = 0xC0FFEEULL` (`include/suf/operator_spec.hpp:70`); keygen RNGs are `std::mt19937_64` seeded from the caller's seed (`src/secure_program.cpp:168, 176, 264, 301`); benchmarks pass fixed seeds (`1234` in `bench_fusefss_model.cpp:136, 167, 231`; `5555` in `bench_fusefss_security_canary.cpp:115`).

**Contrast with PriX:**
- PriX's [`prix/fss/spline.py`](../../prix/fss/spline.py) implements the true 2PC piecewise polynomial spline gate with fresh per-element CSPRNG masks and Boyle et al. (2021) §4.2 mask re-expansion ($P_i(\hat{x} - (r + O_i)) = \sum e_{i,k}(r) \hat{x}^k$). Online evaluation is local in $\hat{x}$ (0 Beaver multiplications), then 1 truncation: 2 rounds and 16 B/elem. A cyclic summation-by-parts table $W[i] = A_{(i-1) \bmod m} - A_i$ eliminates the separate wrap query $d_0$ and supports arbitrary partitions; coarse interval indexing (`spline_frac_bits = 6`: 14-level DCF for activations, 19-level for $\exp$) with $2^{-6}$-overlapped midpoint Chebyshev fits cuts the DCF key depth; and C AES-NI induced-subtree frontier BFS (`vdcf_eval_frontier_elem` in [`prix/csrc/aes_prng.c`](../../prix/csrc/aes_prng.c)) with 8-element CW stack tiling eliminates 4 KB L1D cache aliasing on power-of-2 tensors.
- **PriX does not have the `deltas` leak.** `spline_gen_jit` passes the $r$-dependent differences $-\Delta_i$ as vector-DCF payloads (`vdcf_gen_jit`), so they only enter correction words $v_{\text{cw}} = \pm(\alpha_i \beta - V - (v_0 - v_1))$ and $g_{\text{cw}}$, masked by PRG output under the other party's seed. The wrap payload $c$ is secret-shared by the dealer (`TTPServer.spline_cw`). Regression test: `tests/test_security.py::TestSplineKeyMasking` checks that every 64-bit word of party 0's correction words changes when only party 1's seed changes, bit-for-bit parity with XLA reference evaluation, and that the key is still correct.
- **Measured costs (2026-11-05, CPU, `PRIX_AES_THREADS=4`, TFP simulated dealer + `prix.preprocessing` online replay, 5 repeats; not committed results):**

  **$N = 65{,}536$ elements:**

  | per element, 1 party | `sigma` GeLU | `fusefss` GeLU | `sigma` SiLU | `fusefss` SiLU | `sigma` exp | `fusefss` exp | `sigma` Softmax | `fusefss` Softmax |
  |---|---|---|---|---|---|---|---|---|
  | rounds | 6 | **2** | 6 | **2** | 9 | **2** | 28 | **21** |
  | online bytes | 56.3 | **16.0** | 56.3 | **16.0** | 112.1 | **16.0** | 136.5 | **40.4** |
  | key bytes | 1,488.4 | **1,320.0** | 1,496.4 | **1,272.0** | 2,144.2 | **1,664.0** | 3,604.7 | **3,124.4** |
  | total TFP ms (med) | 397.5 | **231.8** | 910.2 | **229.6** | 557.3 | **308.0** | 820.5 | **561.8** |
  | online replay ms (med) | 279.9 | **76.2** | 632.1 | **94.0** | 324.0 | **98.6** | 424.1 | **250.6** |
  | MAE | 4.5e-4 | **3.6e-4** | 7.8e-4 | 8.1e-4 | 1.8e-5 | 5.1e-5 | 1.1e-4 | 1.2e-4 |
  | Max error | 7.6e-3 | **1.1e-3** | 6.4e-3 | **2.7e-3** | 1.8e-4 | **1.2e-4** | 5.8e-2 | 5.8e-2 |

  **$N = 1{,}000$ elements:**
  - GeLU: online replay **12.3 ms** vs `sigma` 21.3 ms ($1.7\times$ speedup); key **1,320 B** (down from earlier 18,544 B); max error $1.1\times 10^{-3}$ vs $7.0\times 10^{-3}$.
  - Exp: online replay **14.0 ms** vs `sigma` 30.1 ms ($2.1\times$ speedup); key **1,664 B** (down from earlier 22,144 B); max error $1.2\times 10^{-4}$ vs $1.7\times 10^{-4}$.

  Of the 1,320 B GeLU key (11% smaller than `sigma`'s 1,488 B), 616 B is one 14-level vector DCF ($16\text{ B seed} + 14 \times (16\text{ B seed CW} + 24\text{ B value CW}) + 24\text{ B } g_{\text{cw}} + 16\text{ B } \rho\text{ shares} + 1\text{ B control bit}$) and 704 B is the ARS truncation key. On $\exp$, the 1,664 B key (22% smaller than `sigma`'s 2,144 B) consists of 832 B for the 19-level vector DCF and 832 B for ARS truncation.
- **Comparison with FuseFSS's reported numbers.** With cyclic telescoping and coarse interval indexing, PriX's `fusefss` now achieves **smaller keys** than `sigma` ($0.89\times$ on GeLU, $0.78\times$ on $\exp$), $3.5\times$ to $7\times$ less online communication, $6.7\times$ lower max GeLU error, and $3.3\times$ to $6.7\times$ faster online CPU evaluation. However, the true per-element 2PC spline key (1,320 B) is still larger than FuseFSS App. B.3's claimed $4.96$--$6.25\times$ key reduction over SIGMA. That claim stems from the artifact's hard-coded 92.125 B/elem formula in `scripts/compare_activation_fair.py` (which assumes a degree-0, 8-bit, 256-interval gate without ARS truncation key and with a single scalar mask shared across the batch).
- Separately, `mode="fss"` (Wave indexing + PriX's Chebyshev-node splines + deferred shift + wide-domain slope fix) was measured earlier at 127 ms on GELU and 266 ms on Softmax (3x–10x faster wall clock than `fusefss`, 2.5x–4x smaller keys, halved rounds/bytes, and 3x–7x higher accuracy). This comes from an earlier draft of this note and was not re-measured here.

### Inferences
- In the semi-honest dealer-assisted GPU 2PC line, SIGMA remains the reference baseline in 2026. Its 2026 successor FuseFSS gets about 1.2-1.5x from compiler fusion, not from a new cryptographic primitive.
- The main new research direction in FSS 2PC since 2025 is **active security** (Shark, then LightShark), not raw semi-honest speed.
- SHAFT's 1.8-2.4x over SIGMA is a CPU/LAN-vs-GPU comparison of uncertain like-for-like fairness; the setup was not verified. FuseFSS says it could not run SHAFT on its GPU and treats it as orthogonal ([arXiv HTML](https://arxiv.org/html/2606.09551)).
- SHAFT is built on CrypTen, so it likely relies on CrypTen's TTP-style correlated-randomness provider (a dealer). This is unverified: neither the README nor the abstract states it.

### Gaps
- Shark's transformer-level numbers (BERT, GPT) and full threat-model details: the ePrint PDF returned 403.
- SHAFT's exact threat model, truncation scheme, hardware and absolute timings: the NDSS PDF could not be parsed.
- Wave's threat model and dealer assumption, any end-to-end LLM numbers, and a Wave code repository: none found.
- No systematic Semantic Scholar or Google Scholar citation crawl of SIGMA or Wave was done. Other 2025-2026 FSS-transformer papers, especially Chinese-venue and IEEE TIFS/TDSC journal papers, may be missing. A patent (CN122394796A) describes an FSS transformer inference method with range LUTs for softmax and GeLU ([patsnap](https://eureka.patsnap.com/patent-CN122394796A)), but it was not examined.

## Q2. New techniques for truncation, comparison, LUT evaluation, softmax and normalization in this setting

### Takeaway
- **Compiler and batching:** FuseFSS turns each scalar nonlinearity into one packed DCF-style comparison plus one vector interval lookup on the masked value.
- **Authenticated DCF:** Shark, then the Grotto-style authenticated DCF in LightShark.
- **Compressed LUTs:** Wave's DWT compression with deterministic or Grotto-parity truncation.
- **Constant-round softmax:** SHAFT, via clipping and an ODE characterization.
- **Constant-round comparison:** a non-FSS secret-sharing protocol (Lu et al., USENIX Security 2025).

### Cited Findings
- **FuseFSS gate template.**
  - Each operator is specified by an interval partition, low-degree polynomial pieces and the predicate bits it needs.
  - The compiler emits two batched FSS evaluations on x̂ = x + r mod 2^n: one packed comparison returning XOR shares of all predicate bits, and one vector interval lookup returning additive shares of the active coefficients and constants.
  - Post-processing uses Beaver multiplications, AND gates and B2A/A2B.
  - Interval boundaries are translated into x̂-space, with secret-shared carry bits.
  - Shapes are padded so that key length does not leak the mask.
  - — [arXiv HTML](https://arxiv.org/html/2606.09551)
- **FuseFSS coverage and gate-level gains.** It covers activations (spline GeLU/SiLU), nExp, reciprocal, rsqrt and truncation/ARS, with extra per-interval constants for fused truncation corrections. Softmax is nExp plus reciprocal; max stays a standard subprotocol. Gate-level results: 1.64-2.46x faster, about 24% less communication, 4.96-6.25x smaller per-gate keys. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- **Authenticated Grotto-style DCF (LightShark).** It keeps Grotto's half-size DCF keys while adding active security; the authors note that extending Grotto to the malicious setting was previously open. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- **Shark's interactive FSS.** It mixes Boolean and arithmetic values in FSS protocols to reduce correlated randomness and rounds under active security. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- **Wave's DWT-compressed LUTs.** Function tables are compressed with DWT, then evaluated with FSS. Truncation is handled by FSS-based deterministic truncation or avoided via Grotto segmentation parity. — [ePrint 2025/013](https://eprint.iacr.org/2025/013); [Nillion blog](https://nillion.com/news/from-ripple-and-curl-to-wave/)
- **SHAFT's constant-round softmax and Fourier GELU.** Softmax is constant-round via input clipping and an ODE characterization; GELU uses a Fourier-series-friendly characterization. — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324)
- **Constant-round 2PC equality and comparison** (Lu, Kang, Zhang et al., USENIX Security 2025).
  - Uses an online/offline design. For 32-bit inputs, online communication is 76 bits for equality testing and 384 bits for comparison.
  - Claims about 9x faster equality testing than Guo et al. The baseline venue is labelled differently across versions (CCS 2020 vs EUROCRYPT 2023).
  - — [USENIX](https://www.usenix.org/conference/usenixsecurity25/presentation/lu); [ePrint 2024/949](https://eprint.iacr.org/2024/949)
  - Follow-up ePrint 2026/808 (Nuida and Ohata) says that comparison needs 3 rounds and proposes a 2-round secret-sharing comparison. — [ePrint 2026/808](https://eprint.iacr.org/2026/808)
- **Guo et al. (arXiv 2509.01178, Sep 2025).** A 2PC framework that relaxes the input bound of USENIX'25 signed-integer reconstruction from |x| < L/3 to |x| < B ≤ L/2.
  - Functions: integer division, sin, and e^(-x).
  - For e^(-x): about 31% of the communication, up to 5.53x faster than SirNN and 3.09x faster than BOLT, with max ULP error 1.435.
  - It does not compare against SIGMA and has no transformer benchmarks.
  - — [arXiv 2509.01178](https://arxiv.org/abs/2509.01178)

### Inferences
- The convergent pattern is "masked-value opening, then a few batched DCF/interval-containment calls, then polynomial post-processing". This matches SIGMA/Pika-style designs, and FuseFSS generalizes it as a compiler target.
- That pattern is relevant to PriX's own `sigma` and `wave` modes.
- Secure faithful or deterministic truncation, as opposed to local truncation, is now the default assumption in this line: SIGMA, Wave and FuseFSS all treat truncation as an explicit FSS gate.

### Gaps
- No 2025-2026 paper was found dedicated specifically to LayerNorm/RMSNorm or rsqrt under FSS beyond FuseFSS's generic rsqrt gate.
- No dedicated new FSS truncation paper from 2025-2026 was found.
- Mixed-ring or bitwidth-reduction work in the FSS setting was not found in this search budget.

## Q3. LLM-specific work: autoregressive decoding, KV cache, long context, Llama scale, quantization

### Takeaway
Llama-scale FSS 2PC results exist, but mainly as SIGMA-relative end-to-end prefill latencies:
- FuseFSS: LLaMA-7B and LLaMA-3.1-8B at sequence lengths up to 64.
- SIGMA: LLaMA2-13B, a pre-2025 baseline.

No 2025-2026 FSS/dealer 2PC paper was found that targets KV-cache decoding, long context or quantized LLMs specifically.

### Cited Findings
- FuseFSS LLaMA-7B and LLaMA-3.1-8B: about 5.5-11 s per inference at sequence lengths 16-64 on Blackwell GPUs. Keys are streamed from host memory because of their size; BERT-base keys alone are 13.7 GB at sequence length 128. — [arXiv HTML](https://arxiv.org/html/2606.09551)
- MPCache (arXiv 2501.06807) studies MPC-friendly KV-cache eviction for private LLM inference. Its design was not verified; only its reference list was surfaced. — [arXiv 2501.06807](https://arxiv.org/pdf/2501.06807)
- "Confidential Prompting" (arXiv 2409.19134) formulates the decode phase as 2PC based on online softmax, with a private per-user KV cache. It is a TEE/2PC hybrid rather than FSS. — [arXiv 2409.19134](https://arxiv.org/html/2409.19134v4)

### Inferences
- FSS key material (tens of GB per BERT-large or GPT-Neo pass) is the practical barrier to long-context and many-token decoding under a dealer model. FuseFSS's 20-24% key reduction and host streaming address this only partly.

### Gaps
- No verified 2025-2026 FSS 2PC result on multi-token generation latency, KV-cache reuse across decode steps, or quantized (int4/int8) LLMs.
- MPCache's protocol substrate was not verified.

## Q4. Impact: top venues vs arXiv-only

### Takeaway
- **Peer-reviewed at top venues:** Wave (PoPETs 2025), SHAFT (NDSS 2025), Shark (IEEE S&P 2025), FuseFSS (ICML 2026), and the Lu et al. comparison primitive (USENIX Security 2025).
- **Under review:** LightShark (CCS 2026 major revision).
- **Preprint only:** Guo et al. (arXiv 2509.01178).

### Cited Findings
- Shark: IEEE S&P 2025. — [dblp](https://dblp.org/rec/conf/sp/GuptaC0K025)
- SHAFT: NDSS 2025. — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324)
- Wave: PoPETs. — [ePrint 2025/013](https://eprint.iacr.org/2025/013)
- FuseFSS: ICML 2026. — [arXiv](https://arxiv.org/abs/2606.09551)
- LightShark: CCS 2026, major revision. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Lu et al.: USENIX Security 2025. — [USENIX](https://www.usenix.org/conference/usenixsecurity25/presentation/lu)
- A SoK, "SoK: Private Transformer-Based Model Inference" (ePrint 2026/491; major revision at USENIX Security), re-benchmarks representative systems under standardized configurations and checks their reproducibility. It is a useful cross-check source; its tables were not extracted. — [ePrint 2026/491](https://eprint.iacr.org/2026/491)
- Survey: "Private Transformer Inference in MLaaS: A Survey" (arXiv 2505.10315). — [arXiv](https://arxiv.org/pdf/2505.10315)

### Inferences
- **Most impactful for the FSS/dealer line:** Shark, because it opens the malicious-security FSS lineage at S&P and already has a CCS follow-up, and SHAFT, which is NDSS, has open code, and explicitly beats SIGMA.
- **Most directly relevant to semi-honest GPU performance:** FuseFSS, because it has code and is built on SIGMA.

### Gaps
- Citation counts were not collected.

### See also (out of scope: hybrid HE+MPC, 3PC/RSS, HE-only, obfuscation; listed only)
- **Mosformer**: maliciously secure 3PC transformer inference, CCS 2025. Uses verifiable DPFs for comparison and LUTs for GELU, softmax and LayerNorm. — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510.pdf)
- **Nimbus**: 2PC, client holds input and server holds model, semi-honest; targets softmax and GELU (likely HE-based linear layers, unverified). — [ePrint 2025/2250](https://eprint.iacr.org/2025/2250.pdf); [arXiv 2411.15707](https://arxiv.org/pdf/2411.15707)
- **BumbleBee**: HE+2PC, NDSS 2025. — [ePrint 2023/1678](https://eprint.iacr.org/2023/1678.pdf)
- **EncryptedLLM**: CKKS on GPU for GPT-2. — [ePrint 2026/105](https://eprint.iacr.org/2026/105.pdf)
- **ROSETTA**: hybrid CKKS/TFHE LLM decoding. — [arXiv 2609.16915](https://arxiv.org/pdf/2609.16915)
- **Comet**: activation-sparsity private LLM inference. — [arXiv 2505.07239](https://arxiv.org/pdf/2505.07239)
- **Shuffling-defense insecurity**: "On the (In-)Security of the Shuffling Defense in the Transformer Secure Inference". — [arXiv 2605.04901](https://arxiv.org/pdf/2605.04901)
- **KV-cache obfuscation and attacks**: KV-Cloak (NDSS 2026) and GELO (arXiv 2603.05035). — [NDSS 2026](https://www.ndss-symposium.org/wp-content/uploads/2026-f258-paper.pdf); [arXiv 2603.05035](https://arxiv.org/pdf/2603.05035)

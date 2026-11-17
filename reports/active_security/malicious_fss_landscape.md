# Actively/maliciously secure FSS inference vs. SHARK: landscape and improvement avenues (as of Nov 2026)

Source note: the full PDFs of SHARK (ePrint 2025/716), LightShark (ePrint 2026/1487), Mosformer (ePrint 2025/1510) and SMASH (USENIX Security 2026 prepub) were read in full text (ePrint direct access returned 403; copies fetched via web.archive.org). Numbers below are quoted from those texts unless noted.

## Q1. Prior and follow-up malicious FSS works: what each improved

### Takeaway
SHARK (S&P 2025) is the first implemented actively secure FSS inference system, but it is **active security against one of two computing parties with a trusted (semi-honest, non-colluding) dealer**; it does not verify dealer keys. Its key trick is authenticating n-bit *masked* values (instead of masking (n+s)-bit authenticated values as in Boyle et al. EUROCRYPT 2021), so FSS keys stay over n-bit domains. The only direct follow-up found, LightShark (CCS 2026 major revision), replaces SHARK's authenticated DCF with an authenticated Grotto/Half-Tree-style DCF (half the key size) and reports 1.49-2.69x speedups and ~68% smaller preprocessing on BERT-base. Verifiable DPF/sketching lines (Poplar, de Castro-Polychroniadou, Pika, Mosformer, VeriFSS) address a *different* threat (malicious key generator / malicious server in a 3-party or dealer-free setting).

### Cited Findings
**SHARK (Gupta, Chandran, Gupta, Katz, Sharma; IEEE S&P 2025)** — [ePrint 2025/716](https://eprint.iacr.org/2025/716); code [github.com/kanav99/shark](https://github.com/kanav99/shark)
- Threat model: "we assume a trusted dealer who provides input-independent preprocessing material"; dealer modeled as ideal F_dealer, instantiable by "specialized secure-computation protocols run as part of a preprocessing phase", "an external trusted party", or trusted hardware. Adversary statically corrupts one of the two parties and deviates arbitrarily. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Authentication: SPDZ2k-style arithmetic MACs, with global keys ∆A ∈ Z_{2^s} and boolean MACs (Frederiksen et al.) with ∆B ∈ {0,1}^κ. Arithmetic masks are sampled in Z_{2^{n+s}}; parties hold n-bit masked wire values x̂ = x + r_in mod 2^n, and each gate's (I)FSS key outputs shares of ỹ ‖ ∆A·ỹ in Z_{2^{n+s}}. Parties exchange ỹ shares (in Z_{2^{n+s}}) and defer tag checks to a batch MAC check at the end (separate arithmetic and boolean checks; output opening uses another batch check). — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Prior approach (Boyle et al. [6], EUROCRYPT 2021 "FSS for mixed-mode and fixed-point"): masked authenticated values in the larger ring, FSS run twice (value and tag) on (n+s)-bit inputs; not applicable to bitwise ops/boolean values; unimplemented. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- "Interactive FSS" (IFSS): FSS generalized to allow interaction plus an AUX output of opened values and their tags, which are batch-checked at the end. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Concrete per-op cost (Table 1, n=64, s=64, κ=40, λ=126, ñ=n+s=128):
  - ReLU: SHARK 126 AES calls, 129 bits comm, 11,879 bits preprocessing, 2 rounds; Boyle et al. [6] 1536 AES, 128 bits, 83,838 bits, 1 round; Escudero et al. [29] 621 bits, 18,459 bits, O(log n) rounds.
  - ARS (truncation, f=16): SHARK 160 AES, 130 bits, 14,960 bits, 2 rounds; [6] 512 AES, 128 bits, 49,790 bits, 1 round.
  - ReluARS: SHARK 288 AES, 131 bits, 16,537 bits, 2 rounds; [6] 2048 AES, 256 bits, 133,628 bits, 2 rounds.
  - Spline (m=19 intervals, degree 2): SHARK 4,864 AES, 512 bits, 27,262 bits, 2 rounds; [6] 282,112 AES, 128 bits, 1,928,318 bits, 1 round; [29] 7,703 bits comm, 338,433 bits prep.
  - Headline: up to 70x less preprocessing and 58x fewer AES calls than [6] "while keeping the online communication and round complexity nearly the same (at most one extra round)"; up to 15x less communication than [29]. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Spline construction: one DCF key keyed on r_in, evaluated at 2 public shifted boundaries per interval to get a 1-hot interval vector u; dot product selects masked polynomial coefficients, which are opened and evaluated on the masked input. SHARK notes Grotto gives m-independent spline cost semi-honestly but "it is not known how to extend Grotto to the malicious setting". — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- LUT: FSS LUT with preprocessing n(λ+2)+λ+4(ℓ+s) bits and (2+⌈2(ℓ+s)/128⌉)·2^n−2 AES calls; "Pika shows an FSS scheme for look-up tables in a stronger threat model where the dealer can be malicious. Our protocol is equivalent to theirs if the dealer-specific checks are removed." — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Reciprocal (for softmax): SIGMA-style float conversion; sign/abs, clip |x| to (0, 2^{2f}], LUT on mantissa only; LUT of size 128 at n=64; fint=20. First actively secure FSS reciprocal. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Parameters: n = s = 64, κ = 40, fixed-point precision 16 (all benchmarks use a 64-bit ring). — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Evaluation: CPU only (C++, OpenMP, Eigen, cryptoTools AES-NI), 2 machines x 4 threads AMD Epyc 7742; LAN 9.4 Gbps/0.05 ms; WAN 320 Mbps/60 ms. Nonlinear microbenchmarks 12-20x faster, 4.8-33x less comm than [29]; end-to-end CNNs 4.2-320x less comm, 11-115x faster LAN, 31-2352x WAN. VGG16: 3,000.91 MB online comm, 66.70 s LAN, 76 rounds, 34,852 MB preprocessing. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Transformer result: BERT-Base *using the MPCFormer architecture* (GeLU replaced by a quadratic, softmax exponentials replaced by ReLUs); 128 tokens: 41 s LAN, 2.7 GB. vs MPCFormer/CrypTen: 1.04x less comm, 3x faster. vs SIGMA: "roughly 2× slower and communicates roughly 3× more". Abstract/intro: "less than 3× overhead compared to ... SIGMA". — [ePrint 2025/716](https://eprint.iacr.org/2025/716)

**LightShark (Zeng, Feng, He, Luo — Wuhan University; ePrint 2026/1487, CCS 2026 major revision)** — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Same threat model as SHARK: "secure two-party computation with a trusted dealer, as in Shark"; adds an appendix instantiating F_dealer via 2PC; online protocol adapted from TurboSPDZ. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Technique: authenticated DCF on a correlated GGM (cGGM) tree from Half-Tree (EUROCRYPT 2023), authenticating tree nodes with IT-MACs "without any additional increase in key size". Key sizes (Table 1): LightShark (n+1)·λ; Shark-DCF (n+1)(λ+κ+1)+2n; Boyle-DCF (n+1)(λ+n+s)+2n; semi-honest Grotto-DCF (n+1)·λ+2λ−2. Up to 66.15% key-size reduction vs SHARK. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Microbenchmarks (Table 4): DReLU 10^6 inputs: SHARK 0.473 s LAN / 1.876 s WAN, 1550.7 MB prep, 11.44 MB comm; LightShark 0.252 / 1.436 s, 1016.6 MB prep, same 11.44 MB comm. Reciprocal (10^4): SHARK 0.393 s, 85.42 MB prep, 2.54 MB comm; LightShark 0.144 s, 43.29 MB, 0.992 MB. Sigmoid (10^4): semi-honest Grotto 0.136 s, 6.86 MB prep, 0.687 MB comm; SHARK 0.188 s, 35.67 MB, 1.87 MB; LightShark 0.148 s, 35.06 MB, 0.99 MB. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Inference (Table 6, CPU for SHARK/LightShark, GPU for SIGMA):
  - BERT-base 128 tokens: SIGMA (GPU, passive) 3.08 s LAN / 11.8 s WAN, 0.99 GB online, 12.83 GB offline; SHARK 50.58 s / 160.7 s, 1.43 GB online, 50.5 GB offline, 477.3 s dealer time; LightShark 18.8 s / 107.9 s, 1.38 GB online, 15.88 GB offline, 75.1 s dealer time.
  - GPT2-base 64 tokens: SIGMA GPU 2.05 s, 0.37 GB online, 6.8 GB offline; LightShark 10.9 s, 0.6 GB, 8.11 GB; Mosformer (3PC active) 39.26 s, 3.07 GB.
  - BERT-large 128 tokens: SIGMA GPU 7.4 s, 2.64 GB / 40.44 GB; LightShark 59.1 s, 3.7 GB / 46.8 GB.
  - CNNs: speedup over SHARK up to 1.49x, preprocessing reduced up to 31%; online comm identical to SHARK. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Uses MPCFormer/SIGMA/SHARK-style approximations for softmax, GELU, sqrt, reciprocal. Code: github.com/Crypto-Lab-WHU/LightShark-Opensource. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Note a discrepancy: SHARK reports BERT-base 41 s / 2.7 GB; LightShark's rerun of SHARK reports 50.58 s and 1.43 GB online (2.7 GB may count both directions; not confirmed). — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)

**Verifiable DPF / sketching line (malicious key generator or malicious server)**
- Boneh, Boyle, Corrigan-Gibbs, Gilboa, Ishai, "Lightweight Techniques for Private Heavy Hitters" (Poplar, IEEE S&P 2021): two-server system protecting client privacy against arbitrary misbehavior of one server, no public-key crypto beyond channels and no general MPC; 200 most popular of 400,000 256-bit strings in 54 min. — [ePrint 2021/017](https://eprint.iacr.org/2021/017)
- de Castro & Polychroniadou, "Lightweight, Maliciously Secure Verifiable Function Secret Sharing" (EUROCRYPT 2022): symmetric-key-only DPF verification; performance "comparable with state-of-the-art non-verifiable DPF"; batch-verifying polynomially many DPF shares costs the same communication as one pair; claimed first DPF verification secure with a malicious server. — [ePrint 2021/580](https://eprint.iacr.org/2021/580)
- Pika (Wagh, PoPETs 2022): FSS LUTs over rings; malicious extension in the honest-majority setting via a sketching protocol over rings (Schwartz-Zippel over rings); 3 rounds semi-honest / 4 malicious; 54-121x lower communication than prior art. — [ePrint 2022/826](https://eprint.iacr.org/2022/826); [PoPETs](https://petsymposium.org/popets/2022/popets-2022-0113.php)
- Mosformer reports that Pika's LUT key validation is over Z_{2^{ℓ+t}} (t a security parameter), giving O(2^{ℓ+t}) offline cost; Mosformer validates over Z_{2^ℓ} and is up to 207.8x faster offline (LAN, 10^5 inputs: 284.9 s vs 1.37 s), with somewhat higher online comm (5.34 vs 2.29 MB). — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
- VeriFSS (Xue et al., NUDT; ePrint 2026/1697, preprint Aug 2026): dealer-free 2PC FSS key generation actively secure against one malicious party; two rounds, 5 field elements per party per level; certification O(n); certified DPF keys 5.4% larger than semi-honest dealer-free baseline at n=16; 1,282 bytes certification traffic per instance; extends to comparison functions, Z_{2^k} payloads, and lifts Boyle et al. EUROCRYPT 2021 gates (interval containment, ReLU, LUT). Admits a single-bit selective-failure leakage. No ML evaluation. — [ePrint 2026/1697](https://eprint.iacr.org/2026/1697)
- NDSS 2025 "Distributed Function Secret Sharing and Applications": dealer-less DPF/DCF key generation, semi-honest; malicious security left as future work (per search snippet, not read in full). — [NDSS 2025](https://www.ndss-symposium.org/wp-content/uploads/2025-2233-paper.pdf)
- Ji, Zhang, Zhou, Ren (ePrint 2024/937) found a soundness flaw (missing β validation) in a DPF-with-constraints scheme (Servan-Schreiber et al., S&P 2023): a caution that verification details are fragile. — [ePrint 2024/937](https://eprint.iacr.org/2024/937)

### Inferences
- SHARK/LightShark do not remove the trusted dealer; they only add active security among the two evaluators. A PriX analogue would be "semi-honest non-colluding dealer + actively secure evaluators", which is a strict extension of PriX's current TTP model, not a different trust base.
- The improvement frontier SHARK left open (Grotto-style malicious DCF) has been taken by LightShark; the next obvious gaps are (a) malicious Grotto-style *spline/LUT* with m-independent cost, (b) GPU implementations (both are CPU-only), (c) real (non-MPCFormer) GeLU/softmax/LayerNorm, and (d) smaller rings.
- Verifiable-DPF techniques (de Castro-Polychroniadou, Pika sketching, VeriFSS) are the toolbox for removing the trusted-dealer assumption, but none has been applied to end-to-end 2PC transformer inference.

### Gaps
- Orca (S&P 2024), Grotto (CCS 2023) and Doerner-shelat (CCS 2017, distributed DPF keygen) primary texts were not fetched; only mentioned via SHARK/LightShark citations. Doerner-shelat's malicious keygen cost is not reported here.
- No Semantic Scholar "cited by" crawl of SHARK was possible; other citing papers (e.g. Chinese journals) may be missing. "Mario" (a candidate comparison system) was not found.

## Q2. Malicious secure Transformer inference not based on 2PC FSS, and overheads vs. semi-honest

### Takeaway
Non-FSS actively secure transformer inference is dominated by 3PC honest-majority (Privformer, Mosformer) and dishonest-majority multi-party (MD-ML, SMASH). Reported malicious-vs-semi-honest overheads range from ~2-3x (SHARK vs SIGMA) to 7-16x runtime and ~4x comm (SMASH, own semi-honest variant). Mosformer claims online parity with semi-honest 2PC/3PC systems (BOLT, BumbleBee, SHAFT, PUMA, Ditto) mostly via mixed bitwidths and VDPF LUTs. No actively secure 2PC transformer runs the real GeLU/softmax at SIGMA's accuracy on GPU.

### Cited Findings
- **Mosformer** (Cheng et al., Xidian/NUS; ACM CCS 2025): first maliciously secure 3PC framework for large transformers, honest majority; (3,2)-replicated sharing, Falcon-style linear layers; VDPF-based constant-round DReLU (18 rounds, 24ℓ−8 bits per comparison at ℓ=32, 1.6x fewer rounds and 3.9x less comm than Falcon) and VDPF LUT; protocols for inverse, rsqrt, GELU, softmax, LayerNorm. Mixed moduli: linear Z_{2^64} f=16; softmax/rsqrt Z_{2^32} f=12; ReLU/GELU Z_{2^16} f=6. Claims 3.4-5.3x faster and 1.8-4.3x less comm than Privformer/Falcon, and 1.2-9x lower online time than semi-honest BOLT, BumbleBee, SHAFT, PUMA, Ditto; utility loss within 2%. Code: github.com/XidianNSS/Mosformer. — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510); [ACM DL](https://dl.acm.org/doi/10.1145/3719027.3765028)
- Mosformer reports Privformer (EuroS&P 2023, 3PC malicious honest majority) "is approximately 5× slower" than its semi-honest counterpart and uses ReLU-based attention. — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
- LightShark's table: Mosformer GPT2-base 64 tokens 39.26 s LAN, 98.89 s WAN, 3.07 GB; BERT-base 59.47 s / 143.02 s, 4.6 GB (taken from Mosformer paper; different network). — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- **SMASH** (Lv et al., USENIX Security 2026): dishonest-majority malicious hybrid MPC for LLMs, dealer-free, DFT-based rotation + lightweight ZKPoK for LUT-style nonlinearities (SM-LUT), 24-bit fixed point with 16 fractional bits, ElGamal threshold HE over BLS12-381. Up to 18.9x faster and 103x less comm than MP-SPDZ / MD-ML. Malicious vs own semi-honest variant: nonlinear time 7x/15x/16x (Tiny/Base/Large) and 4x communication; for Qwen3-0.6B ops, 0.2-15.6x runtime and 4x comm (e.g. softmax 4.18 s/10 MB malicious vs 0.381 s/2 MB semi-honest). Table 2 (10^4 inputs): SHARK 2PC GeLU 0.018 s LAN / 0.324 MB, ReLU 0.162 MB, softmax 0.487 MB — "SHARK attains the lowest online latency and communication in 2PC, but relies on a trusted dealer". MD-ML ReLU 0.378 s / 19.985 MB. — [USENIX Security 2026 prepub](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_lv.pdf)
- MD-ML (USENIX Security 2024; malicious dishonest majority with dealer): SHARK says MD-ML uses insecure local truncation; on AlexNet MD-ML has 1.6x more comm and is 2.65x slower (LAN) than SHARK. LightShark: 6.33x LAN / 45.8x WAN faster than MD-ML on AlexNet. — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Escudero et al. (CRYPTO 2020, MP-SPDZ, SPDZ2k-style): ReLU needs Θ(log n) rounds, 7n+3s bits comm; splines Θ(d+log n) rounds, Θ((m+d)(n+s)) bits. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- SIMC++ (one-sided: malicious client, semi-honest server): SHARK has 8x (M1) and 16x (M2) less comm. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)

### Inferences
- Order of overhead: 2PC FSS-with-trusted-dealer active security ≈ 2-6x over SIGMA (SHARK CPU vs SIGMA GPU ~16x wall-clock in LightShark's table, but ~2x in SHARK's own like-for-like statement); dealer-free/ZK-based active security ≈ 7-16x over semi-honest.
- Mosformer's "parity with semi-honest" comes largely from aggressive bitwidth reduction (16-bit GELU with 6 fractional bits) and from comparing against slower HE/OT semi-honest baselines, not against SIGMA.

### Gaps
- Swift, Tetrad, Fantastic Four, Piranha: not researched in depth (time budget); they are CNN/general honest-majority 3PC/4PC frameworks without transformer-specific results found here. Ditto, Nimbus, SecFormer, MPCFormer, PUMA are semi-honest (per Mosformer's comparison table); no malicious variants of PUMA/SecFormer were found.
- No actively secure 2PC *LLaMA-scale* result found; SMASH reports Qwen3-0.6B primitives only, not end-to-end timings.

## Q3. Improvement avenues for FSS nonlinearities that transfer to the malicious setting, and their cost

### Takeaway
Inside SHARK's framework, any FSS gate whose output is "masked value + authenticated tag in Z_{2^{n+s}}" transfers with little change: LUTs (SHARK's own LUT = Pika minus dealer checks), splines (one DCF key reused across intervals), and fused gates (ReluARS). The costs that grow under malicious security are (i) every arithmetic payload widens from n to n+s bits (2x at n=s=64) and (ii) DCF keys carry an extra κ-bit boolean MAC per level (removed by LightShark). Smaller rings and LUT-heavy designs therefore pay proportionally more for the s-bit slack unless s is decoupled from n.

### Cited Findings
- SHARK's design keeps FSS domains at n bits; only payloads are in Z_{2^{n+s}} — so LUT/DPF/DCF *evaluation* cost is unchanged except for wider payload words: LUT AES calls (2+⌈2(ℓ+s)/128⌉)·2^n−2. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- SHARK's spline cost scales with m (4mn AES, n(λ+2ñ)+6dñ prep bits); semi-honest Grotto is m-independent; LightShark's malicious Grotto-style DCF supports ReLU, spline and truncation with half-size keys. — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Gate-level costs vs semi-honest Grotto (10^4 inputs): sigmoid prep 35.06 MB (LightShark) vs 6.86 MB (Grotto) = 5.1x; online comm 0.99 vs 0.687 MB = 1.44x. RSqrt: 27.18 vs 7.2 MB prep (3.8x), 0.801 vs 0.687 MB comm (1.17x). Tanh: 43.9 vs 6.86 MB (6.4x), 1.125 vs 0.687 MB (1.64x). — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- Mixed bitwidths under malicious security: Mosformer runs GELU in Z_{2^16} (f=6), softmax in Z_{2^32} (f=12) with secure modulus conversion; VDPF key validation over Z_{2^ℓ} rather than Z_{2^{ℓ+t}} is what makes LUTs cheap offline. — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
- Semi-honest FSS nonlinearity advances that are candidates for transfer: FuseFSS (ICML 2026) compiles each scalar nonlinearity to one packed comparison + one vector interval lookup, reporting 1.24-1.50x end-to-end over SIGMA, 1.64-2.46x faster gates, 4.96-6.25x smaller per-gate keys (semi-honest). — [arXiv 2606.09551](https://arxiv.org/abs/2606.09551)
- SHAFT (NDSS 2025): constant-round softmax (clipping + ODE characterization) and Fourier GELU, semi-honest. — [ePrint 2025/2324](https://eprint.iacr.org/2025/2324); [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Wave (PoPETs 2025): DWT-compressed LUTs evaluated with FSS; semi-honest. — [ePrint 2025/013](https://eprint.iacr.org/2025/013)
- SHARK/LightShark transformer runs use MPCFormer-style approximations (quadratic GeLU, ReLU-based softmax), not exact GeLU/softmax, so their accuracy is that of a distilled model. — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)

### Inferences
- Concrete avenues where a protocol could beat SHARK on transformers:
  1. Exact (non-MPCFormer) GeLU/SiLU via a single-DCF-key spline or Wave/FuseFSS-style compressed LUT with authenticated payloads: online cost ≈ one opening of (ℓ+s)-bit words; avoids distillation.
  2. Small-domain LUTs (8-16-bit inputs after secure truncation) with authenticated outputs: EvalAll cost is 2^n·(few AES), payload widening is the only malicious overhead; SHARK's reciprocal already uses a 128-entry LUT.
  3. Decouple MAC slack from ring width: SPDZ2k needs s ≈ 64 bits on top of n; with small n (16-32 bits) payloads triple or quintuple. Using field-based MACs or boolean-only MACs for LUT outputs might reduce this (not evaluated in sources).
  4. GPU implementation: SIGMA GPU is ~6x faster than LightShark CPU on BERT-base (3.08 s vs 18.8 s LAN) with similar online comm (0.99 vs 1.38 GB), suggesting a GPU actively secure FSS system with LightShark keys could approach ~1.5-2x of SIGMA.
  5. Preprocessing size is the dominant malicious cost (SHARK BERT-base 50.5 GB vs SIGMA 12.83 GB; LightShark 15.88 GB): key-compression (Half-Tree/cGGM, packed comparisons à la FuseFSS) matters more than online bytes.
- Any of these still inherits the trusted-dealer assumption unless combined with VDPF/sketching or dealer-free keygen (VeriFSS), whose ML-scale costs are unknown.

### Gaps
- No published malicious version of Wave, SHAFT, or FuseFSS was found.
- No source quantified malicious iDCF (interactive DCF) variants beyond SHARK's IFSS definition.
- No source evaluated smaller s (e.g. s=40) with SPDZ2k for FSS inference accuracy/security trade-offs.

## Q4. Cost of malicious security in FSS: where SHARK's overhead comes from

### Takeaway
SHARK's overhead over semi-honest FSS decomposes into: (1) MAC ring expansion — every opened arithmetic value is (n+s) = 128 bits instead of 64 (≈2x online bytes for arithmetic openings; boolean openings are unchanged at 1 bit plus κ-bit tags kept local); (2) DCF key growth from boolean IT-MACs in the leaves/levels — (n+1)(λ+κ+1)+2n vs (n+1)λ+2λ−2 bits (~1.3x+), plus extra keys for authenticated selection/tags; (3) one extra round per gate in some gates (IFSS interaction); (4) final batch MAC checks (amortized, negligible). Dealer key verification is *not* part of SHARK's cost because the dealer is trusted.

### Cited Findings
- SHARK ReLU online comm ñ+1 = 129 bits at n=s=64 (vs ~n+1 for a semi-honest masked opening), 2 rounds vs 1 for Boyle et al. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- SHARK DCF key (n+1)(λ+κ+1)+2n bits vs semi-honest Grotto DCF (n+1)λ+2λ−2 bits; LightShark brings authenticated DCF to (n+1)λ. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- End-to-end BERT-base (LightShark's measurements): online comm SHARK 1.43 GB vs SIGMA 0.99 GB (1.44x); preprocessing 50.5 GB vs 12.83 GB (3.9x); LightShark 1.38 GB / 15.88 GB (1.39x / 1.24x vs SIGMA). LightShark's online comm equals SHARK's on CNNs, so its gains are from key size and AES count, not online bytes. — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- SHARK's own statement vs SIGMA: ~2x slower and ~3x more communication on BERT-Base. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)
- Two-dealer / verified-dealer alternatives: Pika's honest-majority sketching adds one round (3→4) and validates keys over Z_{2^{ℓ+t}}; Mosformer's VDPF validation over Z_{2^ℓ} is 85-208x faster offline than Pika's. VeriFSS dealer-free certification adds ~5.4% key size and ~1.3 KB per instance. — [ePrint 2022/826](https://eprint.iacr.org/2022/826); [ePrint 2025/1510](https://eprint.iacr.org/2025/1510); [ePrint 2026/1697](https://eprint.iacr.org/2026/1697)
- Escudero et al.'s SPDZ2k-based costs grow with s in every comparison (7n+3s bits for ReLU), illustrating that s-bit slack is paid per nonlinear op in non-FSS approaches too. — [ePrint 2025/716](https://eprint.iacr.org/2025/716)

### Inferences
- Rough budget for SHARK BERT-base relative to SIGMA: ~1.4x online bytes (MAC widening on arithmetic openings, partly offset because many openings are boolean) and ~4x preprocessing (DCF key MACs + wider payloads + extra keys); runtime gap is mostly CPU vs GPU plus AES count.
- For PriX: PriX is currently semi-honest with a non-colluding dealer, and its docs state `malicious_audit`/`active_security`/RSS3 are not malicious security ([`AGENTS.md`](../../AGENTS.md)). To "beat SHARK" honestly, PriX would need SHARK-style authenticated masked values (SPDZ2k tags in Z_{2^{n+s}} plus boolean MACs) and IFSS AUX batch checks; then its LUT/spline/Wave methods could carry over with mostly payload-widening cost. Beating SHARK on semi-honest numbers alone would not be a like-for-like comparison.

### Gaps
- No source separates SHARK's runtime into MAC-widening vs key-size vs extra-round components; the decomposition above is analytical from Table 1 and LightShark's tables.
- Exact SIGMA ReLU/truncation key sizes at matched bitwidths were not extracted here, so per-gate semi-honest/malicious ratios are approximate.

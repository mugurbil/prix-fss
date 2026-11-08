# Honest-majority / RSS / SHAFT-style secure Transformer inference and MPC-friendly co-design (Jan 2025 – Nov 2026)

Scope note: budget was about 20 search/fetch calls. Most details below come from arXiv/ePrint abstract pages, not full PDFs, so per-model numbers (sequence lengths, runtimes, accuracy deltas) are often missing and are listed under Gaps. Pre-2025 work is baseline context only.

## Q1. New 3PC / honest-majority Transformer inference protocols (2025–2026) and their claims over PUMA and SHAFT

### Takeaway
I verified few new semi-honest RSS 3PC end-to-end Transformer frameworks from 2025–2026. The flagship 3PC result is **Mosformer (CCS 2025)**, which is *maliciously* secure, uses VDPF-based (FSS) comparison and LUTs, and claims online cost comparable to or better than semi-honest SHAFT, Ditto, BOLT and BumbleBee. Other 2025 3PC work is either a primitive (MIZAR's sign-bit extraction on GPU) or an orthogonal system optimization (MPCache, Comet). PUMA got a 2025 journal version.

### Cited Findings

**Baseline context (pre-2025, or journal re-publication)**
- PUMA (Dong et al., arXiv 2307.12533, 2023) was republished in *Security and Safety* in 2025 (doi 10.1051/sands/2025014). It is semi-honest honest-majority 3PC with a model owner, a client and three non-colluding computing parties. On three Alibaba Cloud servers it generates one LLaMA-7B token in about 200 s for an 8-token input, with 1.794 GB of communication — [PUMA journal](https://doi.org/10.1051/sands/2025014); [arXiv](https://arxiv.org/pdf/2307.12533)
- A 2026 graph analysis tabulates PUMA's per-token cost at the 7–13B scale as 164 s on a 20 Gbps LAN. It projects about 27 min/token at 70B and about 2.6 h at 405B — [Das, Azad, Saxena, arXiv 2610.19607](https://arxiv.org/html/2610.19607)
- The 2024 survey lists PUMA and PrivFormer as 3PC systems using 2-out-of-3 replicated secret sharing with re-sharing, under an honest-majority assumption — [Survey on Private Transformer Inference, arXiv 2412.08145](https://arxiv.org/pdf/2412.08145)
- SHAFT (Kei & Chow, NDSS 2025) is a secret-sharing framework in a two-server (helper-assisted) setting, not 3PC. It claims to outperform SIGMA (PETS'24) and BumbleBee (NDSS'25) — [SHAFT NDSS paper](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf). Das et al. classify SHAFT as "helper-assisted / multi-party MPC relying on non-colluding entities" and place it in their 14-system comparable cluster — [arXiv 2610.19607](https://arxiv.org/html/2610.19607)

**2025–2026 new work**
- **Mosformer: Maliciously Secure Three-Party Inference Framework for Large Transformers.** Authors: Ke Cheng, Yuheng Xia, Anxiao Song, Jiaxuan Fu, Yulong Shen (Xidian), Wenjie Qu, Jiaheng Zhang (NUS). Venue: ACM CCS 2025 (doi 10.1145/3719027.3765028); ePrint 2025/1510 (received 2025-08-22). — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
  - It claims to be the "first maliciously secure 3PC inference framework" that efficiently supports BERT and GPT — [ePrint](https://eprint.iacr.org/2025/1510)
  - Nonlinearities use constant-round comparison and lookup-table protocols built on **verifiable DPFs (VDPF)**, plus optimized modulus conversion — [ePrint](https://eprint.iacr.org/2025/1510)
  - On a vanilla Transformer block it reports up to 5.3x speedup and 4.3x lower communication than prior maliciously secure protocols. On full BERT and GPT-2, its online performance is "comparable or even superior" to semi-honest BOLT, BumbleBee, SHAFT and Ditto — [ePrint](https://eprint.iacr.org/2025/1510)
  - A ResearchGate summary describes it as honest-majority 3PC — [ResearchGate](https://www.researchgate.net/publication/397882164_Mosformer_Maliciously_Secure_Three-Party_Inference_Framework_for_Large_Transformers). The ePrint abstract page itself did not state the majority assumption.
  - The abstract names no PUMA comparison, and the abstract page links no code — [ePrint](https://eprint.iacr.org/2025/1510)
- **MIZAR: Boosting Secure Three-Party Deep Learning with Co-Designed Sign-Bit Extraction and GPU Acceleration.** Authors: Ye Dong (NUS; a PUMA co-author), Xudong Chen, Xiangfu Song, Yaxi Yang, Tianwei Zhang, Jin-Song Dong. Venue: ACSAC 2025; ePrint 2025/1063. — [ePrint 2025/1063](https://eprint.iacr.org/2025/1063)
  - It uses constant-round, DGK-style sign-bit extraction, building on Aegis. A masked randomized list based on a prefix-sum upper bound cuts online communication by up to 50%. GPU work adds fast modular reduction and kernel fusion, plus piecewise-polynomial and Maxpool optimizations — [ePrint](https://eprint.iacr.org/2025/1063)
  - Against Aegis it reports 2–2.5x faster sign-bit extraction with 2–3.5x less communication, 1.5–3.5x gains on nonlinear functions and NNs, and 10–50% GPU memory savings. **The abstract reports no Transformer benchmarks** — [ePrint](https://eprint.iacr.org/2025/1063)
- **3PC FSS for secure Transformer inference (GitHub FLL-jyz/3PC-FSS-for-STI).** This is an open-source 3PC Transformer inference implementation based on function secret sharing, with BERT and GPT-2 tests. I did not identify an associated paper — [GitHub](https://github.com/FLL-jyz/3PC-FSS-for-STI)
- **High-Throughput and Scalable Secure Inference Protocols for Deep Learning with Packed Secret Sharing** (arXiv 2601.13041, Jan 2026). This is an honest-majority, packed-Shamir style, n-party line of work that surfaced in search. I did not fetch it, so its Transformer coverage is unverified — [arXiv 2601.13041](https://arxiv.org/pdf/2601.13041)
- **MPCache** (NeurIPS 2025) and **Comet** (IEEE S&P 2025) are system-level LLM accelerations under MPC, covered in Q3/Q4. Their abstracts do not state the party count.

### Inferences
- Since early 2025, the 3PC frontier has moved toward stronger threat models (Mosformer, malicious) and GPU/primitive engineering (MIZAR), not toward new semi-honest RSS end-to-end LLM frameworks that beat PUMA on the same setting. Mosformer's use of VDPF shows FSS techniques entering the 3PC setting. Inference: honest-majority 3PC lets parties generate DPF keys without a dealer.
- Mosformer's headline comparison is against semi-honest 2PC/helper systems (SHAFT, BumbleBee, BOLT) and Ditto, not PUMA. Threat models differ (malicious 3PC vs semi-honest 2PC), and Das et al. find almost no system pairs directly comparable, so "comparable or superior" should not be read as a like-for-like win.
- The Dong group (PUMA, MIZAR, MPCache, SecP-Tuning co-author) appears to be the main continuation of the SecretFlow-SPU 3PC lineage. That is inferred from shared authorship, not a stated claim.

### Gaps
- I could not confirm any 2025–2026 *semi-honest* RSS 3PC framework claiming end-to-end speedups over PUMA on LLaMA-7B. Search did not surface one; it may exist and be missed within this budget.
- Mosformer's per-model runtime, communication, sequence length and network settings, and any code release, were not on the abstract page.
- I found no SHAFT "successor" paper (constant-round Fourier/ODE-style softmax/GeLU) from 2025–2026. The Semantic Scholar citation lists of PUMA and SHAFT were not crawled.
- Ditto (ICML 2024, quantization-aware 3PC on SPU), SecFormer (2024), PrivFormer (2023) and MPCFormer (ICLR 2023) are pre-2025 baselines I did not re-verify here.

## Q2. New softmax/exp/GeLU/LayerNorm approximation techniques (without retraining)

### Takeaway
Among the 2025–2026 papers I verified, training-free nonlinearity work in the RSS/secret-sharing world centres on **LUT-based approaches** (Mosformer's VDPF LUTs, multi-input LUT softmax for quantized BERT) and on **reducing how much softmax is computed** (KV-cache eviction, activation sparsity, token pruning), not on new polynomial or Fourier families. PUMA-style Taylor or piecewise approximations remain the reference training-free method.

### Cited Findings
- A 2025 systematic review classifies "high-order polynomial approximation without training" as a category. It cites PUMA, CipherGPT and BumbleBee approximating exp with a Taylor series. It contrasts these with MPCFormer and SecFormer, whose quadratic softmax replacements need distillation or fine-tuning. It also says PUMA "achieves near plaintext-level accuracy ... without requiring any model fine-tuning" — [Towards Efficient PPML: A Systematic Review, arXiv 2507.14519](https://arxiv.org/pdf/2507.14519)
- **Mosformer** (CCS 2025) evaluates nonlinearities with constant-round VDPF-based comparison and LUTs plus optimized modulus conversion. That is LUT-based and needs no retraining — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
- **Privacy-Preserving Inference for Quantized BERT Models** (Tianpei Lu, Bingsheng Zhang, Lekun Peng, Bowen Zheng, Lichun Li, Kui Ren; arXiv 2508.01636, Aug 2025; no venue listed):
  - Techniques: a multi-input lookup-table protocol for secure softmax, and dual secret-sharing schemes with LUT-based precision conversion that "removes truncation overhead". It also uses fine-grained layer-wise quantization and supports 1-bit-weight FC layers.
  - Its motivation is that prior methods using public quantization parameters leak information.
  - On BERT-base it reports up to 8x over Lu et al. (NDSS'25, i.e. BumbleBee), 9x over Gupta et al. (PETS'24, SIGMA) and 22x over Knott et al. (NeurIPS'21, CrypTen). The abstract page reports no accuracy and links no code.
  - [arXiv 2508.01636](https://arxiv.org/abs/2508.01636)
- **MIZAR** gives cheaper constant-round sign-bit extraction plus piecewise-polynomial optimizations in 3PC. This is the building block for GeLU/ReLU-style piecewise approximations — [ePrint 2025/1063](https://eprint.iacr.org/2025/1063)
- **MPCache** (Zeng, Dong, Zhou, Tan, Wang, Wei, Wang, Li; arXiv 2501.06807; NeurIPS 2025) is training-free in spirit. It combines one-time static KV eviction with query-aware dynamic selection, using MPC-friendly similarity approximation, hierarchical KV clustering and cross-layer index sharing. It reports 1.8–2.01x lower decoding latency and 3.39–8.37x lower communication, depending on sequence length — [arXiv 2501.06807](https://arxiv.org/abs/2501.06807). Its related work states that quadratic/polynomial softmax replacements "cannot avoid finetuning or re-training", whereas MPCache "aims to compress the KV cache in attention without training" — [MPCache PDF](https://arxiv.org/pdf/2501.06807)
- **Comet** (Guang Yan, Yuhui Zhang, Zimu Guo, Lutan Zhao, Xiaojun Chen, Chen Wang, Wenhao Wang, Dan Meng, Rui Hou; IEEE S&P 2025; arXiv 2505.07239):
  - A predictor estimates activation sparsity, and the protocol skips predicted-zero computations using spatial locality. A cache-refilling strategy merges miss requests and prefetches to repair KV-cache disruption.
  - Evaluated on 4 LLMs against 6 state-of-the-art private inference systems, it reports 1.87–2.63x speedup and 1.94–2.64x lower communication.
  - The abstract does not state the party count or link code.
  - [arXiv 2505.07239](https://arxiv.org/abs/2505.07239)
- **Fission** (Ugurbil, Mouris, Santos, Cabrero-Holgueras, de Vega [Nillion], Sengupta [Meta]; IEEE CNS 2025; ePrint 2025/653) avoids approximating nonlinearities in MPC at all. An MPC network does the linear layers, and a separate evaluator network computes nonlinearities on **shuffled values in the clear**. It reports up to 8x faster inference and 8x lower bandwidth than prior work — [ePrint 2025/653](https://eprint.iacr.org/2025/653). Note: this is a weaker, leakage-based model (evaluators see shuffled plaintext activations), and a 2026 paper questions the security of shuffling defenses in Transformer secure inference — [arXiv 2605.04901](https://arxiv.org/pdf/2605.04901) (not fetched).

### Inferences
- The 2025 trend for training-free nonlinearities in secret-sharing MPC is LUTs/FSS (including in 3PC) plus quantization, which removes truncation. Fourier/ODE (SHAFT-style) or Newton/Goldschmidt advances did not surface in 2025–2026 sources I could verify.
- KV-cache eviction (MPCache) and sparsity skipping (Comet) are orthogonal to the protocol and could stack on any RSS backend.

### Gaps
- I verified no 2025–2026 paper proposing a new Fourier-series, ODE, Newton-reciprocal or rsqrt method specifically for RSS/3PC.
- Accuracy deltas for quantized-BERT LUT softmax, MPCache and Comet were not on the abstract pages.
- Fission's evaluator collusion assumptions are not stated on the abstract page. arXiv 2605.04901's specific attack was not fetched.

## Q3. Co-design (retraining-based) approaches and their accuracy/cost trade-off

### Takeaway
2025–2026 co-design moved from "replace softmax with a quadratic and distill" (MPCFormer/SecFormer era) toward **architecture-level redesign with training**: entropy-regularized nonlinearity-reduced LLMs, random-feature/linear attention for private tuning, PEFT-restricted encrypted computation, and HE-oriented Gaussian-kernel attention. Reported speedups are large (12x to 290x), but they are measured against weak or differently-scoped baselines, often on small or vision models.

### Cited Findings
- **Entropy-Guided Attention for Private LLMs** (Nandan Kumar Jha, Brandon Reagen; arXiv 2501.03489; AAAI PPAI Workshop 2025):
  - It finds that removing nonlinearities causes "entropy collapse" in deeper layers and "entropic overload" in early layers.
  - It proposes entropy regularization and PI-friendly LayerNorm alternatives, which requires training.
  - Code: github.com/Nandan91/entropy-guided-attention-llm.
  - [arXiv 2501.03489](https://arxiv.org/abs/2501.03489)
- **SecP-Tuning** (Jinglong Luo, Zhuo Zhang, Yehong Zhang, Shiyu Liu, Ye Dong, Hui Wang, Yue Yu, Xun Zhou, Zenglin Xu; arXiv 2506.15307; ICLR 2026):
  - MPC privacy-preserving *prompt tuning*. It replaces softmax attention with privacy-preserving **Random Feature Attention**, and Forward-only Tuning removes private backprop and optimizer steps.
  - It reports about 12x speedup and 17x less communication than full-parameter SFT, and about 16x / 20x versus gradient-based prompt tuning, with comparable few-shot accuracy.
  - The abstract does not state the party count.
  - [arXiv 2506.15307](https://arxiv.org/abs/2506.15307); [ICLR 2026 PDF](https://yuyue.github.io/res/paper/SecPtuning-ICLR2026.pdf)
- **CryptPEFT** (Saisai Xia, Wenhao Wang, Zihao Wang, Yuhui Zhang, Yier Jin, Dan Meng, Rui Hou; arXiv 2508.12264; NDSS 2026):
  - A one-way-communication architecture confines encrypted computation to the PEFT adapter, and NAS balances efficiency against utility.
  - It uses ViT backbones and reports 20.62x–291.48x speedups (LAN/WAN), with 85.47% on CIFAR-100 at 2.26 s latency.
  - [arXiv 2508.12264](https://arxiv.org/abs/2508.12264)
  - A search snippet describes an MPC-friendly "LinAtten" attention built mainly from additions and multiplications. The abstract page did not confirm this — [search snippet, arXiv PDF](https://arxiv.org/pdf/2508.12264)
- **Quantized BERT under MPC** (arXiv 2508.01636): quantization-aware secure inference with layer-wise quantization and 1-bit-weight FC layers. It implies quantized models, but whether QAT retraining is needed is not stated on the abstract page — [arXiv 2508.01636](https://arxiv.org/abs/2508.01636)
- **CipherPrune** (ICLR 2025; arXiv 2502.16782) is HE+SS 2PC, so it is see-also only. It uses encrypted token pruning layer by layer, assigns lower-degree polynomials to less important tokens, and uses "crypto-aware fine-tuning" of pruning thresholds — [Systematic review 2507.14519](https://arxiv.org/pdf/2507.14519); [arXiv 2502.16782](https://arxiv.org/pdf/2502.16782)
- **Encryption-friendly LLM architecture** (Rho et al., ICLR 2025; arXiv 2410.02486) is HE, so it is see-also only. It replaces softmax with Gaussian kernels and uses LoRA, reporting 6x faster fine-tuning and 2.3x faster inference — [arXiv 2410.02486](https://arxiv.org/pdf/2410.02486)
- Earlier co-design baselines, as described by surveys:
  - MPCFormer and SecFormer use softmax ≈ (x+c)²/Σ(x+c)² plus distillation.
  - PriViT uses softmax ≈ x²/N.
  - MLFormer uses scaled linear attention.
  - [Survey arXiv 2412.08145 / review 2507.14519 via search](https://arxiv.org/pdf/2507.14519)

### Inferences
- The accuracy/cost trade-off in 2025–2026 co-design is that retraining buys order-of-magnitude speedups, but each model needs its own training or tuning pipeline. This conflicts with deploying off-the-shelf checkpoints, which is why training-free work (MPCache, LUT methods) persists in parallel.
- Secure fine-tuning in 2025–2026 has shifted to *parameter-efficient / forward-only* variants (SecP-Tuning, CryptPEFT) rather than full secure backprop through Transformers.

### Gaps
- Specific accuracy deltas (GLUE, perplexity) for the 2025–2026 co-design papers were not available from abstract pages.
- I found no 2025–2026 MPC token-merging paper (as distinct from pruning) and no mixed-ring paper specific to Transformers in RSS, beyond the quantized-BERT dual secret sharing.
- I found no paper doing secret-sharing MPC + LoRA fine-tuning of LLMs. The search agent noted the closest are SecP-Tuning (prompt tuning) and HE-based LoRA work.

## Q4. SoK / benchmark papers (2025–2026) and which protocols they compare

### Takeaway
There are three relevant systematizations: **Chen et al., "SoK: Private Transformer-based Model Inference"** (USENIX Security 2026), which curates 61 frameworks and re-benchmarks representative ones under standardized settings; **Das–Azad–Saxena's graph-based comparability analysis** (arXiv Oct 2026), which finds only 1 of 1,891 system pairs directly comparable; and several 2025–2026 surveys. A 2026 "Confidential Transformer Inference and RAG" SoK also exists but was not fetched.

### Cited Findings
- **SoK: Private Transformer-based Model Inference.** Authors: Yuntian Chen, Tianpei Lu, Zhanyong Tang, Bingsheng Zhang, Zhiying Shi, Yuxiang Luan, Zhuzhu Wang (Northwest Univ., Zhejiang Univ.). Venue: USENIX Security 2026; ePrint 2026/491 (received 2026-03-09, revised 2026-07-20). — [ePrint 2026/491](https://eprint.iacr.org/2026/491); [USENIX Sec'26](https://www.usenix.org/conference/usenixsecurity26/presentation/chen-yuntian)
  - It analyses cryptographic tools, assumptions and computation/communication/accuracy trade-offs, evaluates the reproducibility of prior systems, and "re-benchmark[s] representative solutions under standardized configurations" — [USENIX](https://www.usenix.org/conference/usenixsecurity26/presentation/chen-yuntian)
  - Das et al. describe it as curating 61 frameworks grouped by primitive and re-benchmarking selected systems, including under WAN — [arXiv 2610.19607](https://arxiv.org/html/2610.19607)
  - The exact list of re-benchmarked protocols was not on the abstract page.
- **A Graph-Based Analysis of Comparability, Scale, and Attribution in Private Transformer Inference** (Souvik Das, Ariful Azad, Nitesh Saxena, Texas A&M; arXiv 2610.19607, 14 Oct 2026; corpus frozen July 2026):
  - The corpus covers 62 PTI systems from 2022–2026 across MPC, HE and hybrid backbones. Named systems include MPCFormer, PUMA, SIGMA, BOLT, BumbleBee, Iron, NEXUS, Euston, THOR, CryptoMoE, FLUTE, SMASH and SHAFT.
  - Only 1 of 1,891 candidate pairs is directly comparable, and that pair is a deliberate reimplementation. Comparable systems fall into a 14-system cluster and a 5-system cluster. Threat-model and fidelity mismatches cause most failures.
  - "No paper isolates cryptographic progress": every gain is entangled with changes in workload, fidelity, hardware or accounting.
  - The private-inference frontier has plateaued at about 13B parameters (SIGMA, 2024).
  - [arXiv 2610.19607](https://arxiv.org/html/2610.19607)
- **SoK: Connecting the Dots in Privacy-Preserving ML** (ePrint 2025/1679) — surfaced in search; not fetched — [ePrint 2025/1679](https://eprint.iacr.org/2025/1679.pdf)
- **SoK: Confidential Transformer Inference and Retrieval-Augmented Generation** (ePrint 2026/1544) — surfaced in search; not fetched — [ePrint 2026/1544](https://eprint.iacr.org/2026/1544.pdf)
- **Privacy-Preserving LLM Inference in Practice: A Comparative Survey of Techniques, Trade-Offs, and Deployability** (Andreoletti, Rudi, Carpanzano, Lelli, Leidi; ePrint 2026/105, Jan 2026):
  - It compares approaches across PET families (TEE, crypto-augmented, FHE) on trust, scalability and maturity.
  - It recommends a TEE → crypto-augmented → FHE deployment path.
  - The abstract page does not show 2PC/3PC benchmarking.
  - [ePrint 2026/105](https://eprint.iacr.org/2026/105)
- Surveys: "Private Transformer Inference in MLaaS: A Survey" (arXiv 2505.10315) — [arXiv](https://arxiv.org/pdf/2505.10315); "Towards Efficient PPML: A Systematic Review from Protocol, Model, and System Perspectives" (arXiv 2507.14519) — [arXiv](https://arxiv.org/pdf/2507.14519)

### Inferences
- The Chen et al. SoK shares authors (Tianpei Lu, Bingsheng Zhang) with BumbleBee and the quantized-BERT paper. The re-benchmark may therefore favour the 2PC/HE lineage, but this is speculative. Das et al.'s finding that "almost nothing is directly comparable" is the strongest available argument for standardized benchmarking with provenance, which is relevant to PriX's positioning.

### Gaps
- The concrete list of protocols re-benchmarked in Chen et al. and their numeric results were not retrieved. The full PDF is needed.
- ePrint 2025/1679 and 2026/1544 were not read.

## Q5. Malicious security for Transformer inference

### Takeaway
**Mosformer (CCS 2025)** is the clearly verified 2025 maliciously secure Transformer inference framework (3PC, VDPF-based). Surveys still describe malicious security as underexplored for private Transformer inference.

### Cited Findings
- Mosformer is the "first maliciously secure 3PC inference framework" for BERT/GPT-scale Transformers. It reports up to 5.3x speedup and 4.3x lower communication than prior maliciously secure protocols on a Transformer block, and online cost comparable to semi-honest BOLT, BumbleBee, SHAFT and Ditto — [ePrint 2025/1510](https://eprint.iacr.org/2025/1510)
- A 2025 survey notes that existing private Transformer inference studies are "less resistant to malicious attacks" — [Private Transformer Inference in MLaaS: A Survey, arXiv 2505.10315](https://arxiv.org/pdf/2505.10315) (via search summary)
- Earlier active-security work for DNNs (not Transformer-specific): CompactTag (arXiv 2311.04406) reduces the computation overhead of actively secure MPC for DNNs — [arXiv 2311.04406](https://arxiv.org/pdf/2311.04406)
- Leakage attacks on weaker models: Fission includes an attack showing information leakage from split-inference/obfuscation methods — [ePrint 2025/653](https://eprint.iacr.org/2025/653). arXiv 2605.04901 ("On the (In-)Security of the Shuffling Defense in the Transformer Secure Inference", 2026) targets shuffling defenses — [arXiv 2605.04901](https://arxiv.org/pdf/2605.04901) (not fetched; it presumably bears on shuffle-based designs such as Fission-style evaluators and Centaur-style permutation, which is an inference).

### Inferences
- Malicious-secure Transformer inference appears to be concentrated in honest-majority 3PC, where it is cheapest (Mosformer). I found no 2025–2026 malicious *2PC* Transformer framework, but this budget would not reliably find one.

### Gaps
- I could not verify Mosformer's exact security notion (security with abort? honest majority?) from the abstract page alone.
- I found no other 2025–2026 malicious-secure Transformer frameworks, though that is unconfirmed rather than proven absent.

---

### See also (outside scope: FSS/dealer 2PC, HE+MPC hybrids; listed briefly)
- BumbleBee (NDSS 2025, 2PC HE+MPC) — [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf)
- CipherPrune (ICLR 2025, 2PC HE+SS, token pruning) — [arXiv 2502.16782](https://arxiv.org/pdf/2502.16782)
- THOR (CCS 2025, HE) and NEXUS (NDSS 2025, non-interactive HE) — per [arXiv 2610.19607](https://arxiv.org/html/2610.19607)
- Hybrid CKKS+MPC "Breaking the Layer Barrier" — [arXiv 2508.19525](https://arxiv.org/html/2508.19525v2)
- FESC: encrypted state-space models for long-context PI — [arXiv 2608.17442](https://arxiv.org/pdf/2608.17442)
- Network/compiler optimizations for linear kernels in PTI — [arXiv 2512.11135](https://arxiv.org/pdf/2512.11135)
- MPC-Minimized Secure LLM Inference (Marill; 2024) — [arXiv 2408.03561](https://arxiv.org/pdf/2408.03561)
- Trusted Model Environment for Private Semantic Computations — [arXiv 2609.30032](https://arxiv.org/pdf/2609.30032)

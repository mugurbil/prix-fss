# Hybrid HE+MPC (and MPC-compared FHE) 2PC Transformer/LLM Inference, Jan 2025 – Nov 2026

Scope note: this pass used about 16 tool calls. Most entries rest on arXiv/ePrint abstract pages or search-engine snippets, not full-paper reads. BLB is the exception: I read most of its full HTML. Fields not verified are marked "not verified". Baseline context from before 2025: Iron (NeurIPS'22), BOLT (S&P'24), Nimbus (NeurIPS'24), Cheetah, CipherGPT. BumbleBee and NEXUS appeared at NDSS 2025, so they fall inside the window, but they function as baselines.

## Which hybrid HE+MPC Transformer protocols appeared in 2025–2026, and what do they claim over BOLT/BumbleBee/Nimbus?

### Takeaway
The main peer-reviewed hybrid 2PC successor I could verify is **BLB** (USENIX Security 2025, Meng Li's group at PKU with TikTok). It fuses linear operators to remove HE↔MPC conversions and truncations. It reports about 21× less communication than BOLT and 2× less than BumbleBee, with GPU latency 13× lower than BOLT and 1.8× lower than BumbleBee, but it does not compare against Nimbus. The other 2025–26 hybrid work splits two ways. Some papers are system or algorithm layers on top of a BOLT/BumbleBee-style stack: CipherPrune (ICLR'25), SecMoE (AAAI'26), MPCache (NeurIPS'25) and the "public decoding" paper (ICML'25). Others are preprints: EncFormer (TDSC submission), a key-switching / general linear-layer algorithms paper, and Nimbus's ePrint repost. In parallel, a non-interactive FHE line keeps growing: NEXUS → THOR (CCS'25) → Euston (S&P'26), Cachemir and ROSETTA (CCS'26). Those papers compare against each other, not against hybrid MPC.

### Cited Findings

**Baselines (context, published in or before early 2025)**
- **BumbleBee** (NDSS 2025) is a 2PC HE+OT framework. It introduces Oblivious Linear Transformation (OLT) for the two matmul types, uses VOLE-style OT (an idea it credits to CipherGPT), and evaluates GPT2-base and LLaMA-7B. It claims to be faster than BOLT with about one-tenth the communication. — [NDSS paper](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf); code: [AntCPLab/OpenBumbleBee](https://github.com/AntCPLab/OpenBumbleBee)
- **Nimbus** (NeurIPS 2024; reposted as ePrint 2025/2250) uses a Client-Side Outer Product (COP) protocol and a row-wise encoding for homomorphic matmul. It reports 2.9×–12.5× gains on matmul/GeLU/Softmax and 2.7×–5.9× end to end, all over BumbleBee. — [arXiv 2411.15707](https://arxiv.org/pdf/2411.15707); [ePrint 2025/2250](https://eprint.iacr.org/2025/2250.pdf); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/file/264a9b3ce46abdf572dcfe0401141989-Paper-Conference.pdf)
- One 2025 source describes BOLT as using IKNP-style OT and BumbleBee as using VOLE-style OT. — [search snippet summarizing BLB](https://arxiv.org/html/2508.19525v1)
- **NEXUS** ("Secure Transformer Inference Made Non-interactive", NDSS 2025) is pure FHE: the server evaluates the whole model on FHE-encrypted data. — [NDSS paper](https://www.ndss-symposium.org/wp-content/uploads/2025-868-paper.pdf)

**BLB — "Breaking the Layer Barrier: Remodeling Private Transformer Inference with Hybrid CKKS and MPC"**
- Authors: Tianshi Xu, Wen-jie Lu, Jiangrui Yu, Yi Chen, Chenqi Lin, Runsheng Wang, Meng Li (PKU, TikTok, HUST). Released as arXiv 2508.19525 (Aug 2025) and ePrint 2025/1532, and published at USENIX Security 2025. — [arXiv HTML](https://arxiv.org/html/2508.19525v1); [ePrint 2025/1532](https://eprint.iacr.org/2025/1532.pdf); [USENIX PDF](https://www.usenix.org/system/files/usenixsecurity25-xu-tianshi.pdf)
- Threat model: semi-honest (honest-but-curious) 2PC. The server holds the weights and the client holds the input. The architecture is public, weights stay hidden from the client, and the client learns only the output. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Motivation: in BumbleBee, truncations plus HE/MPC conversions account for more than 80% of total communication. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Linear layers: CKKS. "FineGrainFusion" splits layers into Identity, Expansion, Reduction and Transformation operators and fuses adjacent linear operators so the boundary conversions and truncations go away. Attention uses a rotation-efficient ct-ct MatMul with multi-head packing and BSGS. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Nonlinear layers: OT-based MPC with piecewise-linear approximations. LayerNorm and Softmax follow BumbleBee; GeLU follows BOLT. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Conversion: BLB claims the first *secure* CKKS↔MPC conversion. It finds that MP2ML's conversion uses narrowly distributed FFT-domain masks that can leak high-order bits, and fixes this by sampling masks uniformly over the polynomial ring. It also adds ring/field conversion and probabilistic local truncation. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Benchmarks: BERT-base, BERT-large and GPT2-base on GLUE MRPC/RTE/SST2/QNLI, with sequence length 128 (BERT) and 64 (GPT2). Hardware was a Xeon 8558P and an A100. Networks: LAN (1 Gbps / 0.3 ms), WAN1 (400 Mbps / 4 ms), WAN2 (100 Mbps / 4 ms), WAN3 (100 Mbps / 80 ms). — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Results: BERT-large communication is 7.8 GB for BLB versus 158.9 GB for BOLT and 15.2 GB for BumbleBee. GPU LAN latency on BERT-large is 6.6 min versus 9.7 min (BumbleBee) and 43.8 min (BOLT). The abstract summarizes this as roughly 21× and 2× less communication and 13× and 1.8× lower latency. On CPU over LAN, BLB is *slower* than BumbleBee for BERT-base (6.1 vs 5.0 min) because it does more HE work; it wins on slower networks. NEXUS uses less communication (0.2 GB on BERT-base) but has higher latency because of bootstrapping. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Baselines: Iron, BOLT, BumbleBee, SIGMA, MPCFormer, NEXUS. Nimbus is not among them. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Accuracy: close to plaintext, e.g. BERT-base MRPC 88.5 vs 88.8. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- Code: artifact DOI 10.5281/zenodo.15590214. The paper says logs and test code will come on acceptance and full source later. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)

**EncFormer — "Secure and Efficient Transformer Inference over Encrypted Data"** (arXiv 2604.09975, 11 Apr 2026; submitted to IEEE TDSC)
- Authors: Yufan Zhu, Chao Jin, Khin Mi Mi Aung, Xiaokui Xiao. Two-party MLaaS setting. — [arXiv abs](https://arxiv.org/abs/2604.09975)
- Linear layers are FHE (CKKS) kernels with "Stage Compatible Patterns" that cut repacking and FHE↔MPC conversions. A cost model picks where the FHE/MPC boundaries go. Nonlinear layers use communication-efficient MPC, joined by a secure complex-CKKS↔MPC conversion. — [arXiv abs](https://arxiv.org/abs/2604.09975)
- Claims: 1.4×–30.4× less online MPC communication and 1.3×–9.8× lower end-to-end latency than prior hybrid FHE-MPC systems (unnamed on the abstract page). On BERT-base it is 1.9×–3.5× faster than FHE-only pipelines on a matched backend. Evaluated on GPT-style and BERT-style models and GLUE. — [arXiv abs](https://arxiv.org/abs/2604.09975)

**General linear-layer / key-switching reduction** (arXiv 2606.25349; v1 24 Jun 2026, v3 1 Nov 2026)
- Authors: Wenshao Yang, Zhenhua Liu, Dongdong Yao. The current title is "General Linear-Layer Algorithms for Privacy-Preserving Transformer Inference"; search engines index an earlier title, "General Techniques for Reducing Key-Switching Overhead in Privacy-Preserving Two-Party Transformer Inference". — [arXiv abs](https://arxiv.org/abs/2606.25349); [search result title](https://arxiv.org/pdf/2606.25349)
- Semi-honest 2PC. The linear-layer algorithms combine FHE with additive secret sharing for any RLWE scheme and serve both non-interactive FHE and hybrid FHE-MPC. They aim to remove online key switching, ciphertext transmission and online ring↔field conversion. A fused RNS-CKKS multiply-then-rotate is included. Savings are quantified *analytically*; the abstract reports no experiments. — [arXiv abs](https://arxiv.org/abs/2606.25349)

**System and algorithm layers on hybrid HE/MPC 2PC**
- **CipherPrune** (ICLR 2025, arXiv 2502.16782) runs on a hybrid HE (linear) + MPC (nonlinear) pipeline. It prunes unimportant tokens progressively, layer by layer, inside encrypted inference and lowers polynomial degree for less important tokens. It reports about 6.1× speedup at 128 tokens and 10.6× at 512 tokens over prior methods, with marginal accuracy loss. — [arXiv](https://arxiv.org/pdf/2502.16782); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/file/83a14a36de4502bac5b580db36e81858-Paper-Conference.pdf)
- **SecMoE** (AAAI 2026, arXiv 2601.06790; Bowen Shen, Yuyue Chen, Peng Yang, Bin Zhang, Xi Zhang, Zoe L. Jiang) is 2PC with the client holding the input and the server holding plaintext weights. It hides expert routing through "Select-Then-Compute": parameters are selected obliviously so that only one encrypted entry is computed, the FFN is evaluated homomorphically, and the MoE layer and piecewise polynomials share unified per-entry circuits. It reports 1.8–7.1× less communication and 1.3–3.8× speedup over unnamed SOTA, using 5-expert settings. — [arXiv abs](https://arxiv.org/abs/2601.06790)
- **"An Efficient Private GPT Never Autoregressively Decodes"** (ICML 2025, arXiv 2505.15252; Zhengyi Li, …, Jingwen Leng, Minyi Guo). A public GPT on the client drafts tokens and the private model verifies them securely, with a private sampling protocol and distillation to align the models. It reports 2.1×–6.0× speedup over standard secure decoding. The abstract does not name the primitives. — [arXiv abs](https://arxiv.org/abs/2505.15252)
- **MPCache** (NeurIPS 2025, arXiv 2501.06807) is training-free, MPC-friendly KV-cache eviction: a one-time static eviction plus query-aware dynamic selection. It reports 1.8–2.01× lower decoding latency and 3.39–8.37× less communication across sequence lengths, in 2PC and 3PC settings. — [NeurIPS abstract](https://papers.neurips.cc/paper_files/paper/2025/hash/8c2df4c35cdbee764ebb9e9d0acd5197-Abstract-Conference.html); [arXiv](https://arxiv.org/html/2501.06807v1)

**Pure FHE that relates to the 2PC line**
- **THOR** (ACM CCS 2025; Jungho Moon, Dongwoo Yoo, Xiaoqian Jiang, Miran Kim; ePrint 2024/1881; DOI 10.1145/3719027.3765150) is non-interactive HE. It runs BERT-base with 128 tokens in about 10 min (10.43 min in an update) on one GPU with GLUE accuracy comparable to plaintext. Its attention matmul uses up to 14.5× fewer key switches than the prior HE SOTA. — [ePrint 2024/1881](https://eprint.iacr.org/2024/1881); [fhe.org talk](https://fhe.org/meetups/084-Efficient_Homomorphic_Matrix_Computation_for_Secure_Transformer_Inference)
- **Euston** ("Efficient and User-Friendly Secure Transformer Inference with Non-Interactivity", ePrint 2026/046, to appear at IEEE S&P 2026; Xinwen Gao, Shaojing Fu, Lin Liu, Zhuotao Liu, Yuchuan Luo, Yongjun Wang) uses RNS-CKKS with offline/online phases. It uses column- and diagonal-packed formats for nonlinear operations to avoid rotations, linear layers built from SVD plus batched homomorphic matmul, and depth-regulated nonlinear evaluation. Against NEXUS it reports about 3100× lower user preprocessing, 8.8× higher system throughput, 90× faster matmul and 165.7× faster nonlinear evaluation. — [ePrint 2026/046](https://eprint.iacr.org/2026/046)
- **"Breaking Euston"** (arXiv 2604.17238) claims Euston leaks information through a subspace channel that lets an attacker recover private inputs. I saw only excerpts. — [arXiv PDF](https://arxiv.org/pdf/2604.17238)
- **ELLMo** (ePrint 2026/198) is packing- and depth-aware CKKS Transformer inference that targets rotation and bootstrapping cost, and includes a scale-invariant normalization optimization. Details beyond that are not verified. — [ePrint 2026/198](https://eprint.iacr.org/2026/198.pdf)
- **ENSI** ("Efficient Non-Interactive Secure Inference for LLMs", arXiv 2509.09424) is non-interactive. Details are not verified. — [arXiv](https://arxiv.org/pdf/2509.09424)
- **Garimella et al.** (arXiv 2512.11135, Dec 2025; Brandon Reagen's group at NYU) benchmark CKKS linear kernels in the Orion framework. BSGS beats packed-row by up to 13.7×, FFN pruning gives up to 11.46×, and they add ct-ct matmul for attention. They find SIMD kernels are memory-bound at about 0.1 int-ops per DRAM byte. Code: [baahl-nyu/orion](https://github.com/baahl-nyu/orion). — [arXiv abs](https://arxiv.org/abs/2512.11135)

**Security analysis of "leaky" hybrid shortcuts**
- **"On the (In-)Security of the Shuffling Defense in Transformer Secure Inference"** (ACL 2026, arXiv 2605.04901; Zhengyi Li, …, Jingwen Leng). It attacks schemes that reveal *permuted* intermediate activations to the client so nonlinear layers can run in plaintext. The attack aligns differently shuffled activations (MSE 10⁻⁹–10⁻⁶) and then extracts weights for about $1 in queries, with L1 error 10⁻⁴–10⁻². Experiments use Pythia-70m and GPT-2; target protocols are not named on the abstract page. — [arXiv abs](https://arxiv.org/abs/2605.04901)
- BLB shows that MP2ML's CKKS→share conversion leaks high-order bits (see above). — [arXiv HTML](https://arxiv.org/html/2508.19525v1)

### Inferences
- BLB is the clearest published "post-BumbleBee" hybrid 2PC protocol. The field's emphasis moved from cheaper nonlinear OT protocols (BOLT → BumbleBee → Nimbus) to cutting *conversion and truncation* overhead at the HE/MPC boundaries. BLB, EncFormer and the 2026 key-switching paper all target that boundary.
- No 2025–26 paper I found reports a head-to-head against Nimbus in its abstract. Nimbus's speedups and BLB's are each measured against BumbleBee, so how they rank against each other is unknown.
- Meng Li's group (PKU) appears in BLB, Ironman, MPCache, Cachemir and ROSETTA. This suggests a coordinated line of work covering hybrid 2PC, OT hardware, KV-cache handling and FHE decoding.
- The non-interactive FHE line (NEXUS/THOR/Euston/Cachemir/ROSETTA) mostly compares within FHE. BLB is the main hybrid paper that benchmarks against an FHE system (NEXUS).

### Gaps
- I could not read the full text of EncFormer, SecMoE or the key-switching paper, so their baselines, LAN/WAN numbers and sequence lengths are unknown.
- I could not confirm the NDSS 2026, USENIX Security 2026 or CCS 2026 accepted-paper lists. Searches surfaced no hybrid HE+OT 2PC Transformer paper at NDSS 2026; the only NDSS 2026 hit was STIP, a 3PC permutation scheme.
- The survey ePrint 2026/105 ("Privacy-Preserving LLM Inference in Practice") returned 403 and could not be read. It likely contains a fuller catalog.
- The SoK ePrint 2025/1679 was not read.

## What new matmul/packing techniques for attention (Q·K^T, softmax·V) appeared?

### Takeaway
The verified new techniques are:
- BLB: a rotation-efficient CKKS ct-ct matmul with multi-head packing, BSGS, and linear-operator fusion across layer boundaries.
- THOR: a matmul with fewer key switches in attention.
- Euston: SVD-factored linear layers with batched homomorphic matmul and column/diagonal packing.
- Cachemir: interleaved replicated packing for vector-matrix products against a KV cache.
- EncFormer: "Stage Compatible Patterns" to avoid repacking.
- The 2026 general-linear-layer paper: removing online key switching and fusing multiply-then-rotate.

Nimbus's COP and row-wise encoding (2024) remain the 2PC-specific baseline.

### Cited Findings
- BLB: ct-ct attention MatMul with multi-head packing and BSGS, plus FineGrainFusion. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- THOR: up to 14.5× fewer key switches in the attention linear layers than the prior HE SOTA. — [ePrint 2024/1881](https://eprint.iacr.org/2024/1881)
- Euston: SVD plus batched HMM, and column/diagonal packing that removes rotations. — [ePrint 2026/046](https://eprint.iacr.org/2026/046)
- Cachemir (arXiv 2602.11470, Feb 2026; Ye Yu, Yi-Fan Zhou, Yi Chen, Pedro Soto, Wenjie Xiong, Meng Li): new HE packing for the KV cache, interleaved replicated packing for vector-matrix multiplication, and KV-cache-aware bootstrapping placement. — [arXiv HTML](https://arxiv.org/html/2602.11470v1)
- EncFormer: Stage Compatible Patterns and a cost model for placing FHE/MPC boundaries. — [arXiv abs](https://arxiv.org/abs/2604.09975)
- General linear-layer algorithms: no online key switching, no ciphertext transmission, no online ring↔field conversion, and a fused RNS-CKKS mult+rotate. — [arXiv abs](https://arxiv.org/abs/2606.25349)
- Orion study: BSGS beats packed-row by up to 13.7× at Transformer scale, and ct-ct matmul is added for self-attention. — [arXiv abs](https://arxiv.org/abs/2512.11135)
- Nimbus (baseline): COP protocol and row-wise encoding. — [arXiv](https://arxiv.org/pdf/2411.15707)

### Inferences
- The converging pattern is BSGS diagonal methods plus multi-head packing for Q·K^T, with the remaining effort spent minimizing key switches and rotations. In hybrid settings, the trend is to keep data in HE across several linear operators so conversions are avoided.

### Gaps
- I did not verify the exact ciphertext counts or rotation complexities of the BLB, THOR and Euston attention matmuls.

## Are there LLM-scale results (Llama/GPT-2+ size, autoregressive generation, KV caching)?

### Takeaway
Hybrid HE+MPC 2PC results in 2025–26 that I verified stop at BERT-large and GPT2-base (BLB). The LLaMA-7B result belongs to BumbleBee, which is a baseline. Generation and KV-cache work appears in MPCache (2PC/3PC eviction) and the public-decoding paper. The largest verified model is Llama-3-8B token generation in *pure FHE* (Cachemir), at under 100 s per token on GPU. ROSETTA (CCS 2026) improves on Cachemir by 1.5–2.1× end to end.

### Cited Findings
- BLB evaluates BERT-base, BERT-large and GPT2-base at sequence length 64–128, with no generation. — [arXiv HTML](https://arxiv.org/html/2508.19525v1)
- BumbleBee (NDSS'25) evaluates GPT2-base and LLaMA-7B. — [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf)
- Cachemir: under 100 s per output token for Llama-3-8B on GPU. On CPU it reports 48.83× and 67.16× speedups over MOAI (ICML'25) and THOR (CCS'25). It says THOR and similar frameworks target non-autoregressive models or prefill only. It is a preprint. — [arXiv HTML](https://arxiv.org/html/2602.11470v1)
- **ROSETTA** (arXiv 2609.16915, 15 Sep 2026, accepted at ACM CCS 2026; Jiangrui Yu, Baosheng Zhang, Liang Kong, Lin Ding, Yi Chen, Ye Yu, Mingzhe Zhang, Meng Li) is hybrid CKKS/TFHE, *not* MPC. It uses an adaptive segmented TFHE LUT for nonlinear operations and a scheme-aware operator selector that assigns each operator to CKKS or TFHE. It reports up to 4.8× faster Softmax and 1.5–2.1× end-to-end speedup over Cachemir for decoding. The abstract names no models and no MPC baselines. — [arXiv abs](https://arxiv.org/abs/2609.16915)
- MPCache gives 1.8–2.01× lower decoding latency and 3.39–8.37× less communication through KV eviction. — [NeurIPS](https://papers.neurips.cc/paper_files/paper/2025/hash/8c2df4c35cdbee764ebb9e9d0acd5197-Abstract-Conference.html)
- The public-decoding / secure-verification approach gives 2.1×–6.0× speedup for private GPT generation. — [arXiv abs](https://arxiv.org/abs/2505.15252)
- SecMoE scales private inference to a model 63× larger, with a 15.2× change in end-to-end runtime. — [arXiv abs](https://arxiv.org/abs/2601.06790)

### Inferences
- In 2025–26, LLM-scale *autoregressive* private inference with KV caching has advanced most visibly in FHE (Cachemir, ROSETTA) and in pure-MPC add-ons (MPCache), not in new hybrid HE+OT 2PC protocols. This is inferred from the absence of hybrid 2PC Llama-scale results in the sources I found.

### Gaps
- I did not obtain BLB-style LAN/WAN numbers for any hybrid 2PC protocol at 7B+ scale in 2025–26.
- ROSETTA's models and absolute latencies are not on its abstract page.

## Any work on preprocessing-free or silent-OT/VOLE-based approaches for Transformers?

### Takeaway
Hybrid 2PC Transformer stacks already build on silent OT/VOLE: BumbleBee uses VOLE-style OT, following CipherGPT and the Ferret lineage. The 2025 work targets the *cost* of silent OT rather than replacing it. Ironman is a near-memory-processing accelerator for SPCOT+LPN OT extension, and Silentflow uses a TEE to help generate COT. The non-interactive FHE line (Euston, THOR, ENSI, Cachemir) is the "no interaction" alternative, although Euston has an offline phase.

### Cited Findings
- BumbleBee uses VOLE-style OT, an approach it credits to CipherGPT. BOLT uses IKNP-style OT. — [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf); [BLB snippet](https://arxiv.org/html/2508.19525v1)
- **Ironman** (arXiv 2507.16391, Jul 2025, rev. Oct 2025; Chenqi Lin, Kang Yang, Tianshi Xu, …, Meng Li) is a near-memory-processing accelerator for SPCOT+LPN OT extension, i.e. silent/PCG-style OT (my characterization). It reports 39.2–237.4× OT throughput over a full-thread CPU and 2.1–3.4× lower end-to-end latency across PPML frameworks on CNNs and Transformers. — [arXiv abs](https://arxiv.org/abs/2507.16391)
- **Silentflow** (arXiv 2508.13357) treats correlated-OT generation as the main bottleneck in MPC inference and uses trusted execution with hardware-algorithm co-design. Details are not verified. — [arXiv](https://arxiv.org/pdf/2508.13357)
- The general linear-layer algorithms paper removes online key switching and ring↔field conversion, moving cost offline or eliminating it. — [arXiv abs](https://arxiv.org/abs/2606.25349)
- Euston splits work into offline and online phases and is non-interactive online. — [ePrint 2026/046](https://eprint.iacr.org/2026/046)

### Inferences
- I found no 2025–26 hybrid 2PC Transformer protocol that markets itself as "preprocessing-free" beyond the silent-OT basis it inherits from BumbleBee/Cheetah. Silent OT is now standard plumbing, and the open problem is its computational cost (Ironman).

### Gaps
- I did not verify whether BLB uses Ferret/silent OT internally. It inherits BumbleBee's protocols, so this is likely but not confirmed.

## See also (out of scope: FSS/dealer or 3PC; listed briefly)
- **SHAFT** (NDSS 2025; ePrint 2025/2324) is secret-sharing/CrypTen-style and reports 25–41% less communication than BumbleBee. — [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **STIP** (NDSS 2026) is a three-party, permutation-based scheme described as "lossless". — [NDSS](https://www.ndss-symposium.org/wp-content/uploads/2026-s35-paper.pdf)
- **Mosformer** (ePrint 2025/1510) is a maliciously secure 3PC inference framework. — [ePrint](https://eprint.iacr.org/2025/1510.pdf)
- **Packed secret sharing for high-throughput inference** (arXiv 2601.13041). — [arXiv](https://arxiv.org/pdf/2601.13041)
- **"Beyond Latency: A System-Level Characterization of MPC and FHE for PPML"** (arXiv 2604.00169) is a systems comparison that I did not read. — [arXiv](https://arxiv.org/pdf/2604.00169)
- Surveys: [ePrint 2026/105](https://eprint.iacr.org/2026/105.pdf) (not readable, 403); [SoK ePrint 2025/1679](https://eprint.iacr.org/2025/1679.pdf); [arXiv 2507.14519](https://arxiv.org/pdf/2507.14519); [arXiv 2505.10315](https://arxiv.org/pdf/2505.10315).

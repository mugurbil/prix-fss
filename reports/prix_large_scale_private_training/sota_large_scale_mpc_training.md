# State of the art (Nov 2026): large-scale privacy-preserving training of NNs/Transformers with MPC on GPU/TPU clusters, and competing approaches

Research date: 2026-11-07. About 20 tool calls. The search tooling returned few training-specific MPC papers for 2025-2026. Most 2025-2026 MPC work found is *inference*. Several PDFs could not be parsed (no local PDF tools), so I report some numbers from abstracts or HTML versions only. Anything from background knowledge that I did not verify is marked "unverified" and kept in Inferences or Gaps.

## Q1. Which MPC systems train on GPUs, at what scale, and what slowdown?

### Takeaway
GPU MPC *training* in the literature still means small CNNs on MNIST/CIFAR-10. Examples: Piranha (2022), CryptGPU (2021), Orca (S&P 2024) and Spin (2024). Runs take hours to about a day for VGG16-class models. As of Nov 2026, the largest transformer "training" under MPC that I found is SecP-Tuning (ICLR 2026). It runs CrypTen on 3 A100s and does forward-only, backprop-free prompt tuning of RoBERTa-large (355M parameters). Its authors say no prior work did MPC-based fine-tuning of LLMs. I found no MPC system that fine-tunes a billion-parameter LLM, with or without LoRA. The closest is HE-based: Zama fine-tuned Llama-3.2-1B with LoRA.

### Cited Findings
**Piranha (USENIX Security 2022, Watson, Wagh, Popa; UC Berkeley)**
- GPU platform for secret-sharing MPC. It supports SecureML (2PC), Falcon (3PC) and FantasticFour (4PC) — [Piranha eScholarship](https://escholarship.org/uc/item/6pn8591j); [USENIX artifact appendix](https://usenix.org/system/files/usenixsecurity22-watson.pdf)
- Training is 16-48x faster than CPU implementations of the same protocols. End-to-end VGG training takes "a little over one day" — [Piranha summary via search](https://escholarship.org/uc/item/6pn8591j)
- Spin's authors note that Piranha computes the reciprocal in softmax *in plaintext*, and that its fully secure softmax variant failed to train — [Spin arXiv 2402.02320](https://arxiv.org/html/2402.02320v2)
- Orca's authors state that prior secure fixed-point training, Piranha included, uses *insecure* stochastic truncation — [Orca ePrint 2023/206](https://eprint.iacr.org/2023/206)

**CryptGPU (IEEE S&P 2021, Tan, Knott, Tian, Wu)**
- 3-party honest-majority system built on CrypTen. It emulates 64-bit ring arithmetic with floating-point components so it can use GPU tensor cores — [Spin related work](https://arxiv.org/html/2402.02320v2); [CryptGPU paper](https://www.cs.utexas.edu/~dwu4/papers/CryptGPU.pdf)
- Claims 2-8x faster private inference and 6-36x faster private training than the prior state of the art. ResNet-152 ImageNet inference takes about 25 s — [CryptGPU arXiv 2104.10949](https://arxiv.org/pdf/2104.10949)
- Later work says CryptGPU still lacks the accuracy to train a deep network from scratch — [Spin](https://arxiv.org/html/2402.02320v2)

**Orca (IEEE S&P 2024, Jawalkar, Gupta, Basu, Chandran, Gupta, Sharma; MSR India/IISc)**
- FSS-based 2PC with a trusted dealer, accelerated on GPUs. Against Piranha on CIFAR-10 *training*, it gets 4% higher accuracy with 98x less communication and 26x less time. The ePrint news item for an earlier version says 19x faster and 123x less communication — [Orca ePrint 2023/206](https://eprint.iacr.org/2023/206); [IACR news](https://iacr.org/news/item/20124); [MSR page](https://www.microsoft.com/en-us/research/publication/orca-fss-based-secure-training-and-inference-with-gpus/)
- It gives the first secure stochastic truncation protocol and the first end-to-end secure fixed-point training evaluation — [ePrint 2023/206](https://eprint.iacr.org/2023/206)
- Its main bottleneck is *storage* of correlated randomness (FSS keys). Once compute is on the GPU, reading GBs of keys from SSD dominates. New protocols cut key size by up to 5x — [ePrint 2023/206](https://eprint.iacr.org/2023/206); [search summary of SP2024 paper](https://www.csa.iisc.ac.in/~arkapravab/papers/SP2024_Orca.pdf)
- ImageNet inference: VGG-16 and ResNet-50 take under one second, 8-103x faster than prior work — [ePrint 2023/206](https://eprint.iacr.org/2023/206)

**Spin (arXiv 2402.02320, Feb 2024; Tsingjiao Information Technology + Tsinghua)** — [arXiv HTML](https://arxiv.org/html/2402.02320v2)
- Semi-honest, dishonest majority, n-party (up to n-1 corrupted).
- Each party has 1x A100 80 GB, an EPYC 7H12, a ConnectX-6 NIC and a 200 Gbps InfiniBand switch. Messages above 0.125 MB go over RDMA, the rest over sockets (about 25 Gbps).
- Ring Z_2^64 (Fixed64). Precision is 23 bits for Simple/LeNet/AlexNet and 26 bits for VGG16m training. Some attention ops use Fixed32 to halve comparison cost.
- Online seconds per epoch: Simple 32.0, LeNet 120.5, AlexNet 119.4, VGG16m 804.4. RDMA-enhanced Piranha-Falcon takes 49.0 / 162.9 / 265.8 / 1686.8, so Spin is about 2x faster. Ten epochs from scratch reach accuracy within about 0.2-1.2 points of plaintext doubles (VGG16m: 63.17 vs 64.41).
- RDMA can be *slower* for small models (Simple on Spin-CPU: 34.0 s with RDMA vs 26.6 s with sockets).
- Party scaling (Simple, RDMA): 2 parties 37.2 s, 3 parties 54.9 s, 4 parties 82.2 s, 5 parties 102.9 s.
- Transformer results are inference only (LeViT-256, 18.9M parameters): 3.08 img/s.
- Spin's GEMM is about 2.4x faster than Piranha-CUTLASS below 1000x1000.
- The paper reports no slowdown against plaintext training *time*.

**SecP-Tuning (arXiv 2506.15307; ICLR 2026 per a paper-notes site)** — [arXiv HTML](https://arxiv.org/html/2506.15307); [ICLR 2026 note](https://en.papernotes.org/ICLR2026/llm_safety/secp-tuning_efficient_privacy-preserving_prompt_tuning_for_large_language_mode/)
- Two non-colluding servers plus a TTP for the offline phase, semi-honest, on CrypTen. Three servers, each with one A100. LAN is 3 Gbps with 0.8 ms RTT. WAN is 100 Mbps/80 ms or 200 Mbps/40 ms.
- Model: RoBERTa-large, sequence length 512. Per-iteration time / communication on LAN:
  - full SFT: 651.6 s / 970.7 GB
  - gradient prompt tuning: 882.1 s / 1116.2 GB
  - SecP forward-only tuning (FoT): 174.1 s / 205.4 GB
  - FoT + random feature attention (RFA): 55.2 s / 56.5 GB
- WAN (100 Mbps): SFT 5494.8 s vs FoT+RFA 211.3 s.
- Fine-tuning as a service until early stopping:
  - SST-2: SecP 8.81 h / 14.22 TB vs SFT 65.86 h / 67.36 TB
  - AG News: SecP 10.43 h / 19.68 TB vs SFT 75.37 h / 121.27 TB
- The authors claim "no prior work has explored MPC-based [private fine-tuning] of LLMs". They give no MPC LoRA baseline. They argue that LoRA and gradient prompt tuning still need private backprop and softmax, which is expensive.

**Other 2025-2026 items**
- PriFFT (arXiv 2503.03146; IEEE TDSC 2026): privacy-preserving *federated* LLM fine-tuning with hybrid arithmetic and function secret sharing, GPU accelerated. It reports up to 59.1% less execution time and 77.0% less communication than other secret-sharing methods. Model sizes not verified — [IEEE CSDL](https://www.computer.org/csdl/journal/tq/2026/03/11373208/2dZJqVtQymk); [arXiv](https://arxiv.org/pdf/2503.03146)
- SENTRA (ePrint 2026/1443): combines TEEs, secret sharing and MPC for outsourced training. It reaches up to 8.89 samples/s, 1.29x faster than a CrypTen baseline. GPU use not verified — [ePrint 2026/1443](https://eprint.iacr.org/2026/1443)
- SHAFT (NDSS 2025, GPU transformer *inference* on CrypTen) lists private transformer fine-tuning as future work, because it needs derivatives of nonlinear functions — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- "Covert Attacks on ML Training in Passively Secure MPC" (ePrint 2025/906) shows gradient-manipulation attacks on semi-honest MPC training — [ePrint 2025/906](https://eprint.iacr.org/2025/906.pdf)
- GuardianMPC (ePrint 2025/1729): 2PC garbled-circuit training with backprop, MNIST only — [ePrint 2025/1729](https://eprint.iacr.org/2025/1729.pdf)
- "Wildest Dreams" (arXiv 2403.03592) is a reproducibility study of privacy-preserving NN training — [arXiv](https://arxiv.org/pdf/2403.03592)

### Inferences
- The gap between MPC training and plaintext is several orders of magnitude. A plaintext RoBERTa-large step at sequence length 512 takes well under a second on an A100. SecP measures about 650 s per SFT iteration on LAN with about 1 TB of communication, which suggests roughly 10^3-10^4x slowdown and about 1 TB of traffic per step at that scale.
- Communication volume, not GPU FLOPs, dominates transformer MPC training. 1 TB per step at 3 Gbps is already about 45 min, so the measured 650 s implies the authors overlapped or batched traffic, or that their accounting differs. This is unresolved.
- No paper I found reports tensor or pipeline parallelism *within* a party for MPC training. Every training system found uses one GPU per party.

### Gaps
- Falcon (PETS 2021), Tetrad (NDSS 2022), MPCLeague, SecureML (2017) and CrypTen training numbers were not re-fetched. They are mostly CPU-based or older than 2022. From background knowledge (unverified): Tetrad and MPCLeague are CPU 4PC frameworks without GPU training.
- Exact Piranha VGG16 wall-clock and communication numbers are not verified. "~30 h per run" appeared in an unattributed snippet.
- No MPC LoRA or full fine-tuning of an LLM above 1B parameters was found at CCS, USENIX, S&P or NDSS 2025-2026 in these searches. That does not prove none exists, since search coverage of 2026 venues was thin.
- I found no TPU-based MPC training system.

## Q2. How do they parallelize (data, tensor, pipeline), and what multi-node/RDMA/NCCL comm stacks exist?

### Takeaway
Published GPU MPC training systems use one GPU per party, with parties linked by TCP or, in Spin, RDMA over 200 Gbps InfiniBand. Searches found no work on MPC training over NCCL or GPU-direct between parties, and none on tensor or pipeline parallelism inside each party. The parallelism that is studied is the number of parties and kernel-level batching.

### Cited Findings
- Spin adds RDMA (InfiniBand ConnectX-6, 200 Gbps) for inter-party messages above 0.125 MB. Each party has a single A100 — [Spin](https://arxiv.org/html/2402.02320v2)
- Spin's party-count scaling raises cost from 1.00x at 2 parties to 2.76x at 5 parties (Simple model) — [Spin](https://arxiv.org/html/2402.02320v2)
- Piranha is the base that Spin extended with RDMA. Piranha itself is single-GPU per party, as Spin describes it — [Spin search snippet](https://arxiv.org/pdf/2402.02320v2.pdf)
- A search for MPC, NCCL and secret-shared model parallelism returned only COPA, which uses FPGA/SmartNIC acceleration for secret-sharing MPC on the grounds that MPC is network-bound — [COPA arXiv 2204.04816](https://arxiv.org/pdf/2204.04816)
- SecP-Tuning uses one A100 per party and simulates LAN/WAN with Linux tc — [SecP-Tuning](https://arxiv.org/html/2506.15307)
- In the HE line, AEGIS (arXiv 2604.03425) uses "hybrid parallelism on multi-GPU systems" for long-sequence HE transformer *inference*. This is evidence that multi-GPU sharding of private computation is starting to appear, in inference first — [AEGIS](https://arxiv.org/pdf/2604.03425)

### Inferences
- A system with data, tensor or pipeline parallelism *within* each MPC party, plus RDMA/NCCL between parties, appears to be an open design space as of Nov 2026. Secret-sharing protocols are local-linear, so each party could in principle run a Megatron-style shard over its shares and only exchange openings with the peer shard of matching rank. I found no paper that evaluates this.

### Gaps
- From background knowledge, unverified here: MPC-Pipe (2022-2023 arXiv) proposed pipelining for MPC ML training, and CrypTen has multi-GPU support via torch.distributed. Neither was confirmed in this session.

## Q3. Fixed-point training details: ring, precision, truncation, optimizer, divergence

### Takeaway
Systems train on a 64-bit ring with about 13-26 fractional bits. Stochastic or probabilistic truncation is required for accuracy, but most systems before Orca implemented it insecurely. Softmax and the reciprocal are the main sources of training failure. Piranha's fully secure softmax failed to train.

### Cited Findings
- Spin trains on Z_2^64 with p = 23 (MNIST/CIFAR small CNNs) and p = 26 (VGG16m). The exponentiation default is p = 14 — [Spin](https://arxiv.org/html/2402.02320v2)
- Stochastic truncation is needed for accuracy. Orca says it gives the first *secure* stochastic truncation, and that Piranha and other prior fixed-point trainers used insecure ones — [Orca](https://eprint.iacr.org/2023/206)
- Piranha's secure softmax variant failed to train, so the paper used a plaintext reciprocal — [Spin related work](https://arxiv.org/html/2402.02320v2)
- CryptGPU lacks the accuracy to train deep networks from scratch — [Spin](https://arxiv.org/html/2402.02320v2)
- SecP-Tuning avoids MPC backprop and softmax entirely. It uses forward-only tuning with CMA-ES on the data owner's side and random-feature attention instead of softmax — [SecP-Tuning](https://arxiv.org/html/2506.15307)
- Zama's HE LoRA work uses "HE-compatible quantization" and reports convergence results — [arXiv 2505.07329](https://arxiv.org/abs/2505.07329)

### Inferences
- PriX's secure EGK/exact truncation addresses the same flaw Orca identified in Piranha-era training, so it is a real differentiator for end-to-end-secure training claims.

### Gaps
- I found no source on Adam vs SGD under MPC, loss scaling, or documented divergence rates for transformer MPC training. Spin and Orca trained CNNs, apparently with SGD (optimizer not confirmed).

## Q4. Practical/industry deployments of MPC training

### Takeaway
I found no verified public evidence of production-scale MPC *training* of large neural networks at Meta, Ant, TikTok, Duality, Inpher or Partisia. Industry MPC frameworks (CrypTen, SecretFlow-SPU) are released as research-grade.

### Cited Findings
- SecretFlow-SPU (Ant Group, USENIX ATC 2023) compiles ML programs to an MPC IR. It is up to 4.1x faster than MP-SPDZ and 2.3x faster than TF Encrypted over WAN — [ATC23 paper](https://www.usenix.org/conference/atc23/presentation/ma)
- The SPU PyPI page says its demo module is "NOT designed for production". In normal use SPU runs under the SecretFlow framework — [PyPI spu](https://pypi.org/project/spu)
- Spin comes from Tsingjiao, a Chinese MPC company, which suggests commercial interest in GPU MPC training — [Spin](https://arxiv.org/html/2402.02320v2)

### Gaps
- Searches returned nothing on TikTok PrivacyGo, Duality, Inpher or Partisia training deployments or their parameters. Meta's CrypTen production use is not verified.

## Q5. Competing/hybrid approaches: TEEs/confidential GPUs, HE, FL+SA+DP, split learning, MPC+TEE

### Takeaway
Confidential GPUs are by far the cheapest option for training. On Blackwell B200 (8 GPUs, encrypted NVLink, TDX) the overhead is about 10-13% for 41-43B-parameter models. On H100, multi-GPU DDP training under CC can be 2-80x slower, because all-reduce traffic is encrypted in software through bounce buffers, though tuning brings this to about 1.6-3x. HE-based training has reached LoRA on a 1B model. The trust model differs from MPC: you trust NVIDIA/Intel hardware and attestation, not non-collusion.

### Cited Findings
**Blackwell (B200) confidential computing, training** — [arXiv 2608.26575, June/Aug 2026](https://arxiv.org/html/2608.26575v1)
- Setup: one host with 8x B200 under Intel TDX, Megatron-core 0.19 and TransformerEngine 2.18.
- In-house 41B dense model, TP8, bf16: 15.8 s per step under CC vs 13.95 s without (1.13x; 550 vs 627 TFLOPs).
- Same model with delayed FP8: 1.24x (480 vs 600 TFLOPs).
- About 43B MoE, EP8: 1.11x (2.40 vs 2.16 s).
- The authors attribute the tax "entirely" to encrypted collective communication. GEMM and HBM are unaffected.
- Host-to-device CC transfers run about 3.5 GB/s vs 51.6 GB/s without CC, but this matters mainly at load time.
- Not multi-node. The authors recommend bf16 over FP8 under CC.
- The encrypted-NVLink tax on MoE inference is about 1.5-3% across TP4/TP8 — [search summary of same paper](https://arxiv.org/html/2608.26575v1)
- NVIDIA says Blackwell is the first TEE-I/O-capable GPU, with near-identical throughput in CC mode. HGX B200/B300 extend CC to 8 GPUs with NVLink encryption — [NVIDIA Blackwell page](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/); [NVIDIA dev blog](https://developer.nvidia.com/blog/hardware-rooted-ai-security-that-wont-slow-you-down/)
- A separate B300 serving study finds the confidential data path ("serialized bridge") to be the bottleneck — [arXiv 2606.23969](https://arxiv.org/pdf/2606.23969)

**H100 confidential computing** — [arXiv 2501.11771v3, USC (Lee, Wang, Rajat, Li, Annavaram), rev. Aug 2025](https://arxiv.org/html/2501.11771v3)
- Single-GPU H100 CC is measured on real hardware. Multi-GPU results are *emulated* with CUDA encrypt/MAC kernels, because NVIDIA had no driver for distributed CC in one CVM.
- DDP per-iteration overhead:
  - 2 GPUs: 1.97x (ResNet-50) to 16.78x (GPT2-Large)
  - 4 GPUs: 3.29x to 42.36x, average 8.68x
  - 8 GPUs: about 16x on average, 81.8x for GPT2-XL
- The cost comes from encrypt/MAC on every ring all-reduce phase and scales with the number of async all-reduces (ResNet-50: 5, BERT-L: 38, GPT2-XL: 142).
- Mitigation: setting bucket_cap_mb to 400 MB gives 4.95x lower overhead on 2 GPUs and 7.31x on 4. GPT2-XL is still 1.62x slower on 2 GPUs and 3.03x on 4.
- H100 CC *inference* overhead is under 5% for most LLM queries. Llama-3.1-8B shows 6.85% lower throughput and 19% higher TTFT — [arXiv 2409.03992](https://arxiv.org/html/2409.03992v3)
- H100 + TDX inference shows about 21% (Mistral-7B) to 27-30% (Qwen3-30B-A3B) TTFT/latency overhead (2026) — [arXiv 2607.19353](https://arxiv.org/html/2607.19353)

**HE-based training**
- Zama (arXiv 2505.07329, May 2025): private LoRA fine-tuning of Llama-3.2-1B. The server computes linear algebra on encrypted activations. The client keeps the LoRA weights and the nonlinearities, so the server never sees data, activations or adapters in the clear. It runs on GPUs with HE-compatible quantization. Runtime numbers were not visible in the abstract — [arXiv abs](https://arxiv.org/abs/2505.07329); [awesomepapers summary](https://awesomepapers.io/llm-papers/papers/2505.07329)
- SecP-Tuning cites HE fine-tuning works (BlindTuner, PrivTuner) without numbers — [SecP-Tuning](https://arxiv.org/html/2506.15307)

**FL + secure aggregation + DP, split learning, hybrids**
- PriFFT combines federated LLM fine-tuning with hybrid secret sharing — [arXiv 2503.03146](https://arxiv.org/pdf/2503.03146)
- FedShield-LLM is a federated LLM fine-tuning design (security mechanism not verified) — [arXiv 2506.05640](https://arxiv.org/pdf/2506.05640)
- MPC+TEE hybrid: SENTRA uses enclave-backed secret-share storage plus MPC, reaching 8.89 samples/s, 1.29x faster than CrypTen — [ePrint 2026/1443](https://eprint.iacr.org/2026/1443)
- A TEE plus DP GPU-outsourcing hybrid exists for inference (SpliTEE) — [arXiv 2609.15039](https://arxiv.org/pdf/2609.15039)
- A system-level characterization of MPC vs FHE for PPML (arXiv 2604.00169) is a likely source for cross-technique throughput — [arXiv 2604.00169](https://arxiv.org/pdf/2604.00169)

### Inferences
- On throughput relative to plaintext, the rough ordering for LLM-scale training as of Nov 2026 is:
  1. Blackwell CC: about 1.1-1.25x
  2. H100 multi-GPU CC: about 1.6-3x after tuning, worse untuned and emulated
  3. FL+SA+DP: near-plaintext compute, but no model privacy against clients
  4. HE LoRA at 1B scale: overhead unquantified here
  5. MPC: about 10^3x or more for RoBERTa-large SFT, judging from SecP's 650 s per step and about 1 TB per step
- MPC's selling point against CC is the trust model: no hardware vendor root of trust, and resistance to side-channel and attestation attacks. Its throughput is not competitive.
- The H100 multi-GPU CC numbers come from emulation. B200 numbers come from one host and in-house models, so neither is fully representative of multi-node training.

### Gaps
- I found no published multi-node confidential-GPU *training* benchmark (cross-host TDISP/IDE or encrypted InfiniBand) for H100 or Blackwell.
- AMD SEV-SNP + GPU CC training numbers were not found.
- Runtime and communication numbers for Zama's HE LoRA were not obtained (full paper not parsed).
- No DP-SGD or secure-aggregation LLM-scale training throughput numbers were gathered in this session.

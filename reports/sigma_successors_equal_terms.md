# Few claimed gains over SIGMA survive equal terms

**Bottom line.** Since SIGMA (Gupta et al., PoPETs 2024), no published claim of a gain over SIGMA for private transformer inference has been shown on equal terms. Equal terms here means five things: the same truncation functionality, fresh masks per element, accuracy measured in a real multi-party run, input ranges from real checkpoints, and baselines rerun rather than quoted.

**The one partial survivor is FuseFSS (ICML 2026).** It stays in SIGMA's own threat model and, by inference from its numbers, reruns SIGMA in the same harness, for **1.24-1.50× end to end** ([FuseFSS](https://arxiv.org/html/2606.09551)). That gain does not isolate FuseFSS's main construction. In the released artifact:
- the end-to-end bridge runs SIGMA's dense-LUT key generator for the table gates;
- it lowers the input precision of softmax-inverse and LayerNorm-rsqrt to 6 fractional bits;
- its accuracy table is cleartext quantization that never applies the spline gates.

**The other claims change the contract.**
- SHAFT's "1.3× faster than SIGMA" is modelled, not measured. It sets SHAFT's formula time, with free randomness and local truncation, against SIGMA's paper numbers with about 35 s of key transfer added.
- FLUTE encrypts only part of the model.
- Quantized BERT changes both the model and the threat model.
- BumbleBee and BLB are dealer-free. Their gains are real under that contract, but they come from removing the dealer, not from better protocols.

SIGMA's own evaluation is not clean either. Its benchmark dealer runs inside each party's process from the fixed curand seed 12345. Its GLUE validation drivers are cleartext backends. It compared against Grotto by counting PRG calls, even though Grotto's code was public.

For PriX, this means the paper cannot borrow any published "SIGMA successor" number. It has to produce the equal-terms comparison itself, against SIGMA and Grotto. Two text changes are also needed:
- **Boyle et al. 2021 must be cited.** Its Fig. 5 spline gate already evaluates one DCF key at m public shifted points and gets mask-re-centred coefficients in one round. What PriX adds is the m-independent, function-independent payload (1, −r, r²) and the cyclic cancellation of the per-interval corrections.
- **Two new artifact issues need disclosure:** a Curl TFP one-hot mask-range leak and SecFormer's reused, narrow-range Fourier mask.

Throughout, **[V]** marks a finding verified in code at a stated commit, **[P]** a statement in the paper text, and **[I]** an inference.

## Thirty papers, eleven axes: the per-paper matrix

The literature splits into four groups:
- **FSS building blocks without a transformer benchmark:** Pika, LLAMA, Grotto, Wave and Orca.
- **FSS transformer systems in the 2PC-plus-dealer model:** SIGMA and FuseFSS.
- **CrypTen-lineage systems:** MPCFormer, SecFormer, Curl and SHAFT.
- **Dealer-free 2PC, 3PC and malicious systems:** Iron, BOLT, BumbleBee, Nimbus, BLB, PUMA, Ditto, SHARK and LightShark.

Only SIGMA and FuseFSS are FSS transformer systems in SIGMA's own model with full-text detail ([SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf); [FuseFSS](https://arxiv.org/html/2606.09551)). Every other paper that claims a gain over SIGMA does at least one of these things:
- changes the threat model (3PC, partial encryption or no dealer);
- changes the model (quantization or distillation);
- quotes SIGMA's numbers instead of rerunning them;
- is available to us only as an abstract.

The two tables below give the eleven requested axes. Table A covers security and arithmetic; Table B covers evaluation. "n/s" means the paper does not state it.

### Table A: threat model, arithmetic, truncation, comparison, nonlinearities

| Paper | Threat model and parties | Ring, frac bits | Truncation, and the functionality it realizes | Comparison | Nonlinear approximations and stated domains |
|---|---|---|---|---|---|
| [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf) PoPETs'24 | Semi-honest static 2PC, trusted dealer | f = 12; n = 37 (BERT-tiny) to 51 (GPT-Neo); BERT-large uses 50 in linear layers, 44 in GeLU, 39 in softmax | Faithful GapARS / TR / ARS, which is the **standard deterministic shift**; local truncation is rejected as insecure (§4.2) | Single-DPF DReLU; inputs must lie in [0, 2^{n−2}) ∪ [2^n − 2^{n−2}, 2^n) | GeLU: ReLU minus a 2^8 LUT on (−4, 4). SiLU: 2^10 LUT on (−16, 16). nExp: two 8-bit LUTs on [0, 16). Inverse: 2^{6+⌈log2(k+1)⌉} LUT on [1, k]. rsqrt: 13-bit float LUT with no bound |
| [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf) PoPETs'22 | Semi-honest 2PC, trusted dealer | Mixed widths, e.g. sigmoid n = 16, s_I = 9, s_O = 14 | Faithful TR/ARS, "bitwise equivalent" to cleartext fixed point | DCF (Boyle et al.) | Boyle et al. splines within 4 ULP on a clipped domain; 2-round mixed-bitwidth protocol |
| [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf) PoPETs'22 | 3 parties (P2 deals); semi-honest, plus a malicious honest-majority variant | ℓ = 32 or 64 | Probabilistic truncation, as characterised by [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf) | DPF LUT | Full-domain DPF lookup tables; 2 online rounds |
| [Grotto](https://doi.org/10.1145/3576915.3623147) CCS'23 | (2+1)-PC, pairwise non-colluding, semi-honest | 64-bit; benchmarks from 16 = 7+9 up to 64 = 48+16 | Local shift plus MSB correction. The default is biased, undershooting by 2^−(p0+1) in expectation. "Grotto+" adds a DCF carry-in for one more round and is faithful [I] | DPF prefix parity | 65 gadgets; claims maximum error below one fixed-point ULP; full-domain piece selection |
| [Orca](https://eprint.iacr.org/2023/206) S&P'24 | FSS 2PC on GPU | n/s (abstract only) | "First secure protocol for stochastic truncation" | FSS | CNNs and training; no transformers |
| [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf) PoPETs'25 | Semi-honest (2+1)-party, trusted dealer | ℓ = 64, f = 24 | DCF deterministic truncation (Haar+Pika), or none (bior(5,3)+Grotto) | DCF / Grotto parity | DWT-compressed LUTs. Domains: GeLU and tanh on [−8, 8]; sigmoid, SiLU, softplus and Mish on [−16, 16]; exp on [−16, 0]; reciprocal on [1, 64]. All chosen by a T = 2^−18 tail threshold |
| [FuseFSS](https://arxiv.org/html/2606.09551) ICML'26 | 2 non-colluding semi-honest servers, "conceptual dealer" | Symbolic ℤ_{2^n}; end-to-end ring very likely inherited from SIGMA [I] | "Explicit truncation and ARS" (Catrina-Saxena) per the paper. The scalar artifact gate omits ARS ([PriX audit](../baselines/fusefss/README.md)) | Packed DCF-style / DMPF | Interval LUT with Beaver-Horner. The paper states no domains; the artifact's dense path requires in_bits ≤ 16 |
| [SHAFT](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf) NDSS'25 | 2 semi-honest servers plus a semi-honest triple provider; **code default TFP**, where party 0 deals | ℓ = 64, t = 16 | CrypTen 2PC **local** share division, claimed to "remain secure". This conflicts with SIGMA and Li et al. | CrypTen GMW | ODE softmax clipped to [−4, 12] without max subtraction; GeLU Fourier series K = 8 on (−4, 4); Newton inverse sqrt |
| [Curl](https://ceur-ws.org/Vol-3920/paper02.pdf) CAMLIS'24 | 2PC plus trusted dealer; code default TTP | ℤ_2^64, f = 16 | **EGK TruncPr**, secure only under Curl's **cutoff-revealing** functionality | CrypTen GMW | Haar / bior wavelet LUTs; default GeLU `bior-lut-only` on about [−4, 4) |
| [SecFormer](https://arxiv.org/pdf/2401.00793) ACL-F'24 | 2 servers plus an assistant T (CrypTen) | CrypTen 16-bit precision | Code runs `WORLD_SIZE=2`, so CrypTen 2PC local truncation [V] | CrypTen | Fourier erf (period 20) on [−2.5, 2.5) and ±1 outside; 2Quad softmax; Goldschmidt division |
| [MPCFormer](https://arxiv.org/pdf/2211.01452) ICLR'23 | 2PC CrypTen | 64, 16 (CrypTen default) | CrypTen 2PC local | CrypTen | Quadratic GeLU and softmax, followed by distillation |
| [BumbleBee](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf) NDSS'25 | Dealer-free semi-honest 2PC, HE plus OT | ℓ = 64, f = 18; ℓ′ = 32, f′ = 12 for GeLU and exp | Cheetah-style (cites [36], [16]); functionality not stated [I] | OT-based | Piecewise polynomials |
| [Nimbus](https://arxiv.org/pdf/2411.15707) NeurIPS'24 | Dealer-free semi-honest 2PC, HE | ℤ_2^64, s = 18; ℤ_2^32, s = 12 for nonlinear | Fused with upcast | OT-based | Distribution-fitted. exp is P3 on [T_exp, 0]; GeLU is P2 on [−2.1, 0.2], with breakpoints that "change for different depths" |
| [BLB](https://arxiv.org/html/2508.19525v1) USENIX'25 | Dealer-free 2PC hybrid | l = 43, s = 13 for nonlinear | Extends shares to ℤ_{l+40}, then truncates locally with error rate below 2^−40, a probabilistic local truncation [I] | n/s here | Piecewise linear |
| [PUMA](https://arxiv.org/pdf/2307.12533) | Semi-honest honest-majority 3PC RSS (SPU) | ℤ_2^64, 18 frac bits | SPU Π_Trunc; the artifact's SPU registers `TruncAPr2` [V at 2ad9980] | ABY3 | GeLU piecewise on [−4, 3]; negExp on [−14, 0] |
| [Ditto](https://arxiv.org/pdf/2405.05525) ICML'24 | 3PC RSS (SPU) | Mixed widths | SPU (not inspected) | ABY3 | Quantization-aware distillation |
| [SHARK](https://eprint.iacr.org/2025/716) / [LightShark](https://eprint.iacr.org/2026/1487) | Malicious-with-abort 2PC, trusted dealer | SPDZ_2^k over ℤ_2^128 for 64-bit values | (repo audit) | Authenticated DCF | SHARK uses the MPCFormer architecture (quadratic GeLU, ReLU softmax) |
| [FLUTE](https://doi.org/10.1109/TDSC.2025.3610646) TDSC'26 | FSS 2PC with **partial** encryption | n/s (abstract only) | n/s | n/s | n/s |
| [Quantized BERT](https://arxiv.org/html/2508.01636) | Semi-honest 3PC in which the model owner P0 builds the LUTs | 1-bit weights, 4-bit activations, 16-bit rings | Local `trc` on shares, with no error analysis | LUT | Quantized LUTs |

### Table B: accuracy method, workloads, baselines, hardware, artifacts, claimed gain

| Paper | How accuracy was measured | Models, sequence length | SIGMA / baselines rerun or quoted | Hardware, network | Artifact @ commit | Claimed gain over SIGMA |
|---|---|---|---|---|---|---|
| SIGMA | Paper: SyTorch backends are "bitwise equivalent". Code: the GLUE validation drivers use a cleartext backend [V]. That Table 4 came from cleartext is [I] (about 54 GPU-hours and 419 GB of keys per inference for Llama2-13B LAMBADA) | BERT-tiny/base/large, GPT-2, GPT-Neo-1.3B, Llama2-7B/13B at L = 128; GPT-2 at 64-1024 | CrypTen **rerun**. Grotto compared by **PRG counts**, saying its code was "unavailable" (Grotto's paper gives a GitHub URL). Orca estimated | 2× A6000, 9.4 Gbps / 0.05 ms LAN; WAN 305 Mb/s / 60 ms | mpc-msri/EzPC GPU-MPC; PriX pins `f24bf3e` | Reference point: 12.2-19× over CrypTen |
| FuseFSS | "MPC-style fixed-point semantics". Code: cleartext output rounding only; nonlinearities stay exact float32; the SIGMA column is copied from SIGMA's paper [V] | BERT-tiny/base/large, GPT-2, GPT-Neo at L = 128; BERT-base at 32-512; LLaMA-7B / 3.1-8B at 16-64 | SIGMA most likely rerun [I]: its SIGMA times are 6-12% below SIGMA's paper. SHAFT failed with "device mismatch" | 2× RTX PRO 6000 Blackwell; LAN/WAN **projected** from a model | ponyyuhan/FuseFSS; PriX pins `6f8dbbe` | **1.24-1.50×** end to end, 9-16% less online communication, keys 20-24% smaller |
| SHAFT | `--acc` runs **one process, world_size = 1** [V] | BERT-base/large, GPT-2, ViT-base | SIGMA, BumbleBee and BOLT **quoted**; SIGMA time **estimated** by formula | 2× A40, same machine; time = formula | andeskyl/SHAFT; PriX pins `e7536c9` (= AE tag logic) | NDSS: 25-41% less communication, "matches" SIGMA's time, 1.3× on BERT. ePrint: 62-70% and **1.8-2.4×** |
| Curl | One BERT-Tiny QNLI number (80.3 vs 81.4%); the script is single-process unless `--multiprocess` [V] | BERT-Tiny/base, GPT-2 and others | Iron/MPCFormer/PUMA/BOLT apparently quoted [I]; CrypTen rerun | c5n.9xlarge, separate processes | jimouris/curl @ `b114749` | Qualitative only ("deterministic truncation ... falls short in speed") |
| SecFormer | Plaintext fp32 with exact GeLU and LayerNorm [V]; MPCFormer BERT-base numbers **copied** | BERT-base/large | MPCFormer copied; PUMA re-implemented on CrypTen | 3× V100, 10 GB/s | jinglong696/SecFormer @ `4c1db49` | None against SIGMA |
| MPCFormer | Plaintext HF distillation; CrypTen used for timing only [V] | BERT, L = 128 (GLUE), 512 (IMDb) | Own ablations | 2× V100, 10 GbE | @ `38cb42c` | Predates SIGMA; SIGMA reports beating it by 6.4× |
| BumbleBee | "Conducted using the proposed protocols, rather than through simulation" [P] | BERT-base/large, GPT2-base, ViT, LLaMA-7B (8 tokens) | BOLT, MPCFormer, PUMA rerun; **SIGMA estimated** from its paper plus key transfer at 1 Gbps | 64 vCPU; 1 Gbps / 0.5 ms; 400 Mb/s / 4 ms | AntCPLab/OpenBumbleBee | 84% less communication than SIGMA (key bytes counted) |
| Nimbus | n/s whether secure or emulated | BERT-base, L = 128 | Iron re-implemented; BumbleBee rerun; SIGMA not compared | 3 Gbps / 1 ms; 400 Mb/s / 10 ms | secretflow/spu | None against SIGMA |
| BLB | n/s | BERT-base/large at 128; GPT2-base at 64 | **SIGMA rerun on the same machine**, including offline key transmission | n/s here | n/s | BERT-base LAN 6.1 vs 7.8 min; 3.0 vs 34.4 GB |
| PUMA | Matches plaintext Flax within 0.011; that this came from secure SPU runs is [I] | BERT-Base, RoBERTa, BERT-Large, GPT-2, LLaMA-7B | MPCFormer rerun | 5 Gbps / 1 ms | puma_benchmarks @ `df36d1e` runs real 3PC on localhost [V] | Predates SIGMA |
| SHARK / LightShark | n/s | BERT-base at 128 | LightShark ran SIGMA on GPU: 3.08 s LAN (repo audit) | CPU vs GPU | kanav99/shark; LightShark-Opensource | Slower than SIGMA by design (malicious security) |
| FLUTE / FASTI / PrivMLLM / Matchmaker | Abstract only | Llama 3.1-8B/70B (FLUTE) | n/s | n/s | None found (FLUTE) | FLUTE 3×; FASTI 5× communication; PrivMLLM 1.3-3×; Matchmaker up to 21× (SIGMA as a baseline unverified) |
| Quantized BERT | n/s; GLUE average 87.2 → 82.9 | BERT-base, L = 8-128 | n/s. The text says SIGMA took "1212 s"; its table says 12311.4 ms | 2× Xeon E5-2690 v4; 5 Gbps / 100 Mbps | None | 9× |

### Sources for Table B

| Source | Used for |
|---|---|
| [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf) §6-7, Tables 4, 5 and 9; [bert.cpp:279-315](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/ext/sytorch/examples/bert.cpp#L279-L315) | SIGMA's evaluation and its cleartext validation driver |
| [FuseFSS](https://arxiv.org/html/2606.09551) §6, Tables 1, 4 and 8; [fixed_point.py:76-140](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/bench/fixed_point.py#L76-L140) | FuseFSS's claims and its accuracy emulation |
| [SHAFT](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf) §V-C, Table VII; [SHAFT ePrint](https://eprint.iacr.org/2025/2324); [run_glue_private.py:411-426](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/examples/text-classification/run_glue_private.py#L411-L426) | SHAFT's two sets of claims and its accuracy path |
| [BumbleBee](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf) Table V | BumbleBee's SIGMA estimate |
| [BLB](https://arxiv.org/html/2508.19525v1) Table 9 | BLB's SIGMA rerun |
| [LightShark](https://eprint.iacr.org/2026/1487) | LightShark's SIGMA run |
| [Quantized BERT](https://arxiv.org/html/2508.01636) | Quantized BERT's claims and inconsistency |

**Two systematizations confirm that the field lacks equal-terms comparisons.** Das, Azad and Saxena find that "only 1 of 1891 candidate system pairs is directly comparable under shared assumptions". They also find that cryptographic progress appears as a factor in 49 of 62 papers but is the sole factor in 0 of 62 ([Das et al.](https://arxiv.org/html/2610.19607)). Chen et al. re-benchmark under standard settings and measure SIGMA at **13.99 s on an A10 GPU**. They attribute SIGMA's lead to "relying on a trusted third party and offloading most computations to the offline phase" ([Chen et al. SoK](https://www.usenix.org/system/files/usenixsecurity26-chen-yuntian.pdf)).

**Neither SoK names a SIGMA successor as a protocol-only improvement.** The matrix shows why. Every column in which SIGMA is strict (faithful truncation, a separate dealer, measured network) is a column in which its successors relax or model.

## Code audit: accuracy paths, masks, truncation, randomness

The code audit of public artifacts finds six classes of problems. Each one moves cost or accuracy numbers in the direction of the claim.

### No accuracy table comes from a real two-party run

- **SHAFT [V].** `--acc` calls `main()` in the parent process, where `ct.init()` defaults to `world_size = 1`. Each "share" is therefore the plaintext value, and `div_(..., rounding_mode="trunc")` is exact. Neither the per-share rounding nor the wrap of 2PC local truncation can occur. The paper's Table VIII (QNLI 90.77 → 90.38%, SST-2 92.66 → 92.20%) matches that script's full-split behaviour, and the paper never says that one party ran it ([run_glue_private.py:411-426](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/examples/text-classification/run_glue_private.py#L411-L426); [arithmetic.py:446-466](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/crypten/mpc/primitives/arithmetic.py#L446-L466)).
- **FuseFSS [V].** The repository's own documentation calls the accuracy path "cleartext fixed-point emulation". `apply_fixed_point_emulation` rounds the outputs of Linear, LayerNorm, Softmax and GELU modules, while PyTorch still computes the nonlinearities exactly. Neither FuseFSS's splines nor SIGMA's LUTs are applied. The SIGMA column is copied from SIGMA's paper ([REPRODUCIBILITY.md:138-148](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/docs/REPRODUCIBILITY.md#L138-L148); [accuracy_compare.py](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/bench/accuracy_compare.py#L372)).
- **SIGMA [V].** The GLUE validation drivers loop over the 872 SST-2 inputs in one process on a cleartext backend at `bw = 50`, `scale = 12` ([bert.cpp](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/ext/sytorch/examples/bert.cpp#L279-L315)). Unlike FuseFSS's emulation, `ClearText::gelu` mirrors SIGMA's protocol step by step ([cleartext.cpp:425-462](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/ext/sytorch/src/sytorch/backend/cleartext.cpp#L425-L462)). Because SIGMA's truncation is faithful, a protocol-mirroring cleartext run is in principle exact for SIGMA [I]. It is still not a real 2PC measurement. Whether Table 4 used `SecureMLClearText` or `ClearText` is unconfirmed.
- **MPCFormer and SecFormer [V].** Both measure accuracy in plaintext PyTorch on distilled models. SecFormer's `modeling.py` uses exact erf-GeLU and exact LayerNorm, so its accuracy table never exercises its own GeLU and LayerNorm protocols ([SecFormer repo](https://github.com/jinglong696/SecFormer/blob/4c1db49c27a2c00a6279df143e5c218c6f0ad56e/performance/README.md); [MPCFormer profile_transformer.py](https://github.com/DachengLi1/MPCFormer/blob/38cb42cb194bfaa2d8deb1e7a9ce7e33543e7519/src/benchmark/profile_transformer.py#L46-L59)).
- **Curl [V].** The classification driver defaults `--multiprocess` to False, which gives a one-party session. The paper does not say which path produced its 80.3% figure ([classification.py](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/examples/llms/classification.py#L114-L139)).
- **PUMA [V].** The bench driver runs real 3PC over localhost sockets ([bench_bert.py:476-479](https://github.com/AntCPLab/puma_benchmarks/blob/df36d1ec5b51e6ee47f8959cef629d0ad7010ea8/bench_bert/bench_bert.py#L476-L479)).
- **BumbleBee [P]** is the only paper that states that its accuracy came from real execution ([BumbleBee](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf)).

### Masks are reused in FuseFSS's benchmarks and in SecFormer

- **FuseFSS [V].** `bench_fusefss_model` defaults to `"unmasked-synthetic-input"`. With `--mask-aware` it switches to `"representative-single-mask"`, where every element gets the same `cfg.mask_in`. It builds party 0 with the fixed seed 1234, times only party 0's local `eval`, and reports `per_gate_eval_ms × gate_count` with no communication ([bench_fusefss_model.cpp:232-300](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/src/bench/bench_fusefss_model.cpp#L232-L300)).
  - This contradicts the paper's own rule that "Mask reuse across different wires is disallowed" ([FuseFSS §3.1](https://arxiv.org/html/2606.09551)).
  - The end-to-end Sigma bridge does use a fresh mask per wire. For table gates, however, it calls SIGMA's `gpuKeyGenLUT` dense DPF LUT after reducing inputs to at most 16 bits ([fusefss_sigma_bridge.cu:1409-1445](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/src/fusefss_sigma_bridge.cu#L1409-L1445)).
  - So the per-gate key figures rest on a scalar mask, and the end-to-end figures do not exercise the paper's DMPF spline [I].
  - The per-gate 4.96-6.25× key claim compares with only about 4% end to end on LLaMA-7B (71.63 vs 68.95 GB) ([FuseFSS](https://arxiv.org/html/2606.09551)).
- **SecFormer [V].** `secformer_gelu.__init__` draws `self.t = (torch.rand(shape) − 1)·2^10` once, at a hard-coded shape `(1, 512, 3072)`. `fur_sin` opens `x − t` on every call, so every forward pass and every batch reuses one mask ([efficiency/utils.py:167-199](https://github.com/jinglong696/SecFormer/blob/4c1db49c27a2c00a6279df143e5c218c6f0ad56e/efficiency/utils.py#L167-L199)).

### Local truncation sits under every CrypTen-lineage cost number

- **SHAFT, SecFormer and MPCFormer [V]** all reach CrypTen's 0-round 2PC branch, `share.div_` for `world_size ≤ 2`. SecFormer's "three servers" are two parties plus a TTP that is not counted in `WORLD_SIZE`. SHAFT's assertion that SecFormer "rel[ies] on the 3PC truncation protocol" therefore contradicts SecFormer's code ([SHAFT §II](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); [profile_bert.py:43-51](https://github.com/jinglong696/SecFormer/blob/4c1db49c27a2c00a6279df143e5c218c6f0ad56e/efficiency/profile_bert.py#L43-L51)).
- **Curl [V]** defaults to EGK (`trunc_method: {prod: "egk", lut: "egk"}`) and still allows the local `crypten` case ([arithmetic.py:401-428](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/curl/mpc/primitives/arithmetic.py#L401-L428)).
- **SIGMA [V]** sets `stochasticT = false` and `stochasticRT = false`, which is faithful truncation ([sigma.h:291-295](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/backend/sigma.h#L291-L295)).
- **Curl measured the cost of local truncation [P]:** 15.83 errors per 2^20 truncations of 48-bit values, against an expected 16 ([Curl §3](https://ceur-ws.org/Vol-3920/paper02.pdf)). SHAFT's one-party accuracy path cannot see such errors.

### Domain clipping ranges from benign saturation to silent wrap

- **SIGMA's GeLU clip is safe by construction [V].** It clips |x| at `scale+2` bits and adds ReLU back ([cleartext.cpp:451-462](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/ext/sytorch/src/sytorch/backend/cleartext.cpp#L451-L462)).
- **Curl's default GeLU wraps [V].** `bior-lut-only` indexes by `z.reveal() % size` with no range check, so |x| ≥ 4 wraps to the opposite end of the table. Its default `inv_sqrt` also has no range check for inputs ≥ 2 ([beaver.py:230-258](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/curl/mpc/primitives/beaver.py#L230-L258); [approximations.py:619-650](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/curl/common/functions/approximations.py#L619-L650)).
- **SHAFT's softmax clamps raw scores [V].** It clamps to [−4, 12] with no max subtraction first, so rows whose scores all exceed 12 collapse to uniform [I] ([approximations.py:631-648](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/crypten/common/functions/approximations.py#L631-L648)).
- **SHAFT's Newton inverse sqrt diverges on real inputs.** It is accurate only for variance in about [0.1, 200], and it diverges on textattack BERT-base LayerNorm inputs, which reach about 1.5e3 ([PriX baselines README](../baselines/README.md)).
- **SecFormer and PUMA [V]** use fixed-breakpoint forms. SecFormer's Goldschmidt division assumes that the denominator lies in its convergence range ([utils.py:76-95](https://github.com/jinglong696/SecFormer/blob/4c1db49c27a2c00a6279df143e5c218c6f0ad56e/efficiency/utils.py#L76-L95)).

### No artifact benchmarks with a separate, cryptographically seeded dealer

- **SIGMA and Orca [V].** SIGMA's `sigma.cu` builds `SIGMAKeygen` inside each party's process and hands the key pointer straight to the evaluator. `initGPURandomness` seeds curand XORWOW with `12345ULL`, and the CPU generator with `1234567890ULL` ([sigma.cu:170-199](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/experiments/sigma/sigma.cu#L170-L199); [gpu_random.cu:105-135](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/utils/gpu_random.cu#L105-L135)). The README explains that keys stay in memory to avoid the disk ([README:58](https://github.com/mpc-msri/EzPC/blob/f24bf3e022dde3493cf0ffe3ebd92dd73936b734/GPU-MPC/experiments/sigma/README.md#L58)). This is a cost-measurement mode, analogous to PriX's `SimulatedDealer`, not a protocol flaw [I]. Its consequence is that SIGMA's reported numbers exclude key transfer, which SHAFT, BumbleBee and BLB then add back at 1 Gbps.
- **SHAFT, SecFormer and MPCFormer [V]** use CrypTen TFP, where party 0 samples every triple, so no preprocessing bytes are sent. The PRNGs are `torch.Generator` objects, which are not cryptographic ([tfp_provider.py:12-35](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/crypten/mpc/provider/tfp_provider.py#L12-L35); [crypten/\_\_init\_\_.py:171-200](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/crypten/__init__.py#L171-L200)).
- **Curl [V]** refuses to report communication under its default TTP, so any Curl communication figure comes from a TFP run ([classification.py:263-264](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/examples/llms/classification.py#L263-L264)).

### Paper and code diverge where it changes cost

- **SHAFT's times are computed, not measured [P/V].** The "computation time" comes from a one-process `--comp` run, and bytes and rounds come from a separate two-process run ([run_glue_private.py:411-416](https://github.com/andeskyl/SHAFT/blob/e7536c94d256a7437f543c0a47fa2208247c91e2/examples/text-classification/run_glue_private.py#L411-L416)). The artifact appendix states the arithmetic: "6.93 + 2 × 10.46 ÷ 1 + 1495 × (0.5 ÷ 1000) = 28.60 s" ([SHAFT](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)).
- **The SIGMA vendored by FuseFSS lowers precision [V].** It replaces SIGMA's `gpuLUTInverse` with a TR truncation to `inv_frac = 6` fractional bits followed by a SUF gate. It also replaces SIGMA's CPU bf16 + 2^13-entry `Rsqrt` with a truncation to `rsqrt_frac = 6` bits ([gpu_softmax.cu:86-112](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/third_party/EzPC_vendor/GPU-MPC/fss/gpu_softmax.cu#L86-L112); [gpu_layernorm.cu:160-175](https://github.com/ponyyuhan/FuseFSS/blob/6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2/third_party/EzPC_vendor/GPU-MPC/fss/gpu_layernorm.cu#L160-L175)). Part of FuseFSS's end-to-end gain may therefore come from lower precision rather than from the DMPF construction [I]. Whether 6 bits is below what SIGMA's LUTs effectively use still needs a line-by-line check.
- **Earlier FuseFSS findings, already in the paper.** The mask-aware DMPF key for inputs wider than 16 bits reveals r_in, and `keygen_dcf_lt` signs the leaf on the wrong bit. Both are verified and disclosed in PriX §7 ([PriX FuseFSS README](../baselines/fusefss/README.md)).

## PriX's spline gate compresses Boyle et al.'s Fig. 5 rather than replacing Grotto

PriX §4.1 opens with "Two prior designs select the active piece": LLAMA and FuseFSS on one side, Grotto on the other. It credits the gate with keeping Grotto's two properties "and remov[ing] that round" ([prix.tex §4.1](../paper/prix.tex)). **That framing omits the closest prior construction.**

**Boyle et al.'s Fig. 5 already has the round structure.** The full version of Boyle, Chandran, Gilboa, Gupta, Ishai, Kumar and Rathee (Eurocrypt 2021) gives a spline gate with these properties ([Boyle et al. 2021, Fig. 5, Thm. 6](https://tzin.bgu.ac.il/~gilboan/publications/Mixed-Mode-Fss-full-version-2020-1392.pdf)):
- it uses **one DCF key** with threshold γ = (N−1) + r_in;
- it evaluates that key at the m public shifted points x̂ + (N − 1 − (p_{i−1} + 1));
- it returns correctly signed shares of the active piece's coefficients, re-expanded around the mask (f′_i(x) = f_i(x − r_in));
- the parties evaluate the polynomial locally at the opened value.

That is one opening and no sign-correction round. The single-key, multi-point technique also appears in the paper's IC and MIC gates (Fig. 3, Lemma 1, Thm. 4). Re-centring coefficients in the payload predates it, in BGI19 ([BGI19](https://eprint.iacr.org/2019/1095.pdf)). LLAMA states that it builds on this gate ([LLAMA §1, §5.1](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)).

**What Boyle et al. lacks is m-independence.** Its payload is the dealer-computed vector of all re-centred coefficients, m(d+1) ring elements. The key also carries **2m(d+1) + 1** extra ring elements of per-interval corrections. Thm. 6 puts the total key at "2mn(d+1)+n bits plus the key size of DCF_{n,U^{m(d+1)}_N}", which is linear in m. Footnote 10 states why this cannot reduce to the MIC gate: the payload is "a function of r_in ... known only to the dealer" ([Boyle et al. 2021 §5.1](https://tzin.bgu.ac.il/~gilboan/publications/Mixed-Mode-Fss-full-version-2020-1392.pdf)).

**The other systems each give up one of PriX's three properties.**
- **Grotto** has the m-independent, function-agnostic key. Its 1-bit DPF outputs are correct only up to sign, so it spends a round that it calls "inherent" to *DPFs with one-bit outputs*, not to spline gates in general ([Grotto §8](https://doi.org/10.1145/3576915.3623147)).
- **FuseFSS** returns unshifted coefficients and runs Beaver-Horner on x = x̂ − r_in, which costs extra rounds. Its §4.3 corollary cancels the I[x̂ < r] term, but it keeps secret per-boundary carry bits ([FuseFSS](https://arxiv.org/pdf/2606.09551)).
- **SIGMA** uses Grotto's protocol for interval lookup (App. H.1, Thm. 7) and LUTs elsewhere ([SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)).
- **Later work.** A screen of the 31 OpenAlex citers of Grotto and of the spline-filtered citers of Boyle et al. found no mask-monomial payload. CAVERN (S&P 2026) is a malicious Grotto-style VIDPF design, and QuickNLP uses per-piece DCFs ([OpenAlex citers of Grotto](https://api.openalex.org/works?filter=cites:W4388857541); [CAVERN](https://doi.org/10.1109/sp63933.2026.00089); [QuickNLP](https://doi.org/10.1109/tdsc.2025.3596625)). That screen was by title and abstract only.

| Property | Boyle et al. 2021 Fig. 5 | LLAMA | Grotto | FuseFSS | PriX spline |
|---|---|---|---|---|---|
| One key for all m pieces | Yes | Yes | Yes (DPF) | No (artifact: one DCF per boundary) | Yes |
| Key size independent of m | **No**: m(d+1) payload plus 2m(d+1)+1 corrections | No | Yes | No | Yes |
| Correlation independent of the function | No (payload is f′_i) | No | Yes | No | Yes |
| Sign-correct shares, local polynomial evaluation in one round | Yes | Yes, after a sign-extension round (2 rounds in mixed bitwidth) | No (extra round) | No (Beaver-Horner) | Yes |

### What is new, and what is not

**Not new in PriX:**
- one DCF key evaluated at m public shifted points with a common mask-dependent threshold (Boyle et al. Figs. 3, 5 and 14);
- mask-re-centred coefficients in a DCF payload that give one-round, sign-correct local evaluation (BGI19, Boyle et al., LLAMA);
- vector DCF payloads (Boyle et al.);
- a reduced-width DCF index domain (LLAMA's Optimization 1);
- a key independent of m and of the function (Grotto, via a DPF);
- memoized evaluation of shared prefixes (Grotto Thm. 4.1; LLAMA's PRG optimization);
- the idea of cancelling the masked-indicator term (FuseFSS §4.3).

Two special cases in Boyle et al. are direct precedents. Its ReLU payload β = (1, −r_in) is exactly the mask-monomial vector for d = 1 and a single interval. Its absolute-value optimization ships one payload with public multipliers applied locally.

**New, to our knowledge, with two caveats:** the screen of later work was by title and abstract, and the derivation is our own. PriX contributes two things:
1. **The payload is the d+1 mask monomials ρ = (1, −r, r², ...), shared by all pieces.** Every re-centred coefficient vector is a public linear image M_i·ρ, so the public tables (PriX's W_i) are applied after evaluation. This cuts the payload from m(d+1) to d+1. It also makes the key independent of both m and the function while keeping a DCF's one-round, sign-correct output.
2. **Cyclic summation by parts with Σ W_i ≡ 0 removes Boyle et al.'s 2m(d+1)+1 per-interval dealer corrections.** For u = x + r mod 2^k, the identity 1{(u − a) mod 2^k < r} = 1{x < a} + 1{u < r} − 1{u < a} holds. The only secret correction, 1{u < r}, is then common to every boundary and cancels, while 1{u < a} is public.
   - The identity was derived in [spline_gate_novelty.md](sigma_successors_equal_terms/spline_gate_novelty.md). We confirmed it exhaustively for k = 5 over all x, r, a ∈ [0, 2^k) [I/V].

The fitted-overlap lemma for a coarse index is a minor, separate contribution. It is close in spirit to LLAMA's reduced domain.

**Citations and rephrasing PriX needs:**
- **§4.1 must cite Boyle et al. 2021** §§4.1-4.2 and 5.1 (Figs. 3-5, Thms. 3-6, the ReLU and absolute-value cases) and BGI19, as the origin of both single-key multi-point evaluation and one-round re-centred evaluation.
- **The LLAMA sentence** should read "one DCF key, following Boyle et al., whose payload grows with m", not "DCFs whose size grows".
- **"Removes that round"** should be framed against Grotto's 1-bit DPF only. A suggested wording: *"Boyle et al. evaluate one DCF key at m shifted public points and obtain the active piece's mask-re-centred coefficients in one round, but the payload holds the m(d+1) dealer-computed coefficients and the key also carries 2m(d+1) correction elements. Every re-centred coefficient vector is a public linear image of the mask monomials (1, −r, r²), so a single payload of d+1 elements serves all pieces, and cyclic summation by parts with Σ W_i ≡ 0 cancels the only secret wrap correction. The key then depends on neither m nor the function, as in Grotto, while keeping one round and correct signs, as in Boyle et al."*
- **Contribution bullet (line 185) and Related Work (line 719)** need the same attribution.
- **Grotto's description of LLAMA conflicts with LLAMA's own.** Grotto says LLAMA evaluates "in the 'obvious' way using multiple rounds of Du-Atallah", while LLAMA describes a sign-extension round followed by a local inner product ([Grotto §3](https://doi.org/10.1145/3576915.3623147); [LLAMA §5.1](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)). PriX should cite LLAMA's own text.

## Which gains over SIGMA survive, and what PriX must measure

The table below scores each claimed gain against the five equal-terms conditions. "Survives" means the claim would plausibly hold with all five equalized. "Different contract" means the claim is real but answers a different question from SIGMA's.

| Claim | Truncation functionality | Fresh per-element masks | Real multi-party accuracy | Real-checkpoint ranges | SIGMA rerun | Verdict |
|---|---|---|---|---|---|---|
| FuseFSS 1.24-1.50× end to end, keys 20-24% smaller ([FuseFSS](https://arxiv.org/html/2606.09551)) | Same as SIGMA's in the bridge [I]; the scalar gate omits ARS [V] | Bridge yes; microbenchmarks no [V] | No: quantization-only emulation [V] | Not stated | Probably, same harness [I] | **Partly survives as a system result.** It does not show the DMPF gate, because the bridge's table gates are SIGMA's LUT and inverse/rsqrt precision drops to 6 bits [V]. The per-gate 4.96-6.25× key claim does not survive (about 4% end to end) |
| SHAFT 1.3× on BERT, 25-41% less communication; ePrint 1.8-2.4×, 62-70% ([NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); [ePrint](https://eprint.iacr.org/2025/2324)) | No: 0-round local vs faithful | n/a; Fourier mask not reduced mod period (PriX §7) | No: world_size = 1 [V] | Softmax clamp; NR diverges on real LayerNorm | No: quoted, then modelled | **Does not survive.** 2 × 17.68 GB of SIGMA keys at 1 Gbps is about 35 of the 38.42 s, and SHAFT's own preprocessing costs nothing under TFP [I] |
| BumbleBee: 84% less communication than SIGMA ([BumbleBee](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf)) | Different (Cheetah) | n/a | Yes [P] | Not shown | No: SIGMA estimated | **Different contract** (dealer-free). The communication gain counts SIGMA's key bytes; the time comparison is estimated, and the authors caution that it "may not be equitable" |
| BLB: BERT-base LAN 6.1 vs 7.8 min, 3.0 vs 34.4 GB ([BLB](https://arxiv.org/html/2508.19525v1)) | Probabilistic local in an extended ring [I] | n/s | n/s | n/s | **Yes**, including key transmission | **Different contract** (dealer-free). It is the only paper that reran SIGMA end to end; the gain comes from removing the dealer |
| FLUTE 3× ([FLUTE](https://doi.org/10.1109/TDSC.2025.3610646)) | n/s | n/s | n/s | n/s | n/s | **Does not survive**: partial encryption is a weaker security claim |
| Quantized BERT 9× ([arXiv 2508.01636](https://arxiv.org/html/2508.01636)) | Local `trc` | n/s | n/s; GLUE 87.2 → 82.9 | No | n/s; text and table disagree (1212 s vs 12311.4 ms) | **Does not survive**: different model and threat model |
| FASTI 5× communication; PrivMLLM 1.3-3×; Matchmaker up to 21× | n/s | n/s | n/s | n/s | n/s | **Unverifiable** (abstract only) |
| SIGMA over Grotto: 2-9× compute, 3-8× communication ([SIGMA §7.1.1](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)) | Grotto default is biased; Grotto+ is faithful | Yes | n/a | n/a | No: PRG counts, code called "unavailable" | **Unmeasured.** Communication is setup-independent and plausible (GeLU 320 vs 58 B/elem); compute is a proxy |
| SIGMA over CrypTen: 12.2-19× ([SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)) | CrypTen uses local truncation | Yes | Cleartext [V] | Clipped domains | CrypTen rerun | **Survives and is conservative**: a faithful-truncation CrypTen would be slower [I] |

**PriX must produce the comparison itself.** The SoKs reach the same conclusion: equal terms requires reimplementation on one substrate ([Das et al.](https://arxiv.org/html/2610.19607)), and that is the factorization PriX's §6.7 already sets up ([prix.tex §6.7](../paper/prix.tex)). The table below lists what PriX still has to measure or state for its claims against SIGMA and Grotto to be defensible. Several cells in PriX's paper are still `\res{}` placeholders, and the GPU decomposition against official SIGMA is marked as a TODO in the source.

| # | Measurement or statement | Why it is needed |
|---|---|---|
| 1 | Official SIGMA (`f24bf3e`) and PriX `sigma_paper` / `sigma` / `spline` on the **same GPU**, filling `DecompSigmaImplGpuX` and `DecompSigmaTotGpuX` | Every successor's SIGMA figure is from a different machine or a model. The GPU run is the one SIGMA's headline uses |
| 2 | Report offline and online separately, plus end to end with key transfer at a stated measured bandwidth | Lets readers check the 35-of-38 s key-transfer effect that SHAFT, BumbleBee and BLB build on; SIGMA's artifact never transfers keys [V] |
| 3 | Equal truncation functionality: Π^ARS in every FSS preset, plus the `_egk` variants as an axis | Already designed. The headline `spline` vs SIGMA number must be the Π^ARS one |
| 4 | Cost of making the coarse-index activation gates **deterministic** (borrow DCF or s_idx = 0) | PriX's own `spline` gates shift x̂ locally, which is cutoff-revealing (Limitations), while `sigma` avoids local masked-input shifts. Without this row, "same truncation functionality" holds for products but not for gate indexing |
| 5 | Key bytes per element with no amortization, for `spline`, `sigma` and `fusefss`, checked against SIGMA's Table 9 (BERT-base 16.84 GB) | Confirms per-element masks and makes the comparison with SIGMA's paper direct; FuseFSS's numbers need its unreused key |
| 6 | Accuracy from real 2-party PriX runs on released checkpoints for `spline`, `sigma` and `sigma_paper` | No published SIGMA-successor accuracy comes from a real run [V] |
| 7 | Official SIGMA accuracy: confirm on a subset that its 2PC binary equals its cleartext backend at the checkpoint ranges PriX measures | SIGMA's Table 4 path is unstated; a bitwise check settles it |
| 8 | SIGMA's clipping on real checkpoints: nExp [0, 16), inverse [1, k], GeLU (−4, 4) with ReLU tail, 13-bit rsqrt | PriX §3 claims that ranges break approximations; SIGMA's clips need the same treatment as `spline`'s 2^12 bound |
| 9 | Equal-accuracy cost (`sigma_big` vs `spline`) as the headline cost comparison | Removes the objection that `spline` is cheaper because it is less accurate, or the reverse |
| 10 | **Run the official Grotto artifact** (github.com/DigitalLibertiesLab/grotto) on a few gadgets and check `grotto` / `spline_grotto` against it; compare with **Grotto+** | SIGMA never ran Grotto, and PriX names Grotto as a main opponent. The faithful variant is Grotto+ |
| 11 | An analytic Boyle et al. Fig. 5 key-size row (Thm. 6 formula) at PriX's m, d and k, next to `spline` and `spline_grotto` | Isolates the novelty claim (m-independent payload) against the true closest construction. An analytic row avoids adding a variant |
| 12 | Measured, or `tc`-emulated, LAN and WAN; no formula times | FuseFSS and SHAFT model their network |
| 13 | FuseFSS end to end with `SUF_INV_FRAC` / `SUF_RSQRT_FRAC` set to SIGMA's precision | Separates the DMPF gain from the 6-bit precision drop, if FuseFSS stays in the paper as evidence |
| 14 | A two-process rerun of SHAFT's `test_bert_base_acc.sh` without `--acc` | Turns the one-party accuracy finding into a measured difference |

SHAFT, CrypTen and FuseFSS belong in this argument as evidence: they show how claimed gains over SIGMA disappear once accounting is equalized. They are not the main opponent, so rows 13 and 14 are optional for the core claim. Rows 1-11 are not.

## Issues to disclose to authors, and open gaps

Two findings are new to the PriX record and need confirmation by proof of concept before disclosure. Several others are methodology divergences that authors should hear before the paper characterises them.

| Artifact | Issue | Status | Severity |
|---|---|---|---|
| Curl @ `b114749` | **TFP one-hot mask-range leak.** `generate_one_hot` shares `r_clear = r % lut_size` as the mask, while `evaluate_lut` opens `x − r` over the full 64-bit ring. The opening reveals the LUT index to within one table width to both parties. The TTP path is correct ([tfp_provider.py:80-92](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/curl/mpc/provider/tfp_provider.py#L80-L92); [beaver.py:246-251](https://github.com/jimouris/curl/blob/b1147490af77706c83c810604cac3c059d2ae457/curl/mpc/primitives/beaver.py#L246-L251)) | [V] in code; needs a PoC like `baselines/shaft/run_fourier_leak.sh` | Security, under the provider used for communication figures. PriX co-authors include Curl authors |
| Curl | Default `bior-lut-only` GeLU wraps for \|x\| ≥ 4; `inv_sqrt` bior has no range check for inputs ≥ 2 | [V] | Correctness on real checkpoints. PriX's `curl` preset must state whether it reproduces the wrap |
| SecFormer @ `4c1db49` | **Reused, narrow Fourier mask.** `t` is drawn once at construction and reused on every forward pass; it lies in [−1024, 0) and is not reduced mod the period before opening; party 0 knows it under TFP. Its generation is also outside the timed pass ([utils.py:167-199](https://github.com/jinglong696/SecFormer/blob/4c1db49c27a2c00a6279df143e5c218c6f0ad56e/efficiency/utils.py#L167-L199)) | [V] in code; PoC pending | Security: two openings reveal x1 − x2 exactly. Preprocessing is missing from Table 3 [I] |
| SHAFT @ `e7536c9` | Accuracy from a one-party `--acc` run; times from a formula; SIGMA quoted; NDSS and ePrint claims conflict (1.3× vs 1.8-2.4×); misstates SecFormer's truncation | [V] / [P] | Methodology. The Fourier-mask leak was already reported (PriX §7) |
| FuseFSS @ `6f8dbbe` | The accuracy emulation applies no gates; the bridge uses SIGMA's LUTs and 6-bit inverse/rsqrt; the model benchmark uses an unmasked or single-mask input with seed 1234 | [V] | Methodology. The r_in leak and leaf-sign bug were already reported |
| SIGMA @ `f24bf3e` | In-process dealer with fixed curand seed 12345; accuracy backend unstated; "Grotto code unavailable": consistent with today (the named repo returns 404 as of 2026-11-19; only libdpf, with Grotto's prefix-parity kernel, is public) | [V] / [P] | Documentation, not a protocol flaw; worth a note to the authors |
| Nimbus, Quantized BERT | Internal inconsistencies: Nimbus says 4.7× in the abstract and 5.9× in the introduction ([Nimbus](https://arxiv.org/pdf/2411.15707)); Quantized BERT gives SIGMA as 1212 s in the text and 12311.4 ms in a table ([arXiv 2508.01636](https://arxiv.org/html/2508.01636)) | [P] | Reporting errors |

**Open gaps.**

*Papers we could not read in full:*
- Orca, FLUTE, FASTI, Matchmaker, PrivMLLM, CipherGPT and BOLT: ePrint 403 errors or closed access.
- The Kei-Chow SoK: abstract only.
- Chen et al.'s rerun appendix.

So the claims of FLUTE, FASTI, PrivMLLM and Matchmaker over SIGMA remain unverifiable rather than refuted.

*Questions left unanswered:*
- **FuseFSS's numeric ring and scale.** Neither its ring and scale, nor whether its paper's per-gate key tables come from the scalar-mask benchmark, were extracted.
- **SIGMA's accuracy backend.** Whether its Table 4 used `SecureMLClearText` or `ClearText` is unconfirmed.
- **SIGMA's GPU communication count.** Whether its `Total Comm` includes the CPU `Rsqrt` traffic is unverified.
- **Truncation in Curl, SecFormer and PUMA.** Whether Curl's paper communication was measured under TFP, and whether SecFormer's `operation/` microbenchmarks reuse `t` in the same way, are both unchecked. Which `Trunc` kernel spu 0.9.5 registers for PUMA's runs is also unverified.
- **Out-of-range frequency.** How often each artifact's domain is exceeded on PriX's six checkpoints needs runs.
- **Spline-gate novelty screen.** For the novelty claim, the full texts of ZIPFormer, the "Key-Reduced DCF" paper, LightShark, SHARK and arXiv 2610.04818 (piecewise polynomials with DCF interval selection under trusted hardware) were not read. A ρ-style payload there is not ruled out.

## Conclusion

The field's comparison problem is not that SIGMA's successors are slow. Their gains over SIGMA are produced by accounting, and each relaxed axis compounds the others:
- free TFP randomness against SIGMA's dealer keys sent over 1 Gbps;
- local truncation against faithful ARS;
- one-party or quantization-only accuracy against SIGMA's protocol-mirroring cleartext;
- single-mask microbenchmarks against per-wire keys;
- modelled networks against measured ones.

SIGMA's own artifact has a mirror-image weakness: its benchmark never transfers a key, which is exactly the cost the successors add back. The comparison that matters is therefore one that fixes the dealer accounting in both directions. PriX's substrate is positioned to make it, if it reports offline transfer, deterministic gate indexing and real-run accuracy explicitly, rather than inheriting any of the shortcuts it criticises.

On novelty, the honest claim is narrower and stronger than the current text's. PriX did not invent one-round DCF splines; Boyle et al. did, at a key cost linear in the number of pieces. PriX shows that this linearity is not inherent. With mask monomials as a shared payload and a cyclic telescoping that cancels the only secret correction, the Boyle et al. gate collapses to Grotto's key size without Grotto's extra round. Framed that way, with an analytic Boyle et al. key-size row and a run of the official Grotto artifact, the contribution can withstand a reviewer who knows the FSS literature.

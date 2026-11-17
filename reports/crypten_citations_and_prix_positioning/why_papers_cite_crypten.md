# Why papers cite CrypTen (Knott et al., NeurIPS 2021, arXiv 2109.00984): qualitative roles, as of November 2026

Method note (applies to every section). Primary data set: the Semantic Scholar (S2) citation-context API for arXiv:2109.00984, pulled 2026-11-14. It returned 592 citing papers, 440 of them with at least one extracted citing sentence. "S2 contexts" below means a sentence taken verbatim from that dump; the only edits are collapsing PDF small-caps artefacts such as "C RYP T EN" to "CrypTen" and trimming with "...". Full texts of PUMA, MPCFormer, SecFormer, SIGMA, Piranha, Nimbus, Ditto, PriViT, East, MPC-Minimized (Marill) and Li et al. 2023 were downloaded and string-searched directly. S2 source for all "S2 contexts" items: [S2 citations API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=contexts,intents,title,venue,year&limit=1000).

## 1. In what roles is CrypTen cited? (taxonomy with quoted examples)

### Takeaway
Seven distinct roles show up: (G) generic "MPC-for-ML exists" background, (B) implementation/evaluation substrate, (C) benchmark baseline, (A) source of specific approximations and sub-protocols, (K) target of critique, (U) usability/API exemplar, and (X) miscitation. One paper often uses several roles at once (SIGMA: baseline + critique; Curl and SHAFT: substrate + approximation source + critique + usability exemplar).

### Cited Findings

**(B) Substrate: the citing work is implemented or measured on CrypTen**
- CryptGPU (S&P 2021): "We build our system on top of CrypTen [24], which is itself built on top of the popular machine learning framework PyTorch [21]." and "CryptGPU is built on top of PyTorch [21] and CrypTen [24] to make it easy to use for machine learning developers and researchers." — S2 contexts; [CryptGPU](https://arxiv.org/abs/2104.10949)
- MPCFormer (ICLR 2023): "We implement MPCFORMER on an MPC system (Knott et al., 2021), with various MPC-friendly approximations." and "Time breakdown is measured with CrypTen, which implements secret sharing with semi-honest adversaries assumption". Its Appendix A.1 is titled "A concrete system implementation of MPC: CrypTen". — [MPCFormer](https://arxiv.org/abs/2211.01452)
- SecFormer (ACL 2024): "We implemented SecFormer using CrypTen, a semi-honest privacy-preserving machine learning framework based on secret sharing." and "We also re-implement PUMA on CrypTen for consistency." — [SecFormer](https://arxiv.org/abs/2401.00793)
- Curl (2024): "Curl builds on top of the user-friendly CrypTen [45] framework, offering high flexibility and low adoption friction for developers and researchers, thereby democratizing access to secure computation techniques." — S2 contexts; [Curl](https://eprint.iacr.org/2024/1127)
- SHAFT (NDSS 2025): "Building on CrypTen [19] with ML-developer-friendly APIs, SHAFT enables seamless import of pretrained models from the popular Hugging Face transformer library [23] via ONNX" and "Like CrypTen [19], we implement the tensor-computation APIs of the popular PyTorch library [21]." — S2 contexts
- Fission (IEEE CNS 2025): "We build Fission on top of CrypTen [11], which exposes MPC primitives via common machine learning abstractions such as tensors and modular neural networks." — S2 contexts
- Comet (S&P 2025): "Comet is implemented based on Crypten [42], a widely-used MPC framework." — S2 contexts
- CryptPEFT (NDSS 2025): "we build our inference system using the privacy-preserving machine learning framework CrypTen [30], which implements secure computation protocols based on secret sharing." — S2 contexts
- HummingBird (2023): "We describe and evaluate the idea of HummingBird on top of CrypTen [12], a GMW-based multi-server MPC framework developed and maintained by Meta." — S2 contexts; [HummingBird](https://arxiv.org/abs/2309.05846)
- CompactTag (2023): "We implement the online phase of SPDZ2k and CompactTag for DNNs on the basis of CrypTen [29], a PyTorch-based [38] MPC framework." — S2 contexts
- MPC-Pipe (2022): "Implementation of MPC-Pipe is based on CrypTen [34], an MPC framework based on PyTorch from Meta AI." — S2 contexts
- MERGE (AAAI 2024): "We implement the whole MPC system based on Crypten (Knott et al. 2021), a semi-honest MPC framework built on PyTorch." — S2 contexts
- SelectFormer (2023): "We implement our scheme based on Crypten (Knott et al., 2021), a popular MPC framework." — S2 contexts
- Architecture-search / "MPC-friendly model" papers use it purely as a latency meter. SAL-ViT (ICCV 2023): "We measure PI latency using CrypTen [15] under the semi-honest threat model [25] on a 8-Core Intel CPU with 16 GB RAM." AutoReP (ICCV 2023): "...exhibit higher 2PC comparison overhead than CrypTen [27] framework which is adopted in our research." RNA-ViT, DeepShare, IG-3D, MPCViT (which cites it for the exponential approximation) follow the same pattern. — S2 contexts
- Applied/domain papers use it as an off-the-shelf library: "FedscGen employs secure multiparty computation (SMPC) using the CrypTen [61] framework" (Genome Biology 2025); "We employ Crypten to encrypt EEG data [19]" (Globecom 2023); "Our experiments are based on CrypTen [26]" (KSFed 2025); "We realized the MPC version of logistic regression by utilizing Facebook's CrypTen framework [52] built on top of the Pytorch [53] Python library" (IEEE Access 2021). — S2 contexts
- Federated-learning papers cite it as the place where the security proofs of their building blocks live: "Secure multiplication MULT, secure comparison PC, secure division DIV, secure square root SQRT, and secure AND operations AND have been proved to be secure in CrypTen [26]." (IoT-J 2023); "Lemma 4: The protocols SMUL, SAND, SDIV, SCMP, and SMIN are secure in the semi-honest model [25]." (TIFS 2024). — S2 contexts

**(C) Baseline to beat**
- SIGMA (PoPETs 2024): "For end-to-end evaluation of transformers, CrypTen [47] is our primary baseline. CrypTen is the state-of-the-art that supports the operations present in transformers, works in the 2PC with preprocessing model, and provides GPU-accelerated implementations." and "Sigma is 12.2 − 19× faster than CrypTen and requires 8.4 − 11.6× lower communication for small models (Table 5). On larger models (such as Llama2-7B), CrypTen runs out of GPU memory." — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Orca (S&P 2024): "Orca achieves the first ever sub-second ImageNet-scale inference of VGG-16 and ResNet-50 and outperforms the state-of-the-art [30], [41] by 8 − 103× (Table 9)." ([41] = CrypTen, [30] = LLAMA.) — S2 contexts
- SecretFlow-SPU (USENIX ATC 2023): "For performance, we use three state-of-the-art MPC-enabled PPML frameworks (i.e., MP-SPDZ [29], TF Encrypted [14], and CrypTen [33]) as the baseline." and "The most relevant works to SPU are TF Encrypted [14], CrypTen [33], and MP-SPDZ [29]." — S2 contexts
- Matchmaker (2025): "In Section 7.1, we compare the performance of LSS_M with state-of-the-art systems based on LSS, Piranha [76] and CrypTen [42]." — S2 contexts
- Fission (2025): "This results in more than 8× faster evaluation for BERT [1], 5× faster evaluation for ModernBERT [2], and more than 3× faster evaluation of LLama 3 1B [3] over CrypTen [11]." — S2 contexts
- SecFormer: "ΠLayerNorm is up to 4.5 times faster than CrypTen (Knott et al., 2021)." — S2 contexts
- PrivMLLM (ICNP 2025): "Compared with SHAFT [19] and CrypTen [55], our approach consistently reduces both communication and runtime". — S2 contexts
- Keller & Sun, Secure Quantized Training (ICML 2021): "The figures for CrypTen (Knott et al., 2021) were obtained by running an adaption of their mpc_autograd_cnn example to the full LeNet with SGD and learning rate 0.01." — S2 contexts
- Privacy-Preserving LLMs Routing (2026): "Baseline (Knott et al., 2021), which leverages CrypTen's built-in max function to iteratively perform the Top-1 operation four times". — S2 contexts

**(A) Source of approximations and sub-protocols**
- SHAFT: "For private transformer inference frameworks, PUMA [29], East [31], SecFormer [14], BumbleBee [27], and NEXUS [33] adopt iterative approximations from CrypTen [19] and Crypt-GPU [34]." and "CrypTen [19] approximates e^x by its limit characterization." — S2 contexts
- BumbleBee (NDSS 2025): "For the softmax function, [45], [68] also use the Taylor series (1 + x/2^n)^(2^n) to approximate the exponentiation except they do not apply the range clipping." — S2 contexts
- NFGen (CCS 2022): "CrypTen [26] and CryptGPU [41] adopt a series of plaintext algorithms like Newton-Raphson iterations, limit approximations to implement 1/x, e^x, √x and ln x." — S2 contexts
- SecGNN (IEEE TSC 2022): "Inspired by the recent work [64], we approximate the reciprocal by the iterative Newton-Raphson algorithm" and "we first approximate e using its limit characterization [64]". — S2 contexts
- SecP-Tuning (2025): "The number of iterations is set to 10 in [Knott et al., 2021] by default." and "The maximum of the n-element vector x is implemented by calling log2 n privacy-preserving comparisons using the tree reduction algorithm [Knott et al., 2021]." — S2 contexts
- SECRECY (NSDI 2023): "we rely on the single-bit conversion protocol also used in CrypTen [70], which requires two rounds of communication." — S2 contexts
- Curl: "the procedure using algorithm 2 in [45] to convert binary shares into arithmetic shares (B2A)". — S2 contexts
- PUMA cites it as the LayerNorm recipe it improves: "To securely evaluate this formula, CrypTen sequentially executes the MPC protocols of square-root, reciprocal, and multiplication. However, we observe that ... is equal to (x[i] − µ) · σ^(−1/2)." — [PUMA](https://arxiv.org/abs/2307.12533)
- Wang et al., "Characterization of MPC-based Private Inference for Transformer-based Models" (ISPASS 2022, co-authored by a CrypTen author): "CrypTen employs 64-bit fixed-point numbers and uses 16 bits as the precision bits [14]." — S2 contexts
- The CrypTen paper itself states the recipe that others quote: "CrypTen evaluates exponentials using a limit approximation, logarithms using Householder iterations [38], and reciprocals using Newton-Rhapson iterations." — [CrypTen paper](https://arxiv.org/abs/2109.00984)

**(K) Target of critique** (details in section 5)
- SIGMA: "it fails to provide standard 2PC security because it uses insecure local truncations." — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Iron (NeurIPS 2022): "Note that, [11] also proposed a softmax protocol but in an unrealistic setting, where except the client and the server, a trusted third party (TTP) exists and assists to generate correlated randomness". — S2 contexts

**(U) Usability/API exemplar**
- Privacy-Preserving ML: Methods, Challenges and Directions (2021): "in order to promote secure MPC adoption in the machine learning domain, Knott et al. [162] proposed the CrypTen framework, which exposes popular MPC primitives via abstractions that are commonly appeared in various machine learning frameworks, such as tensor computations, automatic differentiation, and modular neural n[etworks]". — S2 contexts
- A Survey On Secure Machine Learning (2025): "The CrypTen [KVH+21] framework from Facebook AI Research exemplifies a significant stride in making MPC protocols accessible to machine learning practitioners who lack deep cryptographic expertise." — S2 contexts
- MPCDiff (NDSS 2024): "Meta (Facebook) provides MPC-enabled DL frameworks whose APIs resemble that of PyTorch, thus easing the usage and migration for PyTorch users [57]." — S2 contexts
- SoK: Cryptographic Neural-Network Computation (S&P 2023): "CrypTen [77] proposes PyTorch-style APIs for 2PC protocols (mainly from FalconN's protocol [69])." — S2 contexts
- CoPriv (NeurIPS 2023): "CrypTen [29] proposes a software framework that provides a flexible machine learning focused API." — S2 contexts

**(G) Generic background string cite**
- BOLT (S&P 2024) cites it once, in a list: "significant efforts have been made to design efficient cryptographic protocols that securely evaluate ML algorithms, e.g., [39], [77], [29], [41], [78], [50]." — S2 contexts
- Opacus (2021): "Crypten [7] does training in a secure multi-party setting, without explicit noise addition." — S2 contexts
- Intelligent AI Delegation (2026): "homomorphic encryption (Acar et al., 2018) and secure multi-party computation (Goldreich, 1998; Knott et al., 2021) allow for computation to be performed on encrypted data." — S2 contexts
- AICrypto (2025): "differential privacy (Abadi et al., 2016), homomorphic encryption (Aono et al., 2017), and secure multi-party computation (Knott et al., 2021) are widely applied to protect privacy in machine learning and deep learning." Here CrypTen stands in as the canonical reference for MPC itself, next to Abadi et al. for DP. — S2 contexts
- Transformers in Medical Imaging: A Survey (1,407 citations itself): "CrypTen [419] PyTorch Framework to facilitate research in secure and privacy-preserving machine learning." — S2 contexts

**(X) Miscitations and wrong descriptions** (still count as citations)
- "Knott et al. [14] aimed to visualize a smart house based on two distinct and developing technologies: SR for automating and face recognition for security purposes." (Cluster Computing 2024). — S2 contexts
- "CrypTen is a new framework built on PyTorch to facilitate research in FL [280]." (IEEE COMST 2022); "FL frameworks such as Crypten [15] provide support for this kind of SA." (Flower secure aggregation, 2021). — S2 contexts
- "FATE[2], PySyft [3], TF Encrypted [4], and CrypTen[1], they all apply homomorphic encryption (HE)" (TDSC 2023; HashVFL repeats it). — S2 contexts
- "Knott et al. propose CryptTen [111], built on top of TensorFlow." (IEEE Access survey 2025). — S2 contexts
- PUMA calls it "a three-party framework that uses a non-colluding third party". — [PUMA](https://arxiv.org/abs/2307.12533)

### Inferences
- The same artefact is cited for different reasons by different communities: crypto/systems papers cite it as a baseline or a critique target; ML-architecture papers (MPCFormer lineage, ViT/ReLU-reduction NAS) cite it as the measuring instrument; FL/IoT/medical papers cite it as "the MPC reference".
- The substrate role produces second-order citations: every paper that compares against MPCFormer, CryptGPU, SecFormer, SHAFT or Curl must name the engine underneath (see Nimbus, SIGMA, Curl, HawkEye quotes in section 4).
- Role (X) shows a share of citers never opened the paper; the name plus "PyTorch + privacy" is enough to earn the reference.

### Gaps
- S2 extracted contexts for 440 of 592 citing papers; the other 152 (mostly paywalled journals and 2025-26 items) could not be classified.
- S2's list is incomplete. Piranha (USENIX Security 2022) cites the GitHub repository, not the paper ("[21] Crypten: Privacy-preserving machine learning built on pytorch. https://github.com/facebookresearch/CrypTen, 2019."), so it is absent from the S2 list — [Piranha](https://www.usenix.org/system/files/sec22-watson.pdf). Citations to the repo or to the 2020 NeurIPS PPML workshop version are not consistently merged.
- No Google Scholar count was obtained (not machine-accessible); a third-party aggregator showed "Cited by 390", which is stale relative to S2's 592 — [Liner](https://liner.com/review/crypten-secure-multiparty-computation-meets-machine-learning).

## 2. Roughly what proportion falls in each role?

### Takeaway
In a seeded random sample of 68 unique citing papers, about half (51%) cite CrypTen only as generic background, about a quarter (26%) build on or measure with it, about 9% borrow a specific approximation or sub-protocol, about 7% use it as a benchmark baseline, and only about 3% cite it primarily to criticise it. Whole-corpus keyword counts agree: 54% of citing papers never write the word "CrypTen" in the citing sentence, and 23-26% use build-on language.

### Cited Findings
- Corpus size and shape: 592 citing papers; by year 2020: 3, 2021: 30, 2022: 54, 2023: 102, 2024: 123, 2025: 157, 2026 (to mid-Nov): 105, undated: 18. S2 marks 91-95 as "influential" (about 16%). — [S2 citations API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=contexts,intents,title,venue,year&limit=1000); [S2 paper record](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984?fields=title,citationCount,influentialCitationCount)
- Top venues of citing papers: arXiv 93, IACR ePrint 43, IEEE S&P 17, IEEE TDSC 15, IEEE TIFS 14, IEEE IoT-J 10, USENIX Security 9, NeurIPS 8, PoPETs 7, CCS 7, NDSS 7, ASPLOS 5, ICCV 4, ICML 4, DAC 4, ACL 3, ICLR 3, AAAI 3. — S2 contexts (venue field)
- S2's own intent labels (papers with a label): methodology 123, background 115, result 2. — S2 contexts (intents field)
- Hand classification of a random sample (Python `random.seed(20261114)`, 70 draws from the 440 with contexts, 68 unique after removing a duplicate record), primary role only:

| Role | n | Share | Sample members (year) |
|---|---|---|---|
| G generic background / framework list | 35 | 51% | VILLAIN (2023), LinGCN (2023), SoK NN extraction side channels (2024), DCT-CryptoNets (2024), EQO (2024), SEEC (2025), Nature MI HE-RL (2025), FASTI (2026), Nappa (2026), SwiftSNNI (2026), FLUTE-LLM (2026), plus 24 FL/IoT/survey papers |
| B substrate (implemented on / measured with) | 18 | 26% | PRECAD (2021), MPC-Pipe (2022), CipherNav (2022), EEG depression (2023), document-image benchmark (2024), MPC-Minimized/Marill (2024), xMLP (2024), Centaur (2024), Comet (2025), FedscGen (2025), ranking FL (2025), KSFed (2025), CryptPEFT (2025), DeepShare (2025), IG-3D (2026), CipherBD (2026), gesture recognition (2026), Beyond Latency (2026) |
| A approximation / sub-protocol source | 6 | 9% | NFGen (2022), Privet (2023), Confidential Truth Finding (2023), MapComp (2024), decentralized graph learning (2025), Efficiently Provable Approximations (2025) |
| C benchmark baseline | 5 | 7% | UniFed (2022), SecretFlow-SPU (2023), air-pollution secure training (2023), Comet-arXiv (2024), MLFormer (2024) |
| K critique as the main point | 2 | 3% | Secure Floating-Point Training (2023), HEPIC (2026) |
| X miscitation | 1 | 1.5% | Cluster Computing smart-house (2024) |
| unclear from contexts | 1 | 1.5% | Covert Attacks on ML Training in Passively Secure MPC (2025) |

  — S2 contexts; classification is this researcher's judgement from the extracted sentences
- A critical remark appears as a secondary element in about 7 further sample papers (air-pollution training, Centaur, HEPIC-style TTP remarks, data-pipelines review, GNN paper "though they often rely on trusted third parties"), so roughly 13% of the sample says something negative. — S2 contexts
- Whole-corpus keyword counts over the 440 papers with contexts: build-on phrasing 101-114 (23-26%); "PyTorch" 48 (11%); "popular / widely-used / well-known / state-of-the-art" 50 (11%); semi-honest 47 (11%); slow/overhead/expensive 51 (12%); GPU 29 (7%); Newton/reciprocal/limit approximation 23 (5%); Facebook/Meta 21 (5%); trusted dealer/TTP 21 (5%); truncation 15 (3%); accessible/user-friendly/ML-abstractions 12 (3%); autograd 5 (1%); "tutorial" 0. — S2 contexts (regex counts)
- 238 of 440 (54%) never write "CrypTen" in any extracted citing sentence (bare bracket in a list); 246 of 440 (56%) have exactly one citing sentence. — S2 contexts
- Trend: share of citing papers that never name CrypTen in the sentence was 4/23 (17%) in 2021, 24/45 (53%) in 2022, 37/71 (52%) in 2023, 49/86 (57%) in 2024, 68/119 (57%) in 2025, 42/77 (55%) in 2026. Build-on phrasing fell from 12/23 (52%) in 2021 to 25/119 (21%) in 2025 and 13/77 (17%) in 2026, while absolute build-on counts stayed at 18-25 per year for 2023-2025. — S2 contexts
- Citing papers with transformer/LLM/BERT/GPT/attention in the title: 5 (2022), 10 (2023), 17 (2024), 18 (2025), 20 (2026 to date); 72 in total, about 12% of all citers. — S2 contexts

### Inferences
- The citation mass is the generic tail; the citation engine is the substrate role. Roughly 20 new papers per year are still implemented on CrypTen, and each of those spawns comparisons that cite it again.
- The baseline role is small in count (about 7%) but concentrated in the high-visibility crypto/systems papers (SIGMA, Orca, SPU, Matchmaker).
- From 2022 onward CrypTen became a "default reference for MPC in ML": the stable ~55% bare-bracket share and the steady growth in annual citations (54 → 157 between 2022 and 2025) are consistent with it being copied between related-work sections.
- Sample size 68 gives roughly ±12 percentage points at 95% for the 51% figure and ±10 for the 26% figure; treat single-digit categories as order-of-magnitude.

### Gaps
- The 152 papers without contexts skew toward journals and very recent work and are probably more generic than the classified ones; the generic share is therefore more likely under- than over-estimated.
- Only primary role was counted; a multi-label count over a larger sample was not done.

## 3. Which design/story choices made CrypTen the default thing to cite?

### Takeaway
Citing authors overwhelmingly describe CrypTen by three attributes: "built on PyTorch / PyTorch-like API", "from Facebook/Meta", and "popular/widely used", with GPU support the fourth. Autograd, the tutorials, the NeurIPS venue and the specific benchmark models are almost never mentioned by citers; their effect, if any, is indirect.

### Cited Findings
- The paper's own framing: "Adoption of secure MPC is hampered by the absence of flexible software frameworks that 'speak the language' of machine-learning researchers and engineers. To foster adoption of secure MPC in machine learning, we present CrypTen: a software framework that exposes popular secure MPC primitives via abstractions that are common in modern machine-learning frameworks, such as tensor computations, automatic differentiation, and modular neural networks." and "two parties using CrypTen can securely predict phonemes in speech recordings using Wav2Letter [18] faster than real-time." Affiliation line: "Facebook AI Research". — [CrypTen paper](https://arxiv.org/abs/2109.00984)
- Citers repeat that abstract sentence nearly verbatim: Fission (2025) "exposes MPC primitives via common machine learning abstractions such as tensors and modular neural networks"; AIGC survey (2023) "by means of computations commonly found in modern machine learning frameworks, such as tensor calculus, automatic differentiation, and modular neural..."; Semantic Communication survey (2024) "a user-friendly framework named CrypTen by offering MPC services through familiar ML abstractions". — S2 contexts
- PyTorch is the most frequent descriptor (48 of 440 papers): "CrypTen [15] ... provides a PyTorch [26] interface, making it easy for researchers to implement private inference" (Confidential Trends 2024); "PyTorch-compatible CrypTen [47], and GPU extension CryptGPU [76] for secure tensor processing" (ASPLOS 2022 characterization); "CrypTen [13] provides a PyTorch-compatible MPC framework" (LLM-Redactor 2026); "a well-established framework for integrating SMPC-based encryption with standard Pytorch models" (IJDAR 2024); "CrypTFlow2 [46] and CrypTen [33] are frameworks that provide easy to use APIs that integrate with TensorFlow and PyTorch, respectively" (HE-MAN 2023). — S2 contexts
- Brand (21 of 440 papers name Facebook/Meta): "Facebook's CrypTen [22] and Cape Privacy's TFEncrypted [23]" (TDSC 2023; also Leia 2022); "Facebook's CrypTen [42] and Ant's SecretFlow [43]" (TIFS 2024); "many IT giants have released MPL frameworks, such as CrypTen [25] released by Facebook, TF-Encrypted [9] released by Google, and SecretFlow [30] released by Ant group" (HawkEye, USENIX Security 2025); "Industrial giants, including Meta (Facebook), Microsoft, and Alibaba, are actively developing and promoting their MPC frameworks for DL" (MPCDiff, NDSS 2024); "PPML has become a hot topic ... gained the attention of major software, service and hardware vendors, e.g., Facebook [66], Google [16], Intel [15], and Microsoft [82]" (VASA 2021); "another fixed-point based industrial MPC framework, Crypten [37]" (ePrint 2023); "Pure Secret Sharing (SS) methods, often underpinned by Facebook's CrypTen [16]" (FASTI 2026). — S2 contexts
- Popularity as a self-reinforcing reason (50 of 440): "CrypTen is popular due to its high-speed GPU support [12] and has served as a foundation of several recent works [32,42,43]." (HummingBird 2023); "the popular CrypTen framework [12]" (HummingBird); "a popular MPC framework" (SelectFormer 2023); "a widely-used MPC framework" (Comet, S&P 2025); "a popular SMPC-based solution developed by Facebook" (2022); "three popular MPC-hardened DL frameworks: CrypTen [57], [4], TF-Encrypted [6], and PySyft [1]" (MPCDiff 2024); "we do not deviate from protocols implemented by well-known frameworks such as Crypten" (SelectFormer). — S2 contexts
- GPU (29 of 440): "Here, CrypTen [41] uses GPUs and LLAMA [30] is CPU only." (Orca); "Since the 2PC-Dealer framework [39] supports GPU acceleration, we ran it on the V100." (MPC-Minimized); SIGMA's reason for choosing it as baseline: "works in the 2PC with preprocessing model, and provides GPU-accelerated implementations". — S2 contexts; [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- "No need to be a cryptographer": NFGen (CCS 2022) "general-purpose MPC platforms [7, 23, 26, 29, 37, 41] that provide high-level abstractions and practical performance, allowing people to develop secure data processing applications without understanding the details of underlying MPC protocols"; A Survey On Secure ML (2025) "accessible to machine learning practitioners who lack deep cryptographic expertise"; a 2026 biomedical scoping review "These tools abstract cryptographic complexity and allow non-specialists to build secure workflows". — S2 contexts
- Its examples are used as ready-made benchmarks: Keller & Sun (ICML 2021) "CrypTen provides an MNIST training example (mpc_autograd_cnn)". — S2 contexts
- CrypTen positioned as the meeting point of crypto and ML lines: Force (2023) "Finally, the two lines of research meet at CrypTen (2020) [28]." — S2 contexts
- Low-signal attributes among citers: autograd/automatic differentiation named in 5 of 440 papers (all paraphrasing the abstract); "tutorial" in 0 of 440; Wav2Letter/ResNet/ViT benchmark results are not cited as a reason by any sampled paper; one 2026 survey lists its tasks ("text classification, speech recognition, and image classification"). — S2 contexts
- The 10-100x slowdown figure from the paper is itself quoted: "it is disclosed [57] that when using CrypTen-hardened large DNNs for image analysis tasks, it is about 10 to 100 times slower than using the native PyTorch" (MPCDiff); "Studies like CrypTen [2] have shown that tensor operations in the encrypted domain can be as much as 100 times slower than plaintext computation" (2025 review). — S2 contexts
- Software reach: the GitHub repository has 1,648 stars and 303 forks; last push 2024-11-23; archived (read-only) by the owner on 2025-05-13; GitHub's dependents page lists 0 dependent repositories. — [GitHub API](https://api.github.com/repos/facebookresearch/CrypTen); [dependents page](https://github.com/facebookresearch/CrypTen/network/dependents)

### Inferences
- The citation-generating properties, in order of evidence: (1) PyTorch tensor API that lets an ML group produce "private inference latency" numbers without writing protocols; (2) corporate brand used as shorthand for "real/industrial" MPC; (3) a quotable one-sentence positioning in the abstract that survey authors copy; (4) GPU support, which made it the natural comparison for GPU systems (CryptGPU, Orca, SIGMA, Piranha, Spin); (5) early mover in the PyTorch ecosystem (TF Encrypted is its usual twin in lists).
- The NeurIPS venue probably matters indirectly: citing papers at ICLR/ICML/NeurIPS/ACL/ICCV/AAAI use the author-year form "(Knott et al., 2021)" as their MPC reference, but no citer says the venue is why. This is an inference, not an observed statement.
- 303 forks with 0 registered dependents fits the "fork-and-modify research code" usage mode (CryptGPU, MPCFormer, Curl, SHAFT each ship a modified copy) rather than use as a pip dependency. GitHub's dependents graph only sees manifest-declared dependencies, so 0 is a lower bound.
- Being quotable for a slowdown number ("10-100x slower") gives it a further generic-citation channel in papers arguing that MPC is too slow.

### Gaps
- No direct evidence (surveys of authors, download counts over time) that tutorials or the NeurIPS acceptance drove adoption; citers are silent on both.
- Fork-level analysis (which forks became papers) was not done; GitHub's fork list was not crawled.
- Pip download statistics for the `crypten` package were not retrieved.

## 4. How do the private-Transformer-inference papers describe and use CrypTen, and who became the default baseline?

### Takeaway
CrypTen is the engine of one lineage (MPCFormer → SecFormer, MERGE, Centaur, Comet, Fission, Curl, SHAFT, plus the ViT/NAS latency papers) and the declared primary baseline of the FSS/GPU lineage (SIGMA, Orca, Matchmaker). The HE/OT two-party lineage (Iron → BOLT, BumbleBee, Nimbus) dismisses it for its trusted dealer and compares among itself; the SPU lineage (PUMA, Ditto) barely cites it. No single successor replaced it: baselines fragmented by threat model.

### Cited Findings

| Paper | How it uses / describes CrypTen | Source |
|---|---|---|
| Wang et al., Characterization of MPC-based PI for Transformers (ISPASS 2022; Meta co-authors) | Substrate: "We implemented MPC models using the CrypTen MPC framework [17]." "The performance results are obtained by running 2-party inference using CrypTen [17] on two nodes ... each node with an NVIDIA Tesla V100 Volta GPU." | S2 contexts |
| MPCFormer (ICLR 2023) | Substrate and cost model; Figure 1 says "MPC Engine, e.g., Crypten"; "MPC Systems such as CrypTen (Knott et al., 2021) may also involve a trusted third party (TTP) to help with the joint computation." | [MPCFormer](https://arxiv.org/abs/2211.01452) |
| MPCViT (ICCV 2023) | One citation, for the exponential approximation's input-domain trick ("...which makes the approximation work for a large input domain [30]") | S2 contexts |
| Iron (NeurIPS 2022) | Critique: "In contrast to [11], our setting lies in a practical client-server setting, without any unrealistic assumptions." and "precision-impaired high-order polynomial approximations [16, 11]" | S2 contexts |
| PUMA (2023) | Describes MPCFormer's engine and improves its LayerNorm; "it is based on CrypTen (Knott et al., 2021) which is a three-party framework that uses a non-colluding third party to produce correlated randomness for the client and server." PUMA itself runs on SecretFlow-SPU | [PUMA](https://arxiv.org/abs/2307.12533) |
| BOLT (S&P 2024) | Single generic list citation | S2 contexts |
| BumbleBee (NDSS 2025) | Single citation, approximation source (exponential "Taylor series" without range clipping) | S2 contexts |
| SIGMA (PoPETs 2024) | Primary baseline + critique: "Existing secure transformer inference systems include THE-X [25], Iron [38], and CrypTen [47, 51, 83]"; "Like CrypTen, Sigma works in the 2PC with preprocessing model and uses GPU acceleration, but is an order of magnitude more efficient"; "Sigma running on CPUs is already faster than CrypTen running on GPUs."; "Another potential baseline is MPCFormer [51], a CrypTen-based framework" | [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf) |
| SecFormer (ACL 2024) | Substrate + baseline: Table 1 "SMPC protocols from Knott et al. (2021); Zheng et al. (2023b)... These protocols are invoked in a black-box manner in this paper."; efficiency table rows are CrypTen, PUMA, MPCFormer, SecFormer | [SecFormer](https://arxiv.org/abs/2401.00793) |
| MPC-Minimized Secure LLM Inference / Marill (2024) | Evaluation backend for the dealer setting: "We perform the secure inference experiments on state-of-the-art (open-sourced) frameworks in all MPC settings considered by prior work, namely, 2PC [50, 52], 3PC [16, 52], and 2PC-Dealer [39, 73]." ([39] = CrypTen, cited in its 2020 workshop form.) "The most efficient secure inference works [16, 39, 25] operate in the 3PC and the 2PC-Dealer settings" | [MPC-Minimized](https://arxiv.org/abs/2408.03561) |
| Curl (2024) | Substrate + usability exemplar + critique: "Several works like CrypTen [45] resort to polynomial approximations which has a significant impact on accuracy."; "MPCFormer [47] leverages the CrypTen [45] MPC engine, while Puma [21] utilizes the SecretFlow-SPU [51] MPC engine" | S2 contexts |
| Nimbus (NeurIPS 2024) | Only to explain MPCFormer: "MPCFormer is originally implemented on the Crypten framework [20], which uses secret sharing as its underlying cryptographic primitive instead of homomorphic encryption." Its stated baselines: "The baselines include Iron [14] and BumbleBee [26]." | [Nimbus](https://arxiv.org/abs/2411.15707) |
| SHAFT (NDSS 2025) | Substrate + approximation genealogy + softmax baseline: "motivates benchmarking against specialized secure softmax protocols [19], [37]" | S2 contexts |
| Ditto (ICML 2024) | Does not cite the CrypTen paper (the string "CrypTen" does not occur; only CryptGPU is in the references). Baselines: "We adopt secure inference upon SPU as the vanilla baseline... we compare with two state-of-the-art work MPCFormer (Li et al., 2023) and PUMA (Dong et al., 2023)" | [Ditto](https://arxiv.org/abs/2405.05525) |
| PriViT (2023) | Does not cite the CrypTen paper in its arXiv text (cites the Wang et al. characterization paper and Delphi-style GC costs) | [PriViT](https://arxiv.org/abs/2310.04604) |
| East (2023) | No occurrence of "CrypTen" in its arXiv text, although SHAFT lists East among frameworks that "adopt iterative approximations from CrypTen" | [East](https://arxiv.org/abs/2308.09923) |
| Centaur (ACL 2025) | Substrate + cost anchor: "running BERT-BASE inference with CrypTen (Knott et al., 2021) in a WAN (200 Mbps bandwidth, 40 ms latency) takes 881 seconds, with 865 seconds spent on transmitting 66 GB of intermediate data." | S2 contexts |
| TruncFormer (2024) | Reuses and repairs approximations: "TruncFormer modifies various Crypten (Knott et al., 2021) approximations for out-of-field operations so that they are suitable for use in today's public LLMs." | S2 contexts |
| Hidden No More (ICML 2025) | Reimplementation host: "Values for MPCFormer and Puma are based on reimplementations in CrypTen (Knott et al., 2021) and SPU (Ma et al., 2023)" | S2 contexts |
| HawkEye (USENIX Security 2025) | Profiling target: "Li et al. [26] dynamically profile the secure BERT-BASE model inference process on the two-party backend of CrypTen [25]." | S2 contexts |
| Comet (S&P 2025), CryptPEFT (NDSS 2025), Fission (2025), PrivMLLM (2025), IG-3D (2026) | Substrate and/or baseline (quotes in section 1) | S2 contexts |
| FASTI (2026) | Names the lineage: "Pure Secret Sharing (SS) methods, often underpinned by Facebook's CrypTen [16], focus on tailoring secure protocols for specific nonlinear operators." | S2 contexts |

- S2 citation counts on 2026-11-14 for candidate "successor" references: CrypTen 592; CryptGPU 264; Iron 231; BOLT 209; BumbleBee 166; MPCFormer 159; SIGMA 158; PUMA 135; Pika 76; Orca 69; SecFormer 51; Nimbus 37; Ditto 25; Curl 13. — [S2 batch API](https://api.semanticscholar.org/graph/v1/paper/batch)
- A 2025 review restates SIGMA's verdict as the field's summary: "Crypten [53] has improved performance by leveraging GPU and preprocessing techniques; however, delays during the online and communication phases remain substantial." and "Regarding end-to-end inference, performance enhancements in GeLU and Softmax have enabled SIGMA to be more than 10 times faster than [53]." — S2 contexts (A Review on Secure Inference From Neural Networks, SN Computer Science 2025)

### Inferences
- Baselines split by setting: 2PC with HE/OT compares against Iron, BOLT and BumbleBee (Nimbus is an example); 3PC honest-majority compares against PUMA on SPU (Ditto); 2PC with dealer on GPU compares against CrypTen first and, since 2024, SIGMA/Orca (Matchmaker compares against Piranha, CrypTen and Orca). Within the secret-sharing "MPC-friendly model" lineage, the baseline triple is CrypTen + MPCFormer + PUMA (SecFormer, Hidden No More, PrivMLLM adds SHAFT).
- No successor matches CrypTen's count: the most-cited Transformer-specific systems have 135-231 citations versus 592. Iron and BOLT are the most-cited Transformer baselines; SIGMA is the one that displaced CrypTen as the performance reference in the dealer/GPU setting.
- CrypTen keeps accruing citations from the Transformer literature even where it is not used, because MPCFormer is a near-universal comparison point and must be explained as "CrypTen-based" (PUMA, Nimbus, SIGMA, Curl, HawkEye, SelectFormer all do this).
- The task brief's assumption that PriViT is built on CrypTen and that Ditto and East engage with it is not supported by their reference lists.

### Gaps
- Full texts of Iron, BOLT, BumbleBee, Curl, SHAFT and CipherGPT were not retrievable (ePrint blocks automated download); their rows rest on S2-extracted sentences, which may omit mentions.
- A systematic tally of "which baseline does each 2024-2026 Transformer paper benchmark against" was not built; the successor conclusion rests on about 15 papers plus citation counts.
- HummingBird's PDF text could not be extracted locally; its quotes come from S2.

## 5. What weaknesses do citing papers call out, and does criticism still generate citations?

### Takeaway
Five recurring criticisms: trusted-dealer/TTP assumption, insecure local (probabilistic) truncation, narrow-range and inaccurate iterative approximations, slow/communication-heavy nonlinearities and GPU memory limits, and semi-honest-only security. Criticism does generate citations, and the critical papers are among the most-cited citers (Iron 231, SIGMA 158, Orca 69), but it is a small share of volume (about 3% primary, about 13% including passing remarks). The truncation attack paper itself (Li et al. 2023) does not cite CrypTen; SIGMA and Matchmaker transfer that result to it.

### Cited Findings

**Trusted dealer / TTP**
- The paper states it openly: "Some multi-party computations require Beaver triples [7], which are supplied by a trusted third party (TTP)." — [CrypTen paper](https://arxiv.org/abs/2109.00984)
- Iron (2022): "an unrealistic setting, where except the client and the server, a trusted third party (TTP) exists". — S2 contexts
- SiRnn (S&P 2021) classes it under "works that need additional parties to ensure security such as 3PC with honest majority or 2PC with trusted dealer". — S2 contexts
- HEPIC (2026): "Crypt-GPU [58] and Crypten [36] assume a different threat model that leverages a trusted third party to reduce computational and memory overhead." — S2 contexts
- A 2026 IoT-J paper: "frameworks such as CrypTen [44] can be adapted to support graph operations, though they often rely on trusted third parties." — S2 contexts
- The dealer model is also cited neutrally as precedent: Orca "through a trusted dealer [16], [19], [30], [41], [57], [65]"; SIGMA "a trusted dealer [16, 19, 37, 43, 47, 71, 72, 84] ... In this work, we consider the first approach."; Curl "or more commonly a trusted dealer [3,4,33,39,45,63,64]"; PPMLAC (ISCA 2022) "A more realistic approach widely used in practice (e.g. [24, 27, 46, 67]) is to introduce a trusted third party (TTP)"; MPC-Minimized names the setting "2PC with trusted dealer (2PC-Dealer) [39, 26, 32, 25]"; FLUTE-LLM (2026) "generating correlated randomness via a trusted dealer D [43]". — S2 contexts; [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf); [MPC-Minimized](https://arxiv.org/abs/2408.03561)

**Insecure local truncation**
- Li et al. (USENIX Security 2023): "we have found, as far as we know, for the first time a hidden security issue in many of the current probabilistic truncation protocols [11,17,32,35,36,38]. Briefly put, the root cause of the security issue is that the same randomness is used for both protecting the privacy of the secret value to be truncated, and sampling the 1-bit rounding error for the truncated value probabilistically." The string "CrypTen" does not occur anywhere in this paper. — [Li et al. 2023](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- SIGMA applies it to CrypTen: "Secure inference works like CrypTen [47] and many others [59, 73, 80, 81, 84] use cheap local truncations that have recently been established as insecure [52]."; "While local truncations are almost free to implement, a very recent work Li et al. [52] shows that these do not satisfy standard simulation-based security and are insecure."; "Note that SIGMA provides standard 2PC security whereas Crypten is insecure due to local truncations."; "Even though our truncations are costlier than (almost free) local truncations in CrypTen, our massive performance gains in GeLU, SiLU and Softmax make Sigma more than 10× faster than CrypTen for end-to-end inference." — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Matchmaker (2025): "Prior works using LSS, such as Piranha [76], and CrypTen [42], used fast local operations to emulate stochastic truncations that have been shown to be insecure [47]." and "Since both CrypTen and Piranha use (insecure) local truncations that only provide probabilistic correctness, the use of large bitwidth is necessary for correctness." — S2 contexts
- A 2025 review repeats it (garbled): "the reliance on insecure local transactions fails to meet the standards for secure two-party computation [53]." — S2 contexts
- Curl: "CrypTen [45] proposed a protocol inspired by [70] for division by public value, which can be reduced to a probabilistic truncation with non-zero correctness error." — S2 contexts
- Wrap-around/correctness error: CompactTag (2023) "this method would produce errors if the sum of the shares [v]_i wraps around the ring Z_{2^{k+s}}, as described in [29]."; Fast and Private Inference... (USENIX Security 2023) "the probability of an incorrect result when truncating x is x/2^L where 2^L is the size of the ring [20]."; a 2026 paper: "Conventional solutions typically employ probabilistic truncation protocols [36, 34, 25, 43, 9, 14, 31], but these introduce errors in the higher-order bits." — S2 contexts
- Other papers still adopt it knowingly: "Local truncation protocols [21], [22], [23], [24], which we also adopt in this work, perform truncation non-interactively." (2026). One paper mislabels it: "We introduce the truncation method proposed in CrypTen [35] as interactive truncations (IT)." (PriFFT 2025). — S2 contexts

**Approximation accuracy and input range**
- Private, Efficient, and Accurate (S&P 2022): "CrypTen has such a large error for parts of input values because it uses the Newton-Raphson method to approximate the target function." and "CrypTen, which is accurate only when input values are higher than 0.1 and smaller than 200". — S2 contexts
- Keller & Sun (ICML 2021), on accuracy differences: "We estimate that this is due to the approximations used in CrypTen." — S2 contexts
- Secure floating-point training line (2023): "floating-point MPC training converges the same way as plaintext model training in Keras, while Crypten never converges." and "Recall that Crypten, like all prior secure training implementations, doesn't support LSTM."; "all other prior works in secure training use approximations that lack formal precision guarantees". — S2 contexts
- TruncFormer (2024): "We found that the initial guess for Crypten's algorithms often was not low enough to converge to the positive root." and "The approximations created by Crypten (Knott et al., 2021) are only stable at a bit precision of 16-bits and thus have not seen wide use in modern PI works." — S2 contexts
- Spin (2024): "Crypten [34] uses a heuristic function to generate the initial guess in a specific input domain." — S2 contexts
- SecFormer: earlier GeLU protocols "(Knott et al., 2021; Hao et al., 2022; Dong et al., 2023) ... suffer from issues related to low efficiency or limited computation range", and "CrypTen can only maintain accuracy over a..." (limited range). — S2 contexts; [SecFormer](https://arxiv.org/abs/2401.00793)
- AERO (2024): approximations "tend to work only within narrow input ranges and can make training unstable ... (Knott et al., 2021; Zimerman et al., 2024)". — S2 contexts
- Curl and Fission: "polynomial approximations which has a significant impact on accuracy"; "at the cost of some precision loss". — S2 contexts

**Performance: slow nonlinearities, communication, memory**
- SIGMA: "Although CrypTen leverages GPU acceleration and preprocessing to improve efficiency, its online latency and communication for secure inference are still significant ... because of GPU memory overflows, it fails to scale to larger models." — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Matchmaker: "for a reasonably sized model like VGG16 (batch size of 50), Orca [38] and CrypTen [42] need keys of size 255 GB and 580 GB, respectively". — S2 contexts
- Private retrieval paper (2023): "Crypten (Knott et al. 2021), which we use in our implementation, uses a slow Newton-Raphson approach for computing square roots, requiring multiple rounds of communication." — S2 contexts
- SecFormer: "Previous work (Knott et al., 2021) implements the privacy-preserving computation of LayerNorm in (3) by sequentially invoking ΠrSqrt and ΠDiv, resulting in expensive computational and communication overheads." — [SecFormer](https://arxiv.org/abs/2401.00793)
- Force (2023): CrypTen "requires parties to execute multiplication and truncation in two separate rounds". — S2 contexts
- Keller & Sun: "The implementation of Knott et al. (2021) is purely in Python whereas all others use C/C++." — S2 contexts
- UniFed (2022): "sMPC-based NN training also only use one core, is generally slower, introduces significant communication cost, but consumes less memory." — S2 contexts
- Might I Get Pwned (USENIX Security 2021): "based on a prototype implementation using a 2PC library named Crypten [34], that a single client query would take 16 seconds". — S2 contexts

**Threat model: semi-honest only**
- "We adopted CrypTen [62], developed by Facebook (now Meta), which supports only the passive adversarial model." (MSc thesis). CompactTag: prior online-phase optimizations "mostly focus on the passive secure 2PC protocols". HummingBird: "The major downside is that the user data are safe only when the involving parties do not collude [12]." — S2 contexts
- Semi-honest is far more often cited neutrally as precedent (47 of 440 papers mention semi-honest/honest-but-curious), e.g. HummingBird "As in the original CrypTen paper, we assume an honest-but-curious adversary [12]." and Comet "Following prior works [34], [42], [43], [47], [59], [73], we assume an honest-but-curious adversary". — S2 contexts

**Maintenance**
- No citing sentence in the S2 dump says CrypTen is unmaintained or archived. The only maintenance statement is positive and dated: "developed and maintained by Meta" (HummingBird 2023). A TDSC 2023 paper contrasts it with FATE: "compared to PySyft, TF Encrypted, and CrypTen, FATE is now the complete platform with an active community and a continuous development team." — S2 contexts
- The repository's last push was 2024-11-23 and it was archived on 2025-05-13. — [GitHub API](https://api.github.com/repos/facebookresearch/CrypTen); [dependents page](https://github.com/facebookresearch/CrypTen/network/dependents)
- Citations did not drop after archiving: 157 citing papers dated 2025 and 105 dated 2026 through mid-November, with new 2025-2026 systems still implemented on it (Comet, CryptPEFT, Fission, IG-3D, CipherBD, SoK "we extend CrypTen [98] with missing DP-SGD components"). — S2 contexts

**Does criticism generate citations?**
- The critical citers are high-visibility: Iron (231 citations), SIGMA (158), Orca (69), Private-Efficient-Accurate (28), Secure Quantized Training (94). S2 flags Iron, Orca, Secure Quantized Training and Private-Efficient-Accurate as "influential" citations of CrypTen. — S2 contexts; [S2 batch API](https://api.semanticscholar.org/graph/v1/paper/batch)
- Criticism propagates: SIGMA's "insecure local truncations" sentence reappears in Matchmaker (2025) and the 2025 SN Computer Science review. — S2 contexts
- Share: 2 of 68 sample papers cite CrypTen primarily to criticise it; about 9 of 68 contain any negative remark. Corpus keyword counts: truncation 15, trusted dealer/TTP 21, precision/accuracy problems 17, of 440. — S2 contexts

### Inferences
- Every weakness doubles as a citation hook for a specific sub-community: the dealer for HE/OT two-party papers (Iron line), local truncation for FSS papers (SIGMA, Matchmaker), Newton-Raphson ranges for protocol papers (SecFormer, TruncFormer, Spin, NFGen), slow nonlinearities for the MPC-friendly-architecture papers. A system that is easy to run and has well-known, fixable flaws is an ideal baseline.
- Critique citations are few but durable: they come with benchmark tables, so later papers that compare against the critic inherit the CrypTen row.
- The truncation critique is second-hand. A positioning statement that says "Li et al. 2023 broke CrypTen's truncation" would be inaccurate; the accurate chain is "Li et al. 2023 showed probabilistic truncation protocols miss the standard simulation-based definition; SIGMA (2024) and Matchmaker (2025) state that CrypTen's local truncation falls under this".
- Archiving the repository has not yet affected citation volume; the literature has not registered it. A successor that is maintained, keeps the PyTorch-style surface, and removes the dealer/truncation/approximation objections addresses exactly the complaints citers already write down.
- The dealer assumption is criticised by the HE/OT camp but normalised by everyone else ("2PC-Dealer" is now a named standard setting), so it costs CrypTen little.

### Gaps
- No paper was found that attacks CrypTen concretely (an implemented leakage exploit against its truncation or TTP); critiques are definitional or accuracy/performance measurements. "Is MPC Secure? Leveraging Neural Network Classifiers to Detect Data Leakage Vulnerabilities in MPC Implementations" (2025) and "MPC-Patch-Bench" (2026) cite CrypTen but S2 has no contexts for them; they may contain implementation-level findings and should be checked by hand.
- Whether citing authors are aware of the May 2025 archiving is unknown; no text mentions it.
- The critique share is from sentence-level extraction; critiques buried in evaluation sections that S2 did not extract are missed.

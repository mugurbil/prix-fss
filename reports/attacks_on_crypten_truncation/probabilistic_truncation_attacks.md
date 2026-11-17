# Published attacks and leakage analyses of local / probabilistic truncation (SecureML / CrypTen style)

Scope note: I read the full text of Li et al. (USENIX Sec 2023), Curl (ePrint 2024/1127, CEUR version), Bicoptor 2.0 (arXiv 2309.04909) and MaSTer (ePrint 2024/1026, Springer version), plus abstracts and search snippets for the rest. Several PDFs (Guo et al. USENIX'25, Lu ePrint 2026/102, SoK ePrint 2025/1679, Truncation Untangled PETS'25) could not be read in full; where I only had abstracts or snippets, I say so. Conflict of interest for the report writer: Mehmet Ugurbil, the git user of this repo, is a co-author of Curl, which is one side of the main debate below.

## Q1. Which papers demonstrate attacks on, or leakage from, local/probabilistic truncation?

### Takeaway
There is one primary result. Li, Duan, Huang, Hong, Zhang and Song (USENIX Security 2023) proved that the standard probabilistic truncation protocols (Catrina-de Hoogh, and by extension SecureML, ABY3, BLAZE, SWIFT, Fantastic Four, EGK) do not securely realize the natural ideal probabilistic-truncation functionality, even against semi-honest adversaries. Everything else is a response to that result (Curl, Guo et al., Lu), a correctness analysis (Bicoptor 2.0, MaSTer, Truncation Untangled, the CrypTen paper), or a side mention. I found no published paper that recovers secrets, inputs or model weights in practice by exploiting SecureML/CrypTen local truncation.

### Cited Findings
**Primary attack/impossibility result**
- Yun Li, Yufei Duan, Zhicong Huang, Cheng Hong, Chao Zhang, Yifan Song, "Efficient 3PC for Binary Circuits with Application to Maliciously-Secure DNN Inference", USENIX Security 2023 (Tsinghua, Alibaba, Ant Group). They claim, "for the first time", "a hidden security issue in many of the current probabilistic truncation protocols [11, 17, 32, 35, 36, 38]". Those references are Catrina-de Hoogh (FC/SCN 2010), Dalskov-Escudero-Keller "Fantastic Four" (USENIX Sec 2021), SWIFT (Koti-Pancholi-Patra-Suresh, USENIX Sec 2021), ABY3 (Mohassel-Rindal, CCS 2018), SecureML (Mohassel-Zhang, S&P 2017) and BLAZE (Patra-Suresh, NDSS 2020). Section 5.2 also lists EGK (Escudero-Ghosh-Keller-Rachuri-Scholl, CRYPTO 2020) among the protocols that "do not securely compute the desired functionality" — [Li et al., USENIX Sec 2023 PDF](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Li et al. Theorem 5.2.1: for every negligible ε, protocol TRUNC_PR (Catrina-de Hoogh with a dealer-provided pair ([r],[r>>d])) "is not t-private for F_truncPr with statistical error ε according to the semi-honest security in [9]" (Canetti 2000) — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Li et al. state the root cause as follows: "the same randomness is used for both protecting the privacy of the secret value to be truncated, and sampling the 1-bit rounding error". The problem appears in "the joint distribution of the messages exchanged by the parties and the output of the protocol" — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Practical consequence they report: they switched to exact truncation, which in MP-SPDZ costs 4.34e9 vs 1.22e9 AND gates for ResNet-50, 5.51e9 vs 1.99e9 for DenseNet, and 1.03e9 vs 0.62e9 for SqueezeNet. They also refuse to compare against SWIFT because "the probabilistic truncation protocol is insecure" — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)

**Responses that redefine the functionality (theoretical)**
- Manuel B. Santos, Dimitris Mouris, Mehmet Ugurbil, Stanislaw Jarecki, José Reis, Shubho Sengupta, Miguel de Vega, "Curl: Private LLMs through Wavelet-Encoded Look-Up Tables" (Nillion/Meta/UCI), ePrint 2024/1127, also in CEUR-WS Vol-3920. Section 3.1 says Li et al.'s argument covers "Catrina and Hoogh's [24], CrypTen's [12], and other proposals". Curl proves that EGK's n-optimal probabilistic truncation realizes a *modified* functionality and claims this "settles this debate and restores confidence in secure probabilistic truncation protocols" — [Curl, ePrint 2024/1127](https://eprint.iacr.org/2024/1127.pdf); [CEUR version](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Hao Guo, Liqiang Peng, Haiyang Xue, Li Peng, Weiran Liu, Zhe Liu, Lei Hu, "Improved Secure Two-party Computation from a Geometric Perspective", USENIX Security 2025. According to search snippets, the paper builds on Li et al.'s finding, acknowledges the security issue in probabilistic truncation, and proposes a revised ideal probabilistic-truncation functionality. I could not extract the full text — [Guo et al., USENIX Sec 2025](https://www.usenix.org/system/files/usenixsecurity25-guo-hao-improved.pdf)
- Tianpei Lu, "Secure Computation for Fixed-point and Floating-point Arithmetic", ePrint 2026/102. Snippet only: it notes that some probabilistic truncation protocols have security issues in the simulation-based model and says its own scheme avoids them — [ePrint 2026/102](https://eprint.iacr.org/2026/102.pdf)
- Zbudila, Suresh, Yalame, Mirzamohammadi, Abidin, Preneel, "SoK: Connecting the Dots in Privacy-Preserving ML" (ePrint 2025/1679, revised 2026-04-01). Snippet only: it notes "identified issues in earlier 2PC/3PC probabilistic truncation" and lists SecureML's local truncation as adopted by Delphi, AriaNN, ABY2.0 and Pika — [ePrint 2025/1679](https://eprint.iacr.org/2025/1679)

**Correctness (not privacy) analyses of SecureML/CrypTen local truncation**
- Lijing Zhou et al. (Huawei), "Bicoptor 2.0: Addressing Challenges in Probabilistic Truncation for Enhanced Privacy-Preserving Machine Learning", arXiv 2309.04909v2 (Mar 2024). It splits SecureML's error into e0, a 1-bit carry error "caused by the carry bit generated by the truncated part", and e1, a wrap error that "can directly cause truncation failure". Its 8-bit worked example yields 1111 0100 instead of 0000 0100. The paper treats these as correctness issues and builds a deterministic non-interactive truncation that eliminates e1 — [Bicoptor 2.0](https://arxiv.org/pdf/2309.04909)
- Zbudila, Pohle, Abidin, Preneel, "MaSTer: Maliciously Secure Truncation for Replicated Secret Sharing without Pre-Processing", ePrint 2024/1026 (Springer LNCS, 2024). It gives a detailed error analysis of SecureML truncation ("Theorem 1 (SecureML truncation error)"). It notes that ABY3 observed the SecureML local truncation "fails when" extended to 3 parties, and that the ABY3 approach "on its own is not secure in the presence of a malicious adversary" — [MaSTer ePrint](https://eprint.iacr.org/2024/1026); [Lirias PDF](https://lirias.kuleuven.be/retrieve/581e5631-e379-486a-91ed-6b8884fd8fbe)
- Harth-Kitzerow, Suresh, Carle, "SoK: Truncation Untangled: Scaling Fixed-Point Arithmetic for Privacy-Preserving Machine Learning to Large Models and Datasets", PoPETs 2025(4):369-391, ePrint 2024/1953. A large-scale accuracy study of truncation schemes in HPMPC; from the abstract, it is not an attack paper — [PoPETs 2025-0135](https://petsymposium.org/popets/2025/popets-2025-0135.pdf); [ePrint 2024/1953](https://eprint.iacr.org/2024/1953)
- The CrypTen paper (Knott et al., NeurIPS 2021) itself states that truncation errs with probability P(η_{x,r} ≠ 0) = ⌊B·x⌉/Q, i.e. proportional to |x|/ring size. It also says such wrap-around errors are hard to debug because they may only arise in the multi-party setting, where no individual party can detect them (from a search snippet of the PDF) — [CrypTen paper](https://lvdmaaten.github.io/publications/papers/crypten.pdf)

**Searched but not truncation attacks (false positives)**
- Jagielski, Rachuri, Escudero, Scholl, "Covert Attacks on Machine Learning Training in Passively Secure MPC", ePrint 2025/906 / arXiv 2505.17092. It uses additive attacks on multiplications to reconstruct training data. On truncation it only remarks that "fixed-point arithmetic may be vulnerable to even stronger attacks due to expanding the attack surface", gives truncation as an example, and leaves this unexplored. Its experiments are floating-point simulations in JAX — [arXiv HTML](https://arxiv.org/html/2505.17092v1); [ePrint 2025/906](https://eprint.iacr.org/2025/906)
- Boudgoust and Simkin, "Scale, Round, Break: Simple Leakage Attacks on Secret Sharing Schemes", ePrint 2026/833 (ASIACRYPT 2026). This is about *local leakage resilience*: lg t + O(1) leaked bits per share recover the secret in additive or Shamir sharing. It does not attack truncation protocols — [ePrint 2026/833](https://eprint.iacr.org/2026/833)
- Kyster, Nielsen, Oechsner, Scholl, "Rushing at SPDZ", IEEE S&P 2025 (ePrint 2025/789). The abstract covers MAC-key leakage in SPDZ MAC checks. A search snippet mentioned a section on "overflow leakage in truncation protocols", but I could not verify its content — [ePrint 2025/789](https://eprint.iacr.org/2025/789)

### Inferences
- The only published "attack" is a simulation-based impossibility proof. It shows a gap between the real protocol and an ideal functionality that hides the rounding coin. It is not an extraction attack.
- Li et al. formally analyze only Catrina-de Hoogh with a dealer-provided truncation pair (open x+r, then subtract r>>d). They cite SecureML as affected. Curl extends the claim explicitly to CrypTen. For SecureML/CrypTen 2-party local truncation the same argument plausibly applies: the rounding bit equals the carry out of the low-d bits of x0+x1, and party 0 holds x0. But no paper I found writes out that proof for the purely local, non-interactive protocol.

### Gaps
- No full text was accessible for Guo et al. (USENIX'25), Lu (2026/102), the two SoKs or Rushing at SPDZ, so their exact functionality definitions and claims are unverified.
- I did not check whether the Li et al. authors have replied to Curl's redefinition.

## Q2. What exactly leaks, how many queries are needed, and does it give input recovery or model extraction?

### Takeaway
In the Li et al. analysis, what leaks is the rounding bit u, the ±1 coin. It is a deterministic function of the input's low f bits and the corrupted party's view, so the corrupted party knows which way the output was rounded. Combined with the output, this reveals information about the low f bits of x, and only the low bits. No published work turns this into input recovery or model extraction against an ML deployment. The separate large "wrap" error of local truncation (probability about 2^-(ℓ - |x|)) has been analyzed only as a correctness failure.

### Cited Findings
- Li et al.'s counterexample uses x = 2^(d-1) with P1 corrupted. In the real world, x̃' = (x+r)_d − r_d "is fixed given the views of corrupted parties". In the ideal world, x' is a uniformly random bit (0 or 1 with probability 1/2) independent of the corrupted view. So the joint distribution (output, view) cannot be simulated — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Li et al. describe the intuition as follows: "for a fixed input [x], whether the output x′ is rounding up or down is solely determined by r ... x′ is fixed given the view of P1", whereas the ideal output "should be independent of the view of P1" — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Curl restates this: "the rounding error u is a deterministic function of input x and an information which the protocol reveals ... a deterministic function of x^(f) = (x mod 2^f), i.e., the last f bits of x". Curl's modified functionality reveals a uniformly random cutoff s ∈ Z_{2^f} and sets u = 1 iff x mod 2^f > s. Curl argues that this "conveys as much information as the correctness definition of the probabilistic truncation itself": over repeated runs one can estimate x mod 2^f ≈ p_x·2^f from the outputs anyway, and each revealed s partitions [0, 2^f) and so bounds the low bits — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- Curl's Theorem 3.1: EGK's n-optimal probabilistic truncation (ePrint 2020/338, CRYPTO 2020) securely realizes the modified F_TruncPr (semi-honest, stand-alone). Curl adds that "several other probabilistic truncation protocols, e.g., [24], also realize this functionality, after adjustments related to correctness error" — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- Bicoptor 2.0 says the e1 failure of SecureML truncation happens exactly when LT(x, x + R mod 2^ℓ) = 1, i.e. the wrap event depends on the comparison of x with its masked share. The paper treats this as an accuracy problem, not as a privacy leak — [Bicoptor 2.0](https://arxiv.org/pdf/2309.04909)

### Inferences
- The leakage in the Li et al. sense covers at most the f fractional bits per truncation, in the form of a threshold comparison against a uniformly random cutoff. That is roughly one bit of information about the low bits per truncation instance seen by the corrupted party. Turning this into recovery of x's low bits would need many truncations of the *same* value. That is rare in inference, since each truncation input is a fresh product. No paper quantifies this.
- One leak follows from the protocol mechanics but is not stated in any source I found. In 2-party local truncation, the wrap event (catastrophic error) is determined by x0 and x together. If the truncated value, or something derived from it, is later revealed to party 0, observing whether a wrap occurred tells party 0 an inequality between x and its share. That is a comparison bit on the high part of x. Its probability per truncation is about |x|/2^ℓ (about 2^-16 for 48-bit inputs in a 64-bit ring, per Curl's numbers). I found no paper that analyzes or exploits this as a privacy leak, so it should be presented as an open observation, not a published result.

### Gaps
- No query-complexity or extraction experiments exist in the literature I found, for input recovery or for model extraction.

## Q3. Is it only a correctness issue, or a real privacy break? Which papers argue that the error correlates with the secret, and which show non-simulatability?

### Takeaway
The literature is split. Li et al. (USENIX'23) prove that the protocols are insecure with respect to the natural ideal functionality, where the rounding coin is hidden and independent. Curl (ePrint 2024/1127) and, per snippets, Guo et al. (USENIX'25) answer that the protocols are secure for a slightly leakier functionality that reveals the random cutoff. Curl argues that this extra leakage is no more than what correct outputs already reveal. Correctness-oriented papers (Bicoptor 2.0, MaSTer, Truncation Untangled, Curl Section 3.3) treat the 1-bit error and the wrap error as accuracy issues. For CrypTen specifically, Curl also points to a non-negligible correctness failure rate and to a rounding error that grows linearly with the number of parties.

### Cited Findings
- Li et al. argue that this is a real violation of the standard definition (Canetti 2000) and that it holds "even ... in the semi-honest security". They therefore use exact truncation — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Curl writes: "This led several recent papers, e.g., [15] (SIGMA) ... to move away from the inexpensive probabilistic truncation protocols because of concerns regarding their security". Curl also says LLAMA [50] chose deterministic truncation for rounding-error reasons — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- According to search snippets, Guo et al. (USENIX'25) say the flaw stems from an overly strict definition of the ideal probabilistic truncation functionality in Li et al., and that under a revised definition the protocol is secure — [Guo et al.](https://www.usenix.org/system/files/usenixsecurity25-guo-hao-improved.pdf) (snippet; unverified in full text)
- Curl Section 3.3 on CrypTen's truncation: it "incurs a correctness error with probability 2^-(n-|x|)". With 64-bit rings and 48-bit products this is 2^-16, so a GPT-2 forward pass with at least 2^20 inner products is expected to see about 16 catastrophic errors. They measured 2^20 CrypTen truncations of 48-bit elements 30 times and observed an average of 15.83 errors. Curl also notes that "CrypTen's rounding error is linear in N because each party truncates their share ... locally", so the output can be up to N away from ⌊x/2^f⌋ — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- MaSTer labels SecureML's ±1 error "small" and treats the probability-2^(ℓx+1−ℓ) wrap as an "error of magnitude". This is an analysis of honest executions — [MaSTer](https://eprint.iacr.org/2024/1026)

### Inferences
- Read faithfully, the published record supports this statement: SecureML/CrypTen-style truncation is not simulatable for the natural "hidden-coin" probabilistic truncation functionality (Li et al., applied to CrypTen by Curl's reading), and its catastrophic error probability is not negligible at practical ring widths (Curl, CrypTen paper). It does *not* support the claim that a practical secret-recovery attack has been demonstrated.
- Curl's positive result covers EGK-style truncation with a correctness-free design. Curl does not claim that CrypTen's local truncation realizes the modified functionality. It explicitly rejects CrypTen's truncation on correctness grounds, so the "debate settled" claim does not rehabilitate local truncation.

### Gaps
- No paper I found gives a simulation proof, or a disproof, for SecureML's 2-party local truncation against a functionality that leaks the wrap event.

## Q4. Are there concrete demos (code, extracted values) against real frameworks?

### Takeaway
None found for privacy. The only concrete experiments are correctness measurements: Curl measured CrypTen's catastrophic-error rate, Li et al. counted AND gates in MP-SPDZ, and Bicoptor 2.0 gives worked numeric examples.

### Cited Findings
- Curl ran 2^20 CrypTen truncations of 48-bit elements 30 times and observed an average of 15.83 errors against an expected 2^4 — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- Li et al. compiled ResNet-50, DenseNet and SqueezeNet in MP-SPDZ with `trunc_pr` on and off to measure the cost of the fix. They give no exploit code. Their repository is https://github.com/AntCPLab/malicious_3pc_binary — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Bicoptor 2.0 gives 8-bit worked examples of the e0 and e1 errors for SecureML truncation — [Bicoptor 2.0](https://arxiv.org/pdf/2309.04909)
- The Covert Attacks paper (2025/906) demonstrates training-data reconstruction against passively secure MPC training. It works through additive errors, not truncation, in a JAX floating-point simulator, not a real framework — [arXiv 2505.17092](https://arxiv.org/html/2505.17092v1)

### Gaps
- No exploit code against CrypTen, MP-SPDZ, SecretFlow/SPU or similar frameworks that targets truncation leakage was found.

## Q5. Attacks on "fixed" probabilistic truncation with dealer-provided (r, r>>f) pairs (ABY3, Dalskov et al., Escudero et al.)

### Takeaway
Li et al.'s theorem is stated precisely for the dealer-pair variant: TRUNC_PR in the F_truncPair-hybrid model, which reveals x+r and outputs (x+r)>>d − r>>d. Li et al. list ABY3, Fantastic Four (Dalskov-Escudero-Keller), SWIFT, BLAZE and EGK as affected. Curl proves that EGK's variant realizes the modified (cutoff-revealing) functionality. So the dealer-pair variants have the same simulation gap as local truncation with respect to the hidden-coin functionality, but they do not have the catastrophic-wrap correctness problem.

### Cited Findings
- Protocol 1 (TRUNC_PR) of Li et al.: F_truncPair samples r and distributes ([r],[r_d]); parties open x+r to P1; output [x'] = (x+r)_d − [r_d]. The correctness failure needs x+r ≥ 2^k, which happens with probability below 2^-τ given x < 2^(k-τ). The theorem shows non-simulatability regardless of that failure — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Li et al. say the efficient protocols "based on [11] (including but not limited to protocols in [17, 18, 32, 35]) do not securely compute the desired functionality". Those are Fantastic Four, EGK, SWIFT and ABY3 — [Li et al.](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- Curl: "the same issue pertains to the n-optimal probabilistic truncation of [52] (EGK)". Curl then proves that EGK realizes F_TruncPr with a revealed cutoff s^(f) and no correctness error, and says EGK's truncation output "is at most 1 away" from ⌊x/2^f⌋ — [Curl](https://eprint.iacr.org/2024/1127.pdf)
- MaSTer builds a maliciously secure 3-party truncation from SecureML truncation combined with ABY3's semi-honest 3PC method. It notes that ABY3's approach is not secure against malicious adversaries on its own — [MaSTer](https://eprint.iacr.org/2024/1026)

### Inferences
- For PriX: EGK-style truncation is covered by Curl's modified-functionality proof. Exact truncation is covered by the standard functionality. CrypTen/SecureML local truncation is covered by neither positive result, and it adds a non-negligible catastrophic error at practical bit widths.

### Gaps
- No published active attack (for example, a malicious party biasing the truncation pair or the opened x+r) specifically against ABY3/Fantastic Four truncation was found in this search. The Covert Attacks paper flags truncation as unexplored attack surface.

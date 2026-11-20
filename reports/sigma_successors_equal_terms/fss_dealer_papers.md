# FSS / dealer-aided ((2+1)-party) private transformer inference, 2021-2026, and how its claims relate to SIGMA

Scope and method. I read the full text of these papers: SIGMA (PoPETs 2024), LLAMA (PoPETs 2022), Pika (PoPETs 2022), Grotto (CCS 2023, the local copy `paper/grotto.pdf`), Wave (PoPETs 2025), SHAFT (NDSS 2025 version) and FuseFSS (arXiv HTML, both halves including the appendices). I extracted the PDFs locally with pypdf. Orca (S&P 2024) is covered from its ePrint abstract page only, because the ePrint PDF returned HTTP 403 and an HTML challenge page. I enumerated the 161 papers that Semantic Scholar lists as citing SIGMA; of those, FLUTE, FASTI, PrivMLLM, Matchmaker and LightShark are covered from their abstracts only.

Repo context already known, not re-derived here:
- `paper/prix.tex` §1, §2, §5, §6.7 and §7.
- `reports/mpc_transformer_inference_since_2025.md` and its `fss_dealer_2pc.md`.
- `baselines/README.md`.

Those files already record the FuseFSS artifact audit at `6f8dbbe`, the SHAFT TFP/TTP issue and PriX's pinned SIGMA commit `f24bf3e`. Where these notes rely on that earlier audit, they cite the repo file.

## Q0. Which papers are in scope, and what is the per-paper matrix?

### Takeaway
Only SIGMA and FuseFSS are FSS-based *transformer* systems with full-text detail, in the 2PC-plus-dealer model, that benchmark end-to-end models. Pika, LLAMA, Grotto and Wave are FSS building-block papers with no transformer benchmark; Orca targets CNNs and training. Every other 2024-2026 paper that claims a gain over SIGMA does one of four things:
- changes the threat model: 3PC RSS, partial encryption, or honest-majority;
- changes the model: quantization or retraining;
- copies SIGMA's numbers from its paper instead of rerunning them;
- is available only as an abstract.

### Cited Findings
Per-paper matrix. The sources are given in the rows of the later sections; "n/s" means the paper does not state it.

| Paper | Parties / threat model | Ring, frac bits | Truncation | Comparison | Transformer models benchmarked | SIGMA baseline | Artifact |
|---|---|---|---|---|---|---|---|
| Pika (PoPETs'22) | 3 parties P0, P1, P2 (P2 supplies correlations); semi-honest and malicious honest-majority | ℓ = 32 or 64; f "about 9 to 17" in the literature | Input reduced mod 2^k: "probabilistic truncation approach" (per Wave) | DPF LUT | none | n/a (predates) | n/s in paper text |
| LLAMA (PoPETs'22) | semi-honest 2PC, trusted dealer | mixed bitwidths, e.g. sigmoid n=16, s_I=9, s_O=14 | faithful TR / ARS ("all types of truncations ... are faithful") | DCF (Boyle et al.) | none (CNNs, RNN) | n/a | github.com/mpc-msri/EzPC/tree/master/FSS |
| Grotto (CCS'23) | (2+1)-PC, three pairwise non-colluding semi-honest parties | 64-bit; benchmarks 16 = 7+9 ... 64 = 48+16 | local shift plus interactive MSB correction, optional DCF carry-in ("Grotto+") | DPF prefix parity | none | n/a | github.com/DigitalLibertiesLab/grotto.git (GPLv3) |
| Orca (S&P'24) | FSS 2PC on GPU (abstract) | n/s (abstract) | "first secure protocol for stochastic truncation" | FSS | none (CNN inference/training) | n/a | n/s on ePrint page |
| SIGMA (PoPETs'24) | 2PC with preprocessing, trusted dealer, semi-honest static | f = 12; n = 37 to 51 per model | faithful GapARS / TR / ARS; local truncation rejected as insecure | single-DPF DReLU | BERT-tiny/base/large, GPT-2, GPT-Neo-1.3B, Llama2-7B/13B; L = 128 (64-1024 for GPT-2) | itself; CrypTen rerun; Grotto by PRG counts | github.com/mpc-msri/EzPC/tree/master/GPU-MPC/experiments/sigma |
| Wave (PoPETs'25) | semi-honest (2+1)-party, trusted dealer | ℓ = 64, f = 24 | DCF deterministic (Haar+Pika) or none (bior(5,3)+Grotto) | DCF / Grotto parity | none (1000-element LUT microbenchmarks) | not compared | github.com/NillionNetwork/WaveHelloToPrivacy |
| SHAFT (NDSS'25) | 2 semi-honest servers plus a semi-honest "service provider" for triples | ℓ = 64, t = 16 | CrypTen's non-interactive 2PC (local) truncation | CrypTen (GMW-style) | BERT-base/large, GPT-2, ViT-base | **quoted** from paper; time "estimated" | github.com/andeskyl/SHAFT |
| FuseFSS (ICML'26) | 2 non-colluding semi-honest servers, conceptual dealer | ℤ_2^n, n and f symbolic | "explicit truncation and arithmetic right shift (ARS)" | packed DCF-style | BERT-tiny/base/large, GPT-2, GPT-Neo at L = 128; BERT-base at L = 32-512; LLaMA-7B / 3.1-8B at L = 16-64 | same-system rerun (inferred; not stated) | github.com/ponyyuhan/FuseFSS |
| FLUTE (TDSC'26) | FSS 2PC with *partial* transformer encryption | n/s (abstract) | n/s | n/s | Llama 3.1-8B, 3.1-70B | n/s | none found |
| FASTI (BigDataSec'26) | FSS (abstract) | n/s | n/s | n/s | n/s | n/s | n/s |
| Quantized BERT (arXiv 2508.01636) | semi-honest 3PC (RSS + 2-party LUT) | 1-bit weights, 4-bit activations, 16-bit rings | local `trc` plus LUT precision conversion | LUT | BERT-base, L = 8-128 | n/s whether rerun | none given |

### Inferences
- PriX's claim that the field is "rarely compared on equal terms" holds even inside the FSS line. Among the papers above, only FuseFSS (by inference) and SIGMA (against CrypTen) appear to rerun their main baseline on their own hardware. SHAFT quotes SIGMA and rescales it with a formula, and Grotto/SIGMA compare each other by counting PRG calls or by running only the other system's 16-bit reference.

### Gaps
- Orca's full text, FLUTE, FASTI and Matchmaker could not be read: an ePrint 403, non-open-access IEEE pages, and abstract-only coverage.
- "Vertin" (JISA 2025, "key-compact secure inference system for NNs and LLMs") appears in SIGMA's citation list without an abstract, and a web search did not find it.

## Q1. Threat model and party count

### Takeaway
SIGMA, LLAMA, Wave, Grotto and FuseFSS all assume semi-honest parties with a non-colluding dealer. They differ in wording: SIGMA and LLAMA say "2PC with a trusted dealer", while Grotto and Wave say "(2+1)-party". Pika adds a malicious honest-majority variant. SHAFT is CrypTen 2PC with a semi-honest triple provider. FLUTE weakens the model by encrypting only part of the transformer.

### Cited Findings
- **SIGMA:** correlated randomness comes from "a trusted dealer". The protocols satisfy "simulation-based security ... against a semi-honest static probabilistic polynomial time (PPT) adversary corrupting either P0 or P1" (§2.2) — [SIGMA PoPETs PDF](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **LLAMA:** "an end-to-end semi-honest secure 2PC inference system (in the trusted dealer model)" (§1.2). Experiments use "3 virtual machines (one dealer and 2 servers)" (§6) — [LLAMA PoPETs PDF](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Grotto** works in "(2 + 1)-party computation (also known as server-aided 2-party computation), a special sub-class of semi-honest 3-party computation". It "assume[s] three pairwise non-colluding and semi-honest parties". A malicious 2PC port is "beyond the scope" (§1, Threat model) — [Grotto, CCS'23, local paper/grotto.pdf; DOI](https://doi.org/10.1145/3576915.3623147)
- **Wave:** "Our protocols operate in the semi-honest (2+1)-party model, wherein a trusted dealer prepares data-independent, correlated randomness" (§2.2) — [Wave PoPETs PDF](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Pika:** P2 generates the DPF keys and correlated randomness (Fig. 1). The paper extends the protocol "to be secure in the presence of malicious ad[versaries]" in the honest-majority setting (abstract, §5) — [Pika PoPETs PDF](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)
- **Orca:** an "end-to-end system that accelerates FSS-based 2PC on GPUs" (ePrint abstract, paraphrased by the fetch tool) — [Orca ePrint 2023/206](https://eprint.iacr.org/2023/206)
- **FuseFSS:**
  - Two parties in the preprocessing model, "two non-colluding servers", semi-honest corruption of at most one, and a "conceptual dealer" (§3.1, §5.2) — [FuseFSS arXiv HTML](https://arxiv.org/html/2606.09551)
  - The model architecture and weights are public, while client inputs and activations are secret — [PriX notes, fss_dealer_2pc.md](../../reports/mpc_transformer_inference_since_2025/fss_dealer_2pc.md)
- **SHAFT:** "static semi-honest probabilistic polynomial time (PPT) adversaries corrupting either P0 or P1". Triples come from "a semi-honest cryptographic service provider (SP) offering triples-as-a-service" (§III-C) — [SHAFT NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **SHAFT artifact:** the default `TFP` provider lets rank 0 generate all correlations, so it is "not secure against rank 0". The `TTP` provider is broken upstream for the private embedding — [PriX baselines/README.md](../../baselines/README.md)
- **FLUTE:** "the first FSS-based 2PC inference framework for LLMs with partial transformer encryption". The authors "identify a subset of transformer core blocks" to encrypt and claim "security comparable to encrypting the entire LLM" (abstract) — [FLUTE, TDSC 2026, abstract via Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.56553/popets-2024-0107/citations); [DOI](https://doi.org/10.1109/TDSC.2025.3610646)
- **Quantized BERT:** three parties, "the model owner P0, the data owner P1, and the computing assistant P2", semi-honest. P0 generates the lookup tables offline — [arXiv 2508.01636 HTML](https://arxiv.org/html/2508.01636)

### Inferences
- FLUTE's "3× over SIGMA" compares a partially encrypted model with SIGMA's fully encrypted one, which makes it a different security claim. In the Quantized BERT paper, the model owner P0 builds the tables and the model is quantized, so it changes both the threat model and the model.

### Gaps
- Orca's exact threat-model wording and Pika's default threat model for its benchmarks were not extracted.

## Q2. Ring size and fractional bits

### Takeaway
SIGMA's results use f = 12 with per-model bitwidths of 37-51. FuseFSS never states n or f. Wave uses ℓ = 64, f = 24, and SHAFT uses ℓ = 64, t = 16. Grotto's runtime table mixes 16-bit and 64-bit = 48+16 words. LLAMA's math functions are 16-bit.

### Cited Findings
- **SIGMA:**
  - "We set the precision f = 12, and the bitwidths to be large enough so that Sigma's accuracy matches that of PyTorch. In particular, for BERT-tiny a bitwidth of 37 suffices, whereas the other models require larger bitwidths (between 48 and 51)" (§7.0.2).
  - Table 4 lists BERT-tiny 37, BERT-base/large 50, GPT-2 50, GPT-Neo 51 and Llama2-7B/13B 48.
  - BERT-large communicates "bitwidths 50 in linear layers, 44 in GeLU, and 39 in Softmax" (§5.4).
  - Source: [SIGMA PoPETs PDF](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA effective bitwidths:** GeLU input "m = n − f", softmax max "m = n − f + 1" and nExp input "m = n − f + 2" (§5.4.1). Comparisons require inputs in "[0, 2^{n−2}) ∪ [2^n − 2^{n−2}, 2^n)" (§4.3) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **FuseFSS:** the ring is "ℤ_{2^n}", with no numeric n and f left symbolic (§3.2). Appendix N's example works with "any number of fractional bits" — [FuseFSS arXiv HTML](https://arxiv.org/html/2606.09551)
- **FuseFSS artifact:** `GpuSecureSufProgram` defaults to `in_bits = 64`, and the dense-table path requires `in_bits <= 16` — [PriX notes, fss_dealer_2pc.md](../../reports/mpc_transformer_inference_since_2025/fss_dealer_2pc.md)
- **Wave:** "The precision is f = 24, and all LUT outputs have l = 64 bits" (§7.1). Runtime sweeps cover n from 28 to 32 with ℓ = 64 (§7.3) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Grotto:** Table 1 rows use "16 = 7 + 9", "16 = 5 + 11", "16 = 3 + 13", "16 = 6 + 10", "16 = 4 + 12" and "64 = 48 + 16" (total = int + frac) — [Grotto local PDF](https://doi.org/10.1145/3576915.3623147)
- **LLAMA:** sigmoid uses "nI = nO = 16, sI = 9, sO = 14", tanh "nI = nO = 16, sI = sO = 9" and reciprocal square root "nI = nO = 16, sI = 12, sO = 11" (§6.1 table) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **SHAFT:** "uniform bitwidth of ℓ = 64 and precision t = 16" (§III-A) — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **Pika:** the bit size is "set to either 32 or 64" (§5). Typical f in the literature is "about 9 to 17 bits" (§3) — [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)

### Inferences
- Because FuseFSS runs as "a drop-in replacement for Sigma's hand-written nonlinear protocols" (§6.1), its end-to-end numbers very likely inherit SIGMA's f = 12 and ~50-bit rings. This is an inference: the paper does not say so.
- That matches PriX's choice to report `sigma_paper` and `sigma` separately.

### Gaps
- FuseFSS's numeric ring and scale for the Table 1 runs.
- Orca's bitwidths.

## Q3. Truncation protocol and the functionality it realizes

### Takeaway
SIGMA, LLAMA and (by its own description) FuseFSS use faithful ARS/TR, which realizes the standard deterministic shift. Grotto's default is biased local truncation plus MSB correction, with an optional DCF carry-in. Wave avoids or determinizes truncation in its LUT index. SHAFT uses CrypTen's *local* 2PC truncation and asserts that it "remains secure", which conflicts with SIGMA's reading of Li et al. No paper here uses EGK/TruncPr for its headline numbers.

### Cited Findings
- **SIGMA's position on local truncation:** "a very recent work Li et al. [52] shows that these do not satisfy standard simulation-based security and are insecure. In light of this, in this work, all our protocols for secure inference only use faithful truncations or arithmetic right shifts (ARS)" (§4.2) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA's three truncation protocols:**
  - Π^GapARS (Theorem 3) needs inputs in [0, 2^{n−2}) ∪ [2^n − 2^{n−2}, 2^n) and has "communication of 2 bits in 1 round".
  - Π^TR (Theorem 4) "communicates 2 bits in 1 round".
  - Π^ARS without a known gap is TR followed by SignExt (Theorem 5) and "communicates 2(n − f) + 4 bits in 3 rounds".
  - For n = 64, f = 12, "Π^GapARS has 17.5× smaller key size and 30× lower online compute, and Π^ARS has 2.5× smaller key size and 3× lower online compute" than Boyle et al. (§4.2.4).
  - Source: [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA's footnote 4** on ARS-as-TR+SignExt: "Similar approach was used in Orca [43] for stochastic truncations" — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **Orca:** "the first secure protocol for stochastic truncation", which enables secure fixed-point training (abstract, paraphrased) — [Orca ePrint](https://eprint.iacr.org/2023/206)
- **LLAMA:** "in LLAMA all types of truncations (bitwidth preserving or bitwidth reducing) and comparisons are faithful ... our FSS implementations are bitwise equivalent to the corresponding cleartext fixed-point implementations" (§1.2) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Grotto (§7.1.2):** each party first shifts its share locally. An interactive correction for the redundant sign bits follows, using Du-Atallah and ABY2.0-style multiplications. The remaining LSB error "occurs with probability 0.5", and "our answer undershoots the correct answer by 2^−(p0+1) in expectation (and up to 2^−p0 in the worst case)". Fixing that LSB uses "a DCF that adds only a single round". Rows labelled "Grotto" "forgo the carry-in correction" and "Grotto+" rows include it (Table 1 note) — [Grotto local PDF](https://doi.org/10.1145/3576915.3623147)
- **Wave:**
  - On Pika: "Pika employs a probabilistic truncation approach for this step that we want to avoid".
  - Wave proposes "one using DCFs to perform deterministic truncation in a Pika-like protocol, and the other entirely side-stepping the need for truncation by using Grotto's segment-parity approach" (§4.1.1).
  - Appendix K: "Our work also uses exact truncation instead of Curl's probabilistic truncation leading to better accuracy".
  - Source: [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **FuseFSS:** rescaling uses "explicit truncation and arithmetic right shift (ARS) primitives", citing Catrina and Saxena 2010 (§3.2). The paper does not say that this is SIGMA's protocol — [FuseFSS](https://arxiv.org/html/2606.09551)
- **SHAFT:**
  - "Multiplying two floating-point values (of precision t) is followed by a truncation that is non-interactive in 2PC" (§III-D).
  - Footnote 15: "CrypTen has two truncation protocols: a non-interactive one for 2PC and an interactive one ... for MPC with ≥3 servers. Li et al. [40] show that the latter is insecure due to the misuse of precomputed randomness. SHAFT uses the first one, which remains secure."
  - Source: [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **SIGMA's contrary statement:** CrypTen "fails to provide standard 2PC security because it uses insecure local truncations" (§1) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **Quantized BERT** claims to eliminate truncation overhead with LUT precision conversion. The fetch tool reported that Algorithm 3 still applies local `trc` (keep-top-bits) operations to shares, with no error analysis — [arXiv 2508.01636](https://arxiv.org/html/2508.01636)

### Inferences
- SIGMA's and SHAFT's statements conflict: SIGMA cites Li et al. to call local truncation insecure, and SHAFT says the 2PC local variant "remains secure". PriX's paper already sides with SIGMA and Li et al., because PriX rejects local truncation unconditionally. That means PriX's `shaft` preset (TruncPr) is not SHAFT's published truncation, which the paper should state explicitly.
- Grotto's uncorrected variant is a *biased* deterministic error (it always undershoots in expectation), not EGK's cutoff-revealing TruncPr. "Grotto+" is the faithful one.
- None of these papers uses EGK/TruncPr as its default truncation. In this literature, EGK appears through Curl and CrypTen's 3PC path, not in the FSS papers.

### Gaps
- Whether Wave's Beaver-product outputs inside its LUT protocols need any truncation, and how they are handled, was not extracted.
- The concrete FuseFSS truncation construction and its round and byte cost were not checked against SIGMA's Π^ARS.

## Q4. Comparison protocol

### Takeaway
LLAMA and Pika-era protocols compare with DCFs. Grotto replaces DCFs with a DPF prefix-parity scan. SIGMA uses a single-DPF DReLU with a restricted input domain. FuseFSS uses one packed DCF-style comparison. SHAFT uses CrypTen's secret-sharing comparison.

### Cited Findings
- **SIGMA:**
  - "Prior FSS works [16, 19, 37, 43] provide a non-interactive protocol for DReLU that uses a DCF key for comparison and evaluates it twice during online phase. In contrast, we provide a non-interactive protocol that does a single evaluation of a DPF key for comparison. In all, we get > 4× reduction in online compute" (§4.3).
  - Inputs must lie in "[0, 2^{n−2}) ∪ [2^n − 2^{n−2}, 2^n)" (§4.3).
  - Source: [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **LLAMA:** "LLAMA uses correct protocols for comparison and ReLU from [3]" (Boyle et al., DCF-based) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Grotto:** "Whereas the DCFs that Llama uses to map inputs to parts each occupy about λ·(lg N + 1) + P·(lg N)^2·(d+1) + 2P·(d+1) lg N ... the corresponding DPF only uses about λ·(lg N − lg λ) ∈ O(λ·lg N) bits". The cost of using 1-bit-output DPFs is that "Relative to a DCF, using DPFs with 1-bit outputs necessitates an extra round of interaction" (§8 Analysis) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **FuseFSS:** packed comparisons come from the FSS backend on DPF/DCF-style primitives (§3.6) — [FuseFSS](https://arxiv.org/html/2606.09551)

### Inferences
- SIGMA's restricted comparison domain is the same kind of unchecked range assumption that PriX's §3 examines. It holds by construction after a truncation by f, not at run time.

### Gaps
- FuseFSS's exact DCF variant (vector DCF vs. per-cutpoint DCF) and its key formula, beyond the artifact audit already in the repo.

## Q5. Nonlinear approximations and their stated input domains and clipping

### Takeaway
SIGMA clips every activation and exp input and uses small LUTs:
- GeLU: 2^8 entries on (−4, 4).
- SiLU: 2^10 entries on (−16, 16).
- nExp: two 8-bit LUTs on [0, 16).
- Inverse: a 2^(6+⌈log2(k+1)⌉)-entry LUT on [1, k].
- rsqrt: a 13-bit float LUT with no range bound.

Wave sizes its domains by a 2^−18 tail threshold. FuseFSS does not state domains in the paper.

### Cited Findings
- **SIGMA GeLU:** "δ(x) becomes negligible outside the range (−4, 4) and for precision f = 12, δ(−4) = δ(4) = 0. Hence, we first restrict the inputs to (−4, 4)". The LUT input is scaled "down to 6-bits of precision, retaining 8-bits of information". The approximation "achieves an ULP error of 31" (§5.1, Fig. 5) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA SiLU:** δ "is zero outside the interval (−16, 16)", the clip interval is "[−2^{f+4} + 1, 2^{f+4} − 1]" and the LUT "has 2^10 = 1024 entries" (App. F) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA nExp:** "for f = 12, x ⩾ 16, fixed-point representation of nExp(x), i.e., ⌊e^{−x}·2^12⌋ = 0. Hence, we first clip the inputs to the interval [0, 16)". The input is split into two 8-bit LUTs (the SeeDot technique), giving "100×" lower online compute than a 16-bit LUT (§5.2.2) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA inverse:** for softmax of size k, "z ∈ [1, k]". The input is reduced to "bitwidth q = 6 + ⌈log2(k + 1)⌉" and looked up in a q-bit LUT. Footnote 6: this "can lose all information from the input and result in garbage result for inverse, it is still safe to do in our setting because the initial input has a meaningful lower bound" (§5.2.3) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA rsqrt:**
  - "we do not have any useful lower or upper bound on the input. Hence ... a custom 13-bit floating-point representation" (§5.3.1).
  - The representation has a 7-bit mantissa "Taking inspiration from the bfloat16" and a 6-bit exponent for n ≤ 64 (App. H.2).
  - LayerNorm adds 1 to the sum of squares "To avoid invoking reciprocal square root on 0" (App. H.3).
  - Overall LUT sizes: "LUTs of size 2^8 for GeLU and exponential, 2^10 for SiLU, an LUT of size between 2^13 and 2^16 for inverse, and an LUT of size 2^13 for reciprocal square root, independent of bitwidth n" (§5).
  - Source: [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **Wave:**
  - "For GeLU and tanh, we focus on the domain [−8,8]"; sigmoid, SiLU, softplus and Mish use "[−16,16]"; exp uses "[−16,0]"; reciprocal "only ... [1,64] because this resembles the range of input that it's going to take in a softmax function of up to 64 values".
  - Domains are chosen with "a threshold T = 2^−18 ≈ 3.81×10^−6".
  - Source: [Wave §7.1](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **LLAMA:** splines approximate within "at most 4ULPs of error". The first step is to "clip the input domain to an interesting interval": the largest x_L and smallest x_R such that setting sigmoid to 0 or 1 outside keeps "ULP error ⩽ 4" (§5) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Grotto** ships "65 in all" gadgets (in the extended version). It claims "Grotto's LUTs exhibit a maximum error less than the fixed-point numbers can represent, whereas Llama tolerates deviations of up to 4 units in the last place" (§8) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **FuseFSS:** input domains and clipping are not stated in the paper. The only LUT figure is "2,080 B LUT payload for a GELU gate" (Table 9, App. B.4) — [FuseFSS](https://arxiv.org/html/2606.09551)
- **FuseFSS artifact (earlier repo audit):**
  - The end-to-end Sigma bridge asserts degree-0 LUT-only builtins ("FuseFSS strict key consume only supports LUT-only builtins").
  - The dense-table builder requires `in_bits <= 16`.
  - The GELU `in_bits = 8` / `scale_in = 12` claim was not re-checked.
  - Source: [PriX notes, fss_dealer_2pc.md](../../reports/mpc_transformer_inference_since_2025/fss_dealer_2pc.md)
- **SHAFT:** softmax combines "input clipping (with a refined input range)" with an ODE characterization, GELU uses a Fourier series, and reciprocal and inverse square root use Newton-style iterations, per its configuration — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); [PriX baselines/README.md](../../baselines/README.md)

### Inferences
- SIGMA's inverse domain [1, k] and Wave's reciprocal domain [1, 64] are both tied to softmax length, so Wave's reciprocal table as published would not cover softmax rows longer than 64.
- SIGMA's rsqrt is the only approximation here with no range bound, which agrees with PriX §1 ("SIGMA's floating-point table covers every positive input").

### Gaps
- FuseFSS's per-operator domains and table bits in the paper.
- Orca's softmax recipe beyond SIGMA's description (2PC floating-point protocols, §7.1.2).

## Q6. How accuracy was measured

### Takeaway
No paper in this set states that its full-dataset accuracy came from real two-party execution. SIGMA's frontend has a fixed-point cleartext backend that is "bitwise equivalent" to the protocols. FuseFSS reports accuracy under "MPC-style fixed-point semantics". Wave and Grotto measure approximation error on functions only.

### Cited Findings
- **SIGMA's SyTorch frontend** runs models "with various backends, e.g., fixed-point cleartext or Sigma's protocols for CPUs/GPUs. ... Given a SyTorch model and an input, the outputs from all backends are bitwise equivalent" (§6.0.3) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA Table 4** (accuracy, f = 12):
  - BERT-base: SST2 92.55 → 92.55, MRPC 84.31 → 87.25, QNLI 91.60 → 91.63.
  - GPT2 Lambada: 32.46 → 33.28.
  - GPT-Neo: 57.46 → 57.81.
  - Llama2-7B: 70.17 → 69.92.
  - Llama2-13B: 73.14 → 72.99.
  - Validation sizes are 872 (SST2), 408 (MRPC), 5463 (QNLI) and 5153 (Lambada).
  - Source: [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **FuseFSS:** compares PyTorch with FuseFSS "running the same models under our MPC-style fixed-point semantics" (App. B.1, Table 4). It does not say whether this was a real 2PC run, an emulation or a plaintext fixed-point simulation. Selected results:
  - BERT-base MRPC: 88.73 → 88.48.
  - GPT-2 LAMBADA: 60.59 → 60.90.
  - GPT-Neo LAMBADA: 75.46 → 75.57.
  - Source: [FuseFSS](https://arxiv.org/html/2606.09551)
- **Wave:** Table 1 reports the mean and maximum absolute error of quantization, Haar and bior(5,3) LUTs on single functions with "2^n equidistant values" (§7.1). There is no model-level accuracy — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Grotto:** fidelity metrics are "maximum error and root-mean-squared approximation error" per gadget, in the extended version (§8). There is no model-level accuracy — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **LLAMA:** precision is established as ULP error by exhaustive testing over the 16-bit input domain ("this exhaustive testing is feasible", §5) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **SHAFT** claims "accuracy comparable to plaintext models" (abstract). Its artifact has a `--acc` mode that runs a "single process, same fixed-point arithmetic, no communication" — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); [PriX baselines/README.md](../../baselines/README.md)
- **Quantized BERT:** the GLUE average falls from 87.2 to 82.9, for example RTE 72.2 → 58.8 and STS-B 90.1 → 84.5. The paper does not say whether this was real MPC or a plaintext simulation — [arXiv 2508.01636](https://arxiv.org/html/2508.01636)

### Inferences
- SIGMA's accuracy runs 5153 LAMBADA examples on Llama2-13B at 37.59 s per inference (Table 5), about 54 GPU-hours, plus 419 GB of keys per inference (Table 9). They were therefore almost certainly produced with the bitwise-equivalent cleartext backend, not real 2PC. The paper never states this; it is my inference.
- Because SIGMA's protocols are bitwise equivalent to its cleartext backend, its claimed equivalence is to SIGMA's own fixed-point reference, not to fp32.
- In FuseFSS's Table 4, BERT-base MRPC is 88.73 under PyTorch, while SIGMA's Table 4 gives 84.31 for BERT-base MRPC. The two papers use different checkpoints or splits, so their accuracy columns are not comparable across papers. This is an inference from the two tables.

### Gaps
- Neither SIGMA nor FuseFSS says which backend produced its accuracy table.

## Q7. Models and sequence lengths benchmarked

### Takeaway
SIGMA fixed L = 128 for every model and swept GPT-2 from 64 to 1024. FuseFSS used L = 128 for all models except LLaMA (16-64) and swept BERT-base from 32 to 512. The building-block papers (Pika, LLAMA, Grotto, Wave) benchmark no transformers.

### Cited Findings
- **SIGMA:** BERT-tiny, BERT-base and BERT-large on SST2, QNLI and MRPC; GPT-2, GPT-Neo-1.3B, LLaMa2-7B and LLaMa2-13B on Lambada. "Following Iron [38], we evaluate all models on inputs of sequence length 128". Appendix K covers GPT-2 at 64, 128, 256, 512 and 1024 (Table 8) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **FuseFSS:**
  - Table 1: BERT-tiny-128, BERT-base-128, BERT-large-128, GPT-2-128 and GPT-Neo-128.
  - Table 2: BERT-base at 32, 64, 128, 256 and 512.
  - Table 8 (App. B.2): LLaMA-7B and LLaMA-3.1-8B at 16, 32 and 64, where "these runs use host-side key buffers and streaming".
  - Source: [FuseFSS](https://arxiv.org/html/2606.09551)
- **SHAFT Table VII:** BERT-base, BERT-large, GPT-2 (ℓ = 64 and ℓ = 128) and ViT-base — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **Wave:** "1000 function evaluations (average time for 100 runs)" for n from 28 to 32 and J from 10 to 24 (§7.3) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Grotto:** "the peers perform 10,000 evaluations in parallel" (§8) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **LLAMA:** ResNet-50 on ImageNet, an RNN on Google-30 and benchmarks from AriaNN (§1.2) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)

### Gaps
- Orca's model list, beyond VGG-16 and ResNet-50 in the abstract.

## Q8. Were baseline numbers, especially SIGMA's, rerun on the same hardware or copied?

### Takeaway
- SIGMA ran CrypTen on its own setup, but compared with Grotto analytically, saying Grotto's code was "unavailable" even though Grotto's paper gives a GitHub URL.
- SHAFT *quoted* SIGMA and rescaled it with a network formula.
- FuseFSS does not say whether it reran SIGMA, but its SIGMA numbers differ from SIGMA's paper, which suggests it did.
- Pika states that it reran its baselines on the same setup, and Grotto ran LLAMA's reference implementation.

### Cited Findings
- **SIGMA on Grotto:** "Since the source code of Grotto is unavailable, we cannot evaluate it on our setup. However, the communication and the key size are independent of the setup. ... we use these [PRG calls] as a proxy for the computation overheads" (§7.1.1, Table 2) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **Grotto's paper itself:** "it can be cloned from https://github.com/DigitalLibertiesLab/grotto.git" (§8 footnote 9) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **SIGMA on Orca:** a protocol-level communication estimate ("7 GB (for BERT-tiny) to 1.1 TB (for GPT-Neo) of communication for evaluating GeLU and Softmax", §7.1.2), not a run — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA on CrypTen:** Table 5 reports CrypTen times on SIGMA's setup, and CrypTen "runs out of GPU memory" on Llama2-7B (§7). "Preprocessing costs are not included for both CrypTen and Sigma" (§7.2) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SHAFT:**
  - "As the code of SIGMA and BumbleBee were not available and we could not compile the code of BOLT, we quote their results".
  - SHAFT's own time "is calculated as: computation time + 2×communication÷bandwidth + rounds × latency".
  - For SIGMA, "the estimated running-time lower bound is: computation time + key generation time + 2 × (communication + key size) ÷ bandwidth".
  - Table VII footnote: "†: Here, we estimate running time by assuming (1 Gbps, 0.05 ms) for LAN".
  - Footnote 8: the SIGMA and BumbleBee preprints' "acceptance ... became public only shortly before our submission deadline".
  - Source: [SHAFT NDSS §V-C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **FuseFSS:**
  - It calls Sigma "the primary like-for-like GPU FSS baseline" (App. B.5) and FuseFSS "a drop-in replacement for Sigma's hand-written nonlinear protocols" (§6.1), but never says whether its SIGMA numbers were rerun.
  - Its SIGMA online times on 2× RTX PRO 6000 Blackwell are BERT-base 1613.8 ms, GPT-2 1423.9 ms and GPT-Neo 6326.2 ms (Table 1).
  - SIGMA's own paper reports 1.72 s, 1.51 s and 7.19 s on A6000 (SIGMA Table 5).
  - Sources: [FuseFSS](https://arxiv.org/html/2606.09551); [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **FuseFSS on SHAFT:** "the provided script failed due to a device mismatch" (§6.1), so SHAFT is treated as "an orthogonal reference point". BOLT and BumbleBee are best-effort runs, judged "not directly comparable" (App. B.5, Table 11) — [FuseFSS](https://arxiv.org/html/2606.09551)
- **Pika:** "All numbers reported for prior work were run on the same Azure set-up for an apples-to-apples comparison" (§6) — [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)
- **Grotto:** isqrt, tanh and sigmoid "are also provided by the reference implementation of Llama, albeit only with 16-bit words". Grotto ran "the dealer and two online parties in separate Docker containers" and used `tc` for network emulation (§8) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **Wave:** "We run comparison experiments with Pika and Curl by fixing n and picking a J value that gives a DWT compression error less than 0.001" (App. K). SIGMA is cited only in related work and is not compared — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Quantized BERT:** it does not say whether SIGMA was rerun. The text gives Sigma as "1212 s" at 4 threads, while the table entry is 12311.4 ms, an internal inconsistency — [arXiv 2508.01636](https://arxiv.org/html/2508.01636)

### Inferences
- FuseFSS's SIGMA numbers differ from SIGMA's published ones by 6-12% in the same direction, which fits a same-hardware rerun inside FuseFSS's harness. That makes FuseFSS the only post-SIGMA paper whose SIGMA comparison is plausibly same-hardware. This is an inference: the paper does not say so.
- SHAFT's SIGMA comparison is three steps removed from a measurement:
  1. SIGMA's numbers are copied.
  2. They are rescaled to 1 Gbps with key-transfer time added as if keys travel over the same link.
  3. SHAFT's own time is computed from a formula rather than measured.
- So "SHAFT 1.3× faster than SIGMA" is a modelled comparison, not a measured one.
- SIGMA's claim that Grotto's code was unavailable conflicts with the GitHub URL in Grotto's CCS'23 paper. Checked 2026-11-19: github.com/DigitalLibertiesLab/grotto returns 404 and Software Heritage has no copy, so the claim holds today; only DigitalLibertiesLab/libdpf, which contains Grotto's prefix-parity kernel, is public. It may have been accurate when SIGMA was written; the timing is unverified.

### Gaps
- FuseFSS's README or scripts might document how SIGMA was run (e.g. paired GPU-MPC binaries); the repo's `baselines/fusefss/launch_fusefss_gpu.py` runs "paired FuseFSS/SIGMA GPU binaries", but the paper's own procedure is not stated.

## Q9. Hardware and network settings

### Takeaway
SIGMA uses A6000 GPUs and a 9.4 Gbps / 0.05 ms LAN. FuseFSS uses Blackwell RTX PRO 6000 GPUs with *projected*, not measured, 1 GB/s LAN and 400 MB/s WAN. Grotto and Wave use an i9-13900KS with `tc`-emulated links. SHAFT uses A40 GPUs with modelled network time.

### Cited Findings
- **SIGMA:** "two machines connected via LAN with 9.4 Gbps bandwidth and 0.05 ms ping time. Each machine has 1 TB RAM, an A6000 GPU with 46GB GPU memory, and an AMD Epyc 7742 processor. Sigma running on CPUs uses 4 threads" (§7.0.3). The WAN is "305 Mbits per second and ping latency 60ms" (App. J) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **FuseFSS:** "two RTX PRO 6000 Blackwell Workstation Edition GPUs (one per party), two EPYC 9654 CPUs, and CUDA 13.0". The LAN (1 GB/s, 0.5 ms) and WAN (400 MB/s, 4 ms) figures are projected from a model, not measured (§6.1) — [FuseFSS](https://arxiv.org/html/2606.09551)
- **SHAFT:** "5318Y CPUs at 2.10 GHz, two NVIDIA A40 GPUs, and 256 GB of RAM. Like CrypTen, each party is assigned a GPU". The LAN is "1 GBps bandwidth and 0.5 ms latency" and the WAN "(400 MBps, 4 ms)" (§V) — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **Grotto:** "128GiB of RAM and an Intel Core i9-13900KS processor running Ubuntu Server 22.04 LTS". Network conditions are 1000 mbit/0 ms, 100 mbit/50 ms and 10 mbit/100 ms, emulated with `tc` (§8, Table 1) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **Wave:** "Intel Core i9-13900KS processor and 128 GiB of RAM, running Ubuntu 23.04". "All LAN experiments are run with 5000 Mbit bandwith and 0.2 ms latency, whereas WAN experiments are run with 300 Mbit bandwith and 70 ms latency" (§7) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **LLAMA:** "a 4-core 3.7 GHz Xeon processor and 16 GBs of RAM". The LAN is "340 MBps and RTT of 0.96 ms" and the WAN "120 MBps and 72.3 ms" (§6) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Pika:** "Intel(R) Xeon(R) CPU E5-2690 v3 @ 2.60GHz, 36 cores (72 threads), 64 GB of RAM". The LAN is "10 Gbps and ping time of 0.2 ms" and the WAN "100 Mbps and 70 ms"; experiments use 16 threads (§6) — [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)
- **Quantized BERT:** "two Intel Xeon E5-2690 v4 @ 2.60GHz CPUs and 64 GiB memory". The links are "5Gbps/100Mbps bandwidth and 0.2ms/40ms round trip latency" — [arXiv 2508.01636](https://arxiv.org/html/2508.01636)

### Inferences
- FuseFSS's LAN and WAN figures and all of SHAFT's network times are modelled. Only SIGMA, Grotto, Wave, LLAMA and Pika report measured, or at least `tc`-emulated, network time.

## Q10. Artifact availability

### Takeaway
Artifacts are public for SIGMA, LLAMA, Grotto, Wave, SHAFT and FuseFSS. None of the papers pins a commit; PriX's audit pins SIGMA `f24bf3e`, FuseFSS `6f8dbbe` and SHAFT `e7536c9`.

### Cited Findings
- **SIGMA:** "publicly available at https://github.com/mpc-msri/EzPC/tree/master/GPU-MPC/experiments/sigma" (§1.1) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **LLAMA:** "https://github.com/mpc-msri/EzPC/tree/master/FSS" (§6) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Grotto:** "https://github.com/DigitalLibertiesLab/grotto.git" (GPLv3), built on libdpf++ (§8) — [Grotto](https://doi.org/10.1145/3576915.3623147)
- **Wave:** "https://github.com/NillionNetwork/WaveHelloToPrivacy" (§7) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **FuseFSS:** the paper text shows no artifact URL (only an arXiv build-log link). The public repo is github.com/ponyyuhan/FuseFSS, described as "Compiler, CUDA runtime, and Sigma integration" — [FuseFSS](https://arxiv.org/html/2606.09551); [PriX notes, fss_dealer_2pc.md](../../reports/mpc_transformer_inference_since_2025/fss_dealer_2pc.md)
- **Pinned commits used by PriX:** SIGMA `mpc-msri/EzPC @ f24bf3e`, FuseFSS `ponyyuhan/FuseFSS @ 6f8dbbe`, SHAFT `andeskyl/SHAFT @ e7536c9` — [PriX paper §6.7](../../paper/prix.tex); [baselines/README.md](../../baselines/README.md)
- **FLUTE:** no code release was found, and OpenAlex lists it as not open access — [researchr](https://researchr.org/publication/XueLLSF26)
- **Matchmaker:** the ePrint page lists no code repository — [ePrint 2025/424](https://eprint.iacr.org/2025/424)

### Gaps
- Whether Pika's and Orca's code is public; Orca is probably inside EzPC's GPU-MPC tree, but that is unverified.

## Q11. Claimed gain over SIGMA, or over the prior state of the art, quoted exactly

### Takeaway
The only same-model-family, same-threat-model successor is FuseFSS, at 1.24-1.50×. Larger claims against SIGMA come from changed security (FLUTE's partial encryption), changed models (Quantized BERT) or modelled times (SHAFT). SHAFT's own two versions disagree.

### Cited Findings
- **SIGMA:**
  - Abstract: "Sigma improves the latency of secure inference by 12.2 − 19× over the state-of-the-art" (§1.1).
  - "Sigma outperforms CrypTen by 12.2 − 19× in latency and 8.4 − 11.6× in communication" (§7.2.1, Table 5).
  - Over Grotto: "Sigma beats Grotto by 2 − 9× in computation (or PRG calls), and by 3 − 8× in communication. It improves only marginally over Grotto in terms of key size (1.02 − 1.4×) for all protocols except inverse (11×)" (§7.1.1, Table 2).
  - Source: [SIGMA PoPETs](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **SIGMA version discrepancy:** the PoPETs text gives Llama2-13B "38 seconds" and GPT2 "1.5 seconds" (§1.1; Table 5: 37.59 s). The ePrint/MSR abstract, as quoted by search results, gives "44 seconds" and "1.6 seconds". The search summary also gave "11-19x" for ePrint versus "12.2 − 19×" in PoPETs — [SIGMA PoPETs](https://petsymposium.org/popets/2024/popets-2024-0107.pdf); [SIGMA ePrint landing page](https://eprint.iacr.org/2023/1269)
- **FuseFSS:**
  - Abstract: "preserves accuracy while achieving a 1.24×–1.50× end-to-end speedup" and "reducing online communication by 9%–16%". Key generation is 14%–23% faster and keys are 20%–24% smaller.
  - §6.2: latency reduction "19–33%" (Table 1).
  - Table 1 (SIGMA → FuseFSS, L = 128): BERT-base 1613.8 → 1149.5 ms and 1.062 → 0.891 GB; GPT-2 1423.9 → 1072.7 ms; GPT-Neo 6326.2 → 5115.8 ms.
  - LLaMA-7B speedups at 16/32/64 are 1.09/1.17/1.22, and LLaMA-3.1-8B gets 1.05/1.11/1.17 (Table 8).
  - App. B.3 claims a per-gate key reduction of "4.96–6.25×". Yet LLaMA-7B at L = 16 has total keys of 71.63 GB (Sigma) vs 68.95 GB (FuseFSS), about 4% smaller.
  - Source: [FuseFSS](https://arxiv.org/html/2606.09551)
- **SHAFT, NDSS version:** "SHAFT minimizes communication by 25-41% and matches SIGMA's running time" (abstract). §V-C: "Despite using a larger bitwidth (64 vs. 50), SHAFT is 1.3× faster for BERT models and has comparable running time for GPT-2 on LAN". Table VII gives BERT-base SIGMA †38.42 s / 17.68 GB vs SHAFT 28.60 s / 10.46 GB, and GPT-2 (ℓ = 128) SIGMA †32.68 s vs SHAFT †32.59 s — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- **SHAFT, ePrint version** (posted 2025-12-25): "SHAFT reduces communication by 62–70% and is 1.8–2.4× faster than SIGMA" (abstract) — [SHAFT ePrint 2025/2324](https://eprint.iacr.org/2025/2324). This conflicts with the NDSS version's "25-41%" and "matches SIGMA's running time".
- **FLUTE:** "outperforms the SOTA (SIGMA) by 3× in both latency and communication" on Llama 3.1-8B, with "even greater advantages in larger LLMs, such as Llama 3.1-70B" (abstract) — [FLUTE DOI](https://doi.org/10.1109/TDSC.2025.3610646), abstract via [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.56553/popets-2024-0107/citations)
- **FASTI:** "achieves a reduction of 5× in communication compared to the state-of-the-art (SOTA) FSS-based framework SIGMA, while maintaining nearly identical online communication overhead". It also claims "2.5× speedup compared to BLB ... in local area network (1 Gbps, 0.3 ms)" (abstract) — [FASTI DOI](https://doi.org/10.1109/BigDataSecurity69476.2026.00026), abstract via [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.56553/popets-2024-0107/citations)
- **Quantized BERT:** "9× speedup compared to Gupta et al. (PETS 24)" (abstract), and 9.36× at 4 threads on LAN in the text. "96-thread CPU is 4.8× faster than Sigma on GPU (969.5 vs 4667.9 ms)", as paraphrased by the fetch tool — [arXiv 2508.01636](https://arxiv.org/html/2508.01636)
- **PrivMLLM** (3PC, ICNP 2025): benchmarks ViT and LLM submodules "against the SOTA schemes, SHAFT (NDSS 2025) and SIGMA (PETS 2024), achieving 1.3~3× performance gains" (abstract) — [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.56553/popets-2024-0107/citations)
- **Matchmaker** (MSR/IISc, the same group as SIGMA and Orca): proposes FSS^M and LSS^M and claims to beat "state-of-the-art secure inference systems by up to 21× (geomean 3.25×)". The abstract was paraphrased by the fetch tool; whether SIGMA is among the baselines was not verified — [ePrint 2025/424](https://eprint.iacr.org/2025/424)
- **Grotto over LLAMA:**
  - "Grotto's preprocessing time and communication costs are a fraction of what Llama uses; online computation times are consistently lower as well, with even Grotto on 64-bit words remaining competitive with Llama on 16-bit words" (§8).
  - In Table 1's first row (isqrt by the §8 text order), preprocessing at 1000 mbit is "17 000 ± 1000ms" for LLAMA vs "103 ± 2 ms" for Grotto, with 157.39 MiB vs 2.91 MiB.
  - Online it is "4700 ± 400ms" vs "105 ± 5 ms", with 351.57 KiB vs 625 KiB.
  - Rounds are 3 (LLAMA) vs 3 (Grotto) vs 4 (Grotto+).
  - Source: [Grotto](https://doi.org/10.1145/3576915.3623147)
- **LLAMA over SIRNN:** "roughly 48×, 22×, and 19× improvement in communication, rounds and performance over SIRNN" on the Google-30 RNN (§1.2) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **Pika:** "54 − 121× lower than prior art" in communication and "2−1163× faster runtime" (abstract) — [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)
- **Wave over Pika:** "for n past 20, Curl and Wave both outperform Pika with the gains exponentially increasing with n" (App. K). Online communication is "24 bytes per evaluation" for Haar and "40 bytes" for bior(5,3) (§7.3) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Orca:** "26× speedup on CIFAR-10" over Piranha and "8–103×" over prior work on ImageNet inference (abstract, paraphrased) — [Orca ePrint](https://eprint.iacr.org/2023/206)

### Inferences
- Grotto's Table 1 shows *higher* online communication than LLAMA (625 KiB vs 351.57 KiB for 10,000 evaluations), a point Grotto itself concedes ("only a nominally higher online communication cost"). SIGMA's comparison with Grotto (Table 2) counts communication per element: Grotto 320 B vs SIGMA 58 B for GeLU.
- FuseFSS's per-gate 4.96-6.25× key claim does not carry over end-to-end (about 4% on LLaMA-7B). PriX's prior audit traced the per-gate formula to a hard-coded 92.125 B/elem in `scripts/compare_activation_fair.py`.

### Gaps
- The SHAFT version conflict was not resolved: it is unclear which numbers are current and why they changed.
- FLUTE's and FASTI's experimental setups are unavailable, since only their abstracts were read.

## Q12. Are masks fresh per element, or reused across a tensor or batch, in the key accounting?

### Takeaway
SIGMA, LLAMA and FuseFSS (in the paper) specify one fresh mask per wire. The FuseFSS model benchmark reuses one scalar mask for every element. For FuseFSS, the paper's key accounting and the artifact's key accounting therefore do not describe the same protocol.

### Cited Findings
- **SIGMA:** "For each wire w_i, sample a random mask r_i from the appropriate group. Then, for each of the gate g with input wire w_i and output wire w_j, generate an FSS key for its offset function" (§2.4.1) — [SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- **LLAMA:** "the dealer picks a mask value r_i uniformly at [random]" for each wire, in the trusted-dealer model (§2) — [LLAMA](https://www.petsymposium.org/popets/2022/popets-2022-0109.pdf)
- **FuseFSS paper:**
  - "Mask reuse across different wires is disallowed" (§3.1).
  - "This does not reuse preprocessing masks or keys: each layer still consumes fresh masks/keys" (App. B.4).
  - Appendix F's protocol uses one mask r_in per gate instance.
  - Source: [FuseFSS](https://arxiv.org/html/2606.09551)
- **FuseFSS artifact (PriX audit at `6f8dbbe`):**
  - "`bench_fusefss_model.cpp:235` masks every element with the same `cfg.mask_in`, so opening x̂_i = x_i + r_in reveals all pairwise differences x_i − x_j".
  - The per-gate key formula assumes "a single scalar mask shared across the batch".
  - Keygen uses `std::mt19937_64` with fixed seeds.
  - The spline path for `in_bits > 16` stores the r-dependent deltas unshared in both keys, and r_in was recovered "in 4000/4000 trials".
  - Source: [PriX notes, fss_dealer_2pc.md](../../reports/mpc_transformer_inference_since_2025/fss_dealer_2pc.md); [baselines/README.md](../../baselines/README.md)
- **Wave:** each LUT protocol has "Per-run pre-processing" in which the "Dealer distributes sharings [r] ... for r ∈R Z_{2^ℓ}" (Figs. 5, 6) — [Wave](https://petsymposium.org/popets/2025/popets-2025-0083.pdf)
- **Pika:** P2 generates a DPF at r per invocation, and the total communication is "2ℓ + k + (ν+2)λ + 2ν bits" per evaluation (§4) — [Pika](https://petsymposium.org/popets/2022/popets-2022-0113.pdf)

### Inferences
- Under SIGMA's model, a tensor of N elements is N wires and so N masks and N keys; SIGMA's Table 9 key sizes, such as 16.84 GB for BERT-base, reflect this. This is an inference from §2.4.1.
- If FuseFSS's per-gate key claims and model-level microbenchmarks rest on a shared scalar mask, they understate the key material of the protocol the paper describes. PriX's own `fusefss` preset (per-element masks) is the like-for-like version.
- Grotto benchmarks "10,000 simultaneous evaluations", and Wave reports per-evaluation key and communication costs. Both imply one key per element; this is an inference, not stated as a mask-reuse policy.

### Gaps
- Whether FuseFSS's *end-to-end* Table 1 runs (through the SIGMA bridge) use per-element masks. The prior repo audit verified the mask reuse only for `bench_fusefss_model.cpp`, and the SIGMA-bridge path consumes SIGMA's keys. That is likely per-element, but unverified.
- Mask policies for Orca, FLUTE and FASTI.

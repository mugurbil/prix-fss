# SHARK: Actively Secure Inference using Function Secret Sharing (Gupta, Chandran, Gupta, Katz, Sharma; IEEE S&P 2025)

Source note: I could not read the paper PDF. eprint.iacr.org returned HTTP 403 to WebFetch for both `2025/716.pdf` and the versions page, and the IEEE CSDL page rendered empty. The paper-level claims below come from the ePrint abstract page, a third-party summary (Lacuna), and citing papers. Most construction-level detail comes from my own reading of the official code (github.com/kanav99/shark, cloned 2026-11-04 at commit 023e889, 2025-11-27). Byte counts marked "(code)" are my arithmetic from the serialization code, not numbers from the paper. Before quoting any of this as "the paper says", check it against the paper's tables.

Bibliographic facts:
- ePrint 2025/716, received and approved 2025-04-21, CC BY 4.0. Affiliations: Kanav Gupta (UMD), Chandran, D. Gupta and Sharma (Microsoft Research), Katz (Google) — [ePrint](https://eprint.iacr.org/2025/716)
- IEEE S&P 2025, DOI 10.1109/SP61157.2025.00175, pp. 2472–2490 — [repo README](https://github.com/kanav99/shark); [FuseFSS bibliography](https://arxiv.org/html/2606.09551)

## Threat model: parties, dealer, malicious model, what is authenticated

### Takeaway
SHARK is a 2-party computation (2PC) protocol in the preprocessing model with a trusted dealer, which is a third party. The dealer generates every piece of correlated randomness, including the MAC keys, so it is fully trusted and never verified. The two online parties are malicious, and the protocol gives security with abort. Arithmetic values carry SPDZ2k-style MACs over Z_2^128 (k = 64, s = 64). Boolean values carry 64-bit XOR (TinyOT/FKOS-style) MACs. The FSS keys are "authenticated" in the sense that each DCF/DPF outputs a pair (value share, MAC share).

### Cited Findings
- The setting is "two-party ML inference secure against malicious adversaries in the preprocessing model", with input-independent correlated randomness generated offline. The baseline is Escudero et al. (CRYPTO 2020) — [ePrint abstract](https://eprint.iacr.org/2025/716)
- The paper introduces "interactive FSS" (IFSS), a generalization of FSS that allows limited interaction during evaluation, and it mixes boolean and arithmetic values inside FSS protocols — [ePrint abstract](https://eprint.iacr.org/2025/716); [Lacuna summary](https://lacuna.tiptreesystems.com/work/shark-actively-secure-inference-using-function-secret-sharing/wrk_e6b8bbd1edc6f6afeb6cc6672e4178fd)
- A citing paper describes SHARK as keeping "an external dealer that ships authenticated keys and correlated randomness". It says the dealer "issues authenticated FSS keys and correlated randomness, which enlarges the offline material relative to semi-honest FSS" (its Sec. II-E) — [Xue et al., arXiv 2610.04818](https://arxiv.org/html/2610.04818v1)
- (code) Three roles: DEALER, SERVER and CLIENT. `init::gen` runs on the dealer. It samples the arithmetic MAC key `ring_key = k0 + k1` (two `u64` values added in a `u128`) and the boolean MAC key `bit_key = b0 ^ b1` (`u64`), then sends one share to each party. The dealer therefore knows both global MAC keys and every mask, so security depends entirely on the dealer being honest. Nothing checks the keys the dealer sends — [src/protocols/init.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/init.cpp)
- (code) Arithmetic sharing works like this. A value x ∈ Z_2^64 sits in the low half of a `u128`, and the dealer randomizes the high 64 bits of the shares. The MAC tag is `ring_key * (x0 + x1)` over Z_2^128. This is SPDZ2k with k = 64 and s = 64, giving 32 bytes per party per element (16-byte share plus 16-byte tag). The code carries a "TODO: packing, PRG optimization" note, meaning shares are not yet PRG-compressed — [src/protocols/common.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp)
- (code) Boolean sharing works like this. A bit is shared by XOR with a 64-bit tag: `tag1 = tag0 ^ (bit * bit_key)`. The share type is literally named `FKOS`, after Frederiksen–Keller–Orsini–Scholl, the TinyOT/MASCOT-style binary MAC. Each authenticated bit costs 9 bytes per party (1 byte + 8 bytes, unpacked) — [common.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp)
- (code) The MAC check is deferred and batched. Each `authenticated_reconstruct` opens the full 128-bit share and pushes `z = opened*ring_key - tag` into a buffer; boolean openings work the same way. `batch_check()` then runs only inside `output::call`, just before the result is revealed. That check does commit-and-exchange coin-tossing for a PRG seed, takes a random linear combination with u64 coefficients, and runs a commit-and-open equality check. So every intermediate masked value is opened without a check, and the parties abort only at output time — [common.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp), [src/protocols/output.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/output.cpp)
- (code) Input sharing works like this. The dealer sends the mask r in the clear to the owner, and the owner broadcasts x + r. Weights are entered the same way, with SERVER as owner (`model_input` in `benchmarks/bert.cpp`) — [src/protocols/input.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/input.cpp)

### Inferences
- The security notion is the standard "malicious 2PC with abort, honest (trusted) dealer". The dealer is not split or verified, and nothing protects against a dealer colluding with a party; the dealer knows Δ, so collusion breaks everything. This matches PriX's TTP model with a stronger online adversary.
- Opening a 128-bit share doubles online bytes compared with semi-honest 64-bit FSS openings, because each reconstruction sends a `u128`.
- **Prototype-level security flaws in the public code (my reading; I have not verified whether they are fixed elsewhere):**
  1. The dealer's PRG is seeded with the constant `0xdeadbeef` in `init::from_args`.
  2. The evaluators seed `prngGlobal` from `::rand()`, and `srand` is never called anywhere in the repo, so both parties get the same deterministic seed.
  3. `commit_and_exchange` checks the peer's commitment using its *own* nonce r, never the peer's. That check only passes because both parties generate the same r (consequence of item 2).

  As a result, the batch-MAC-check coefficients are predictable. A malicious party could add errors that cancel in the linear combination, so the shipped binary does not actually provide the claimed active security. This is fine for benchmarking but should not be reused as-is.
- I did not find a way for parties to check whether the dealer's keys are well-formed. Active security comes only from MACs on the FSS outputs, under the assumption that the dealer is honest.

### Gaps
- I could not confirm the paper's formal ideal functionality, simulator, or whether it also states a "dealer emulated by 2PC" variant. The PDF was unavailable.
- I could not confirm whether the paper's IFSS definition sends authenticated intermediate values between rounds, or how it handles selective-failure attacks. The code relies on the deferred final MAC check.

## Building blocks: constructions, key sizes, rounds, communication

### Takeaway
Everything is built on three authenticated FSS gadgets: a boolean-output DCF (`dcfbit`), a ring-output DCF (`dcfring`), and a ring-output DPF with full-domain evaluation (`dpfring`). Each is a BGI/Boyle-style GGM-tree DCF whose payload is (value, MAC), so correction words carry a second group element for the tag. Nonlinear protocols are "interactive". Parties open a few authenticated masked bits, such as the comparison results d, w and t, then use them as public indices into small dealer-provided tables of authenticated ring shares. This is how boolean and arithmetic values mix. Each nonlinearity costs 1–2 rounds, and keys are about 1.6–3.1 KB per element at 64 bits (code-derived).

### Cited Findings
- The paper lists these protocols: ReLU, ARS/LRS (arithmetic and logical right shift, used for truncation), a fused ReluARS, splines, and a reciprocal "approximated using other FSS schemes". Microbenchmarks cover ReLU, ReluARS and splines — [Lacuna summary](https://lacuna.tiptreesystems.com/work/shark-actively-secure-inference-using-function-secret-sharing/wrk_e6b8bbd1edc6f6afeb6cc6672e4178fd)
- SHARK notes that Grotto, a DCF with half the key size (CCS'23), is "not known how to extend ... to the malicious setting". That is why SHARK uses the classic BCG+ DCF tree with authenticated payloads — [LightShark ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- (code) **Authenticated DCF, ring output** (`dcfring`). It uses a GGM tree with fixed-key AES (6 fixed AES keys, MMO-style `AES(k,x)^x`). The payload is `(1, ring_key)` in Z_2^128 × Z_2^128; the code says the top s bits need not be randomized because the output is always added to fresh shares. Per level, a 16-byte seed/control-bit correction word plus 2 × 16-byte value correction words (ring and tag). Key per party: 16(n+1) + 32n + 32 = **48n + 48 bytes**, so **3,120 bytes for n = 64**. Evaluation returns (share, tag) in Z_2^128 — [src/crypto/dcfring.cpp](https://github.com/kanav99/shark/blob/main/src/crypto/dcfring.cpp), [common.cpp send_dcfring](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp)
- (code) **Authenticated DCF, bit output** (`dcfbit`). The payload is `(1, bit_key)`, the output is (bit share, 64-bit XOR tag), and a second tag field (`v_tag_2`) is commented out. Key per party: 16(n+1) + n + 8n + 1 + 8 = **25n + 25 bytes**, so **1,625 bytes for n = 64** and 1,600 bytes for n = 63 — [src/crypto/dcfbit.cpp](https://github.com/kanav99/shark/blob/main/src/crypto/dcfbit.cpp), [common.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp)
- (code) **Authenticated DPF** (`dpfring`). Key 16(n+1) + 32 bytes. It is used for LUTs through `dpfring_evalall_reduce`, a full-domain evaluation dot-producted with a public table — [src/protocols/lut.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/lut.cpp)
- (code) **DReLU (sign bit).** One `dcfbit` key at bw−1 = 63 bits, plus one authenticated mask bit. Online, the party evaluates the DCF at `-x-1`, XORs in the mask, conditionally NOTs on the MSB of the public x, and opens 1 authenticated bit. That is **1 round** and about 1,609 bytes of key per party. A flag `mpspdz_32bit_compaison` switches to 32-bit comparisons, presumably for the MP-SPDZ comparison — [src/protocols/drelu.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/drelu.cpp)
- (code) **Select / ReLU.** ReLU = DReLU followed by Select. Select consumes 4 authenticated ring shares (u, v, w, z: 128 bytes per party) and opens one 128-bit value, so **ReLU = 2 rounds** with about 1.74 KB of key per element — [src/protocols/relu.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/relu.cpp), [select.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/select.cpp)
- (code) **LRS (logical right shift / truncation by f).** It uses two `dcfbit` keys: n = 64 for the wrap bit w, and n = f for the lower-bits carry t. It also uses 2 authenticated mask bits and a 4-entry table of authenticated ring shares `T[w,t] = 2^(64-f)·w − t − (r>>f) + r_out`. Online: open 2 bits (round 1), select T[ŵ, t̂] locally, open the output (round 2). ARS is LRS on x + 2^63 with a correction — [src/protocols/lrs.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/lrs.cpp), [include/shark/protocols/ars.hpp](https://github.com/kanav99/shark/blob/main/include/shark/protocols/ars.hpp)
- (code) **Fused ReLU+truncate (ReluARS).** One `dcfbit` key at n = 64, evaluated at **two points**: x for w and x + 2^63 for the sign d (d = w ⊕ DCF(x+2^63), with a fix-up). It adds one `dcfbit` key at n = f for t, 3 authenticated mask bits, an **8-entry table** T[d,w,t] of authenticated ring shares (8 × 32 = 256 bytes), and one authenticated arithmetic copy of r_d. Output: `Y = d_ext·(X>>f) + T[idx]`. Online: open d, w and t (3 bytes, round 1), then open Y (16 bytes, round 2). Key ≈ 1,625 + (25f + 25) + 27 + 256 + 32 = **≈2,365 bytes per element at f = 16** — [src/protocols/relutruncate.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/relutruncate.cpp)
- (code) **Splines** (piecewise polynomials, degree d, m public knots, n-bit input). There is a **single `dcfring` key evaluated at all m+1 shifted knot points**, which gives authenticated arithmetic interval indicators. The selected polynomial coefficients are masked with (d+1) authenticated shares. The code then opens those masked coefficients, and the dealer sends (d+1) authenticated shares S = powers of −r_x and (d+1) shares T, so the polynomial can be evaluated in a second step without further multiplications. Key ≈ 48n + 48 + 96(d+1) bytes. sigmoid and tanh are built on splines — [src/protocols/spline.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/spline.cpp), [include/shark/protocols/sigmoid.hpp, tanh.hpp](https://github.com/kanav99/shark/tree/main/include/shark/protocols)
- (code) **Reciprocal.** A `dcfring` key on 2f+1 bits is evaluated at the 2f power-of-two knots to find the exponent, followed by an n_m-bit mantissa LUT `2^f_p / (2^n_m + i)` through an authenticated DPF in full-domain evaluation. Authenticated scale factors `r_m_scale` and `r_e_scale` are also used. The reciprocal test is marked "failing" in CMakeLists — [src/protocols/reciprocal.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/reciprocal.cpp), [CMakeLists.txt](https://github.com/kanav99/shark/blob/main/CMakeLists.txt)
- (code) **Mul / MatMul.** These are authenticated Beaver-style products on masked values. The dealer sends authenticated r_X, r_Y and r_X·r_Y + r_Z, which is 3 × 32 bytes per element for Mul and (ab + bc + ac) × 32 bytes for an a×b · b×c matmul. Each opens one 128-bit share per output: 1 round — [src/protocols/mul.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/mul.cpp), [matmul.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/matmul.cpp)
- (code) **MaxPool** is built from comparisons and selects, and there is also **SumPool**. The `conv` test is marked failing — [src/protocols/maxpool.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/maxpool.cpp), [CMakeLists.txt](https://github.com/kanav99/shark/blob/main/CMakeLists.txt)
- (code) **No GeLU, softmax-exp, LayerNorm or rsqrt protocol exists.** The BERT benchmark uses MPCFormer-style substitutes:
  - GeLU(x) ≈ x²/8 + x/4 + 1/2, computed as one Mul plus one ARS.
  - The softmax "exp" is ReLU(x), followed by a row sum, reciprocal(sum + 1), Mul and LRS.
  - **`layernorm()` returns x unchanged.**
  - Configuration: sequence length 128, f = 16, 64-bit ring, 12 layers, 12 heads, hidden size 768, intermediate size 3072.

  [benchmarks/bert.cpp](https://github.com/kanav99/shark/blob/main/benchmarks/bert.cpp)

### Inferences
- In this codebase, "interactive FSS" means: evaluate an authenticated DCF, open a few MAC'd masked bits, then use those public bits to index a small dealer-generated table of authenticated arithmetic shares. That costs one extra round, but it avoids the DCF payload blow-up of semi-honest SIGMA/Orca-style fused gates and the need for authenticated multiplications. PriX already opens masked values per FSS gate, so porting it is mainly three pieces of work: a (value, tag) payload on DCF/DPF, SPDZ2k Z_2^128 openings, and a deferred batched MAC check.
- Code-derived improvement opportunities:
  - Shares are unpacked u128 values, not PRG-compressed; one party's shares and tags could come from a seed.
  - Bits travel as 1 byte each.
  - Bits and tags are sent as full u64/u128 values.
  - The DCF is the classic 2-element-per-level construction. LightShark's authenticated Grotto-style DCF claims a 66.7% communication cut.
  - The 8-entry ReluARS table costs 256 bytes per element.
- Because the BERT benchmark drops LayerNorm and uses Quad-GeLU and ReLU-softmax, SHARK's "first actively secure transformer" figure is not comparable to SIGMA-style exact GeLU/softmax/LayerNorm pipelines. Note this explicitly in any PriX comparison.

### Gaps
- I have no paper-stated asymptotic key sizes, round counts or per-element communication tables, such as a microbenchmark table for ReLU/ReluARS/spline. The byte counts above come from the code.
- I could not confirm how the paper's IFSS formalism differs from the "open-then-LUT" pattern in the code, or whether the paper has a dedicated 1-round authenticated comparison.

## Concrete numbers: overhead, end-to-end results, hardware, network

### Takeaway
The headline claims are up to 2300× faster and 320× less communication than Escudero et al. (CRYPTO'20) on CNN benchmarks, 4× to more than 200× faster microbenchmarks, and BERT-base (MPCFormer variant) at under 3× overhead versus state-of-the-art semi-honest solutions. I could not get the exact per-table numbers. The implementation is CPU-only, with 4 OpenMP threads per party in the scripts. There are no GPU results, and no GPT-2 or Llama results.

### Cited Findings
- "Up to 2300× faster than prior state of the art" — [ePrint abstract](https://eprint.iacr.org/2025/716)
- Up to 2300× faster runtime and 320× less communication than Escudero et al. [29] across ML benchmarks. Microbenchmarks show 4× to more than 200× speedups depending on function and LAN/WAN. BERT-base inference has less than 3× overhead versus state-of-the-art semi-honest solutions — [Lacuna summary](https://lacuna.tiptreesystems.com/work/shark-actively-secure-inference-using-function-secret-sharing/wrk_e6b8bbd1edc6f6afeb6cc6672e4178fd)
- Evaluated models:
  - D4: DeepSecure benchmark 4, a fully connected network.
  - M1: a 2-layer CNN on MNIST.
  - M2: a 7-layer CNN on CIFAR-10.
  - HiNet: a 3-layer CNN on CIFAR-10.
  - AlexNet: 8 layers, ImageNet.
  - VGG16: ImageNet.
  - BERT-base from MPCFormer.

  Both LAN and WAN settings are used — [Lacuna summary](https://lacuna.tiptreesystems.com/work/shark-actively-secure-inference-using-function-secret-sharing/wrk_e6b8bbd1edc6f6afeb6cc6672e4178fd)
- The repo's benchmark binaries are deepsecure1–4, simc1/2 (SiMC), mnist-A, hinet, alexnet, alexnet-localtrunc, vgg16 and bert. The README says the scripts "reproduce ... Table 2 and 3" and run each party with 4 threads (`OMP_NUM_THREADS=4`) — [README](https://github.com/kanav99/shark), [CMakeLists.txt](https://github.com/kanav99/shark/blob/main/CMakeLists.txt)
- A third-party *model* (not a measurement) of a "Shark-like" dealer-based malicious FSS estimates the following for one BERT-base query:
  - 37.6 GB of offline material, 2.2× their semi-honest DFA figure of 17.1 GB.
  - 43.9 s LAN latency, of which 37.6 s is key distribution.
  - 22.4 s without the authenticated-key blow-up.

  These are the authors' performance-model estimates — [Xue et al., arXiv 2610.04818](https://arxiv.org/html/2610.04818v1)
- LightShark reports that it is 1.49×–2.69× faster than SHARK and cuts communication by 66.7% on BERT-base. Another search summary gives 1.69× LAN and 1.49× WAN — [LightShark ePrint 2026/1487](https://eprint.iacr.org/2026/1487)

### Inferences
- The "<3× vs semi-honest" claim is presumably against SIGMA or Orca on CPU, or a CPU FSS baseline. I could not confirm the baseline or the hardware.
- Because the BERT pipeline skips LayerNorm, end-to-end BERT figures understate the cost of a faithful transformer.

### Gaps
- Exact Table 2/3 entries (runtime, communication, key size per model, LAN/WAN), machine specs and network parameters: not obtained. The PDF was blocked (403).
- I could not establish whether SHARK compares against MP-SPDZ (the `mpspdz_32bit_compaison` flag hints at it), Orca, SIGMA or Rabbit, or what the alexnet-localtrunc variant's numbers are.

## Implementation: code, language, size, framework

### Takeaway
The code is public under the MIT license at github.com/kanav99/shark. It is standalone C++20 (CMake, Eigen3, OpenMP, and Kanav's `simdcrypt` AES-NI library) and is **not** built on EzPC or GPU-MPC. It is about 7.9k LOC including tests and benchmarks, with about 2.4k LOC of protocols, CPU-only. It is a single squashed commit, and some tests are known to fail.

### Cited Findings
- The README requires C++20, CMake ≥ 3.16, Eigen3 and optional OpenMP, and supports a single-machine (local) setup or a two-machine setup. Key generation runs as `./build/benchmark-model 2` and writes key files for both parties; the parties then run with `0 <ip>` and `1 <ip>` on ports 42000–42100 — [README](https://github.com/kanav99/shark)
- (code) The history is 1 commit (023e889, 2025-11-27). The license is "MIT License, Copyright (c) 2025 Kanav Gupta". Line counts:
  - Total for src/include/benchmarks/microbenchmarks/tests: 7,859 lines of C++.
  - `src/protocols/*.cpp`: 2,357 lines.
  - Crypto: dcfbit, dcfring and dpfring.

  `simdcrypt` is fetched from github.com/kanav99/simdcrypt at `main`, which is unpinned — [repo](https://github.com/kanav99/shark), [CMakeLists.txt](https://github.com/kanav99/shark/blob/main/CMakeLists.txt)
- (code) The `conv` and `reciprocal` multi-party tests are commented out as "failing", and `tests/failing/` holds conv.cpp and reciprocal.cpp — [CMakeLists.txt](https://github.com/kanav99/shark/blob/main/CMakeLists.txt)
- (code) The dealer streams keys element by element through per-party files (`Peer(filename[i])`, `Dealer(filename[party], oneShot)`), with no packing or seed compression ("TODO: packing, PRG optimization"; "TODO: batch check like ring shares" for bits) — [common.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/common.cpp), [init.cpp](https://github.com/kanav99/shark/blob/main/src/protocols/init.cpp)

### Inferences
- The code is small and clean enough to port protocol by protocol. The authenticated DCF is about 300 lines.
- For PriX, the main effort is in five places:
  1. A doubled-width Z_2^128 ring type, or a separate 64-bit tag lane with s = 64. JAX x64 has no native u128, so an emulated two-limb representation is needed.
  2. (value, tag) payloads in the DCF/DPF kernels.
  3. A deferred MAC-check buffer with coin-tossing.
  4. Authenticated boolean shares.
  5. Dealer bundles that roughly double in size.
- I found no statement in the paper about which engineering parts were hardest (PDF not read).

### Gaps
- I could not read the paper's own implementation section, so the "hardest engineering parts" question is unanswered.

## Limitations, errata, critiques, follow-ups (2025–2026)

### Takeaway
Limitations:
- A fully trusted dealer that knows the MAC keys.
- Large authenticated offline material: a third-party model estimates about 2.2× semi-honest FSS.
- No faithful LayerNorm or GeLU in BERT.
- CPU-only.
- Code-level PRNG and commitment weaknesses that make the shipped MAC check predictable.

The main follow-up is LightShark (CCS 2026), an authenticated Grotto-style DCF that is 1.49–2.69× faster and uses 66.7% less communication on BERT-base. Other works build on or compare against SHARK's dealer model.

### Cited Findings
- **LightShark** (Zeng, Feng, He, Luo; Wuhan University; ePrint 2026/1487, received 2026-07-21; "Major revision, ACM CCS 2026"). It presents the first actively secure Grotto-style DCF, built on a correlated GGM tree, that keeps Grotto's smaller keys. It supports ReLU, spline and truncation, evaluates VGG-16, GPT and BERT, and reports 1.49×–2.69× speedup and 66.7% less communication than SHARK on BERT-base — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)
- **VIGOR-DFA** (Xue et al., NUDT; arXiv 2610.04818, 2026-10-03, "Trusted Hardware Acceleration for Malicious-Secure Function Secret Sharing"). It argues that shipping, storing and rereading SHARK-style authenticated material from an external dealer dominates latency. It generates the authenticated correlations inside a trusted module instead. It claims 21.8–563 GB of per-query offline material removed and 10.1–14.0× lower LAN latency, but against a *modeled* SHARK-family baseline — [arXiv 2610.04818](https://arxiv.org/html/2610.04818v1)
- Other citing works (Semantic Scholar, 12 citations):
  - ObliviGate (IEEE TSC 2026, malicious-secure inference).
  - CAVERN (IEEE S&P 2026, honest-majority malicious (2+1)-PC over Z_2^n via DPF).
  - "Trusted Hardware Acceleration for FSS" (arXiv 2608.16223).
  - "Distributed Point Functions and Function Secret Sharing" survey (Proc. IEEE 2026).
  - FuseFSS (arXiv 2606.09551).
  - SoK: Connecting the Dots in PPML (ePrint 2025).
  - Silenzio (arXiv 2504.17785).

  [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/SP61157.2025.00175/citations?fields=title,year,venue,externalIds&limit=100)
- FuseFSS mentions SHARK only in related work ("studies actively secure inference using FSS") and is itself semi-honest — [FuseFSS arXiv 2606.09551](https://arxiv.org/html/2606.09551)
- SHARK's reciprocal is a deliberate approximation, and the earlier theoretical framework for actively secure FSS ([6]) "did not cover arbitrary FSS protocols and required larger input sizes", which SHARK claims to fix — [Lacuna summary](https://lacuna.tiptreesystems.com/work/shark-actively-secure-inference-using-function-secret-sharing/wrk_e6b8bbd1edc6f6afeb6cc6672e4178fd)

### Inferences
- I found no published attack on SHARK's protocols and no erratum. The issues I identified are implementation-level (see the threat-model section): a deterministic `::rand()` seed, a fixed dealer seed, a commitment check using one's own nonce, and a final-output-only MAC check. They are not protocol breaks, but anyone reusing the code must fix them.
- Opportunities for an improved implementation:
  - An authenticated half-key DCF (the LightShark approach).
  - Seed-compressed shares and tags.
  - Bit packing.
  - GPU kernels (SHARK is CPU-only).
  - Faithful LayerNorm, GeLU and softmax under active security.
  - Removing or splitting the trusted dealer, for example by generating the material inside TEEs (VIGOR) or with distributed key generation.

### Gaps
- I did not search Google Scholar directly. Semantic Scholar listed 12 citations, and I did not read each one for critiques.
- I could not find any author-acknowledged limitations section text, because the PDF was unavailable.

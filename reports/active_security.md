# Actively Secure 2PC Transformer Inference: SHARK/LightShark Analysis, Architecture, and Roadmap

This report consolidates PriX's evaluation of **SHARK** (Gupta, Chandran, Gupta, Katz, Sharma; IEEE S&P 2025, [ePrint 2025/716](https://eprint.iacr.org/2025/716)) and **LightShark** (Zeng, Feng, He, Luo; CCS 2026 major revision, [ePrint 2026/1487](https://eprint.iacr.org/2026/1487)) with the architecture, quantitative cost profiles, and module-by-module implementation roadmap for adding **active (malicious-with-abort) two-party computation (2PC) security** to PriX in the non-colluding dealer preprocessing model (`TTP` in [`prix/provider/ttp.py`](../prix/provider/ttp.py) and offline bundles in [`prix/dealer.py`](../prix/dealer.py)).

It integrates primary-source findings from auditing upstream C++ repositories, incorporates **Li et al. (USENIX Security 2023, Theorem 5.2.1)** showing why probabilistic truncation (`EGK TruncPr`) fails simulation security, and specifies **five PriX-specific algorithmic and systems improvements** for exact, leak-free malicious 2PC Transformer inference on real pretrained checkpoints.

**Supporting notes:**
- [`active_security/shark_lightshark_audit.md`](active_security/shark_lightshark_audit.md) — Primary-source Shark & LightShark paper/code audit, bibliographic details, C++ security bugs, and exploit verification script.
- [`active_security/prix_protocols_and_algebra.md`](active_security/prix_protocols_and_algebra.md) — Exact $\mathbb{Z}_{2^{128}}$ $\text{SPDZ}_{2^k}$ & packed FKOS algebra, Li et al. `TruncPr` proof & distinguisher, `GapDCFRing` / `LightGapTrunc`, Active Wave, Active FuseFSS, asymmetric `64×128` GEMMs, and runnable reference simulator.
- [`active_security/malicious_fss_landscape.md`](active_security/malicious_fss_landscape.md) — Literature comparison across Shark, LightShark, verifiable DPF/sketching (Poplar, Pika, VeriFSS), 3PC honest-majority (Mosformer, Privformer), and dealer-free 2PC (SMASH, MD-ML).
- [`active_security/prix_codebase_readiness.md`](active_security/prix_codebase_readiness.md) — Codebase survey of PriX's semi-honest invariants, provider/record-replay touchpoints, 64-bit `DATATYPE` constraints, and git-history calibration.

---

## 1. Executive Summary & Scope Reconciliation

PriX today is **semi-honest, dishonest-majority 2PC with a semi-honest, non-colluding dealer** ([`docs/security.md`](../docs/security.md), [`AGENTS.md`](../AGENTS.md)). Its existing debug/audit helpers (`malicious_audit`, `active_security`, and experimental `RSS3Share` in [`prix/security.py`](../prix/security.py)) do not provide malicious security: `malicious_audit` hashes `all_reduce` openings without commitments (a cheating 2PC party knows what the honest party opened and can forge a matching digest), and `active_security` runs a Beaver sacrifice check whose challenge is opened in the clear without authenticating shares. Any claim that current semi-honest PriX numbers beat SHARK would compare different threat models and would be false.

SHARK establishes the threat model PriX must target: **malicious security with abort against one corrupted online computing party, given an honest, non-colluding preprocessing dealer** ($\mathcal{F}_{\text{dealer}}$). Because the dealer knows both global MAC keys and all input masks without key verification, dealer collusion with an online party breaks security—matching PriX's `TTP` / offline-dealer trust base with a stronger online adversary. Rather than masking $(n+s)$-bit authenticated shares and running FSS twice over $(n+s)$-bit domains as in Boyle et al. (EUROCRYPT 2021), SHARK holds **$n$-bit masked wire values $\hat{x} = x + r_{\text{in}} \bmod 2^n$**, widens FSS payloads to output authenticated shares in $\mathbb{Z}_{2^{n+s}}$ ($n = s = 64$, i.e. $\mathbb{Z}_{2^{128}}$) via $\text{SPDZ}_{2^k}$ and Boolean tags over $\mathbb{F}_2^{64}$ via FKOS, and defers all tag checks to a single commit-and-open batch check immediately before output revelation. LightShark further eliminates per-level payload correction words in bit comparisons via an authenticated Half-Tree Grotto correlated GGM tree.

Crucially, per **Li et al. (USENIX Security 2023, Theorem 5.2.1)**, probabilistic truncation (`[EGK+20] TruncPr`) fails simulation-based privacy because the low-bit mask is dual-purposed for input masking and the probabilistic rounding carry (and under $\text{SPDZ}_{2^k}$, opening the full 128-bit masked value exposes the low bits directly). Active PriX unconditionally rejects `egk` in active modes, standardizing on exact 0-ulp gap truncation: **1-round `GapDCFRing` (`active_sigma_ars`)** or **2-round `LightGapTrunc` (`light_ars`)**.

### 1.1 Reconciling Initial vs. Refined Effort Estimates

An initial codebase readiness survey ([`active_security/prix_codebase_readiness.md`](active_security/prix_codebase_readiness.md)) estimated **~18–34 person-weeks solo (~8–16 person-weeks AI-assisted)** under the conservative assumption of a cross-cutting rewrite of every `DATATYPE = jnp.int64` path, symmetric 4-way `128×128` matmuls, and bespoke authenticated circuits for all five FSS gate families plus a legacy SHARK artifact adapter.

Subsequent algebraic and kernel design ([`active_security/prix_protocols_and_algebra.md`](active_security/prix_protocols_and_algebra.md)) compressed the engineering footprint substantially to **~4,150–4,450 LoC + ~1,200 LoC tests (~4–5.5 weeks solo / 6–10 AI-assisted days of implementation, plus dedicated cryptographic security review)** via three structural simplifications:
1. **Localized `_auth` sidecar (`(share_hi, mac_lo, mac_hi)` `uint64` arrays)** attached to `Array` rather than rewriting PriX's 64-bit `DATATYPE` core, failing closed (`SecurityError`) if `_auth is None` when active security is enabled.
2. **Authenticated masked static weights with asymmetric `64×128` GEMMs**: online `Linear(X, W)` opens only 64-bit $\epsilon = (X - A) \bmod 2^{64}$ and executes two `64×128` GEMMs ($\epsilon \cdot [W]$ and $\epsilon \cdot [m_W]$) instead of four `128×128` matmuls.
3. **Half-Tree `CCRH` reuse in [`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c)** across `LightDCFBit`, `LightGapTrunc`, and 2-round separated `Active Wave`, avoiding per-level MAC correction words.

Security review against the UC simulation proofs—specifically verifying that *every* opening channel (`all_reduce`, `reveal_packed_bits`, direct `send`/`recv`, output reveal) feeds `BatchMACVerifier` before any output share leaves a party—remains the step that compresses least and warrants an explicit 1–2 week audit buffer beyond coding time.

### 1.2 Phased Effort Breakdown

Calibrated against PriX git velocity (e.g., `FuseFSS` in `dc896fe` added `+866/-6` LoC across 14 files; `default`/`fss` optimizations in `346d36a` added coalesced gates, per-window `inv_sqrt`, and `fss_spline`):

| Phase | Scope & PriX Touchpoints | Code Footprint | Solo Engineer | AI-Assisted |
|---|---|---|---|---|
| **Phase 1: Active Ring & Boolean Core** | New `prix/auth.py` (`(lo, hi)` `uint64` $\text{SPDZ}_{2^k}$ + packed FKOS $\mathbb{F}_2^{64}$ shares); `BatchMACVerifier` in [`prix/security.py`](../prix/security.py) (Blake2b-256 commit-and-open + $\mathbb{F}_{2^{64}}$ `clmul` + verify-before-output in [`Array.reconstruct`](../prix/array.py)); `_auth` propagation across [`prix/tensor_ops.py`](../prix/tensor_ops.py); asymmetric `64×128` limb GEMMs in [`prix/provider/ring.py`](../prix/provider/ring.py); authenticated input masks + static weights; reject `egk` truncation in active mode in [`prix/protocols.py`](../prix/protocols.py); [`tfp.py`](../prix/provider/tfp.py), [`ttp.py`](../prix/provider/ttp.py), [`dealer.py`](../prix/dealer.py), [`preprocessing.py`](../prix/preprocessing.py) | ~1,600 LoC + 400 LoC tests | **6 – 8 days** (~1.5 wks) | **1.5 – 2.5 days** |
| **Phase 2: Exact Active Truncation & LightShark** | AES-NI/VAES/NEON `CCRH` & `clmul64` in [`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c) + XLA ChaCha12 `CCRH` in [`prix/fss/primitives.py`](../prix/fss/primitives.py); `prix/fss/active_lightshark.py` (`LightDCFBit`, `LightDPFRing`, `LightGapTrunc` / `light_ars` 2-round exact truncation, `GapDCFRing` / `active_sigma_ars` 1-round exact truncation, `LightLRS`, `LightReLU`, `LightSpline`); `prix/config/lightshark.yaml` (+ optional ~300 LoC `prix/fss/active_shark.py` & `prix/config/shark.yaml`) | ~1,250 LoC (+300 Shark) + 500 LoC tests | **7 – 9 days** (~1.5–2 wks) | **2 – 3 days** |
| **Phase 3: PriX Improvements (Active Wave, Active FuseFSS, Real LLMs)** | `prix/fss/active_wave.py` (2-round separated Half-Tree Active Wave + [`_bior_final_shift`](../prix/fss/wave.py) deferred shift); authenticated vector-DCF in [`prix/fss/spline.py`](../prix/fss/spline.py) (`Active FuseFSS` with 1-round exact `GapDCFRing` in Round 2); multi-query `fss_bits=48` `LightDCFBit` counterparts of [`fss_msb_eval_3way_jit`](../prix/fss/comparisons.py) & [`fss_msb_eval_multi_jit`](../prix/fss/comparisons.py) for real `LayerNorm`, `RMSNorm`, `Softmax`, `GeLU`, `SiLU` on unmodified HF checkpoints | ~1,000 LoC + 300 LoC tests | **5 – 7 days** (~1–1.5 wks) | **1.5 – 2.5 days** |
| **Phase 4: Security Audit, Docs & Benchmarks** | Selective-failure & bit-flip tamper suite across every gate (`tests/test_active_security.py`); `TTP`/`TFP` online byte & round parity tests; [`PrixConfig._PRESET_FILES`](../prix/config/config.py); [`_METHOD_KEYS`](../tests/test_numerics.py); [`tests/run_tiers.py`](../tests/run_tiers.py); document Li et al. `TruncPr` nuance in [`docs/security.md`](../docs/security.md); [`security_profile()`](../prix/__init__.py); CPU/GPU benchmark drivers + dedicated proof/channel-coverage security review | ~300 LoC + docs/drivers | **3 – 5 days** coding + **1 – 2 wks** audit | **1 – 2 days** coding + **1 wk** audit |
| **Total (LightShark + PriX Improvements)** | End-to-end malicious-with-abort 2PC Transformer inference on CPU, GPU, and TPU | **~4,150–4,450 LoC + ~1,200 LoC tests** | **4 – 5.5 weeks** (+ audit buffer) | **6 – 10 days** (+ audit buffer) |
| **Optional Phase 5: $N$-Party Active `onehot` + Mask Chaining** | Dishonest-majority $N \ge 3$ active 2-round [`onehot_cmp.py`](../prix/onehot_cmp.py) comparisons/LUTs + DAG mask-chaining (`Trunc` $\to$ `LUT` saving 1 round) | +500 LoC | **+5 days** (+1 wk) | **+1.5 – 2 days** |

*Scoping notes*:
- **Minimum Viable Scope**: Skipping the legacy `shark` baseline preset (-300 LoC) while shipping `lightshark`, `active_fss`, and `active_fusefss` saves ~1.5–2 solo days (~0.5 AI-assisted day).
- **Semi-honest-only features**: Fission, hybrid HE (`mpc.he_linear`), unauthenticated fused `*_and_pre` kernels, and 0-round `PRZS` input sharing must be explicitly rejected under active modes.

---

## 2. SHARK, LightShark, and Active PriX Cost Structure

### 2.1 SHARK Paper Table 1 vs. Boyle et al. (EUROCRYPT 2021)

SHARK Table 1 ($n = s = 64, \kappa = 40, \lambda = 126$) demonstrates up to **70× less preprocessing and 58× fewer AES calls** than Boyle et al. [6] at a cost of at most one extra round:

| Gate | SHARK AES / Online Comm / Prep / Rounds | Boyle et al. [6] AES / Online Comm / Prep / Rounds |
|---|---|---|
| **ReLU** | 126 / 129 b / 11,879 b (~1.48 KB) / 2 | 1,536 / 128 b / 83,838 b / 1 |
| **ARS ($f = 16$)** | 160 / 130 b / 14,960 b (~1.87 KB) / 2 | 512 / 128 b / 49,790 b / 1 |
| **ReluARS** | 288 / 131 b / 16,537 b (~2.07 KB) / 2 | 2,048 / 256 b / 133,628 b / 2 |
| **Spline ($m = 19$, deg 2)** | 4,864 / 512 b / 27,262 b (~3.41 KB) / 2 | 282,112 / 128 b / 1,928,318 b / 1 |

**Key discrepancies between SHARK's paper, C++ code, and LightShark's rerun:**
1. **Boolean MAC width ($\kappa = 40$ vs. `u64`)**: Paper Table 1 sets $\Delta_B \in \{0,1\}^{40}$, whereas `kanav99/shark` uses a 64-bit `u64` tag and sends each opened bit unpacked (`1 B/bit` + `8 B` tag storage instead of packed `0.125 B/bit`). Consequently, code-serialized keys are larger than Table 1: ~1.74 KB vs. 1.48 KB for ReLU, and ~2.37 KB vs. 2.07 KB for ReluARS.
2. **BERT-base online traffic (2.7 GB vs. 1.43 GB)**: SHARK reports **41 s LAN and 2.7 GB** on MPCFormer BERT-base (128 tokens, 4 OpenMP threads on AMD EPYC 7742). LightShark's rerun of SHARK's binary reports **50.58 s LAN, 160.7 s WAN, 1.43 GB online, and 50.5 GB offline** (477.3 s dealer time), suggesting SHARK's 2.7 GB likely sums bidirectional socket counters (~$2 \times 1.38\text{--}1.43$ GB).
3. **Where LightShark wins (offline preprocessing, not online bytes)**: LightShark reaches BERT-base in **18.8 s LAN / 107.9 s WAN with 1.38 GB online and 15.88 GB offline** (75.1 s dealer time), cutting key sizes by up to **66.15%** and BERT offline material by **68.6%** while leaving online communication nearly unchanged (1.38 GB vs. 1.43 GB; identical on CNNs). By comparison, passive GPU SIGMA runs BERT-base in **3.08 s LAN, 0.99 GB online, and 12.83 GB offline**—confirming that **offline key size and CPU-only execution, rather than online bytes (~1.4× passive), dominate current active FSS overhead**.

### 2.2 Verified Per-Element Protocol Cost Comparison ($f=16$, $\sigma=64$-Bit MAC)

Comparing current semi-honest PriX `fss` (post-`346d36a`), Shark C++, LightShark C++, and proposed Active PriX (`active_fss` / `active_fusefss`):

| Operation | Semi-Honest PriX `fss` | **Shark** (S&P ’25, code) | **LightShark** (ePrint ’26) | **Active PriX (`active_fss` / `active_fusefss`)** |
|---|---|---|---|---|
| **DReLU (`x < 0`)** | 2 rds, 8.13 B<br>Key: 672 B (`fss_bits=48`) | 2 rds, 16.13 B\*<br>Key: 1,609 B (126 AES) | 2 rds, 16.13 B\*<br>Key: 1,033 B\*\* (63 AES) | **2 rds, 16.13 B** (`fss_bits=48`)<br>**Key: 776 B unseeded / 772 B seeded (47 AES)** |
| **Product Truncation (`>> f`)** | 1 rd, 8 B (`egk`)<br>Key: 24 B (0 AES) | 2–3 rds, 32.25 B\*<br>Key: 2,196 B (160 AES) | 2 rds\*\*\*, 16.13 B\*<br>Key: 376–408 B\*\* (16 AES) | **1 rd, 16 B (`active_sigma_ars` / `GapDCFRing`: 912 B unseeded / 864 B seeded, 32–48 AES, 0-ulp exact)**<br>*or* **2 rds, 16.13 B (`light_ars` / `LightGapTrunc`: 408 B unseeded / 344 B seeded, 16 AES, 0-ulp exact)**<br>*(Note: `egk` rejected in active security per Li et al. USENIX ’23)* |
| **Spline / LUT (`exp` on $[-8,0]$, $J=6, j=13$)** | 2 rds, 40 B (def. shift)<br>Key: ~700 B | 4–5 rds, 96.25 B<br>Key: 3,684 B (1,696 AES) | 3–4 rds, ~34–82 B\*<br>Key: 1,762–3,202 B (400 AES) | **2 rds, 64.13 B (Active Wave + def. shift)**<br>**Key: 664 B unseeded / 516 B seeded (204–268 AES)** |
| **Tail-Safe `GeLU` / `SiLU`** | 3 rds, 56.25 B (shared mask)<br>Key: ~1.49 KB | *(Quadratic poly in `bert.cpp`)* | *(Quadratic poly in `light_bert.cpp`)* | **Active Wave**: **3 rds, 96.4 B** *(shared mask; 112.4 B unshared)*, **Key: ~1.41–1.69 KB (~249–281 AES)**<br>**Active FuseFSS**: **2 rds, 32 B**, **Key: ~51.5 KB (~40.7 KB Half-Tree, ~2,624–2,640 AES, exact 0-ulp)** |
| **`Linear(X, W)` ($M \times K \times N$)** | 1 rd, $8 MK$ B<br>1 `64×64` GEMM (10 limbs) | 1 rd, $16 MN$ B<br>4 `128×128` scalar CPU | 1 rd, $16 MN$ B<br>4 `128×128` scalar CPU | **1 rd, $16 MK$ B (0 B for $W$/$Z$)**<br>**2 `64×128` online GEMMs (52 FP64 limbs) on GPU/TPU/CPU** |
| **Real `LayerNorm` / `RMSNorm`** | Yes (9 rds, 12-bit 4-win `inv_sqrt`) | **Omitted (`return x;`)** | **Omitted (`return x;`)** | **Yes (~9–11 rds, 4-window saturating `inv_sqrt`)** |

*\*Assuming PriX’s 64:1 bit-packing (`0.125 B/bit`); upstream Shark/LightShark C++ transmit unpacked `u8` (`1 B/bit`).*  
*\*\*Clean Half-Tree key size (`16*(n+1)` B); upstream `lightdcf.cpp` transmits an unread `bin + 2` block (+16 B).*  
*\*\*\*2 rounds in PriX’s additive-share model (`1 + 2 = 3` rounds for `Linear + LightGapTrunc`, matching LightShark’s `1` round in `matmul` + `2` rounds in `light_gap_trunc`).*

---

## 3. Upstream Shark & LightShark C++ Audit & Benchmark Caveats

A line-by-line audit of `kanav99/shark` and `Crypto-Lab-WHU/LightShark-Opensource` ([`active_security/shark_lightshark_audit.md`](active_security/shark_lightshark_audit.md)) surfaced four severe implementation vulnerabilities and critical benchmark omissions that PriX must avoid:

1. **Bug 1 — Full Global MAC Key Recovery from ~2 `daBit` Shares (`common.cpp`, `init.cpp`, `light_gap_trunc.cpp`)**:
   In both repositories, `randomize(span<u128>)` populates only the lower 64 bits (`x = (u128)prng.get<u64>()`, leaving `high64 == 0` on `share_0` and `share_0_tag`), while `init.cpp` samples `ring_key_0` and `ring_key_1` as 64-bit integers. When the dealer deals a `daBit` arithmetic share $x \in \{0,1\}$, Client (`party == 1`) algebraically recovers $\text{ring\_key} \bmod 2^{64}$ whenever $\text{high64}(\text{share\_1}) + 1$ is odd, uniquely recovering the entire global MAC key from ~2 `daBit` shares.
2. **Bug 2 — Predictable PRGs & Zero-Entropy `batch_check` Coin Toss (`init.cpp`, `common.cpp`)**:
   Shark seeds the dealer PRG with constant `0xdeadbeef`, and both repos seed evaluator `prngGlobal` with unseeded C `::rand()`. Worse, `commit_and_exchange` never sends the commitment nonce `r` and verifies the peer's commitment against its *own* nonce—passing only because `r_prng == peer_r_prng`, which forces `prng_seed = r_prng ^ peer_r_prng = ZeroBlock` (`0`) on every run and makes all MAC-check linear-combination weights deterministic.
3. **Bug 3 — Boolean MAC Soundness & Missing `clmul` (`dcfbit.cpp`, `lightdcf.cpp`, `common.cpp`)**:
   Shark truncates Boolean MAC tags to 40 bits while XORing with 64-bit keys, and both repos accumulate Boolean `batch_check` linear combinations using 64-bit integer addition instead of carry-less multiplication (`clmul`) in $\mathbb{F}_{2^{64}}$, breaking algebraic binding.
4. **Bug 4 — Unread Dead Block & Failing Ops (`lightdcf.cpp`, `CMakeLists.txt`)**:
   `LightDCFBitKey` serializes `bin + 2` 128-bit blocks where `k[bin + 1]` is never read (+16 B/key waste); in Shark, multi-party `conv` and `reciprocal` tests are disabled under `tests/failing/`.
5. **Simplified MPCFormer Benchmark (`benchmarks/bert.cpp`, `light_bert.cpp`)**:
   Both repos benchmark an MPCFormer-style substitute rather than standard BERT: `GeLU` is replaced by $0.125 x^2 + 0.25 x + 0.5$, `Softmax` replaces $\exp$ with $\text{ReLU}(x) / \sum \text{ReLU}(x)$, and **`layernorm()` is literally `return x;`** (omitting LayerNorm entirely). Reproducing SHARK's MPCFormer BERT under real dealers provides a clean like-for-like systems baseline, while faithful `GeLU`/`Softmax`/`LayerNorm` is an accuracy upgrade rather than a raw latency shortcut.

---

## 4. Five PriX-Specific Active-Security Improvements

Mathematical derivations and verification scripts are given in [`active_security/prix_protocols_and_algebra.md`](active_security/prix_protocols_and_algebra.md):

1. **Active Wave (2-Round Malicious Degree-1 Splines + Zero-Round Deferred Shift)**:
   Decomposes Wave's LUT at $(J, j)$ into a $J$-level `LightDPFRingKey` ($16(J+1)+32$ B) and a $j$-level Half-Tree `LightDCFBitKey` ($16(j+1)$ B) with folded branch correlations $(K_0, K_1)$, evaluating Chebyshev minimax degree-1 splines in **2 rounds**, **64.13 B/elem** online, and **516–664 B** key size on `exp` ($J=6, j=13$). Combining with [`_bior_final_shift`](../prix/fss/wave.py) emits $[y]$ at precision $f + s$ ($s = 12$) so downstream product truncation absorbs $\gg s$ at **zero extra rounds**.
2. **Active FuseFSS (2-Round Authenticated Vector-DCF + 1-Round Exact `GapDCFRing`)**:
   *Reconciling semi-honest vs. active FuseFSS key sizes*: An early `fusefss` prototype (`dc896fe`) used 18.5 KB keys per element before domain narrowing (`e548426`, `346d36a`). Current semi-honest `fusefss` ([`prix/config/fusefss.yaml`](../prix/config/fusefss.yaml)) uses **1,064 B** keys (2-round, 16 B online) on `GeLU`/`SiLU` and **1,408 B** on `exp`—and **600 B** / **800 B** (1-round, 8 B online) with deferred shift in [`prix/config/fss_spline.yaml`](../prix/config/fss_spline.yaml). Extending `vdcf_gen_jit` to 128-bit `(val, tag)` payloads ($\mathbb{Z}_{2^{128}}^{2p}$) plus 1-round `GapDCFRing` in Round 2 achieves **2 rounds, 32 B/elem online** with 0-ulp exactness, at **~51.5 KB key/elem (~40.7 KB with Half-Tree)** ($m=18, p=3, \text{nbits}=24$)—trading larger offline keys for minimal WAN rounds.
3. **Exact Active Gap Truncation (`light_ars` & `active_sigma_ars`) — Avoiding Li et al. (USENIX ’23) `TruncPr` Leakage**:
   Rejects `egk` under active security and provides two exact $\lfloor x / 2^f \rfloor$ protocols on $|x| < 2^{62}$ that mask arbitrary upper-64-bit $\text{SPDZ}_{2^k}$ carry garbage with a 128-bit mask $R \in_R \mathbb{Z}_{2^{128}}$:
   - **`light_ars` (`LightGapTrunc`)**: 2 rounds, 16.125 B online, 344–408 B key, 16 AES calls (offline-bandwidth optimal).
   - **`active_sigma_ars` (`GapDCFRing`)**: 1 round, 16 B online, 864–912 B key, 32–48 AES calls (WAN-latency optimal).
4. **Authenticated Masked Static Weights + GPU/TPU Asymmetric `64×128` Limb GEMMs**:
   Authenticates $\Delta_W = (W - B) \bmod 2^{64}$ once at model load time via two client preprocessing GEMMs so the dealer never sees $W$. Online `Linear(X, W)` opens only 64-bit $\epsilon = (X - A) \bmod 2^{64}$ (**$16 MK$ B, 0 B for $W$ or $Z$**) and runs **2 asymmetric `64×128` GEMMs** (52 FP64 limb products sharing $\epsilon$'s 4 16-bit limbs, or INT8 radix-256 digits) on GPU Tensor Cores, TPU MXUs, or CPU (~2.5× fewer limb products than four `128×128` GEMMs).
5. **Compact `fss_bits=48` Domains & Real Pretrained LLM Checkpoints**:
   Multi-query 48-bit Half-Tree `LightDCFBit` keys shrink comparison keys by ~25% vs. $n=64$ (`772–776 B` vs. `1,033 B`) and drive PriX's shared-mask tail-safe `GeLU`/`SiLU` and 12-bit 4-window per-window `inv_sqrt` (`LayerNorm`/`RMSNorm`), running unmodified HuggingFace checkpoints without MPCFormer distillation.

---

## 5. Module-by-Module Implementation Blueprint

### Phase 1: Active Ring, Boolean Core & Linear Protocols
- [ ] **`prix/auth.py`**:
  - Implement `@jax.jit` $\mathbb{Z}_{2^{128}}$ arithmetic on `(lo, hi)` `uint64` pairs: `u128_add`, `u128_sub`, `u128_neg`, `u128_mul_u64`, `u128_mul_u128`.
  - Implement FKOS Boolean operations on `(bit, tag_u64)` pairs: XOR, NOT, public scalar multiplication.
- [ ] **[`prix/security.py`](../prix/security.py)**:
  - Implement `BatchMACVerifier`:
    - Record arithmetic residuals $z_i = \tilde{x}\alpha_p - [m_x]_p \pmod{2^{128}}$ and Boolean residuals $z_{\text{bit},i} = \tau_p \oplus (\hat{b}\cdot\Delta_{\text{bit},p})$.
    - Implement `verify()`: Blake2b-256 commit-and-open 128-bit OS-CSPRNG nonce $\to$ expand challenge stream via `cfg.mpc.prng` $\to$ accumulate $\sum \chi_i z_i \pmod{2^{128}}$ and $\bigoplus \psi_i \otimes_{\mathbb{F}_{2^{64}}} z_{\text{bit},i}$ (`clmul`) $\to$ Blake2b-256 commit-and-open check digests $\to$ raise `SecurityError` on mismatch.
- [ ] **[`prix/array.py`](../prix/array.py) & [`prix/tensor_ops.py`](../prix/tensor_ops.py)**:
  - Attach `_auth = (share_hi, mac_lo, mac_hi)` to `Array` and propagate across `TensorOpsMixin`, failing closed (`raise SecurityError`) if `_auth is None` under active mode.
  - Disable 0-round `PRZS` input sharing in `Array.__init__` under active modes; draw dealer-authenticated input masks and `prix.rand` shares.
  - Enforce **verify-before-output** in `Array.reveal`, `Array.reconstruct`, and `Array.get_plain_text` using dealer output masks `[r_out]` for single-party reveals.
- [ ] **[`prix/provider/ring.py`](../prix/provider/ring.py) & [`prix/protocols.py`](../prix/protocols.py)**:
  - Add `_u64_x_u128_matmul` and `_u64_x_u128_conv`; upgrade `_beaver_protocol` for authenticated masked weights and dynamic matmuls.
  - In [`prix/protocols.py`](../prix/protocols.py), unconditionally reject `encoder.truncation: "egk"` under active security with `SecurityError`.
- [ ] **Providers & Preprocessing**:
  - Deal session-level $(\alpha_p, \Delta_{\text{bit},p})$ in `TTP` setup and [`prix/dealer.py`](../prix/dealer.py) `bind_setup` (outside per-request replay stream); update [`prix/provider/base.py`](../prix/provider/base.py), [`prix/provider/tfp.py`](../prix/provider/tfp.py), [`prix/provider/ttp.py`](../prix/provider/ttp.py), and [`prix/preprocessing.py`](../prix/preprocessing.py).

### Phase 2: Exact Active Truncation & LightShark (+ Optional Shark Baseline)
- [ ] **[`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c) & [`prix/fss/primitives.py`](../prix/fss/primitives.py)**:
  - Add AES-NI/VAES/NEON `CCRH(s) = AES_0(\sigma(s)) \oplus \sigma(s)` and `clmul64`, plus XLA ChaCha12 `CCRH` fallback.
- [ ] **`prix/fss/active_lightshark.py` & `prix/config/lightshark.yaml`**:
  - Implement `LightDCFBitGen`/`Eval`, `LightDPFRingGen`/`EvalAll`, `LightGapTrunc` (`light_ars`), `GapDCFRing` (`active_sigma_ars`), `LightLRS`, `LightReLU`, and `LightSpline`; register preset in [`PrixConfig._PRESET_FILES`](../prix/config/config.py).

### Phase 3: PriX Improvements (Active Wave, Active FuseFSS, Real LLMs)
- [ ] **`prix/fss/active_wave.py`**:
  - Implement 2-round separated Half-Tree Active Wave degree-1 splines with deferred shift (`_bior_final_shift`) and shared-mask multi-query `fss_bits=48` `LightDCFBit` gates for tail-safe `GeLU`/`SiLU`, `Softmax` `exp`, and 4-window per-window `inv_sqrt`.
- [ ] **[`prix/fss/spline.py`](../prix/fss/spline.py)**:
  - Add `Active FuseFSS` authenticated `(val, tag)` vector-DCF keygen/eval paired with 1-round `GapDCFRing`.
- [ ] **Presets**:
  - Add `prix/config/active_fss.yaml` and `prix/config/active_fusefss.yaml`.

### Phase 4: Security Audit, Docs & Benchmarks
- [ ] **Tests (`tests/test_active_security.py`)**:
  - Register in [`tests/run_tiers.py`](../tests/run_tiers.py) under `CORE`; test bit-flip tampering on every arithmetic, Boolean, FSS, and truncation gate, verify-before-output abort, single-use MAC keys per offline bundle, TTP/TFP online round/byte parity ([`tests/test_security.py`](../tests/test_security.py)), and `egk` rejection.
- [ ] **Configuration, Docs & Benchmarks**:
  - Extend `_METHOD_KEYS` in [`tests/test_numerics.py`](../tests/test_numerics.py); update [`security_profile()`](../prix/__init__.py) and [`docs/security.md`](../docs/security.md) (including Li et al. `TruncPr` note); add provenance-clean MPCFormer-BERT and faithful-LLM benchmarks.

---

## 6. Open Design Decisions Before Starting Phase 1

1. **Legacy `shark` Baseline Preset & MPCFormer Reproduction**:
   - *Option A (Recommended)*: Ship `lightshark`, `active_fss`, and `active_fusefss` first, plus an MPCFormer-BERT benchmark config (`quad` GeLU, ReLU-softmax, identity LayerNorm) for apples-to-apples comparison against SHARK/LightShark artifacts; add legacy `shark` (`25n+25` B DCFBit) only if paper tables require direct S&P 2025 key-size rows.
   - *Option B*: Implement `shark` concurrently with `lightshark` (+300 LoC).
2. **Default Exact Truncation in `active_fss.yaml`**:
   - *Option A (Recommended)*: Default to `encoder.truncation: "light_ars"` (2 rounds, 16.13 B online, 344–408 B key, 16 AES — lowest offline key size, ideal for LAN), with `encoder.truncation: "active_sigma_ars"` (1 round, 16 B online, 864–912 B key — ideal for WAN) selectable via override.
   - *Option B*: Default to 1-round `active_sigma_ars`.
3. **Mask Sharing in Tail-Safe `GeLU`/`SiLU`**:
   - *Option A (Recommended)*: Share a single Round-1 mask $r$ between the 3-way interval comparison and Active Wave LUT (matching semi-honest `fss` post-`346d36a`), cutting online communication from **112.4 B** to **96.4 B/elem**.
   - *Option B*: Keep input masks uncoupled (112.4 B/elem).

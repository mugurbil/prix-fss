# Actively Secure 2PC Transformer Inference: Architecture, Effort Estimate, and Roadmap

This report specifies the architecture, quantitative cost profiles, engineering timeline, and module-by-module implementation plan for adding **active (malicious-with-abort) two-party computation (2PC) security** to PriX in the non-colluding dealer preprocessing model (`TTP` in [`prix/provider/ttp.py`](../prix/provider/ttp.py) and offline bundles in [`prix/dealer.py`](../prix/dealer.py)).

It integrates the state-of-the-art protocols from **Shark** (IEEE S&P 2025) and **LightShark** (ePrint 2026/1487), incorporates the critical finding from **Li et al. (USENIX Security 2023)** showing why probabilistic truncation (`EGK TruncPr`) fails simulation security, and introduces **five PriX-specific algorithmic and systems improvements** that achieve exact, leak-free malicious 2PC Transformer inference.

---

## 1. Executive Summary & Engineering Effort Estimates

PriX currently provides semi-honest 2PC inference across arithmetic and function secret sharing (FSS) protocols, with experimental debug-only auditing in [`prix/security.py`](../prix/security.py). Adding malicious security with abort requires authenticating arithmetic shares over $\mathbb{Z}_{2^{64+64}} = \mathbb{Z}_{2^{128}}$ via $\text{SPDZ}_{2^k}$ ($k=64, s=64$), authenticating Boolean shares over $\mathbb{F}_2^{64}$ via FKOS, verifying all opened wire residuals once before output via a deferred commit-and-open check, and upgrading FSS kernels to authenticated Half-Tree primitives.

Because JAX/XLA lacks a native `uint128` data type, 128-bit ring shares and MAC tags are represented as pairs of `uint64` arrays `(lo, hi)`.

Crucially, per **Li et al. (USENIX Security 2023, Theorem 5.2.1)**, probabilistic truncation (`[EGK+20] TruncPr`) fails simulation-based privacy because the low-bit mask is dual-purposed for input masking and probabilistic rounding carry. Active PriX unconditionally rejects `egk` in active modes, standardizing instead on exact 0-ulp gap truncation: either **1-round `GapDCFRing` (`active_sigma_ars`)** or **2-round `LightGapTrunc` (`light_ars`)**.

### 1.1 Effort Breakdown

Calibrated against PriX development velocity (e.g., `FuseFSS` in commit `dc896fe` added `+866/-6` LoC across 14 files; `fss`/`wave` optimizations in `e548426` added `+930/-204` LoC across 36 files):

| Phase | Scope & PriX Touchpoints | Code Footprint | Solo Engineer | AI-Assisted |
|---|---|---|---|---|
| **Phase 1: Active Ring & Boolean Core** | New [`prix/auth.py`](../prix/auth.py) (`(lo, hi)` `uint64` $\text{SPDZ}_{2^k}$ + packed FKOS $\mathbb{F}_2^{64}$ shares); `BatchMACVerifier` in [`prix/security.py`](../prix/security.py) (Blake2b-256 commit-and-open + $\mathbb{F}_{2^{64}}$ `clmul` + verify-before-output in [`Array.reconstruct`](../prix/array.py#L513-L532)); `_auth` propagation across [`prix/tensor_ops.py`](../prix/tensor_ops.py); asymmetric `64×128` limb GEMMs in [`prix/provider/ring.py`](../prix/provider/ring.py); authenticated input masks + static weights; reject `egk` truncation in active mode in [`prix/protocols.py`](../prix/protocols.py); [`tfp.py`](../prix/provider/tfp.py), [`ttp.py`](../prix/provider/ttp.py), [`dealer.py`](../prix/dealer.py), [`preprocessing.py`](../prix/preprocessing.py) | ~1,600 LoC + 400 LoC tests | **6 – 8 days** (~1.5 wks) | **1.5 – 2.5 days** |
| **Phase 2: Exact Active Truncation & LightShark** | AES-NI/VAES/NEON `CCRH` & `clmul64` in [`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c) + XLA ChaCha12 `CCRH` in [`prix/fss/primitives.py`](../prix/fss/primitives.py); `prix/fss/active_lightshark.py` (`LightDCFBit`, `LightDPFRing`, `LightGapTrunc` / `light_ars` 2-round exact truncation, `GapDCFRing` / `active_sigma_ars` 1-round exact truncation, `LightLRS`, `LightReLU`, `LightSpline`); `lightshark.yaml` (+ optional ~300 LoC `prix/fss/active_shark.py` & `shark.yaml`) | ~1,250 LoC (+300 Shark) + 500 LoC tests | **7 – 9 days** (~1.5–2 wks) | **2 – 3 days** |
| **Phase 3: PriX Improvements (Active Wave, Active FuseFSS, Real LLMs)** | `prix/fss/active_wave.py` (2-round separated Half-Tree Active Wave + [`_bior_final_shift`](../prix/fss/wave.py#L556-L581) deferred shift); authenticated vector-DCF in [`prix/fss/spline.py`](../prix/fss/spline.py) (`Active FuseFSS` with 1-round exact `GapDCFRing` in Round 2); multi-query `fss_bits=48` `LightDCFBit` counterparts of [`fss_msb_eval_3way_jit`](../prix/fss/comparisons.py#L264-L320) & [`fss_msb_eval_multi_jit`](../prix/fss/comparisons.py#L323-L360) for real `LayerNorm`, `RMSNorm`, `Softmax`, `GeLU`, `SiLU` on unmodified HF checkpoints | ~1,000 LoC + 300 LoC tests | **5 – 7 days** (~1–1.5 wks) | **1.5 – 2.5 days** |
| **Phase 4: Security Audit, Docs & Benchmarks** | Selective-failure & bit-flip tamper suite across every gate; `TTP`/`TFP` online byte & round parity tests; [`PrixConfig._PRESET_FILES`](../prix/config/config.py#L244-L261); [`_METHOD_KEYS`](../tests/test_numerics.py#L78); [`tests/run_tiers.py`](../tests/run_tiers.py#L64-L120); document Li et al. `TruncPr` nuance in [`docs/security.md`](../docs/security.md); [`security_profile()`](../prix/__init__.py#L177-L217); CPU/GPU benchmark drivers | ~300 LoC + docs/drivers | **3 – 5 days** (~1 wk) | **1 – 2 days** *(excl. full study runs)* |
| **Total (Shark + LightShark + PriX Improvements)** | End-to-end malicious-with-abort 2PC Transformer inference on CPU, GPU, and TPU | **~4,150–4,450 LoC + ~1,200 LoC tests** | **4 – 5.5 weeks** (21–29 working days) | **6 – 10 days** |
| **Optional Phase 5: $N$-Party Active `onehot` + Mask Chaining** | Dishonest-majority $N \ge 3$ active 2-round [`onehot_cmp.py`](../prix/onehot_cmp.py) comparisons/LUTs + DAG mask-chaining (`Trunc` $\to$ `LUT` saving 1 round) | +500 LoC | **+5 days** (+1 wk) | **+1.5 – 2 days** |

*Scoping alternatives*:
- **Minimum Viable Scope**: Skipping the legacy `shark` baseline preset (-300 LoC) while shipping `lightshark`, `active_fss`, and `active_fusefss` saves **~1.5–2 solo days** (~0.5 AI-assisted day).
- **Phased Landing**: Phases 1 and 2 deliver complete linear layers, ReLU, and exact active gap truncation; Phase 3 upgrades non-linearities to real Transformer checkpoints; Phase 4 hardens and benchmarks.

---

## 2. Verified Per-Element Protocol Cost Comparison ($f=16$, $\sigma=64$-Bit MAC)

The table below contrasts semi-honest PriX against upstream Shark (S&P 2025), LightShark (ePrint 2026/1487), and the proposed PriX active protocols:

| Operation | Semi-Honest PriX `fss` | **Shark** (S&P ’25) | **LightShark** (ePrint ’26) | **Active PriX (`active_fss` / `active_fusefss`)** |
|---|---|---|---|---|
| **DReLU (`x < 0`)** | 2 rds, 8.13 B<br>Key: 688 B (41 AES) | 2 rds, 16.13 B\*<br>Key: 1,609 B (126 AES) | 2 rds, 16.13 B\*<br>Key: 1,033 B\*\* (63 AES) | **2 rds, 16.13 B** (`fss_bits=48`)<br>**Key: 776 B unseeded / 772 B seeded (47 AES)** |
| **Product Truncation (`>> f`)** | 1 rd, 8 B (`egk`)<br>Key: 24 B (0 AES) | 2–3 rds, 32.25 B\*<br>Key: 2,196 B (160 AES) | 2 rds\*\*\*, 16.13 B\*<br>Key: 376–408 B\*\* (16 AES) | **1 rd, 16 B (`active_sigma_ars` / `GapDCFRing`: 912 B unseeded / 864 B seeded, 32–48 AES, 0-ulp exact)**<br>*or* **2 rds, 16.13 B (`light_ars` / `LightGapTrunc`: 408 B unseeded / 344 B seeded, 16 AES, 0-ulp exact)**<br>*(Note: `egk` rejected in active security per Li et al. USENIX ’23)* |
| **Spline / LUT (`exp` on $[-8,0]$, $J=6, j=13$)** | 2 rds, 40 B (def. shift)<br>Key: ~700 B | 4–5 rds, 96.25 B<br>Key: 3,684 B (1,696 AES) | 3–4 rds, ~34–82 B\*<br>Key: 1,762–3,202 B (400 AES) | **2 rds, 64.13 B (Active Wave + def. shift)**<br>**Key: 664 B unseeded / 516 B seeded (204–268 AES)** |
| **Tail-Safe `GeLU` / `SiLU`** | 3 rds, 64.25 B<br>Key: 1,496 B | *(Quadratic poly in `bert.cpp`)* | *(Quadratic poly in `light_bert.cpp`)* | **Active Wave**: **3 rds, 112.4 B** *(96.4 B shared mask)*, **Key: ~1.41–1.69 KB (~249–281 AES)**<br>**Active FuseFSS**: **2 rds, 32 B**, **Key: ~51.5 KB (~2,624–2,640 AES, exact 0-ulp)** |
| **`Linear(X, W)` ($M \times K \times N$)** | 1 rd, $8 MK$ B<br>1 `64×64` GEMM (10 limbs) | 1 rd, $16 MN$ B<br>4 `128×128` scalar CPU | 1 rd, $16 MN$ B<br>4 `128×128` scalar CPU | **1 rd, $16 MK$ B (0 B for $W$/$Z$)**<br>**2 `64×128` online GEMMs (52 FP64 limbs) on GPU/TPU/CPU** |
| **Real `LayerNorm` / `RMSNorm`** | Yes (11 rds) | **Omitted (`return x;`)** | **Omitted (`return x;`)** | **Yes (~11 rds, 4-window saturating `inv_sqrt`)** |

*\*Assuming PriX’s bit-packing (`0.125 B/bit`); upstream Shark/LightShark C++ send unpacked `u8` (`1 B/bit`).*  
*\*\*Clean Half-Tree key size (`16*(n+1)` B); upstream `lightdcf.cpp` transmits an unread `bin + 2` block (+16 B).*  
*\*\*\*2 rounds in PriX’s additive-share model (`1 + 2 = 3` rounds for `Linear + LightGapTrunc`, matching LightShark’s `1` round in `matmul` + `2` rounds in `light_gap_trunc`).*

---

## 3. Summary of Upstream Shark & LightShark Findings & C++ Bugs to Avoid

A detailed line-by-line audit of upstream C++ source code (`kanav99/shark` and `Crypto-Lab-WHU/LightShark-Opensource`) is documented in [`research_notes/active_security/shark_lightshark_audit.md`](../research_notes/active_security/shark_lightshark_audit.md). The critical takeaways are:

1. **Shared Preprocessing Model**: Both operate in 2PC with abort using an unverified honest dealer (`Party 2 = DEALER`), matching PriX's `TTP` architecture. Intermediate openings verify MACs in a single deferred check (~224 B) immediately prior to output revelation, adding zero rounds to intermediate gates.
2. **Key Structures**:
   - Shark requires explicit value + MAC correction words at each GGM tree level ($25n+25$ B for bit DCF, $48n+48$ B for ring DCF).
   - LightShark introduces Half-Tree Grotto `LightDCFBit`, setting root correlation $\Delta = (\Delta_{\text{bit}} \,\|\, \Delta_{\text{low}})$ with $\text{lsb}(\Delta_{\text{low}})=1$. Along query $x$, the Grotto prefix parity evaluates to $[x < \alpha]\cdot\Delta$, whose LSB is the bit share and high 64 bits are a valid FKOS MAC tag, eliminating all payload correction words (`16*(n+1)` B/key).
3. **Severe Vulnerabilities Discovered in Upstream C++**:
   - *Full Global MAC Key Recovery (~2 daBits)*: In both repos, `randomize(span<u128>)` only populates the low 64 bits (`high64 == 0` on `share_0` and `share_0_tag`), and `init.cpp` samples 64-bit `ring_key` shares. Client (`party == 1`) algebraically recovers the entire global MAC key `ring_key` from ~2 `daBit` shares.
   - *Zero-Entropy `batch_check` Coin Toss*: `commit_and_exchange` fails to transmit the commitment nonce `r`. Verification only succeeds because `init.cpp` seeds `prngGlobal` with unseeded `::rand()`, making both parties' nonces identical and forcing `prng_seed = r_prng ^ peer_r_prng` to `ZeroBlock` (`0`) on every run.
   - *Boolean MAC Soundness*: Shark truncates Boolean MAC tags to 40 bits while XORing with 64-bit keys; both repos use integer addition instead of $\mathbb{F}_{2^{64}}$ carry-less multiplication (`clmul`) in Boolean `batch_check`, send unpacked `1 B/bit` shares, and send an unread dead block in `lightdcf.cpp`.
4. **Benchmark Incompleteness**: Both repos omit real `LayerNorm` (`return x;`), replace `GeLU` with $0.125x^2 + 0.25x + 0.5$, and replace `Softmax` with $\text{ReLU}(x)/\sum\text{ReLU}(x)$. PriX must avoid these shortcuts.

---

## 4. Summary of the Five PriX-Specific Improvements

The mathematical specifications and reference simulations are detailed in [`research_notes/active_security/prix_protocols_and_algebra.md`](../research_notes/active_security/prix_protocols_and_algebra.md):

1. **Active Wave (2-Round Malicious Degree-1 Splines + Zero-Round Deferred Shift)**:
   Decomposing Wave's LUT at $(J, j)$ into a $J$-level `LightDPFRingKey` ($16(J+1)+32$ B) and a $j$-level `LightDCFBitKey` ($16(j+1)$ B) with folded branch correlations yields malicious Chebyshev minimax splines in **2 rounds**, **64.13 B/elem** online, and **516–664 B** key size on `exp` ($J=6, j=13$). Combining with [`_bior_final_shift`](../prix/fss/wave.py#L556-L581) folds `>> s` into downstream product truncation for zero extra rounds.
2. **Active FuseFSS (2-Round Authenticated Vector-DCF with 1-Round Exact GapDCFRing)**:
   Extends vector-DCF to output authenticated `(val, tag)` pairs in $\mathbb{Z}_{2^{128}}^{2p}$. Horner evaluation in public $\hat{x} \bmod 2^{64}$ remains 100% local, followed by 1-round exact `GapDCFRing` truncation, achieving **2 rounds, 32 B/elem online** on `GeLU`/`SiLU` with 0-ulp exact precision and full UC simulation security.
3. **1-Round Exact `GapDCFRing` (`active_sigma_ars`) Alongside 2-Round `LightGapTrunc` (`light_ars`) — Avoiding the Li et al. (USENIX ’23) `TruncPr` Flaw**:
   As proven in Theorem 5.2.1 of Li et al. (USENIX Security 2023), `[EGK+20] TruncPr` violates simulation-based privacy because the low-bit mask is dual-purposed for input masking and probabilistic rounding carry. Active PriX rejects `egk` and provides two exact 0-ulp gap-truncation protocols on $|x| < 2^{62}$ (`_ARS_GAP_BITS = 62`):
   - **`light_ars` (`LightGapTrunc`)**: 2 rounds, 16.125 B online, 344–408 B key, 16 AES calls (bandwidth-optimal).
   - **`active_sigma_ars` (`GapDCFRing`)**: 1 round, 16 B online, 864–912 B key, 32–48 AES calls (latency-optimal, eliminating Round 2).
4. **Authenticated Masked Static Weights + GPU/TPU Asymmetric `64×128` Limb GEMMs**:
   Authenticates $\Delta_W = (W - B) \bmod 2^{64}$ once at model load time via 2 client preprocessing GEMMs. Online `Linear(X, W)` sends **only** $\epsilon = (X - A) \bmod 2^{64}$ (**$16 MK$ B, 0 B for $W$ or $Z$**) and executes **2 asymmetric `64×128` GEMMs** ($\epsilon \cdot [W]$ and $\epsilon \cdot [m_W]$ = 52 FP64 limb products sharing $\epsilon$'s 4 limbs, or INT8 radix-256 digits) on GPU Tensor Cores, TPU MXUs, or CPU. Dynamic matmuls ($QK^T$, $\text{Attn}\cdot V$) use a single 64-bit [`_int64_matmul`](../prix/provider/ring.py#L42-L76).
5. **Real Pretrained LLM Checkpoints**:
   Multi-query `fss_bits=48` `LightDCFBit` kernels (one 768 B Half-Tree key) support PriX's tail-safe `GeLU`/`SiLU` and 4-window saturating `inv_sqrt` (`LayerNorm`/`RMSNorm`), enabling unmodified HuggingFace checkpoints under full malicious 2PC.

---

## 5. Module-by-Module Implementation Blueprint & Continuation Checklist

### Phase 1: Active Ring, Boolean Core & Linear Protocols
- [ ] **`prix/auth.py`**:
  - Implement `@jax.jit` $\mathbb{Z}_{2^{128}}$ arithmetic on `(lo, hi)` `uint64` pairs: `u128_add`, `u128_sub`, `u128_neg`, `u128_mul_u64`, `u128_mul_u128`.
  - Implement FKOS Boolean operations on `(bit, tag_u64)` pairs: XOR, NOT, public scalar multiplication.
- [ ] **[`prix/security.py`](../prix/security.py)**:
  - Implement `BatchMACVerifier`:
    - Record arithmetic residuals $z_i = \tilde{x}\alpha_p - [m_x]_p \pmod{2^{128}}$ and Boolean residuals $z_{\text{bit},i} = \tau_p \oplus (\hat{b}\cdot\Delta_{\text{bit},p})$.
    - Implement `verify()`: Blake2b-256 commit-and-open 128-bit OS-CSPRNG nonce $\to$ expand challenge stream via `cfg.mpc.prng` $\to$ accumulate $\sum \chi_i z_i \pmod{2^{128}}$ and $\bigoplus \psi_i \otimes_{\mathbb{F}_{2^{64}}} z_{\text{bit},i}$ (`clmul`) $\to$ Blake2b-256 commit-and-open check digests $\to$ raise `SecurityError` on mismatch.
- [ ] **[`prix/array.py`](../prix/array.py) & [`prix/tensor_ops.py`](../prix/tensor_ops.py)**:
  - Attach `_auth = (share_hi, mac_lo, mac_hi)` to `Array`.
  - Implement view/reshape propagator across `TensorOpsMixin`, failing closed (`raise SecurityError`) if `_auth is None` under active mode.
  - Disable 0-round `PRZS` input sharing in `Array.__init__` (`lines 254-260`) under active modes; draw dealer-authenticated input masks instead.
  - Draw `prix.rand` tie-breakers from dealer-authenticated shares.
  - Implement **verify-before-output** in `Array.reveal` (`L499-L511`), `Array.reconstruct` (`L513-L532`), and `Array.get_plain_text` (`L533-L535`) using dealer output masks `[r_out]` when revealing to a single party.
- [ ] **[`prix/provider/ring.py`](../prix/provider/ring.py) & [`prix/protocols.py`](../prix/protocols.py)**:
  - Add `_u64_x_u128_matmul` and `_u64_x_u128_conv` (52 FP64 limb products or INT8 digits).
  - Upgrade `_beaver_protocol` (`L211-L350`) for authenticated masked weights and dynamic matmuls.
  - In `prix/protocols.py`, unconditionally reject `encoder.truncation: "egk"` / `encoder.trunc_pr: "egk"` under active security, raising `SecurityError("EGK TruncPr is insecure under active security per Li et al. (USENIX Security 2023, Theorem 5.2.1); use light_ars or active_sigma_ars")`.
- [ ] **Providers & Preprocessing**:
  - Update [`tfp.py`](../prix/provider/tfp.py), [`ttp.py`](../prix/provider/ttp.py), [`dealer.py`](../prix/dealer.py), and [`preprocessing.py`](../prix/preprocessing.py) (`RANDOMNESS_METHODS` in `L50-L53`).

### Phase 2: Exact Active Truncation & LightShark (+ Shark Baseline)
- [ ] **[`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c)**:
  - Implement AES-NI/VAES/NEON `CCRH(s) = AES_0(\sigma(s)) \oplus \sigma(s)` and `clmul64`.
- [ ] **[`prix/fss/primitives.py`](../prix/fss/primitives.py)**:
  - Add XLA ChaCha12 `CCRH` fallback kernel.
- [ ] **`prix/fss/active_lightshark.py`**:
  - Implement `LightDCFBitGen` / `LightDCFBitEval` (Half-Tree Grotto).
  - Implement `LightDPFRingGen` / `LightDPFRingEvalAll`.
  - Implement `LightGapTrunc` / `light_ars` (2-round exact truncation, $16(f+1)$ B key + 1 daBit).
  - Implement `GapDCFRing` / `active_sigma_ars` (1-round exact truncation, $16 + 48f + 32$ B key).
  - Implement `LightLRS`, `LightReLU`, and `LightSpline`.
- [ ] **`prix/config/lightshark.yaml`** (+ optional `prix/fss/active_shark.py` & `shark.yaml`):
  - Register presets in `PrixConfig._PRESET_FILES`.

### Phase 3: PriX Improvements (Active Wave, Active FuseFSS, Real LLMs)
- [ ] **`prix/fss/active_wave.py`**:
  - Implement 2-round separated Half-Tree Active Wave degree-1 splines with deferred shift via `_bior_final_shift`.
  - Implement multi-query `fss_bits=48` `LightDCFBit` kernels for tail-safe `GeLU`/`SiLU` and 4-window `inv_sqrt` (`LayerNorm`/`RMSNorm`).
- [ ] **[`prix/fss/spline.py`](../prix/fss/spline.py)**:
  - Implement `Active FuseFSS` authenticated vector-DCF key generation and evaluation, integrating 1-round exact `GapDCFRing` for Round 2.
- [ ] **Presets**:
  - Add `prix/config/active_fss.yaml` and `prix/config/active_fusefss.yaml`.

### Phase 4: Security Audit, Docs & Benchmarks
- [ ] **Tests (`tests/test_active_security.py`)**:
  - Register in [`tests/run_tiers.py`](../tests/run_tiers.py#L64-L120) under `CORE`.
  - Bit-flip tamper tests across every arithmetic, Boolean, FSS, and truncation gate (verifying abort).
  - Verify-before-output test ensuring output shares are never released on tampered transcripts.
  - TTP/TFP byte and round parity tests.
  - Regression test ensuring `encoder.truncation: "egk"` is refused in active modes.
- [ ] **Configuration & Docs**:
  - Extend `_METHOD_KEYS` in [`tests/test_numerics.py`](../tests/test_numerics.py#L78).
  - Update [`security_profile()`](../prix/__init__.py#L177-L217) and [`docs/security.md`](../docs/security.md), documenting the Li et al. (USENIX ’23) simulation issue for probabilistic truncation.
- [ ] **Benchmarks**:
  - CPU and GPU benchmark drivers for BERT, GPT-2, and LLaMA blocks under `lightshark`, `active_fss`, and `active_fusefss`.

---

## 6. Open Design Decisions Before Starting Phase 1

1. **Legacy `shark` Baseline Preset**:
   - *Option A (Recommended)*: Ship `lightshark`, `active_fss`, and `active_fusefss` first; add legacy `shark` (+300 LoC) only if explicit paper comparison tables against S&P 2025 are required.
   - *Option B*: Implement `shark` concurrently with `lightshark`.
2. **Default Exact Truncation in `active_fss.yaml`**:
   - *Option A (Recommended)*: Set default `encoder.truncation: "light_ars"` (2 rounds, 16.13 B online, 344–408 B key, 16 AES calls — lowest offline key size, ideal for LAN), and allow `encoder.truncation: "active_sigma_ars"` (1 round, 16 B online, 864–912 B key, 32–48 AES calls — lowest latency, ideal for WAN).
   - *Option B*: Standardize on 1-round `active_sigma_ars` as default.
3. **Mask Sharing in Tail-Safe `GeLU`/`SiLU`**:
   - *Option A (Recommended)*: Share a single Round-1 mask $r$ between the 3-way interval comparison and Active Wave LUT evaluation, reducing online communication from **112.4 B** to **96.4 B/elem** (saving 16 B/elem).
   - *Option B*: Keep input masks uncoupled (112.4 B/elem).

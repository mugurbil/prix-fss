# Primary-Source Audit: SHARK (IEEE S&P 2025) & LightShark (CCS 2026)

This note consolidates the paper-level bibliographic findings and line-by-line C++ implementation audit of **SHARK** and **LightShark**, summarized in [`../active_security.md`](../active_security.md).

## Bibliographic & Repository Facts

- **SHARK**: Kanav Gupta (UMD), Nishanth Chandran, Divya Gupta, Rahul Sharma (Microsoft Research), and Jonathan Katz (Google), *"SHARK: Actively Secure Inference using Function Secret Sharing"*, **IEEE S&P 2025**, pp. 2472–2490, DOI `10.1109/SP61157.2025.00175` — [ePrint 2025/716](https://eprint.iacr.org/2025/716) (approved 2025-04-21, CC BY 4.0).
  - Official code: [`github.com/kanav99/shark`](https://github.com/kanav99/shark) (single squashed commit `023e889`, 2025-11-27, MIT License; standalone C++20, CMake, Eigen3, OpenMP, unpinned `kanav99/simdcrypt` AES-NI; 7,859 total LoC across `src/`, `include/`, `benchmarks/`, `tests/`, of which 2,357 LoC are `src/protocols/*.cpp`).
- **LightShark**: Zeng, Feng, He, and Luo (Wuhan University), *"LightShark"*, **ACM CCS 2026** (major revision) — [ePrint 2026/1487](https://eprint.iacr.org/2026/1487) (received 2026-07-21).
  - Official code: `github.com/Crypto-Lab-WHU/LightShark-Opensource` (forked directly from `kanav99/shark`).

---

## 1. Threat Model & Deferred MAC Verification

Both Shark and LightShark operate in the **dishonest-majority 2PC model with abort** in the presence of an **unverified honest dealer** (`Party 2 = DEALER`, modeled as ideal $\mathcal{F}_{\text{dealer}}$):
- **Arithmetic shares ($\text{SPDZ}_{2^k}$ over $\mathbb{Z}_{2^{64+64}} = \mathbb{Z}_{2^{128}}$, $n = s = 64$)**:
  - Dealer samples global key $\alpha = (\alpha_0 + \alpha_1) \bmod 2^{128}$ (`ring_key`).
  - For $x \in \mathbb{Z}_{2^{64}}$, party $p \in \{0,1\}$ holds $([x]_p, [m_x]_p) \in \mathbb{Z}_{2^{128}}^2$ with $[x]_0 + [x]_1 \equiv x \pmod{2^{64}}$ and $[m_x]_0 + [m_x]_1 \equiv \alpha([x]_0 + [x]_1) \pmod{2^{128}}$ (32 B/elem storage per party; code carries a `TODO: packing, PRG optimization` note).
  - Opening (`authenticated_reconstruct`) reveals the full 128-bit $[x]_p$ (**16 B/elem** vs. 8 B semi-honest), pushes $z_i = \tilde{x}\alpha_p - [m_x]_p \pmod{2^{128}}$ into `batchCheckArithmBuffer`, and forwards `low64(x)`.
- **Boolean shares (FKOS / TinyOT)**:
  - Paper Table 1 specifies $\Delta_B \in \{0,1\}^\kappa$ with $\kappa = 40$; the C++ code (`struct FKOS` in `common.cpp`) uses a 64-bit `u64` key $\Delta_{\text{bit}} = \Delta_{\text{bit},0} \oplus \Delta_{\text{bit},1} \in \{0,1\}^{64}$, storing 9 bytes per bit (1-byte bit + 8-byte tag) and sending opened bits unpacked (`1 B/bit`).
  - Opening reveals bit $b_p$ and records $z_{\text{bit},i} = \tau_p \oplus (\hat{b}\cdot\Delta_{\text{bit},p})$.
- **Interactive FSS (IFSS) & Single Deferred Check Before Output**:
  - SHARK formalizes IFSS to let gates open a few authenticated masked bits mid-evaluation (e.g., comparison/wrap/carry bits $d, w, t$) and use them as public indices into small dealer-dealt tables of authenticated ring shares.
  - Neither repo checks MACs at intermediate gates. `batch_check()` runs once inside `output::call` immediately before revealing outputs (~224 B total regardless of circuit depth).
  - Because the dealer knows $(\alpha, \Delta_{\text{bit}})$ and all masks without verification, dealer collusion with either party breaks security completely.

---

## 2. FSS Key Structures, Gate Constructions & Paper vs. Code Sizes

### 2.1 Shark (`kanav99/shark`)
Shark extends classic BGI/Boyle GGM-tree FSS (noting that semi-honest Grotto was *"not known how to extend ... to the malicious setting"*) with explicit value and MAC correction words per level:
- **`DCFBitKey`** (`dcfbit.h`, `dcfbit.cpp`):
  - Embeds $(v_{\text{bit}}, v_{\text{tag}})$ per level. Code key size: $16(n+1) + n + 8n + 1 + 8 =$ **$25n + 25$ B/key** (**1,625 B** at $n=64$, **1,600 B** at $n=63$; 2 AES/level eval, 8 AES/level keygen).
- **`DCFRingKey`** (`dcfring.h`, `dcfring.cpp`):
  - Fixed-key AES MMO (`AES(k,x) ^ x`, 6 fixed keys) with 256-bit $(v_{\text{ring}}, v_{\text{tag}}) \in \mathbb{Z}_{2^{128}}^2$ per level. Key size: $16(n+1) + 32n + 32 =$ **$48n + 48$ B/key** (**3,120 B** at $n=64$; 4 AES/level eval).
- **`DPFRingKey`** (`lut.cpp`):
  - Key size: **$16(n+1) + 32$ B/key**, evaluated via full-domain `dpfring_evalall_reduce` dot-producted against a public LUT (equivalent to Pika's LUT with malicious-dealer sketching removed).
- **Composite Gates**:
  - **DReLU (`drelu.cpp`)**: One `dcfbit` at $bw-1 = 63$ bits evaluated at $-x-1$ + 1 authenticated mask bit (**1 round**, ~1,609 B key).
  - **Select / ReLU (`select.cpp`, `relu.cpp`)**: DReLU + Select consuming 4 authenticated ring shares ($u, v, w, z$: 128 B). **2 rounds**, 129 bits online; key is **~1.74 KB in code** vs. **11,879 bits (~1.48 KB) in Paper Table 1** due to `u64` vs. $\kappa=40$ Boolean tags.
  - **LRS / ARS (`lrs.cpp`, `ars.hpp`)**: Two `dcfbit` keys ($n=64$ wrap $w$, $n=f$ carry $t$) + 2 mask bits + 4-entry authenticated ring table $T[w,t] = 2^{64-f} w - t - (r \gg f) + r_{\text{out}}$. **2 rounds**, 130 bits online; **2,196 B key in code** (160 AES) vs. **14,960 bits (~1.87 KB)** in Table 1.
  - **Fused `ReluARS` (`relutruncate.cpp`)**: Evaluates a single $n=64$ `dcfbit` key at **two points** ($x$ for wrap $w$ and $x + 2^{63}$ for sign $d$), plus one $n=f$ `dcfbit` key for $t$, 3 mask bits, an **8-entry authenticated table** $T[d,w,t]$ (256 B), and arithmetic $[r_d]$. **2 rounds**, 131 bits online; **~2,365 B key in code** (288 AES) vs. **16,537 bits (~2.07 KB)** in Table 1.
  - **Splines (`spline.cpp`, `sigmoid.hpp`, `tanh.hpp`)**: Evaluates one `dcfring` key at $m+1$ shifted knots to obtain authenticated interval indicators, opens $(d+1)$ masked polynomial coefficients, and evaluates via dealer powers $S, T$ of $-r_x$ ($48n + 48 + 96(d+1)$ B; 2 rounds, 512 b online, 27,262 b prep in Table 1 for $m=19, d=2$).
  - **Reciprocal (`reciprocal.cpp`)**: $(2f+1)$-bit `dcfring` evaluated at $2f$ power-of-two knots + 128-entry mantissa `dpfring` LUT (`fint=20`). Marked **failing** in `CMakeLists.txt` (`tests/failing/reciprocal.cpp`), alongside `tests/failing/conv.cpp`.
  - **Mul / MatMul (`mul.cpp`, `matmul.cpp`)**: Authenticated Beaver triples opening output-sized 128-bit shares in 1 round ($(ab + bc + ac) \times 32$ B offline for $a \times b \cdot b \times c$).

### 2.2 LightShark (`Crypto-Lab-WHU/LightShark-Opensource`)
LightShark replaces explicit DCF payload correction words with an authenticated **Half-Tree correlated GGM (cGGM)** construction:
- **`LightDCFBitKey`** (`lightdcf.h`, `lightdcf.cpp`):
  - Sets root correlation to $\Delta = (\Delta_{\text{bit}} \,\|\, \Delta_{\text{low}})$ with $\text{lsb}(\Delta_{\text{low}}) = 1$, expanding levels via $\text{CCRH}(s) = \text{AES}_0(\sigma(s)) \oplus \sigma(s)$:
    $$s_L = \text{CCRH}(s) \oplus (t \cdot sCW_i), \quad s_R = s_L \oplus s$$
  - Along query $x$, the Grotto prefix parity $\bigoplus_{i=1}^n (1 - x_i) s_{R,b}^{(i)}$ XORs across parties to $[x < \alpha] \cdot \Delta$, whose LSB is the bit share and upper 64 bits are a valid FKOS MAC tag under $\Delta_{\text{bit}}$ with **zero payload correction words** (`16*(n+1)` B/key — up to 66.15% smaller than Shark).
- **`LightGapTrunc`** (`light_gap_trunc.h`, `light_gap_trunc.cpp`):
  - Exploits the known-MSB gap ($|x| < 2^{62}$, matching PriX's `_sigma_ars_eval_jit`) to use a single $f$-bit `LightDCFBit` key (**376–408 B/elem**, 16 AES calls).

---

## 3. Benchmark Incompleteness, Discrepancies & Follow-Up Lineage

1. **Simplified BERT Architecture (`benchmarks/bert.cpp`, `benchmark_inference/light_bert.cpp`)**:
   - **Omitted `LayerNorm`**: `layernorm()` literally executes `return x;` (a no-op).
   - **Substituted Activations**: `GeLU` is replaced by MPCFormer's quadratic $0.125x^2 + 0.25x + 0.5$ (1 Mul + 1 ARS); `Softmax` replaces $\exp$ with $\text{ReLU}(x) / \sum \text{ReLU}(x)$.
   - **Scalar CPU Eigen GEMMs & Unmasked Weights**: Model weights are entered as dynamic `SERVER` inputs (`input.cpp`), executing 4 scalar CPU `__uint128_t` Eigen GEMMs + 1 `64×64` GEMM per linear layer (`OMP_NUM_THREADS=4` on AMD EPYC 7742) and opening output-sized $\hat{Z}$.
2. **End-to-End Numbers & Discrepancy**:
   - Shark reports CNN speedups of 11–115× LAN / 31–2352× WAN and 4.2–320× less comm over Escudero et al. (CRYPTO 2020) (e.g., VGG16: 66.70 s LAN, 3,000.91 MB online, 34,852 MB prep, 76 rounds), and BERT-base ($L=128$) at **41 s LAN / 2.7 GB**.
   - LightShark Table 6 measures Shark BERT-base at **50.58 s LAN / 160.7 s WAN, 1.43 GB online, 50.5 GB offline (477.3 s dealer)** vs. LightShark at **18.8 s LAN / 107.9 s WAN, 1.38 GB online, 15.88 GB offline (75.1 s dealer)** and passive GPU SIGMA at **3.08 s LAN, 0.99 GB online, 12.83 GB offline**.
3. **Follow-Up & Citing Works (2025–2026)** (see [`malicious_fss_landscape.md`](malicious_fss_landscape.md) for full survey):
   - **VIGOR-DFA** (Xue et al., [arXiv 2610.04818](https://arxiv.org/html/2610.04818v1)): Generates SHARK-style authenticated correlations inside trusted hardware modules to avoid shipping/storing multi-tens-of-GB dealer files (modeling 37.6 GB offline for BERT-base).
   - **CAVERN** (IEEE S&P 2026): Honest-majority malicious $(2+1)$-PC over $\mathbb{Z}_{2^n}$ via DPF.
   - **VeriFSS** (Xue et al., [ePrint 2026/1697](https://eprint.iacr.org/2026/1697)): Dealer-free 2PC certified DPF/DCF keygen (+5.4% key size at $n=16$, 1,282 B certification traffic, 1-bit selective-failure leakage; no ML benchmarks).
   - **Mosformer** ([ePrint 2025/1510](https://eprint.iacr.org/2025/1510), CCS 2025), **SMASH** (USENIX Security 2026), **ObliviGate** (IEEE TSC 2026), **FuseFSS** ([arXiv 2606.09551](https://arxiv.org/html/2606.09551)), **Silenzio** (arXiv 2504.17785).

---

## 4. Upstream Cryptographic Bugs & Implementation Defects

### Bug 1: Global MAC Key Recovery from ~2 `daBit` Shares
- **Files**: `shark/src/protocols/common.cpp:147-205`, `shark/src/protocols/init.cpp:595-600`, `LightShark/common.cpp:113-171`.
- **Root Cause**: `randomize(span<u128>)` only populates the lower 64 bits:
  ```cpp
  void randomize(span<u128> a) {
      for (auto& x : a) {
          x = (u128)prng.get<u64>(); // BUG: high 64 bits are left 0!
      }
  }
  ```
  In `send_authenticated_ashare`, `share_0` and `share_0_tag` have `high64 == 0`, and `init.cpp` samples `ring_key_0` and `ring_key_1` as 64-bit integers (`ring_key = ring_key_0 + ring_key_1`).
- **Exploit**: In `LightGapTrunc` (`light_gap_trunc.cpp:1078`), the dealer deals a `daBit` arithmetic share $x \in \{0, 1\}$. Client (`party == 1`) receives:
  $$\text{share\_1\_tag} = \text{ring\_key} \cdot (\text{share\_0} + \text{share\_1}) - \text{share\_0\_tag} \pmod{2^{128}}$$
  Because `high64(share_0_tag) == 0` and `high64(share_0) == 0`, the upper 64 bits satisfy:
  $$\text{high64}(\text{share\_1\_tag}) \equiv \text{ring\_key} \cdot \text{high64}(\text{share\_1}) + \delta \pmod{2^{64}}, \quad \delta \in \{-1, 0, 1\}$$
  Taking $((\text{high64}(\text{share\_1}) + 1) \bmod 2^{64})$ odd yields $\text{ring\_key} \bmod 2^{64}$ up to 3 candidates; ~2 `daBit` shares uniquely recover the full `ring_key`.

### Bug 2: Deterministic PRG Seeds & Zero-Entropy `batch_check` Coin Toss
- **Files**: `shark/src/protocols/init.cpp` (`0xdeadbeef`, `::rand()`), `shark/src/protocols/common.cpp:501-520`, `LightShark/common.cpp:444-463`.
- **Root Cause**: Dealer PRG is seeded with `0xdeadbeef`; evaluators seed `prngGlobal` from `::rand()` without `srand()`. In `commit_and_exchange`, the commitment nonce `r` is never transmitted and each party checks the peer's digest against its *own* nonce—succeeding only because `r_prng == peer_r_prng`, which forces `prng_seed = r_prng ^ peer_r_prng = ZeroBlock` (`0`) on every honest run and makes all `batch_check` weights predictable.

### Bug 3: Boolean MAC Soundness & Missing `clmul`
- **Files**: `shark/src/crypto/dcfbit.cpp:320-330`, `LightShark/lightdcf.cpp:410-425`, `common.cpp`.
- **Root Cause**: Shark truncates Boolean MAC tags to 40 bits while XORing with 64-bit keys, and both repos accumulate Boolean `batch_check` linear combinations using 64-bit integer addition rather than $\mathbb{F}_{2^{64}}$ carry-less multiplication (`clmul`), destroying MAC soundness. Both also transmit unpacked bits (`1 B/bit` vs. PriX's `0.125 B/bit`).

### Bug 4: Unread Dead Block in `LightDCFBitKey`
- **Files**: `LightShark/lightdcf.cpp:681, 713`.
- **Root Cause**: `LightDCFBitKey` allocates and serializes `bin + 2` 128-bit blocks, leaving `k[bin + 1]` unread. PriX's Half-Tree layout uses the clean `16*(n+1)` bytes.

---

## 5. Verification Script: Constructive MAC Key Recovery on Upstream C++

```python
import secrets

M64 = (1 << 64) - 1
M128 = (1 << 128) - 1

# Simulate upstream init.cpp: 64-bit ring_key shares
rk0 = secrets.randbits(64)
rk1 = secrets.randbits(64)
ring_key = (rk0 + rk1) & M128

cands = None
while cands is None or len(cands) > 1:
    x = secrets.randbits(1)  # daBit bit value in {0, 1}
    # Simulate upstream randomize(u128) leaving high 64 bits zero
    s0 = secrets.randbits(64)
    s0_tag = secrets.randbits(64)
    h1 = secrets.randbits(64)
    s1 = (h1 << 64) | ((x - s0) & M64)
    s1_tag = (ring_key * ((s0 + s1) & M128) - s0_tag) & M128

    H = (h1 + 1) & M64
    if H % 2 == 0:
        continue
    invH = pow(H, -1, 1 << 64)
    hi_tag = s1_tag >> 64
    cur = {
        (
            ((1 if ((hi_tag - d) * invH & M64) < rk1 else 0) << 64)
            | (((hi_tag - d) * invH) & M64)
        )
        for d in (-1, 0, 1)
    }
    cands = cur if cands is None else (cands & cur)

assert cands == {ring_key}
print("[OK] Recovered exact upstream ring_key uniquely from 2 daBit shares!")
```

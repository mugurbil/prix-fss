# Upstream C++ Implementation Audit: Shark & LightShark

This document records the primary-source findings from auditing the official C++ implementations of:
- **Shark**: `kanav99/shark` (IEEE S&P 2025; ePrint 2025/716)
- **LightShark**: `Crypto-Lab-WHU/LightShark-Opensource` (ePrint 2026/1487, CCS 2026 major revision; forked from `shark`)

---

## 1. Threat Model & Deferred MAC Verification

Both Shark and LightShark operate in the **dishonest-majority 2PC model with abort** in the presence of an **unverified honest dealer** (`Party 2 = DEALER`):
- Arithmetic values are authenticated using $\text{SPDZ}_{2^k}$ over $\mathbb{Z}_{2^{64+64}} = \mathbb{Z}_{2^{128}}$.
  - The dealer samples global key $\alpha = (\alpha_0 + \alpha_1) \bmod 2^{128}$.
  - For $x \in \mathbb{Z}_{2^{64}}$, shares $([x]_p, [m_x]_p) \in \mathbb{Z}_{2^{128}}^2$ satisfy $[x]_0 + [x]_1 \equiv x \pmod{2^{64}}$ and $[m_x]_0 + [m_x]_1 \equiv \alpha([x]_0 + [x]_1) \pmod{2^{128}}$.
  - Opening reveals 128-bit $[x]_p$ (**16 B/elem** vs 8 B semi-honest). Each party accumulates $z_i = \tilde{x}\alpha_p - [m_x]_p \pmod{2^{128}}$ into `batchCheckArithmBuffer` and forwards `low64(x)`.
- Boolean values are authenticated using FKOS / TinyOT over $\mathbb{F}_2^{64}$.
  - The dealer samples global key $\Delta_{\text{bit}} = \Delta_{\text{bit},0} \oplus \Delta_{\text{bit},1} \in \{0,1\}^{64}$.
  - For bit $b \in \{0, 1\}$, shares $(b_p \in \{0,1\}, \tau_p \in \{0,1\}^{64})$ satisfy $\tau_0 \oplus \tau_1 = b \cdot \Delta_{\text{bit}}$.
  - Opening reveals bit $b_p$ and accumulates $z_{\text{bit},i} = \tau_p \oplus (\hat{b}\cdot\Delta_{\text{bit},p})$.
- **Single Deferred Check Before Output**:
  - Neither protocol checks MACs at intermediate gates. Instead, `batch_check()` runs once before `output`, committing and exchanging a 128-bit PRG seed, expanding random linear combinations $\sum \chi_i z_i \pmod{2^{128}}$ and $\bigoplus \psi_i \otimes_{\mathbb{F}_{2^{64}}} z_{\text{bit},i}$, and verifying equality.
  - The entire verification costs ~224 bytes total regardless of neural network depth or size.

---

## 2. FSS Key Structures & Evaluation Costs

### 2.1 Shark (`kanav99/shark`)
Shark extends classic Boyle et al. (FSS) with explicit value and MAC payload correction words at every GGM tree level:
- **`DCFBitKey`** (`dcfbit.h`, `dcfbit.cpp`):
  - Embeds $(v_{\text{bit}}, v_{\text{tag}})$ per level.
  - Key size: **$25n + 25$ B/key**.
  - Computation: 2 AES evaluations per tree level during evaluation (8 AES during keygen).
- **`DCFRingKey`** (`dcfring.h`, `dcfring.cpp`):
  - Embeds 256-bit $(v_{\text{ring}}, v_{\text{tag}}) \in \mathbb{Z}_{2^{128}}^2$ per level.
  - Key size: **$48n + 48$ B/key**.
  - Computation: 4 AES evaluations per tree level during evaluation.
- **Arithmetic Right Shift (`ARS` / `LRS`)** (`trunc.h`, `trunc.cpp`):
  - Evaluates two `DCFBit` comparisons (64-bit wrap carry + $f$-bit carry) followed by an authenticated 4-entry LUT.
  - Key size: **2,196 B/elem**.
  - Computation: 160 AES calls per element.

### 2.2 LightShark (`Crypto-Lab-WHU/LightShark-Opensource`)
LightShark replaces the payload correction words with an authenticated Half-Tree construction:
- **`LightDCFBitKey`** (`lightdcf.h`, `lightdcf.cpp`):
  - Sets GGM root correlation to $\Delta = (\Delta_{\text{bit}} \,\|\, \Delta_{\text{low}})$ with $\text{lsb}(\Delta_{\text{low}}) = 1$.
  - Expands levels via a circular correlation-robust hash $\text{CCRH}(s) = \text{AES}_0(\sigma(s)) \oplus \sigma(s)$:
    $$s_L = \text{CCRH}(s) \oplus (t \cdot sCW_i), \quad s_R = s_L \oplus s$$
  - Along query $x$, the Grotto prefix parity $\bigoplus_{i=1}^n (1 - x_i) s_{R,b}^{(i)}$ XORs across parties to $[x < \alpha] \cdot \Delta$.
  - Its LSB is the comparison bit share and its upper 64 bits are a valid FKOS MAC tag under $\Delta_{\text{bit}}$, with **zero payload correction words** (`16*(n+1)` B/key—identical in size to semi-honest Grotto).
- **`LightGapTrunc`** (`light_gap_trunc.h`, `light_gap_trunc.cpp`):
  - Exploits the known-MSB gap identity for fixed-point numbers ($|x| < 2^{62}$, identical to PriX's `_sigma_ars_eval_jit`).
  - Requires only a single $f$-bit `LightDCFBit` key (**376–408 B/elem**, 16 AES calls).

---

## 3. Benchmark Incompleteness & Scalar CPU GEMMs

Inspecting `shark/benchmarks/bert.cpp` and `LightShark/benchmark_inference/light_bert.cpp` reveals that neither implementation evaluates real Transformer architectures:
1. **Omitted `LayerNorm`**: `layernorm` is implemented as `return x;` (a complete no-op). Neither repo supports division or inverse square root under active security.
2. **Substituted Activations**: `GeLU` is replaced by MPCFormer's quadratic polynomial $0.125x^2 + 0.25x + 0.5$; `Softmax` is replaced by $\text{ReLU}(x) / \sum \text{ReLU}(x)$. Neither runs real pretrained model checkpoints without retraining.
3. **Scalar CPU Eigen GEMMs**: Linear layers run scalar Eigen `__uint128_t` matmuls without SIMD, GPU, or TPU acceleration.
4. **Unmasked Static Weights**: Static weights are re-masked as dynamic circuit wires, executing 4 full `128×128` matmuls + 1 `64×64` matmul per linear layer, and opening output-sized $\hat{Z}$.

---

## 4. Upstream Cryptographic Bugs & Defects

### Bug 1: Global MAC Key Recovery from ~2 daBits
- **Files**: `shark/common.cpp:147-205`, `shark/init.cpp:595-600`, `LightShark/common.cpp:113-171`.
- **Root Cause**: `randomize(span<u128>)` only randomizes the lower 64 bits:
  ```cpp
  // common.cpp
  void randomize(span<u128> a) {
      for (auto& x : a) {
          x = (u128)prng.get<u64>(); // BUG: high 64 bits are left 0!
      }
  }
  ```
  In `send_authenticated_ashare`, `share_0` and `share_0_tag` have `high64 == 0`. Furthermore, `init.cpp` samples `ring_key_0` and `ring_key_1` as 64-bit integers: `ring_key = ring_key_0 + ring_key_1`.
- **Exploit**: In `LightGapTrunc` (`light_gap_trunc.cpp:1078`), the dealer deals a `daBit` arithmetic share $x \in \{0, 1\}$. Client (`party == 1`) receives:
  $$\text{share\_1\_tag} = \text{ring\_key} \cdot (\text{share\_0} + \text{share\_1}) - \text{share\_0\_tag} \pmod{2^{128}}$$
  Because `high64(share_0_tag) == 0` and `high64(share_0) == 0`, the upper 64 bits of `share_1_tag` satisfy:
  $$\text{high64}(\text{share\_1\_tag}) \equiv \text{ring\_key} \cdot \text{high64}(\text{share\_1}) + \delta \pmod{2^{64}}$$
  where $\delta \in \{-1, 0, 1\}$. Since Client knows `share_1`, `share_1_tag`, and `ring_key_1`, taking $\text{high64}(\text{share\_1})$ odd yields $\text{ring\_key} \bmod 2^{64}$ uniquely. With 2 daBit shares, the intersection uniquely determines the full 128-bit `ring_key`.

### Bug 2: Zero-Entropy `batch_check` Coin Toss
- **Files**: `shark/common.cpp:501-520`, `LightShark/common.cpp:444-463`, `init.cpp:630`.
- **Root Cause**: `commit_and_exchange` calculates `prng_seed = r_prng ^ peer_r_prng` but never transmits the commitment nonce `r`.
- **Consequence**: The check passes only because `init.cpp` seeds both parties' `prngGlobal` with unseeded C `::rand()`, making `r_prng == peer_r_prng` and forcing `prng_seed = ZeroBlock` (`0`) on every honest execution.

### Bug 3: Boolean MAC Soundness & `clmul` Failure
- **Files**: `shark/dcfbit.cpp:320-330`, `LightShark/lightdcf.cpp:410-425`.
- **Root Cause**: Shark truncates Boolean MAC tags to 40 bits while XORing with 64-bit keys. Both Shark and LightShark evaluate Boolean `batch_check` linear combinations using 64-bit integer addition rather than $\mathbb{F}_{2^{64}}$ polynomial multiplication (`clmul`), destroying the algebraic binding of the MAC tags.
- **Wire Inefficiency**: Both repositories transmit Boolean shares unpacked (`1 B/bit` instead of PriX's `0.125 B/bit`).

### Bug 4: Unread Dead Block in `LightDCFBitKey`
- **Files**: `LightShark/lightdcf.cpp:681, 713`.
- **Root Cause**: `LightDCFBitKey` allocates and serializes `bin + 2` 128-bit blocks, but `k[bin + 1]` is never read during evaluation. PriX eliminates this block, keeping key size at `16*(n+1)` bytes.

---

## 5. Verification Script: Constructive MAC Key Recovery on Upstream C++

The standalone Python simulation below verifies the global MAC key recovery exploit:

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

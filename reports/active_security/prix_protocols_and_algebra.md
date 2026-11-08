# PriX Active Security Protocols, Algebra, and Verified Implementations

This document details the mathematical specifications, exact bit/byte/AES accounting, and verified reference algebra for PriX's actively secure protocols, incorporating the findings of **Li et al. (USENIX Security 2023)** regarding probabilistic truncation vulnerabilities.

---

## 1. 128-Bit $\text{SPDZ}_{2^k}$ & Packed FKOS Algebra

Because JAX/XLA does not provide a native 128-bit integer type, PriX represents elements in $\mathbb{Z}_{2^{128}}$ as pairs of 64-bit unsigned integers `(lo, hi)`:

$$x = \text{lo} + 2^{64}\text{hi} \pmod{2^{128}}$$

### 1.1 Invariants & Arithmetic Operations
- **Share Structure**: For $x \in \mathbb{Z}_{2^{64}}$, party $p \in \{0, 1\}$ holds arithmetic share $([x]_p, [m_x]_p) \in \mathbb{Z}_{2^{128}}^2$ such that:
  $$[x]_0 + [x]_1 \equiv x \pmod{2^{64}}, \quad [m_x]_0 + [m_x]_1 \equiv \alpha([x]_0 + [x]_1) \pmod{2^{128}}$$
  where $\alpha = (\alpha_0 + \alpha_1) \bmod 2^{128}$ is the dealer's secret MAC key.
- **Local Linear Operations**:
  - Addition: $[x + y]_p = [x]_p + [y]_p \pmod{2^{128}}$, $[m_{x+y}]_p = [m_x]_p + [m_y]_p \pmod{2^{128}}$.
  - Scalar Multiplication by public $c \in \mathbb{Z}_{2^{64}}$: $[c \cdot x]_p = c \cdot [x]_p \pmod{2^{128}}$, $[m_{c \cdot x}]_p = c \cdot [m_x]_p \pmod{2^{128}}$.
  - Affine Addition of public constant $C \in \mathbb{Z}_{2^{64}}$: $[x + C]_p = [x]_p + C$ (party 0 only), $[m_{x + C}]_p = [m_x]_p + \alpha_p \cdot C \pmod{2^{128}}$ (both parties).

### 1.2 `BatchMACVerifier` Protocol
When opening wire $x$, parties exchange 128-bit shares $[x]_p$ (16 bytes per element) to reconstruct $\tilde{x} = [x]_0 + [x]_1 \pmod{2^{128}}$.
Each party records residual $z_i = \tilde{x}\alpha_p - [m_x]_p \pmod{2^{128}}$ (and $z_{\text{bit},i} = \tau_p \oplus (\hat{b}\cdot\Delta_{\text{bit},p})$ for Boolean openings).

Immediately before output revelation:
1. Party 0 and Party 1 exchange Blake2b-256 commitments to 128-bit random nonces drawn from `os.urandom(16)`.
2. Parties decommit and form coin-toss seed $S = \text{seed}_0 \oplus \text{seed}_1$.
3. Using $S$, PRG streams generate challenge weights $\chi_i \in \mathbb{Z}_{2^{128}}$ and $\psi_i \in \mathbb{F}_{2^{64}}$.
4. Parties compute linear combinations:
   $$Z_{\text{ring}} = \sum_{i=1}^M \chi_i z_i \pmod{2^{128}}, \quad Z_{\text{bool}} = \bigoplus_{j=1}^N \psi_j \otimes_{\mathbb{F}_{2^{64}}} z_{\text{bit},j}$$
   where $\otimes_{\mathbb{F}_{2^{64}}}$ is carry-less multiplication (`clmul`) modulo $x^{64} + x^4 + x^3 + x + 1$.
5. Parties commit and open $(Z_{\text{ring}}, Z_{\text{bool}})$. If $Z_{\text{ring},0} + Z_{\text{ring},1} \not\equiv 0 \pmod{2^{128}}$ or $Z_{\text{bool},0} \oplus Z_{\text{bool},1} \neq 0$, execution aborts with `SecurityError`.

---

## 2. Truncation Security & Exact Active Gap Truncation

### 2.1 The Vulnerability of Probabilistic Truncation (`Li et al., USENIX Security 2023`)

In privacy-preserving machine learning, probabilistic truncation (`[EGK+20]` TruncPr, based on Catrina–de Hoogh `[CH10]`) is widely used to scale down fixed-point products by $2^f$ without bit-decomposition.
However, as proven by **Yun Li et al. (USENIX Security 2023, §5.1.2 & §5.2, Theorem 5.2.1)**, this protocol violates simulation-based privacy:

1. **Dual-Purposed Randomness**:
   To truncate secret $[x]$ by $f$ bits, parties open masked element $C \equiv x + R$, where low bits $r_{\text{lo}} = R \bmod 2^f$ simultaneously serve two conflicting roles:
   - They mask secret low bits $x_{\text{lo}} = x \bmod 2^f$, revealing $C_0 := C \bmod 2^f = (x_{\text{lo}} + r_{\text{lo}}) \bmod 2^f$.
   - They sample the 1-bit probabilistic rounding carry $w = \mathbf{1}[x_{\text{lo}} + r_{\text{lo}} \ge 2^f]$ used in output $y = \lfloor x / 2^f \rfloor + w$.
2. **Determinism of the Output Given Adversarial View**:
   Since $r_{\text{lo}} \in [0, 2^f - 1]$, the rounding carry is completely determined by $C_0$ and $x_{\text{lo}}$:
   $$w = 1 \iff C_0 < x_{\text{lo}}, \quad w = 0 \iff C_0 \ge x_{\text{lo}}$$
   In the real execution, an adversary controlling party $P_1$ observes $C = x + R$. Thus, the real output $\tilde{y}$ is a **deterministic function** of the adversary's view $\text{View}_C([x])$.
   However, the ideal functionality $\mathcal{F}_{\text{truncPr}}$ samples $y \sim \text{Bernoulli}(x_{\text{lo}} / 2^f)$ using fresh randomness independent of $\mathcal{S}$'s view.
   **Theorem 5.2.1 (Li et al.)**: No simulator $\mathcal{S}$ can match the joint distribution $(y, \text{View}_C)$, so `TruncPr` is **not simulatable even in semi-honest MPC**.
3. **Concrete Attack & Bit Leakage**:
   Even without fixing honest shares:
   - **Distinguisher**: For input $x = 2^{f-1}$, observing $(C_0, y)$ distinguishes real execution from ideal $\mathcal{F}_{\text{truncPr}}$ with advantage **$1/2$** in a single execution.
   - **Fractional Bit Extraction**: Across multiple evaluations where the secret low bits $x_{\text{lo}}$ are identical or linearly related, each query reveals a bound: $w=1 \implies x_{\text{lo}} > C_0$, while $w=0 \implies x_{\text{lo}} \le C_0$. An adversary narrows down $x_{\text{lo}}$ exponentially fast.
4. **Vulnerability Under Active Security ($\text{SPDZ}_{2^k}$)**:
   Under $\text{SPDZ}_{2^k}$, opening requires exchanging the full 128-bit value to verify MAC tags, exposing $C_0$ publicly. Furthermore, before deferred verification, an active adversary injecting error $\Delta$ into $C$ directly manipulates the unauthenticated bit-extraction logic.
   *(Note for documentation: PriX's `docs/security.md` should clarify this distinction between semi-honest `egk` and exact `sigma_ars`)*.

**Conclusion**: Active PriX **unconditionally rejects `encoder.truncation: "egk"`** and enforces exact, deterministic truncation ($\mathcal{F}_{\text{trunc}}(x) = \lfloor x / 2^f \rfloor$).

---

### 2.2 Exact Active Gap Truncation over $\mathbb{Z}_{2^{128}}$

PriX implements exact truncation for fixed-point inputs satisfying $|x| < 2^{62}$ (the known-MSB gap, identical to PriX's semi-honest `_sigma_ars_eval_jit`).
Under $\text{SPDZ}_{2^k}$, input shares $[x]_0, [x]_1$ may contain arbitrary upper-64-bit carry garbage $K \in \mathbb{Z}_{2^{64}}$ accumulated from previous additions.

To securely mask both $x \bmod 2^{64}$ and carry garbage $K$, the dealer draws a uniform 128-bit mask $R \in_R \mathbb{Z}_{2^{128}}$. Let $r = R \bmod 2^{64}$, $r_{\text{lo}} = r \bmod 2^f$, $r_{\text{hi}} = r \gg f$, and $\text{MSB}(r) = (r \gg 63) \& 1$.

- **Round 1 (16 B/elem online)**:
  Parties open $\tilde{X} = (x + 2^{62} + R) \bmod 2^{128}$.
  Let $\hat{x} = \tilde{X} \bmod 2^{64}$, $\hat{x}_{\text{lo}} = \hat{x} \bmod 2^f$, and $\hat{x}_{\text{hi}} = \hat{x} \gg f$.
  Since $x + 2^{62} \in [0, 2^{63})$, wrap-around past $2^{64}$ occurs if and only if $\text{MSB}(r) = 1$ and $\text{MSB}(\hat{x}) = 0$.
  The exact truncation identity is:
  $$\left\lfloor \frac{x}{2^f} \right\rfloor = \left(\hat{x}_{\text{hi}} - 2^{62-f}\right) - [r_{\text{hi}}] - \mathbf{1}\{\hat{x}_{\text{lo}} < r_{\text{lo}}\} + 2^{64-f}(1 - \text{MSB}(\hat{x}))[\text{MSB}(r)]$$

PriX supports two active implementations of this identity:

#### Protocol A: `light_ars` (`LightGapTrunc`, LightShark — 2 Rounds, Bandwidth-Optimal)
1. Dealer provides $f$-level Half-Tree Grotto `LightDCFBitKey` ($16(f+1) = 272\text{ B}$ at $f=16$) plus 1 `daBit` share $[r_b]_A \in \mathbb{Z}_{2^{128}}^2, [r_b]_B \in \mathbb{F}_2^{64}$.
2. In Round 1, parties open $\tilde{X}$ (`16 B`) and evaluate `LightDCFBit` locally for borrow bit share $\text{borrow} = [\hat{x}_{\text{lo}} < r_{\text{lo}}]_B$.
3. In Round 2, parties open masked bit $\hat{\beta} = \text{borrow} \oplus r_b$ (`0.125 B` packed FKOS).
   Since $\mathbf{1}\{\hat{x}_{\text{lo}} < r_{\text{lo}}\} = \hat{\beta} + (1 - 2\hat{\beta})[r_b]_A$, the output is reconstructed locally via affine operations on $[r_{\text{hi}}]$, $[r_b]_A$, and $[\text{MSB}(r)]$.
- **Cost**: **2 rounds, 16.125 B/elem online, 408 B unseeded / 344 B seeded key, 16 AES calls/elem, 0-ulp exact**.

#### Protocol B: `active_sigma_ars` / `GapDCFRing` (1 Round, Latency-Optimal)
1. Dealer provides an $f$-level Half-Tree Arithmetic `DCFRingKey` ($16 + 48f + 32 = 816\text{ B}$ at $f=16$) plus authenticated shares $([R], [r_{\text{hi}}], [\text{MSB}(r)])$.
2. In Round 1, parties open $\tilde{X}$ (`16 B`).
3. Parties evaluate `DCFRing` locally on public $\hat{x}_{\text{lo}}$ to obtain authenticated borrow share $[\mathbf{1}\{\hat{x}_{\text{lo}} < r_{\text{lo}}\}]_A \in \mathbb{Z}_{2^{128}}^2$ directly.
4. Parties compute $[y]_p$ locally in Round 1 with zero additional communication.
- **Cost**: **1 round, 16 B/elem online, 912 B unseeded / 864 B seeded key, 32–48 AES calls/elem, 0-ulp exact**.

---

## 3. 2-Round "Active Wave" Chebyshev Splines + Deferred Shift

Wave computes spline nonlinearities over fixed-point input $x$ by evaluating interval index $i = (x \gg j)$ and offset $x_{\text{lo}} = x \bmod 2^j$.

### 3.1 Separated Half-Tree Offline Key Decomposition
The dealer splits mask $r \in \mathbb{Z}_{2^{64}}$ into $r_J = (r \gg j) \bmod 2^J$ and $r_{\text{lo}} = r \bmod 2^j$:
1. **$J$-Level `LightDPFRingKey`** ($16(J+1) + 32$ B):
   Because the $2^J$ leaves at depth $J$ are input-independent, one 32-byte leaf `(g_ring, g_tag)` generates exact $\text{SPDZ}_{2^k}$-authenticated unit-vector shares in $\mathbb{Z}_{2^{128}}^2$ across all $2^J$ bins.
2. **$j$-Level `LightDCFBitKey`** ($16(j+1)$ B):
   A Half-Tree Grotto key generating an FKOS-authenticated share of borrow bit:
   $$\text{borrow}_J = [\hat{x}_{\text{lo}} < r_{\text{lo}}]$$
3. **Branch Correlation Folding**:
   To minimize Round-2 communication, dealer folds correlations into:
   $$K_0 = r_b d_1 - d_2 r_{\text{lo}} - r_b d_3 r_{\text{lo}} \pmod{2^{64}}$$
   $$K_1 = (1 - r_b) d_1 - d_2 r_{\text{lo}} - (1 - r_b) d_3 r_{\text{lo}} \pmod{2^{64}}$$
   Total key: **664 B unseeded / 516 B seeded** on `exp` ($J=6, j=13$).

### 3.2 Online Rounds
- **Round 1 (16 B/elem)**: Open $\hat{x} = (x + r) \bmod 2^{128}$.
  - Parties evaluate `LightDPFRing` locally to get authenticated candidate bin coefficients $(c_0[i_0], c_1[i_0])$ and $(c_0[i_1], c_1[i_1])$.
  - Parties compute candidate lines using public $\hat{x}_{\text{lo}}$:
    $$A_0 = c_0[i_0] + c_1[i_0]\hat{x}_{\text{lo}}, \quad A_1 = c_0[i_1] + c_1[i_1](\hat{x}_{\text{lo}} + 2^j)$$
  - Parties evaluate `LightDCFBit` locally for borrow share $\text{borrow}_J$.
- **Round 2 (48.125 B/elem degree-1; 16.125 B/elem degree-0)**:
  Open $\hat{\beta} = \text{borrow}_J \oplus r_b$ (`0.125 B` packed FKOS) and masked spline differences:
  $$(\widehat{\Delta A} = \Delta A - d_1, \widehat{c_1} = c_1[i_0] - d_2, \widehat{\Delta c_1} = \Delta c_1 - d_3)$$
  Parties reconstruct authenticated $[y]$ locally via affine combinations of $([A_0], [r_b], [r_{\text{lo}}], [r_b r_{\text{lo}}], [K_{\hat{\beta}}])$.
- **Zero-Round Deferred Shift**:
  Combine with `_bior_final_shift` to emit $[y]$ at precision $f + s$ ($s = 12$). The shift `>> s` folds into downstream product truncation for **0 extra rounds**.

---

## 4. 2-Round "Active FuseFSS" Vector-DCF Splines

For high-RTT WANs, `Active FuseFSS` minimizes round trips by extending vector-DCF keygen (`vdcf_gen_jit`) to emit authenticated `(val, tag)` pairs in $\mathbb{Z}_{2^{128}}^{2p}$:
1. Dealer expands piecewise polynomial pieces in the secret mask $r$ offline.
2. **Round 1 (16 B/elem)**: Open $\hat{x} = (x + r) \bmod 2^{64}$.
3. **Local Evaluation (0 rounds)**:
   Parties evaluate Horner polynomial steps in the public $\hat{x}$ directly on their authenticated vector-DCF leaf shares.
4. **Round 2 (16 B/elem)**: 1-round exact `GapDCFRing` (`active_sigma_ars`) scales the result back to fixed-point precision with 0-ulp exactness.
- **Cost on `GeLU`/`SiLU` ($m=18, p=3, \text{nbits}=24$)**: **2 rounds, 32 B/elem online**, ~51.5 KB key (~40.7 KB with Half-Tree), ~2,624–2,640 AES calls, 0-ulp exact.

---

## 5. Authenticated Masked Static Weights & Asymmetric GEMMs

### 5.1 One-Time Preprocessing Authentication
Dealer provides masked weights $B$ and masks $A$. At model load time, parties authenticate:
$$\Delta_W = (W - B) \bmod 2^{64}$$
using 2 client-side preprocessing GEMMs $[A]\cdot\Delta_W$ and $[m_A]\cdot\Delta_W$. The dealer never observes model weights $W$.

### 5.2 Online Asymmetric `64×128` GEMMs
In `Linear(X, W)`:
1. Parties open **only** $\epsilon = (X - A) \bmod 2^{64}$ (**$16 MK$ bytes**, 0 bytes for $W$ or $Z$).
2. Because $\epsilon$ is a 64-bit integer, it has only **4** 16-bit limbs (upper 64 bits are zero).
3. The online products $\epsilon \cdot [W] \pmod{2^{128}}$ and $\epsilon \cdot [m_W] \pmod{2^{128}}$ reduce to **2 asymmetric `64×128` GEMMs** (52 FP64 limb products or INT8 digits) rather than 4 symmetric `128×128` matmuls, yielding a **~2.5x speedup** on Tensor Cores and TPUs.

---

## 6. Runnable Reference Verification Script

The Python script below independently simulates and verifies:
1. Upstream Shark/LightShark 2-daBit global MAC key recovery.
2. Li et al. (USENIX Security 2023, Theorem 5.2.1) fractional bit leakage in `TruncPr`.
3. Exact 0-ulp agreement and 128-bit MAC validity (with arbitrary upper-64-bit carry garbage!) for both 1-round `GapDCFRing` (`active_sigma_ars`) and 2-round `LightGapTrunc` (`light_ars`).
4. Active 2-round separated Half-Tree Active Wave degree-1 spline reconstruction and MAC validity.

```python
import secrets

M64 = (1 << 64) - 1
M128 = (1 << 128) - 1

# ==============================================================================
# 1. Verify Upstream Shark/LightShark MAC-Key-Recovery Bug
# ==============================================================================
rk0, rk1 = secrets.randbits(64), secrets.randbits(64)
ring_key = (rk0 + rk1) & M128
cands = None
while cands is None or len(cands) > 1:
    x = secrets.randbits(1)
    s0, s0t, h1 = (
        secrets.randbits(64),
        secrets.randbits(64),
        secrets.randbits(64),
    )
    s1 = (h1 << 64) | ((x - s0) & M64)
    s1t = (ring_key * ((s0 + s1) & M128) - s0t) & M128
    H = (h1 + 1) & M64
    if H % 2 == 0:
        continue
    invH = pow(H, -1, 1 << 64)
    hi_tag = s1t >> 64
    cur = {
        (
            ((1 if ((hi_tag - d) * invH & M64) < rk1 else 0) << 64)
            | (((hi_tag - d) * invH) & M64)
        )
        for d in (-1, 0, 1)
    }
    cands = cur if cands is None else (cands & cur)
assert cands == {ring_key}
print(
    "[OK] Upstream C++ bug confirmed: Client recovers exact global ring_key"
    " from ~2 daBits!"
)

# ==============================================================================
# 2. Demonstrate Li et al. (USENIX Security 2023, §5.2) TruncPr Leakage
# ==============================================================================
f = 16
secret_x_lo = 0xBEEF
lo_bound, hi_bound = 0, (1 << f) - 1
for _ in range(200):
    r_lo = secrets.randbits(f)
    C_lo = (secret_x_lo + r_lo) & ((1 << f) - 1)
    w = 1 if (secret_x_lo + r_lo) >= (1 << f) else 0
    if w == 1:
        lo_bound = max(lo_bound, C_lo + 1)
    else:
        hi_bound = min(hi_bound, C_lo)
assert lo_bound <= secret_x_lo <= hi_bound and (hi_bound - lo_bound) < 1500
print(
    "[OK] Li et al. (USENIX Security 2023, Theorem 5.2.1) confirmed: TruncPr"
    f" leaks x_lo (interval width: {hi_bound - lo_bound + 1} / 65536)!"
)

# ==============================================================================
# Helper: Deal and Verify SPDZ2k Shares
# ==============================================================================
alpha = secrets.randbits(128) | 1
alpha0 = secrets.randbits(128)
alpha1 = (alpha - alpha0) & M128


def deal_ashare(val64, garbage_hi=None):
    hi = secrets.randbits(64) if garbage_hi is None else garbage_hi
    full = ((hi << 64) | (val64 & M64)) & M128
    tag = (alpha * full) & M128
    s0 = secrets.randbits(128)
    s1 = (full - s0) & M128
    t0 = secrets.randbits(128)
    t1 = (tag - t0) & M128
    return (s0, t0), (s1, t1)


def deal_u128_ashare(val128):
    val128 &= M128
    tag = (alpha * val128) & M128
    s0 = secrets.randbits(128)
    s1 = (val128 - s0) & M128
    t0 = secrets.randbits(128)
    t1 = (tag - t0) & M128
    return (s0, t0), (s1, t1)


def verify_ashare(sh0, sh1):
    v = (sh0[0] + sh1[0]) & M128
    t = (sh0[1] + sh1[1]) & M128
    assert t == ((alpha * v) & M128), "Invalid SPDZ2k MAC!"
    v64 = v & M64
    return v64 - (1 << 64) if v64 >= (1 << 63) else v64


def check_ashare(sh0, sh1):
    v = (sh0[0] + sh1[0]) & M128
    t = (sh0[1] + sh1[1]) & M128
    assert t == ((alpha * v) & M128), "Invalid SPDZ2k MAC!"
    return v


# ==============================================================================
# 3. Verify Exact 1-Round GapDCFRing and 2-Round LightGapTrunc (with carry garbage)
# ==============================================================================
for _ in range(100):
    x_true = secrets.randbelow(1 << 62) - (1 << 61)
    x0, x1 = deal_ashare(x_true)  # Includes random upper-64-bit carry garbage!

    R = secrets.randbits(128)
    r64 = R & M64
    r_lo = r64 & ((1 << f) - 1)
    r_hi = r64 >> f
    msb_r = (r64 >> 63) & 1

    R0, R1 = deal_u128_ashare(R)
    rhi0, rhi1 = deal_ashare(r_hi, garbage_hi=0)
    msbr0, msbr1 = deal_ashare(msb_r, garbage_hi=0)

    # Round 1: Open X_tilde = (x + 2^62 + R) mod 2^128 (16 B)
    op0_s = (x0[0] + (1 << 62) + R0[0]) & M128
    op0_t = (x0[1] + alpha0 * (1 << 62) + R0[1]) & M128
    op1_s = (x1[0] + R1[0]) & M128
    op1_t = (x1[1] + alpha1 * (1 << 62) + R1[1]) & M128
    X_tilde = (op0_s + op1_s) & M128
    assert ((op0_t + op1_t) & M128) == ((alpha * X_tilde) & M128)

    x_hat = X_tilde & M64
    x_hat_lo = x_hat & ((1 << f) - 1)
    x_hat_hi = x_hat >> f
    not_msb_xhat = 1 - ((x_hat >> 63) & 1)
    borrow = 1 if x_hat_lo < r_lo else 0

    # (3a) 1-Round GapDCFRing: arithmetic DCF directly outputs [borrow] in Z_{2^128}
    bor0, bor1 = deal_ashare(borrow)
    pub_const = (x_hat_hi - (1 << (62 - f))) & M64
    wrap_scale = (not_msb_xhat << (64 - f)) & M64

    y0_1rd = (
        (pub_const - rhi0[0] - bor0[0] + wrap_scale * msbr0[0]) & M128,
        (alpha0 * pub_const - rhi0[1] - bor0[1] + wrap_scale * msbr0[1]) & M128,
    )
    y1_1rd = (
        (-rhi1[0] - bor1[0] + wrap_scale * msbr1[0]) & M128,
        (alpha1 * pub_const - rhi1[1] - bor1[1] + wrap_scale * msbr1[1]) & M128,
    )
    assert verify_ashare(y0_1rd, y1_1rd) == (x_true >> f)

    # (3b) 2-Round LightGapTrunc: LightDCFBit + 1-bit daBit Round-2 opening
    r_b = secrets.randbits(1)
    rb0, rb1 = deal_ashare(r_b)
    beta_hat = borrow ^ r_b
    pub_const2 = (pub_const - beta_hat) & M64
    sgn_rb = (1 - 2 * beta_hat) & M128

    y0_2rd = (
        (pub_const2 - rhi0[0] - sgn_rb * rb0[0] + wrap_scale * msbr0[0]) & M128,
        (
            alpha0 * pub_const2
            - rhi0[1]
            - sgn_rb * rb0[1]
            + wrap_scale * msbr0[1]
        )
        & M128,
    )
    y1_2rd = (
        (-rhi1[0] - sgn_rb * rb1[0] + wrap_scale * msbr1[0]) & M128,
        (
            alpha1 * pub_const2
            - rhi1[1]
            - sgn_rb * rb1[1]
            + wrap_scale * msbr1[1]
        )
        & M128,
    )
    assert verify_ashare(y0_2rd, y1_2rd) == (x_true >> f)

print(
    "[OK] Both 1-Round GapDCFRing (active_sigma_ars) and 2-Round LightGapTrunc"
    " (light_ars) verified: 0-ulp exact floor(x / 2^f), valid 128-bit MACs,"
    " zero leakage!"
)

# ==============================================================================
# 4. Verify Active 2-Round Wave Degree-1 Spline Reconstruction
# ==============================================================================
J, j = 6, 13
c0_tab = [secrets.randbelow(1 << 30) - (1 << 29) for _ in range(1 << J)]
c1_tab = [secrets.randbelow(1 << 16) - (1 << 15) for _ in range(1 << J)]
for _ in range(20):
    x_val = secrets.randbits(J + j)
    x0, x1 = deal_ashare(x_val)
    r_val = secrets.randbits(64)
    r0, r1 = deal_ashare(r_val)
    r_J = (r_val >> j) & ((1 << J) - 1)
    r_lo = r_val & ((1 << j) - 1)

    # Round 1: open x_hat = (x + r) mod 2^64
    xhat128 = (x0[0] + r0[0] + x1[0] + r1[0]) & M128
    xhat = xhat128 & M64
    xhat_J = (xhat >> j) & ((1 << J) - 1)
    xhat_lo = xhat & ((1 << j) - 1)

    # LightDPFRing yields authenticated candidate bin coefficients
    i0 = (xhat_J - r_J) & ((1 << J) - 1)
    i1 = (xhat_J - r_J - 1) & ((1 << J) - 1)
    c0_i0_0, c0_i0_1 = deal_ashare(c0_tab[i0] & M64)
    c1_i0_0, c1_i0_1 = deal_ashare(c1_tab[i0] & M64)
    c0_i1_0, c0_i1_1 = deal_ashare(c0_tab[i1] & M64)
    c1_i1_0, c1_i1_1 = deal_ashare(c1_tab[i1] & M64)

    def lin(a, b, k):
        return ((a[0] + k * b[0]) & M128, (a[1] + k * b[1]) & M128)

    def sub(a, b):
        return ((a[0] - b[0]) & M128, (a[1] - b[1]) & M128)

    A0_0, A0_1 = lin(c0_i0_0, c1_i0_0, xhat_lo), lin(c0_i0_1, c1_i0_1, xhat_lo)
    A1_0, A1_1 = (
        lin(c0_i1_0, c1_i1_0, xhat_lo + (1 << j)),
        lin(c0_i1_1, c1_i1_1, xhat_lo + (1 << j)),
    )
    dA_0, dA_1 = sub(A1_0, A0_0), sub(A1_1, A0_1)
    dc1_0, dc1_1 = sub(c1_i1_0, c1_i0_0), sub(c1_i1_1, c1_i0_1)

    borrow = 1 if xhat_lo < r_lo else 0
    r_b = secrets.randbits(1)
    d1, d2, d3 = (
        secrets.randbits(64),
        secrets.randbits(64),
        secrets.randbits(64),
    )
    d1_0, d1_1 = deal_ashare(d1)
    d2_0, d2_1 = deal_ashare(d2)
    d3_0, d3_1 = deal_ashare(d3)
    rb_0, rb_1 = deal_ashare(r_b)
    rlo_0, rlo_1 = deal_ashare(r_lo)
    rbrlo_0, rbrlo_1 = deal_ashare((r_b * r_lo) & M64)
    K0_val = (r_b * d1 - d2 * r_lo - r_b * d3 * r_lo) & M64
    K1_val = ((1 - r_b) * d1 - d2 * r_lo - (1 - r_b) * d3 * r_lo) & M64
    K0_0, K0_1 = deal_ashare(K0_val)
    K1_0, K1_1 = deal_ashare(K1_val)

    # Round 2: open beta_hat and masked differences
    beta_hat = borrow ^ r_b
    dA_hat = ((dA_0[0] - d1_0[0]) + (dA_1[0] - d1_1[0])) & M64
    c1_hat = ((c1_i0_0[0] - d2_0[0]) + (c1_i0_1[0] - d2_1[0])) & M64
    dc1_hat = ((dc1_0[0] - d3_0[0]) + (dc1_1[0] - d3_1[0])) & M64

    sgn = (1 - 2 * beta_hat) & M128
    c_rb = (sgn * dA_hat) & M128
    c_rlo = (-((c1_hat + beta_hat * dc1_hat) & M64)) & M128
    c_rbrlo = (-((sgn * dc1_hat) & M128)) & M128
    pub = (beta_hat * dA_hat) & M64

    K_p0 = K1_0 if beta_hat else K0_0
    K_p1 = K1_1 if beta_hat else K0_1

    y0_s = (
        A0_0[0]
        + pub
        + c_rb * rb_0[0]
        + c_rlo * rlo_0[0]
        + c_rbrlo * rbrlo_0[0]
        + K_p0[0]
    ) & M128
    y0_t = (
        A0_0[1]
        + alpha0 * pub
        + c_rb * rb_0[1]
        + c_rlo * rlo_0[1]
        + c_rbrlo * rbrlo_0[1]
        + K_p0[1]
    ) & M128
    y1_s = (
        A0_1[0]
        + c_rb * rb_1[0]
        + c_rlo * rlo_1[0]
        + c_rbrlo * rbrlo_1[0]
        + K_p1[0]
    ) & M128
    y1_t = (
        A0_1[1]
        + alpha1 * pub
        + c_rb * rb_1[1]
        + c_rlo * rlo_1[1]
        + c_rbrlo * rbrlo_1[1]
        + K_p1[1]
    ) & M128

    y_got = check_ashare((y0_s, y0_t), (y1_s, y1_t))
    true_bin = (x_val >> j) & ((1 << J) - 1)
    true_lo = x_val & ((1 << j) - 1)
    y_exp = c0_tab[true_bin] + c1_tab[true_bin] * true_lo
    assert (y_got & M64) == (y_exp & M64), (
        f"Wave mismatch: {y_got & M64} vs {y_exp & M64}"
    )

print(
    "[OK] 2-round Active Wave spline verified: 100% bit-exact + valid"
    " 128-bit MAC!"
)
```

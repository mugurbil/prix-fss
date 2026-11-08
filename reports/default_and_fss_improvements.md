# PriX `default` and `fss` Modes: Comparative Architecture, Quantitative Benchmarks, and Phased Improvement Plan

> [!NOTE]
> **Implementation Status on `main` (Commits `346d36a` & `4791537`):**
> **Tiers 1A, 1B, Tier 2A (`fss`), and Tier 2B (`fss_spline`) have landed on `main`** and are verified in [`../tests/test_default_fss_opt.py`](../tests/test_default_fss_opt.py) and [`../docs/modes_and_configuration.md`](../docs/modes_and_configuration.md):
> - **`fss` (Tier 1A + Tier 2A)**: Shared Round-1 mask `x + r` (`generate_gated_wave_key`) and 1-threshold `fss_gated_lut`; 3-round gated `GeLU`/`SiLU`/`sigmoid`/`tanh`/`erf` (`56.25 B/elem`), 3-round `exp` (`56.125 B/elem`), **22-round Softmax**, **9-round LayerNorm**; `inv_sqrt` upgraded to `bior_size_bits: 12` (4,096 knots) with per-window unshifted truncation `j_k = j - e_k` (**3 rounds, `200.625 B/elem`, `<4,500 B/elem` key**, `0.94×` of the old `10`-bit table's `5.3 KB` key).
> - **`default` (Tier 1B)**: Coalesced `_exact_truncmod` + `_onehot_ltz_and_abs_lt` (7 rounds standalone; **6 rounds** with opt-in `bior_defer_shift: True` while `default.yaml` keeps `bior_defer_shift: False`), plus signed overflow, square, and `allow_double_defer=True` guards (Softmax double-defer safety).
> - **`fss_spline` (Tier 2B)**: Added in [`../prix/config/fss_spline.yaml`](../prix/config/fss_spline.yaml) (16 intervals, `spline_defer_shift: True`, `spline_scale_bits: 14`) achieving **1 round / `8 B/elem`**, 3-round `gelu @ w`, **20-round Softmax**, and **9-round LayerNorm**.
> - **Still open**: Tier 2A `default` MSB-normalized 256-bin `inv_sqrt` (`136.2 KB → ~3 KB/elem`), Tier 3 extensions, and full `benchmarks/run_studies.sh` table regeneration.

This report provides the comparative findings, quantitative profiles, theoretical trade-offs, and an engineering implementation roadmap for improving **`mode="default"`** and **`mode="fss"`** in PriX.

It consolidates the architectural relationships across PriX's approximation presets (`default`, `fss`, `fusefss`, `curl`, `shaft`), documents the exact protocol bottlenecks, and establishes a phased blueprint for protocol coalescing, dealer-key compression, and deferred-shift polynomial hybridization.

---

## 1. Executive Summary, Prioritized Tiers & Paper-Sync Strategy

PriX recently finalized multi-party computation (MPC) benchmark sweeps and paper tables at commit `7de77d8` (`paper/tables/*.tex`, `paper/prix.pdf`). In accordance with repository invariants documented in [`AGENTS.md`](../AGENTS.md), modifying `default.yaml` or `fss.yaml` rounds, online byte counts, or preprocessing key sizes directly on branch `main` causes `HEAD` to diverge from committed paper tables until all affected stages in `benchmarks/run_studies.sh` are regenerated.

Therefore, the improvements outlined below are structured across three prioritized tiers. Tier 1 and Tier 2 improvements are recommended for implementation on a feature branch (e.g., `feat/default-fss-opt`), while hybrid spline optimizations can be introduced cleanly as a dedicated preset (`mode="fss_spline"` in `prix/config/fss_spline.yaml`) before deciding whether to update base presets.

### 1.1 Effort and Impact Summary

| Tier | Optimization Target | Touchpoints | Quantitative Win | Engineering Effort (AI-Assisted) |
|---|---|---|---|---|
| **Tier 1A** | **`fss` Protocol Coalescing & Mask Sharing**<br>*(Bit-identical numerics)* | [`prix/approximations/elementary.py`](../prix/approximations/elementary.py#L98-L108)<br>[`prix/approximations/activations.py`](../prix/approximations/activations.py#L145-L382)<br>[`prix/fss/wave.py`](../prix/fss/wave.py#L833-L1264)<br>[`prix/provider/{base,tfp,ttp}.py`](../prix/provider/ttp.py#L201-L285) | • Softmax `exp` **5 $\to$ 3 rounds** (Softmax **24 $\to$ 22 rounds**, resolving mismatch with [`docs/modes_and_configuration.md`](../docs/modes_and_configuration.md#L16))<br>• `GeLU`/`SiLU` online bytes **64.25 $\to$ 56.25 B/elem** ($-12.5\%$, sharing $x+r$ mask)<br>• `inv_sqrt` online bytes **248.6 $\to$ 216.6 B/elem** ($-32$ B/elem) | **1 – 1.5 days**<br>(~3–4 solo days) |
| **Tier 1B** | **`default` Async Coalescing & One-Hot `bior_defer_shift`**<br>*(Same spline tables)* | [`prix/approximations/activations.py`](../prix/approximations/activations.py#L504-L660)<br>[`prix/approximations/elementary.py`](../prix/approximations/elementary.py#L440-L452)<br>[`prix/protocols.py`](../prix/protocols.py#L992-L1040)<br>[`prix/onehot_cmp.py`](../prix/onehot_cmp.py#L850-L917)<br>[`tests/test_numerics.py`](../tests/test_numerics.py#L41) | • `-2` rounds on gated/multi-window LUTs via async `onehot_cmp` overlap<br>• `-1` round and `-8 B/elem` per spline LUT via `bior_defer_shift: True`<br>• `GeLU`/`SiLU`/`inv_sqrt` **9 $\to$ 6 rounds**<br>• `1/x` **6 $\to$ 5 rounds**<br>• BERT-base block **87 $\to$ ~75 rounds** ($-14\%$) across all $N \ge 2$ parties | **1.5 – 2 days**<br>(~4–5 solo days) |
| **Tier 2A** | **Exact Per-Window Truncation $j_k = j - e_k$ & `inv_sqrt` Key Reduction** | [`prix/approximations/elementary.py`](../prix/approximations/elementary.py#L386-L452)<br>[`prix/fss/wave.py`](../prix/fss/wave.py#L1050-L1264)<br>[`prix/luts.py`](../prix/luts.py#L562-L579)<br>[`prix/config/fss.yaml`](../prix/config/fss.yaml#L43) | • In `fss`, eliminates 38 redundant Grotto/DCF levels per element ($-28\%$ key size on `inv_sqrt`)<br>• Closes Gemma 3 270M real-weight MAE gap (**0.068 $\to$ 0.031**)<br>• In `default`, skips $e=20$ slope multiplication immediately, or MSB-normalizes to single 256-bin spline (**136.2 KB $\to$ ~3 KB/elem**, **$45\times$ smaller key**) | **1.5 – 2 days**<br>(~4–5 solo days) |
| **Tier 2B** | **Hybrid 2PC Preset `fss_spline`**<br>*(`fss` backbone + 1-round `fusefss` splines)* | [`prix/config/fss_spline.yaml`](../prix/config/fss_spline.yaml)<br>[`prix/fss/spline.py`](../prix/fss/spline.py#L1-L35)<br>[`prix/config/config.py`](../prix/config/config.py#L244-L261)<br>[`tests/test_numerics.py`](../tests/test_numerics.py#L245-L255) | • 16-interval deferred-shift vDCF gates (**1 round, 8 B/elem, 600 B key** on `GeLU`/`SiLU`, 800 B on `exp`)<br>• Zero $O(2^J)$ Grotto DPF tree expansion on activations<br>• BERT-base block **62 rds / 72.6 MB / 1.02 GB** $\to$ **~48 rds / ~42 MB / ~0.75 GB**<br>• $2.9\times$ faster CPU activation replay, identical $\sim 2\times 10^{-4}$ block MAE | **0.5 – 1 day**<br>(~2–3 solo days) |
| **Tier 3** | **Longer-Term Research Extensions** | [`prix/approximations/reductions.py`](../prix/approximations/reductions.py#L230-L260)<br>[`prix/onehot_cmp.py`](../prix/onehot_cmp.py)<br>[`prix/csrc/aes_prng.c`](../prix/csrc/aes_prng.c) | • $N$-party degree-2 splines over `onehot_cmp` (4-round activations)<br>• 2D Kronecker one-hot correlations ($e_r = e_{r_{\text{hi}}} \otimes e_{r_{\text{lo}}}$, $>25\times$ general key compression)<br>• Radix-4 tournament `max` reduction (Softmax $L=128$: 14 $\to$ 8–10 rounds)<br>• CUDA/Pallas register-tiled GPU kernels for Grotto/vDCF | **2 – 3 weeks** |

---

## 2. Consolidated Session Findings: Comparative Analysis & Mode Selection

### 2.1 Architectural Taxonomy

1. **`mode="default"` ([`prix/config/default.yaml`](../prix/config/default.yaml))**:
   - **Party generality**: Supports any $N \ge 2$ computing parties under Beaver arithmetic (`mpc.protocol: "beaver"`).
   - **Product truncation**: Secure 1-round probabilistic truncation (`encoder.truncation: "egk"`).
   - **Index reduction**: `_exact_truncmod` ([`prix/approximations/dispatch.py`](../prix/approximations/dispatch.py#L208-L227)) computes exact floor $\lfloor x / 2^m \rfloor$ via 1-round `egk_truncmod_pr` and a 2-round $(m+1)$-bit `onehot` sign correction of the remainder, eliminating Curl's boundary extrapolation errors.
   - **Splines**: First-order Chebyshev-node splines (`encoder.wavelet_method: "minimax"`) passing through two Chebyshev nodes per bin.
   - **Comparisons**: 2-round DP-balanced `(9,9,9,10,10)` CDF step bitmask comparisons (`mpc.cmp: "onehot"`, `cmp_bits: 48`), consuming 9.125 B/elem online and 840 B dealer material without bit-decomposition.
   - **Safety**: Tail-safe `GeLU`/`SiLU` ($\text{ReLU}(x) - \text{LUT}(|x|)$) exact outside $[-4, 4]$ and $[-16, 16]$; range-extended saturating `inv_sqrt` across $[2^{-16}, 2^{16})$ with an exact 1-ULP endpoint table on $e=20$; length-sized Softmax reciprocal; static masked weights (`mpc.masked_weights: True`).

2. **`mode="curl"` vs. `default`**:
   - Curl relies on PyWavelets `bior2.2` wavelets and probabilistic `egk` LUT indexing (`lut_indexing: "egk"`). Because `egk` rounds fractional indices up with probability equal to the remainder, one-hot evaluations frequently extrapolate the neighboring bin's linear slope, causing boundary error spikes.
   - Curl's un-gated `bior-lut-only` `GeLU`/`SiLU` tables on $[-8, 8)$ and $[-16, 16)$ fail catastrophically when real LLM/ViT FFN activations exceed range (e.g., ViT-B/16 MAE 28, SmolLM2 MAE $10^4$ in [`paper/tables/real_weights.tex`](../paper/tables/real_weights.tex#L6-L9)).
   - Bounded `inv_sqrt` on $[0, 16)$ causes LayerNorm to fail when row variances $\ge 16$.

3. **`mode="shaft"` vs. `default`**:
   - SHAFT evaluates activations via 1-round trigonometric-triple Fourier series and Softmax via a 16-iteration Forward-Euler ODE (`functions.softmax.method: "ode"`).
   - The ODE Softmax requires 67 communication rounds and 156.2 MB online for a single $(1, 12, 128, 128)$ attention head (vs. 31 rounds and 19.5 MB in `default`), increasing WAN execution time on BERT-base from 3.54 s to 8.44 s ([`paper/tables/net.tex`](../paper/tables/net.tex#L5-L11)).
   - CrypTen Newton–Raphson `inv_sqrt` diverges negative for $x \gtrsim 200$, yielding $\sim 8\times 10^8$ MAE on uncalibrated real-weight LLM checkpoints ([`paper/tables/real_weights.tex`](../paper/tables/real_weights.tex#L5-L9)).

4. **`mode="fss"` vs. `default`**:
   - `fss` transplants `default`'s exact Chebyshev minimax splines, tail-safe gating, and 4-window `inv_sqrt` onto 2-party Function Secret Sharing:
     - 48-bit early-terminated ($\nu=7$, 128-bit CDF leaf) Grotto prefix DPF comparisons (`mpc.fss_bits: 48`), cutting keys from 840 B to 672.25 B ($-20\%$) and online communication to 8.125 B/elem.
     - Wave's $(J+j)$-level Grotto segment-parity DPF + arithmetic DCF LUT indexing with deferred output shifts (`bior_scale_bits: 12`, `bior_defer_shift: True`), evaluating first-order splines in 2 rounds / 40 B/elem.
     - Coalesced async openings (`fss_gated_lut` and `fss_multi_lut_and_lt`), reducing `GeLU`, `SiLU`, and `inv_sqrt` from 9 rounds to 3 rounds.
     - Capped table size: `inv_sqrt.bior_size_bits: 10` ($1,024$ knots vs. $4,096$ in `default`) to limit $O(2^J N)$ DPF expansion time.

### 2.2 Verified Quantitative Benchmark Comparison

Extracted from committed paper tables ([`paper/tables/fss_primitives.tex`](../paper/tables/fss_primitives.tex), [`fss_keysize.tex`](../paper/tables/fss_keysize.tex), [`fss_bert_base.tex`](../paper/tables/fss_bert_base.tex), [`net.tex`](../paper/tables/net.tex), [`modern.tex`](../paper/tables/modern.tex), [`real_weights.tex`](../paper/tables/real_weights.tex)):

#### Microbenchmarks (Primitives & Composite Layers)

| Benchmark / Op | Metric | `default` | `fss` | `fusefss` | `curl` | `shaft` |
|---|---|---:|---:|---:|---:|---:|
| **`GeLU`** $(1, 128, 3072)$ | Rounds / Online MB | 9 / 29.8 | 3 / 25.3 | **2 / 6.3** | 4 / 15.7 | 5 / 17.1 |
| | Key GB ($\lambda=128$) | 1.041 | 0.557 | 0.418 | **0.119** | 0.846 |
| | Time / MAE | 1.94 s / $1.29\times 10^{-4}$ | 3.06 s / $1.28\times 10^{-4}$ | 1.03 s / $5.38\times 10^{-4}$ | 0.19 s / $9.81\times 10^{-3}$ | 2.68 s / $9.80\times 10^{-4}$ |
| **`Softmax`** $(1, 12, 128, 128)$ | Rounds / Online MB | 31 / 19.5 | 24 / 17.4 | **21 / 7.9** | 31 / 20.2 | 67 / 156.2 |
| | Key GB ($\lambda=128$) | 0.588 | **0.414** | 0.545 | 0.556 | 0.680 |
| | Time / MAE | 1.21 s / $7.92\times 10^{-6}$ | 2.80 s / $7.87\times 10^{-6}$ | 1.21 s / $1.63\times 10^{-5}$ | 1.27 s / $2.77\times 10^{-4}$ | 3.29 s / $3.03\times 10^{-4}$ |
| **`LayerNorm`** $(1, 128, 768)$ | Rounds / Online MB | 17 / 4.8 | **11 / 4.8** | 14 / 4.7 | 12 / 4.7 | 63 / 4.8 |
| | Key GB ($\lambda=128$) | 0.024 | 0.008 | 0.128 | 0.008 | **0.007** |
| | Time / MAE | **0.11 s** / $1.05\times 10^{-5}$ | 0.26 s / $1.04\times 10^{-5}$ | 0.33 s / $5.59\times 10^{-4}$ | 0.07 s / $4.45\times 10^{-5}$ | 0.39 s / $1.01\times 10^{-5}$ |
| **`1/x` (1024-bin)** | Rounds / Online B | 6 / 48.4 | **2 / 40.0** | 6 / 48.4 | 4 / 32.0 | 4 / 32.0 |
| | Key B / MAE | 8,312 / $1.12\times 10^{-5}$ | **728** / $6.96\times 10^{-6}$ | 1,024 / $6.24\times 10^{-4}$ | 1,024 / $1.12\times 10^{-5}$ | 24 / $9.0\times 10^{-5}$ |
| **`1/sqrt(x)` (4-window)** | Rounds / Online B | 9 / 320.1 | **3 / 248.6** | 6 / 112.5 | 4 / 96.0 | 4 / 96.0 |
| | Key B / MAE | 136,159 / **$7.06\times 10^{-6}$** | **5,337** / $1.29\times 10^{-5}$ | 13,312 / $5.59\times 10^{-4}$ | 1,024 / $0.125$ | 24 / $1.0\times 10^{-5}$ |

#### Full End-to-End Models

| Workload | Metric | `default` | `fss` | `fusefss` | `curl` | `shaft` |
|---|---|---:|---:|---:|---:|---:|
| **`BERT-base` (1 block, $L=128$)** | Rounds / Online MB | 87 / 79 | 62 / 73 | 64 / **44** | 72 / 66 | 211 / 203 |
| | Key GB / WAN s | 1.71 / 3.54 s | 1.02 / 3.47 s | 1.81 / 6.46 s | **0.72** / **3.29 s** | 1.57 / 8.44 s |
| | Block MAE | **0.00021** | **0.00021** | 0.00082 | 0.019 | 0.0011 |
| **`BERT-base` (12L, $L=128$)** | Rounds / Online GB | 1,044 / 0.951 | 744 / 0.872 | 768 / **0.530** | 864 / 0.790 | 2,532 / 2.439 |
| | Key GB / Time | 20.49 / 59.3 s | 12.19 / 54.1 s | 21.73 / 51.1 s | **8.66** / **28.3 s** | 18.84 / 95.5 s |
| **`BERT-large` (24L)** | Rounds / Online GB | 2,088 / 2.534 | 1,488 / 2.324 | 1,536 / **1.412** | 1,728 / 2.106 | 5,064 / 6.502 |
| | Key GB / Time | 54.37 / 231.5 s | 32.50 / **131.1 s** | 57.94 / 140.2 s | **23.07** / 138.1 s | 50.25 / 268.9 s |
| **`GPT-2` (12L, $L=128$)** | Rounds / Key GB | 1,044 / 20.49 | 744 / 12.19 | 768 / 21.73 | 864 / **8.66** | 2,532 / 18.84 |
| | Time | 91.9 s | 48.7 s | 51.5 s | **47.5 s** | 62.4 s |
| **Gemma 3 270M (Real weights)** | MAE ($\max\|x\|=42,175$) | **0.031** | 0.068 | 0.12 | 90 | $8\times 10^8$ |
| **Qwen3 0.6B (Real weights)** | MAE ($\max\|x\|=6,616$) | **0.00056** | 0.00069 | 0.006 | 4.4 | $5\times 10^8$ |

### 2.3 Mode Selection Matrix ("Which Mode When")

- **Use `mode="default"` when**:
  1. Operating with $N \ge 3$ computing parties (`fss`, `fusefss`, `wave`, `sigma` are strictly 2-party only).
  2. Executing on GPUs or TPUs (avoids AES-NI host callbacks and HBM-bound ChaCha tree tensors).
  3. Evaluating uncalibrated models with extreme residual activations (e.g. Gemma 3 $\max|x| > 40,000$), where `default`'s 4096-knot table and exact $e=20$ endpoint table preserve high fidelity.
  4. Evaluating short-context LLM blocks on single-block CPU LAN where local compute dominates network latency.
- **Use `mode="fss"` when**:
  1. Operating in 2PC on CPU with AES-NI support.
  2. Running full multi-layer transformer models (12L–24L), where $40\%$ lower key size and $29\%$ fewer rounds make end-to-end time $1.1\times\text{--}1.9\times$ faster than `default`.
  3. Operating across WANs or constrained offline key storage while requiring strict numerical parity with float inference (0.00021 BERT block MAE).
- **Use `mode="fusefss"` (or `fss` with `fusefss` activation overrides) when**:
  1. Online bandwidth is the primary bottleneck ($44\%$ less communication than `default`).
  2. A minor accuracy degradation ($\sim 8\times 10^{-4}$ block MAE) is acceptable.
- **Use `mpc.he_linear: True` on a 2-party preset (`default`/`fss`) when**:
  1. 2PC communication is severely bandwidth-constrained over WAN and linear layers dominate communication.
- **Use `mode="fission"` when**:
  1. An independent non-colluding plaintext evaluator server is permitted in the threat model.

---

## 3. Technical Design & Algebra for `mode="fss"` Improvements

### 3.1 Coalesced `fss_gated_lut` for Softmax `exp` and Symmetric Activations

#### The Current Inefficiency
In [`prix/approximations/elementary.py`](../prix/approximations/elementary.py#L98-L108), `_nexp_lut` currently executes:
```python
check = self < (2**cfg.functions.exp.lut_max_bits)  # 2 rounds (fss_lt)
lut = _eval_bior_lut(
    self, luts.get_lut("exp_bior", ...), truncation
)  # 2 rounds
return check * lut  # 1 round (Beaver mul)
```
Total: **5 rounds** (or 6 if shift is undeferred). In Softmax, `max` (14 rounds at $L=128$) + `exp` (5 rounds) + `sum` (0 rounds) + `reciprocal` (2 rounds) + `num * inv_den` (3 rounds) = **24 rounds**, conflicting with the documented 22 rounds in `docs/modes_and_configuration.md`.

#### The Optimization
Introduce a 1-threshold branch in [`prix/fss/wave.py`](../prix/fss/wave.py#L833-L1047) (`fss_gated_lut`):
1. **Round 1 (8 B/elem)**: Open $x_{\text{open}} = -(x + r_{\text{in}}) \bmod 2^{64}$.
2. **Local Evaluation**:
   - Evaluate 1-threshold DPF prefix comparison at threshold $W = 2^{\text{lut\_max\_bits}}$ via `fss_msb_eval_jit(x_hat - W)`.
   - Evaluate Grotto segment parities and inner products for Wave bior LUT via `_wave_bior_r1_jit`.
3. **Round 2 (32.125 B/elem)**: Concurrently reveal binary share $b \oplus r_B$ (1 bit = 0.125 B packed) and Beaver shares $\hat{U}, \hat{A}, \hat{B}, \hat{X}$ (32 B).
4. **Local Assembly**: Reconstruct `check` via `_b2a_combine_jit` and `lut` at deferred precision $f + s$.
5. **Round 3 (16 B/elem)**: Evaluate $\text{delta} = \text{lut} \times \text{check}$ via 1 Beaver product.
6. **Output**: Return $\text{delta}$ at precision $f + s$. Softmax's following `numerator * inv_denominator` absorbs $\gg s$ into its own `TruncPr`, costing **zero extra rounds**.

Softmax drops from **24 to 22 rounds** immediately. Applying symmetric table shifts ($x + W$) to `sigmoid`, `tanh`, and `erf` in [`prix/approximations/activations.py`](../prix/approximations/activations.py#L145-L382) cuts each from **5 rounds to 3 rounds**.

### 3.2 Single Shared Round-1 Mask $x + r$ Across DCF and Wave LUTs

#### The Current Inefficiency
[`prix/fss/wave.py`](../prix/fss/wave.py#L951-L956) opens two separate masks in Round 1:
```python
h_cmp_r1 = comm.get().all_reduce(x.share + r_in_cmp_sh, op="sum", async_op=True)
h_lut_r1 = comm.get().all_reduce(wave_r1_input, op="sum", async_op=True)
```
Transmitting $16\text{ B/elem}$ online across two distinct collective calls.

#### The Shared Mask Protocol
Correlate dealer masks during key generation:
1. Dealer samples single mask $r \xleftarrow{\$} \mathbb{Z}_{2^{64}}$.
2. For DCF comparison: $r_{\text{cmp}} = r$.
3. For Wave LUT: $r_{\text{lut}} = (-r) \bmod 2^{64}$.
4. Online execution:
   - Parties open single element $\hat{x} = x + r \pmod{2^{64}}$ (**8 B/elem**).
   - DCF evaluator uses $\hat{x}_{\text{cmp}} = \hat{x}$.
   - Wave evaluator locally maps $\hat{x}_{\text{lut}} = -(\hat{x} + W) \equiv (-r) - (x + W) \pmod{2^{64}}$.
5. **Communication Savings**:
   - `GeLU`/`SiLU`: **64.25 B $\to$ 56.25 B/elem** ($-12.5\%$).
   - `inv_sqrt`: **248.6 B $\to$ 216.6 B/elem** ($-32\text{ B/elem}$).
   - Halves Round-1 collective operations.

### 3.3 Exact Per-Window Truncation $j_k = j - e_k$ for Multi-Window `inv_sqrt`

#### Mathematical Formulation
In range-extended `inv_sqrt` ([`prix/approximations/elementary.py`](../prix/approximations/elementary.py#L386-L452)), window $k$ evaluates on $x \cdot 2^{e_k}$ with common truncation $j$.
For any $0 \le e_k \le j$:
$$\left\lfloor \frac{x \cdot 2^{e_k}}{2^j} \right\rfloor = \left\lfloor \frac{x}{2^{j - e_k}} \right\rfloor, \qquad (x \cdot 2^{e_k}) \bmod 2^j = \left(x \bmod 2^{j - e_k}\right) \cdot 2^{e_k}$$
Evaluating directly on $x$ with window-specific truncation $j_k = j - e_k$:
1. Absorbs $2^{e_k}$ into the public table slope $d_k$: $d_k' = d_k \cdot 2^{e_k}$.
2. Truncation depth drops from uniform $j=20$ to:
   - Window $e_0 = 20 \implies j_0 = 0$ (**zero DCF levels, exact 1-ULP Haar lookup**).
   - Window $e_1 = 12 \implies j_1 = 8$ (8 DCF levels vs. 20).
   - Window $e_2 = 6 \implies j_2 = 14$ (14 DCF levels vs. 20).
   - Window $e_3 = 0 \implies j_3 = 20$.
3. Total DCF tree depth per element drops from $80$ to $42$ levels (**$-47.5\%$ arithmetic DCF key material**, saving $\sim 1.5\text{ KB/elem}$).
4. Enables restoring `bior_size_bits: 12` on the $e_0=20$ window for exact 1-ULP endpoint evaluation, closing the Gemma 3 270M real-weight MAE gap from **0.068 to 0.031**.

---

## 4. Technical Design & Algebra for `mode="default"` Improvements

### 4.1 Asynchronous Round Coalescing of `onehot_cmp` with `_exact_truncmod`

#### Current Execution Flow
Stand-alone spline LUT evaluation ([`prix/approximations/dispatch.py`](../prix/approximations/dispatch.py#L197-L226)) and gating ([`prix/approximations/activations.py`](../prix/approximations/activations.py#L504-L530)):
1. `_onehot_ltz_and_abs_lt` (2 rounds).
2. `_exact_truncmod` (3 rounds):
   - `egk_truncmod_pr` (1 round).
   - Remainder sign check `rem._ltz(nbits=m+1)` (2 rounds).
3. One-hot rotation and table gather-dot (1 round).
4. Beaver slope multiplication (1 round).
5. Output `TruncPr` (1 round).
6. Mux $\text{ReLU}(x) - \text{LUT} \times \text{check}$ (1 round).
Total: **9 rounds**.

#### Coalesced Execution
Because the comparison thresholds depend solely on $x$, launch `_onehot_ltz_and_abs_lt` concurrently with `_exact_truncmod`:
- **Round 1**: Launch `all_reduce(x - r_cmp)` and `all_reduce(x + r_trunc)`.
- **Round 2**: Launch `reveal_packed_bits(b_cmp)` and `all_reduce(rem - r_sign)`.
- **Round 3**: Complete comparison reconstruction concurrently with `rem._ltz` finish.
Saves **2 rounds** on `GeLU`, `SiLU`, `exp`, and `inv_sqrt` (**~8 rounds per transformer block**) with bit-identical outputs.

### 4.2 Extending `bior_defer_shift` to One-Hot Spline LUTs

In [`prix/protocols.py`](../prix/protocols.py#L1035-L1039), `_evaluate_bior_lut` unconditionally calls:
```python
result = lut.egk_trunc_pr(62, bias)
```
When `cfg.encoder.bior_defer_shift: True`, scale table entries $(c_0, d)$ by extra output scale $s \le \text{bias}$ (e.g. $s=12$) and return `Array.from_shares(lut.share, precision=f + s)` directly. Downstream operations (`lut * check`, `num * inv_den`, `diff * inv_std`) absorb $\gg s$ in their subsequent product truncation at zero extra round or communication cost.
Saves **1 round and 8 B/elem** per LUT.

### 4.3 Structural $45\times$ Key Reduction for `inv_sqrt` via MSB Normalization

In [`prix/provider/ttp.py`](../prix/provider/ttp.py#L201-L225), `generate_one_hot` transmits full $(N, 2^J)$ arrays ($8 \times 2^J\text{ B/elem}$). For 4 windows of $2^{12}$ knots, this costs $136.2\text{ KB/elem}$.
To compress keys for all $N \ge 2$ parties:
1. Normalize $x$ into $u \in [0.25, 1)$ using `_msb_onehot_normalize` ([`prix/approximations/dispatch.py`](../prix/approximations/dispatch.py#L290-L350)) over even exponent buckets $2^{2k}$:
   $$x = u \cdot 2^{2k} \implies \frac{1}{\sqrt{x}} = \frac{1}{\sqrt{u}} \cdot 2^{-k}$$
2. Evaluate a **single 256-bin Chebyshev spline** on $u \in [0.25, 1)$ ($2^8$ knots vs. $4 \times 2^{12} = 16,384$ knots).
3. Scale by $\sum_k \text{onehot}_k \cdot 2^{-k}$ in 1 Beaver round.
4. **Result**: Key material drops from **136.2 KB/elem to ~3 KB/elem ($45\times$ reduction)** while extending coverage across $[2^{-16}, 2^{30})$.

---

## 5. Module-by-Module Implementation Checklist & Verification Plan

### Phase 1: `fss` Protocol Coalescing & Mask Sharing (Tier 1A — **Landed in `346d36a`**)
- [x] **[`prix/approximations/elementary.py`](../prix/approximations/elementary.py)**:
  - Update `_nexp_lut` to call `fss.fss_gated_lut` with 1-threshold mode.
  - Verify Softmax round count drops from 24 to 22.
- [x] **[`prix/approximations/activations.py`](../prix/approximations/activations.py)**:
  - Update `sigmoid`, `tanh`, and `erf` to use symmetric shifted tables and `fss_gated_lut`.
- [x] **[`prix/fss/wave.py`](../prix/fss/wave.py)**:
  - Implement shared-$r$ key generation in `fss_gated_lut` and `fss_multi_lut_and_lt`.
- [x] **Providers & Preprocessing**:
  - Register `generate_gated_wave_key` across [`prix/provider/base.py`](../prix/provider/base.py), [`tfp.py`](../prix/provider/tfp.py), [`ttp.py`](../prix/provider/ttp.py), [`preprocessing.py`](../prix/preprocessing.py), and [`dealer.py`](../prix/dealer.py).

### Phase 2: `default` Async Coalescing & One-Hot `bior_defer_shift` (Tier 1B — **Landed in `346d36a`**)
- [x] **[`prix/protocols.py`](../prix/protocols.py)**:
  - Enable `bior_defer_shift` in `_evaluate_bior_lut` (opt-in; `default.yaml` keeps `bior_defer_shift: False`).
- [x] **[`prix/approximations/activations.py`](../prix/approximations/activations.py)**:
  - Coalesce `_onehot_ltz_and_abs_lt` async calls with `_exact_truncmod`.
- [x] **[`tests/test_numerics.py`](../tests/test_numerics.py)**:
  - Extend `WAVE_ENCODER_KEYS` validation to allow `bior_defer_shift` on `default`.

### Phase 3: Exact Per-Window Truncation & `inv_sqrt` Optimization (Tier 2A)
- [x] **[`prix/approximations/elementary.py`](../prix/approximations/elementary.py)**:
  - Update `_range_ext_inv_sqrt` to use $j_k = j - e_k$ in `fss`.
- [x] **[`prix/fss/wave.py`](../prix/fss/wave.py)**:
  - Update `fss_multi_lut_and_lt` to emit per-window unshifted truncation keys (`3 rds, 200.625 B, <4,500 B key`).
- [x] **[`prix/config/fss.yaml`](../prix/config/fss.yaml)**:
  - Upgrade `inv_sqrt.bior_size_bits` to `12` (4,096 knots).
- [ ] **[`prix/config/default.yaml`](../prix/config/default.yaml) & [`prix/approximations/dispatch.py`](../prix/approximations/dispatch.py)** *(Remaining Tier 2A & Tier 3 work)*:
  - Implement MSB-normalized single 256-bin `inv_sqrt` for `mode="default"` (`136.2 KB → ~3 KB/elem`) and explore Tier 3 extensions (radix-4 tournament `max`, Kronecker 2D one-hot keys, $N$-party deg-2 splines, GPU kernels).

### Phase 4: Hybrid 2PC Preset `fss_spline` (Tier 2B — **Landed in `346d36a`**)
- [x] **[`prix/config/fss_spline.yaml`](../prix/config/fss_spline.yaml)**:
  - Create preset merging `fss` base with 16-interval deferred-shift `fusefss` splines (`spline_defer_shift: True`, `spline_scale_bits: 14`).
- [x] **[`prix/config/config.py`](../prix/config/config.py)**:
  - Add `fss_spline` to `PrixConfig._PRESET_FILES`.
- [x] **[`tests/test_numerics.py`](../tests/test_numerics.py) & [`tests/test_default_fss_opt.py`](../tests/test_default_fss_opt.py)**:
  - Add preset validation, method keys, and end-to-end round/byte/accuracy regression tests.
- [ ] **`benchmarks/run_studies.sh`**:
  - Regenerate full paper tables on `main` when benchmark runs are scheduled.

### Verification Commands
```bash
# 1. Quick regression test of affected numerics and security invariants
JAX_PLATFORMS=cpu PRIX_SLOW_TESTS=0 .venv/bin/python -m pytest tests/test_numerics.py tests/test_security.py tests/test_onehot_cmp.py -q

# 2. Verify dealer and preprocessing replay equivalence
JAX_PLATFORMS=cpu PRIX_SLOW_TESTS=0 .venv/bin/python -m pytest tests/test_preprocessing.py tests/test_dealer.py -q

# 3. Check code style and formatting
make lint

# 4. Verify test selection tiers
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_tiers.py -q
```

---

## 6. Open Decisions Before Resuming Implementation

1. **Branch Strategy**:
   - *Option A (Recommended)*: Create feature branch `feat/default-fss-opt` so commit `7de77d8` paper tables on `main` remain untouched until benchmark runs are scheduled.
   - *Option B*: Implement directly on `main` and immediately run smoke benchmark checks.
2. **Default Activation Configuration in `default.yaml`**:
   - *Option A (Recommended)*: Keep `bior_defer_shift: False` in `default.yaml` initially, validating `bior_defer_shift: True` via `prix.cfg.temp_override` before switching the global default.
   - *Option B*: Enable `bior_defer_shift: True` globally in `default.yaml` from day 1.
3. **Hybrid Preset Integration**:
   - *Option A (Recommended)*: Introduce `mode="fss_spline"` as a distinct preset file first, allowing side-by-side comparison against `mode="fss"`.
   - *Option B*: Upgrade `mode="fss"` directly to use `fusefss` degree-2 splines on activations.

# PriX codebase coverage inventory (for gap analysis vs. 2025–2026 MPC Transformer inference literature)

> [!NOTE]
> Historical code inventory taken at commit `4724761` (branch `test-tiers`, prior to preset consolidation in `d48e4e4` and the `346d36a` optimization merge). On current `main` (`4791537`): `PrixConfig._PRESET_FILES` exposes **11 presets** (`default`, `fss`, `fss_spline`, `curl`, `wave`, `sigma`, `fusefss`, `poly`, `shaft`, `crypten`, `fission`); `hybrid_he.yaml` was replaced by `mpc.he_linear: True`; `sigma_paper` and `puma` moved to [`benchmarks/variants_ablation.py`](../../benchmarks/variants_ablation.py); `nimbus`, `curl_paper`, `wave_paper`, `shaft_paper`, `crypten_paper`, and `nn.dpsmpc.*` were removed; `approximations.yaml` was renamed to [`crypten.yaml`](../../prix/config/crypten.yaml); and `fss` `inv_sqrt` was upgraded to 12-bit per-window `bior_scaled`. See [`../mpc_transformer_inference_since_2025.md`](../mpc_transformer_inference_since_2025.md).

All citations are repo-relative paths with line numbers as of commit `4724761` (`test-tiers`); deleted `*_paper`/`puma`/`hybrid_he` YAML paths are mapped to their surviving locations. This was a local code-reading pass.

## Q1. What `mode=` presets exist, and what does each reproduce?

### Takeaway
At `4724761`, there were 18 preset names mapping to 16 YAML files (`nimbus` aliased `poly`, and `crypten` loaded `approximations.yaml`). Every preset is semi-honest, uses the TTP dealer by default and has secure truncation (EGK TruncPr, exact floor, or SIGMA TR/ARS). The FSS-based presets are 2-party only; the Beaver/one-hot presets support N ≥ 2 parties. The protocol families covered are CrypTen (2021), Curl (2024), SIGMA (2024), PUMA (2023), Nimbus (2024, polynomial part only), SHAFT (NDSS 2025), Wave (PoPETs 2025), Fission (CNS 2025) and Cheetah/BOLT-style HE linear layers. Only SHAFT, Wave and Fission date from 2025. (On `main`, these have since been consolidated to 11 presets plus `benchmarks/variants_ablation.py`.)

### Cited Findings
**Preset registry**
- `PrixConfig._PRESET_FILES` (at `4724761`, since pruned to 11 presets on `main`) mapped: default→default.yaml, fss→fss.yaml, hybrid_he→hybrid_he.yaml, curl, curl_paper, wave, wave_paper, sigma, sigma_paper, poly, puma, **nimbus→poly.yaml** (alias), shaft, shaft_paper, **crypten→approximations.yaml**, crypten_paper, fission — [prix/config/config.py:233-256](../../prix/config/config.py)
- Removed names redirect: sigma_ext→sigma, curl_ext→curl, wave_ext→wave, crypten_ext→crypten, approximations→crypten — [prix/config/config.py:257-263](../../prix/config/config.py)
- The docs count main presets vs paper reproductions/attribution variants (now consolidated to 11 presets in `config.py`, with `sigma_paper`/`puma` in [`benchmarks/variants_ablation.py`](../../benchmarks/variants_ablation.py) and `mpc.he_linear` replacing `hybrid_he`) — [docs/modes_and_configuration.md:3](../../docs/modes_and_configuration.md)
- Presets that use FSS (`fss`, `fss_spline`, `wave`, `sigma`, `fusefss`, plus anything with `mpc.protocol: fss`, `lut_indexing: wave|wave_prob|sigma` or `trunc_pr: sigma_ars`) raise `ValueError` with more than 2 parties. `default`, `crypten`, `shaft`, `curl` and `poly` support N ≥ 2 computing parties — [docs/modes_and_configuration.md:5](../../docs/modes_and_configuration.md)
- The `sigma`, `curl`, `wave`, `shaft` and `crypten` names refer to PriX's *improved* configurations (secure EGK truncation, widened ranges). Paper ablation settings live in `benchmarks/variants_ablation.py`. Local truncation and non-cryptographic PRGs have been removed — [docs/modes_and_configuration.md:7](../../docs/modes_and_configuration.md)

**Defaults inherited by every preset (default.yaml)**
- f = 16 (`precision_bits`). `truncation: egk`, `lut_indexing: exact`, `trunc_pr: egk`, `wavelet_method: minimax`, `haar_sampling: left`, `lut_shift: exact` — [prix/config/default.yaml:6-13](../../prix/config/default.yaml)
- `mpc.provider: TTP`, `simulated_dealer: False`, `dealer: False`, `prng/fss_prg: auto` (AES-128-NI, else ChaCha12), `protocol: beaver`, `cmp: onehot` (2 rounds, ~9 B/elem; `gmw` alternative is 8 rounds, ~168 B/elem), `cmp_bits: 48`, `masked_weights: True`, `fss_bits: 48`, `active_security: False` — [prix/config/default.yaml:111-124](../../prix/config/default.yaml)
- Dead key at `4724761`: `nn.dpsmpc.*` was defined in default.yaml without Python readers (since deleted on `main`) — [prix/config/default.yaml](../../prix/config/default.yaml)

**Per-preset table** (snapshot at `4724761`, all semi-honest with a non-colluding dealer; methods listed as exp / log / reciprocal / sqrt / inv_sqrt / sigmoid_tanh / erf / gelu / silu / softmax / log_softmax / layernorm / max)

| Preset | Reproduces | Parties | f | Truncation / LUT indexing | Comparison | Nonlinear methods & key params | Source |
|---|---|---|---|---|---|---|---|
| `default` | PriX's own | N ≥ 2 | 16 | egk TruncPr for products; `exact` floor for LUT indexing | onehot, 48-bit | bior (first-order Chebyshev-node spline LUTs) for exp (all_neg, 2^6 knots, range 2^3), log (2^8, 2^6), reciprocal (2^10, 2^6), sqrt (2^6), inv_sqrt **bior_scaled** (4 windows `range_scales [20,12,6,0]`, saturate, endpoint tables, 2^12 knots over [0,2^16)), sigmoid_tanh bior (2^9), erf bior, gelu bior (ReLU − LUT(\|x\|) on \|x\|<4, 2^5 knots), silu bior (\|x\|<16, 2^7=128 knots); softmax/log_softmax/layernorm composite; max tree | [default.yaml:14-110](../../prix/config/default.yaml) |
| `fss` | PriX tables on FSS (Wave Grotto DPF + arithmetic DCF indexing + deferred output shift) | 2 | 16 | egk products; `lut_indexing: wave` with deferred output shift (`bior_scale_bits: 12`, `bior_defer_shift: True`, wide-domain slope boost $s + 2(j - f)$ when $j > f$) | DPF/DCF, `fss_bits` 48 | First-order Chebyshev-node spline LUTs (32-knot GeLU on $[0, 4)$, 128-knot SiLU on $[0, 16)$); 5 rounds / 64.25 B/elem for GeLU/SiLU, 2 rounds / 40 B/elem for reciprocal, 5 rounds / 280.62 B/elem for inv_sqrt (12-bit on `main`), 22 rounds for Softmax, 11 rounds for LayerNorm | [fss.yaml:1-65](../../prix/config/fss.yaml) |
| `sigma` | SIGMA (PoPETs 2024) at f=16 | 2 | 16 | `lut_indexing: sigma` (TR); `trunc_pr: sigma_ars` (faithful ARS) | DCF, `fss_bits` **64** | exp **split** (two 2^8 tables); log/reciprocal/sqrt/sigmoid_tanh/erf/gelu/silu **haar** (left-sampled DPF tables; gelu 2^8 on \|x\|<4, silu 2^10 on \|x\|<8); inv_sqrt **float_lut** (13-bit float, 7-bit mantissa); composite softmax/LN; max tree | [sigma.yaml:1-63](../../prix/config/sigma.yaml) |
| `sigma_paper` *(ablation variant)* | SIGMA published settings | 2 | **12** | same as sigma | DCF, `fss_bits` **50** | Same as sigma. Known mismatches: ring stays Z_2^64, not Z_2^50; float conversion uses PriX's MSB normalisation; softmax reciprocal is range-widened | `sigma_paper` in [variants_ablation.py](../../benchmarks/variants_ablation.py) |
| `wave` | Wave (PoPETs 2025) + PriX range-extended inv_sqrt | 2 | 16 | `lut_indexing: wave` (Grotto DPF + DCF); egk products; deferred output shift (`bior_scale_bits: 8`, `bior_defer_shift: True`, wide-domain slope boost $s + 2(j - f)$ when $j > f$ in `_bior_scale_bits`, preserving 2 rounds / 40 B/elem and fixing inv_sqrt $j=20$ slope underflow for 17x lower LayerNorm error) | FSS, 64-bit | `wavelet_method: pywt` (bior2.2), Haar mean-sampled; exp bior (2^5, range 2^4); reciprocal 2^8; inv_sqrt bior_scaled (PriX extension); gelu/silu **bior-lut-only** (2^4 knots, [-8,8) / [-16,16)); composite softmax/LN; max tree | [wave.yaml:1-71](../../prix/config/wave.yaml) |
| `wave_paper` *(removed on `main`)* | Wave published settings | 2 | 16 | same as wave | FSS, 64-bit | inv_sqrt was a single bior table over [0,16) (2^10 knots), otherwise as wave | `wave_paper.yaml` (see [wave.yaml](../../prix/config/wave.yaml)) |
| `fusefss` | FuseFSS (ICML 2026) fused spline gates on top of sigma | 2 | 16 | Faithful TR/ARS; degree-2 vector-DCF spline evaluation in 1 opening of $x + r$ | DCF, `fss_bits` 64 | exp / gelu / silu fusefss (2 rounds, 16 B/elem on secret $x$ via dealer re-expansion); other ops as sigma | [fusefss.yaml:1-54](../../prix/config/fusefss.yaml), [prix/fss/spline.py](../../prix/fss/spline.py) |
| `curl` | Curl (CAMLIS 2024) with widened tables | N ≥ 2 | 16 | egk (both products and LUT index) | onehot | pywt bior2.2 one-hot LUTs; exp 2^5 / range 2^4; reciprocal 2^8; inv_sqrt bior [0,16); gelu/silu bior-lut-only; softmax composite; max log_reduction | [curl.yaml:1-66](../../prix/config/curl.yaml) |
| `curl_paper` *(removed on `main`)* | Curl published tables | N ≥ 2 | 16 | egk | onehot | exp range 2^6; reciprocal 2^7; inv_sqrt only on [0,2) (`lut_max_bits: 1`); gelu \|x\|<4; softmax **crypten** | `curl_paper.yaml` (see [curl.yaml](../../prix/config/curl.yaml)) |
| `poly` *(formerly also `nimbus`)* | PUMA / Nimbus-style piecewise polynomials | N ≥ 2 | 16 | egk | onehot | exp/sigmoid_tanh/erf/gelu/silu **poly** (1 batched comparison + degree-4 polynomial); log iter; reciprocal/sqrt/inv_sqrt **NR**; trig NR; composite softmax; max log_reduction | [poly.yaml:1-56](../../prix/config/poly.yaml); [docs/modes_and_configuration.md:23](../../docs/modes_and_configuration.md) |
| `puma` *(ablation variant)* | PUMA approximations moved into 2PC + dealer (PUMA itself is 3PC ABY3 on SPU, so costs are not PUMA's) | N ≥ 2 | **18** | egk | onehot | exp **puma** ((1+x/2^8)^256, 0 below −14); gelu **puma** (4-segment polynomial); silu puma (x·σ(x)); reciprocal/inv_sqrt **spu** (MSB normalisation + 2 Newton steps); sqrt NR | `puma` in [variants_ablation.py](../../benchmarks/variants_ablation.py) |
| `shaft` | SHAFT (NDSS 2025) | N ≥ 2 | 16 | egk | onehot | sigmoid_tanh/erf/gelu/silu **fourier** (gelu period 8, 8 terms; silu 16/12); softmax **ode** (Forward-Euler, 16 iterations, clip [−4, 12]); exp limit; reciprocal NR 10; sqrt/inv_sqrt NR 5 | [shaft.yaml:1-71](../../prix/config/shaft.yaml) |
| `shaft_paper` *(removed on `main`)* | SHAFT published | N ≥ 2 | 16 | egk | onehot | Identical method/param set to shaft (byte-for-byte the same apart from comments) | `shaft_paper.yaml` (see [shaft.yaml](../../prix/config/shaft.yaml)) |
| `crypten` | CrypTen (NeurIPS 2021) + PriX's softmax | N ≥ 2 | 16 | egk | onehot | exp limit (8 iterations); log iter; reciprocal NR 10 (all_pos False); sqrt/inv_sqrt NR 3; sigmoid_tanh reciprocal; erf Taylor 8; gelu erf; silu sigmoid; softmax composite; max log_reduction | [crypten.yaml:1-56](../../prix/config/crypten.yaml) |
| `crypten_paper` *(removed on `main`)* | CrypTen defaults | N ≥ 2 | 16 | egk (replaces CrypTen's local truncation) | onehot | as crypten, but softmax **crypten** (NR on the raw denominator) | `crypten_paper.yaml` (see [crypten.yaml](../../prix/config/crypten.yaml)) |
| `fission` | Fission (IEEE CNS 2025) | 2 + evaluator | 16 | `truncation: fission` | onehot | Every function's method is `fission`: values are permuted and revealed to a plaintext evaluator party, which computes in float64 | [fission.yaml:1-46](../../prix/config/fission.yaml) |
| `hybrid_he` *(now `mpc.he_linear`)* | Cheetah / BOLT-style HE linear layers + default nonlinearities | 2 | 16 | egk; lut_indexing sigma | FSS 48-bit | Same as fss; `he_linear: True`, RNS-BFV N=8192, 6 primes, plaintext t=2^l (auto: min(52, fss_bits−3)), 80-bit flooding, weight bound \|W\|<2^6, server = rank 1 | `mpc.he_linear` ([docs/modes_and_configuration.md](../../docs/modes_and_configuration.md)) |

**Known accuracy limits per preset** (as documented)
- default: exp assumes x ≤ 0; reciprocal/log tabulated on [0,64) and accurate only for x ≳ 1; inv_sqrt covers [2^-16, 2^16) and saturates outside — [docs/modes_and_configuration.md:160](../../docs/modes_and_configuration.md)
- wave_paper/curl: LayerNorm is wrong for variances ≥ 16; lut-only GeLU/SiLU are wrong outside their ranges. Wave's secure final shift adds 1 round and 8 B/elem to the published 2 rounds / 40 B/elem — [docs/modes_and_configuration.md:161-168](../../docs/modes_and_configuration.md)
- crypten: the Taylor erf diverges beyond |x| ≈ 2, so GeLU is wrong for |x| > 2.5–3; NR inv_sqrt is valid only for ~0.15–150 — [docs/modes_and_configuration.md:169](../../docs/modes_and_configuration.md)
- shaft: the ODE softmax clips logits to [−4, 12], so additive masks do not work — [docs/modes_and_configuration.md:170](../../docs/modes_and_configuration.md)
- The accuracy table in the docs is **pre-audit** (old presets, SplitMix64) and awaiting regeneration — [docs/modes_and_configuration.md:136](../../docs/modes_and_configuration.md)

### 2026 Upgrades to fss and wave Presets

#### 1. FSS Preset Upgraded to Wave Indexing + Deferred Shift + 128-knot SiLU
PriX's `fss` preset was upgraded from SIGMA's $\Pi^{\text{TR}}$ indexing to Wave's Grotto prefix-parity DPF and arithmetic DCF indexing with deferred output shift (`lut_indexing: "wave"`, `bior_scale_bits: 12`, `bior_defer_shift: True`). In addition, `silu.bior_size_bits` was increased from 5 to 7 (128 knots on $[0, 16)$, matching GeLU's $h = 0.125$ knot spacing).

**Measured impact (2PC, $f = 16$):**

| Primitive | Metric | Old `fss` ($\Pi^{\text{TR}}$ + explicit shift) | New `fss` (Wave + deferred shift) | Delta / Speedup / Accuracy Gain |
|---|---|---|---|---|
| **`gelu`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 7 rounds<br>80.25 B/elem<br>1,304.2 B/elem<br>8.08e-5 / 7.60e-4 | **5 rounds**<br>**64.25 B/elem**<br>1,496.4 B/elem<br>8.06e-5 / 7.53e-4 | **-2 rounds (-29%)**<br>**-16.0 B/elem (-20%)**<br>+192 B key (arith DCF)<br>Parity accuracy |
| **`silu`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 7 rounds<br>80.25 B/elem<br>1,352.2 B/elem<br>1.09e-3 / 7.53e-3 | **5 rounds**<br>**64.25 B/elem**<br>1,528.4 B/elem<br>**6.83e-5 / 4.74e-4** | **-2 rounds (-29%)**<br>**-16.0 B/elem (-20%)**<br>+176 B key<br>**16x lower error** (128 knots) |
| **`exp`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 7 rounds<br>80.12 B/elem<br>1,304.1 B/elem<br>6.65e-5 / 9.31e-4 | **5 rounds**<br>**64.12 B/elem**<br>1,496.2 B/elem<br>6.56e-5 / 9.37e-4 | **-2 rounds (-29%)**<br>**-16.0 B/elem (-20%)**<br>+192 B key<br>Parity accuracy |
| **`reciprocal`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 4 rounds<br>56.00 B/elem<br>551.9 B/elem<br>9.13e-6 / 4.58e-4 | **2 rounds**<br>**40.00 B/elem**<br>728.0 B/elem<br>**5.65e-6 / 4.59e-4** | **-2 rounds (-50%)**<br>**-16.0 B/elem (-29%)**<br>+176 B key<br>1.6x lower MAE |
| **`inv_sqrt`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 7 rounds<br>344.62 B/elem<br>7,064.8 B/elem<br>2.59e-3 / 1.11e-1 | **5 rounds**<br>**280.62 B/elem**<br>8,281.2 B/elem<br>2.59e-3 / 1.11e-1 | **-2 rounds (-29%)**<br>**-64.0 B/elem (-19%)**<br>+1,216 B key (4 windows)<br>Parity accuracy |
| **`softmax`** | Rounds<br>Online traffic<br>Key size | 25 rounds<br>105.22 B/elem<br>2,101.1 B/elem | **22 rounds**<br>**89.09 B/elem**<br>2,296.1 B/elem | **-3 rounds (-12%)**<br>**-16.1 B/elem (-15%)**<br>+195 B key |
| **`layernorm`** | Rounds<br>Online traffic<br>Key size<br>MAE / MaxErr | 13 rounds<br>37.78 B/elem<br>158.5 B/elem<br>2.23e-5 / 1.15e-4 | **11 rounds**<br>**36.78 B/elem**<br>177.5 B/elem<br>**1.26e-5 / 5.42e-5** | **-2 rounds (-15%)**<br>**-1.0 B/elem (-3%)**<br>+19 B key<br>**2x lower error** (no intermediate TruncPr) |

#### 2. Wide-Domain Slope Scaling Fix for `wave` and `fss`
In `prix/fss/wave.py:_bior_scale_bits(j_depth: int)`, when $j_{\text{depth}} > f$, the bin width $h = 2^{j_{\text{depth}} - f} > 1$. Previously, the extra output scale $s$ was fixed to a constant ($s = 8$ for `wave`, $s = 12$ for `fss`). In Wave's LUT formulation, per-bin slopes are scaled as $c_1 = \operatorname{round}((t_1 - t_0) / 2^{2j_{\text{depth}} - s})$. When $j_{\text{depth}} > f$, $2j_{\text{depth}} - s = 2f + 2(j_{\text{depth}} - f) - s$. This divided slopes by an unintended factor of $2^{2(j_{\text{depth}} - f)}$. For the top inverse-square-root window ($j_{\text{depth}} = 20, f = 16$), this divided by $2^{2(4)} = 256$, quantizing slopes $c_1$ to zero across the entire $[1, 2^{16})$ variance interval.

`prix/fss/wave.py` now boosts $s$ by $2(j_{\text{depth}} - f)$ (clamped to $j_{\text{depth}}$):
```python
if 0 < s < j_depth and j_depth > f:
    s = min(j_depth, s + 2 * (j_depth - f))
```
This preserves full floating/fixed-point slope resolution for wide windows, improving `wave` LayerNorm accuracy by **17x** (MAE $1.78 \times 10^{-3} \to 1.04 \times 10^{-4}$, MaxErr $7.71 \times 10^{-3} \to 4.23 \times 10^{-4}$) and ensuring `fss` maintains high precision on wide variance ranges.

### Inferences
- `shaft` and `shaft_paper` are now functionally identical. Both use EGK truncation, so the "paper" variant no longer differs in protocol, only in name.
- `nimbus` is only a name alias. Nimbus's actual contribution (client-side outer-product HE linear layers and distribution-aware polynomial fitting) is not reproduced: only "piecewise polynomial approximations" are shared with PUMA. The `hybrid_he` comment cites BOLT/Cheetah, not Nimbus.
- No preset reproduces the 2025–2026 literature beyond SHAFT, Wave and Fission. For example, none reproduces BumbleBee, BOLT's full protocol, Ripple, MPCFormer-style distillation, or later 2025–26 papers (to be filled in from the literature side).

### Gaps
- I did not verify, by running code, that each preset's measured rounds and bytes match the published papers. The committed benchmark results are pre-audit — [AGENTS.md "Numbers and benchmarks"](../../AGENTS.md)

## Q2. What protocol building blocks exist?

### Takeaway
PriX has these primitives:
- additive Beaver arithmetic over Z_2^64
- EGK TruncPr, an exact floor, and SIGMA TR/ARS
- comparisons by GMW (A2B, Kogge-Stone carry-lookahead, B2A), a novel 2-round one-hot comparison, and FSS DPF/DCF
- one-hot LUTs (Curl), DPF LUTs (SIGMA) and Grotto prefix-parity DPF LUTs (Wave)
- Fourier triples (SHAFT)
- a Cheetah-style RNS-BFV linear layer
- a Fission permute-and-reveal evaluator
- TTP, simulated TFP and offline-bundle dealers
- experimental dealerless RSS3 3PC

Nonlinear approximation methods are dispatched per function from config.

### Cited Findings
**Arithmetic / truncation (prix/protocols.py)**
- Beaver multiplication and matmul (`_beaver_protocol`), squaring, and masked-weight correlations for static weights (`masked_weights_active`) — [prix/protocols.py:211, 360, 506](../../prix/protocols.py)
- Wrap-corrected truncation `_truncate`/`_wraps`, EGK TruncPr (`_egk_trunc_pr`, `_egk_pre_reveal/_post_reveal`), and secure integer division `_secure_int_div` — [prix/protocols.py:417-470, 588-631](../../prix/protocols.py)
- One-hot LUT evaluation (`_evaluate_lut`, `_evaluate_bior_lut`), one-hot embedding lookup, and `_shuffle`/`_unshuffle` (used by Fission) — [prix/protocols.py:686-858](../../prix/protocols.py)
- One-hot comparison: the dealer provides one-hot chunks of the mask and masked monomials. It takes 2 rounds and 8 + V/8 B/elem, is exact for |x| < 2^(cmp_bits−1), and also serves equality — [prix/onehot_cmp.py:54-272](../../prix/onehot_cmp.py); [docs/modes_and_configuration.md:108](../../docs/modes_and_configuration.md)

**Binary circuits (prix/circuit.py)**
- Kogge-Stone/SPK carry-lookahead circuit (`_spk_circuit`), `a2b`, `b2a`, `_binary_and`, `ltz`, `eqz_2pc`, and comparison operators eq/ne/lt/le/gt/ge — [prix/circuit.py:178-561](../../prix/circuit.py)

**FSS (prix/fss/)**
- DPF key generation and evaluation (`dpf_gen_jit`, `dpf_eval_lt_jit`), FSS MSB (2-way/3-way), `fss_ltz`, `fss_relu` (DReLU), `fss_max_pairwise`, `fss_ltz_and_abs_lt`, and configurable `fss_bits` — [prix/fss/comparisons.py:36-503](../../prix/fss/comparisons.py)
- Arithmetic DCF gen/eval, SIGMA Π^TR (`sigma_tr_trunc`), and SIGMA Π^ARS (`sigma_ars_trunc`) — [prix/fss/truncation.py:30-364](../../prix/fss/truncation.py)
- Wave: Grotto segment parities (`grotto_segment_parities_jit`), Haar LUT in 2 rounds, bior LUT (deterministic and probabilistic `wave_prob` variants), and the secure bior final shift — [prix/fss/wave.py:36-801](../../prix/fss/wave.py)
- FSS PRGs: fixed-key AES-128 MMO (AES-NI/VAES/NEON C kernel) or ChaCha8/12/20, with 128-bit seeds — [prix/fss/primitives.py:113-342](../../prix/fss/primitives.py); [docs/security.md:24-36](../../docs/security.md)

**Approximation methods per function** (from dispatch branches and the docs table)
- exp: bior, haar, split, limit, poly, puma, fission — [prix/approximations/elementary.py:49-207](../../prix/approximations/elementary.py); [docs/modes_and_configuration.md:119](../../docs/modes_and_configuration.md)
- log: bior, haar, iter, fission — [prix/approximations/elementary.py:224-265](../../prix/approximations/elementary.py)
- reciprocal: bior, haar, NR, spu, log, fission — [prix/approximations/elementary.py:310-359](../../prix/approximations/elementary.py)
- inv_sqrt (used by LayerNorm/RMSNorm): haar, haar_scaled, bior, bior_scaled, tailored_haar, float_lut, spu, NR, fission — [prix/approximations/elementary.py:468-573](../../prix/approximations/elementary.py); [docs/modes_and_configuration.md:121](../../docs/modes_and_configuration.md)
- sqrt: bior, haar, NR, fission — [prix/approximations/elementary.py:583](../../prix/approximations/elementary.py)
- sigmoid/tanh: haar, bior, haar-lut-only, bior-lut-only, chebyshev, reciprocal, poly, fourier, fission — [prix/approximations/activations.py:105-293](../../prix/approximations/activations.py)
- erf: haar, bior, *-lut-only, Taylor, tanh, poly, fourier, fission — [prix/approximations/activations.py:303-379](../../prix/approximations/activations.py)
- gelu: haar, bior, haar-lut-only, bior-lut-only, haar-clip, bior-clip, erf, puma, poly, fourier, fission — [prix/approximations/activations.py:412-491](../../prix/approximations/activations.py)
- silu: same set, with `sigmoid` in place of `erf` — [prix/approximations/activations.py:501-580](../../prix/approximations/activations.py)
- softmax: composite, crypten, ode (SHAFT), fission. log_softmax: composite, fission. layernorm (also RMSNorm): composite, fission — [prix/approximations/activations.py:623-777](../../prix/approximations/activations.py); [docs/modes_and_configuration.md:125-127](../../docs/modes_and_configuration.md)
- max: tree, log_reduction, double_log_reduction, accelerated_cascade. topk_mask: pairwise, argmax — [prix/approximations/reductions.py:328-460](../../prix/approximations/reductions.py)
- trigonometry: bior, haar, NR (CrypTen-style) — [prix/config/default.yaml:72-77](../../prix/config/default.yaml)
- Tiled online softmax ("flash attention" style) and `FlashMultiheadAttention` — [prix/nn/flash_attention.py:44, 224](../../prix/nn/flash_attention.py)

**HE (prix/he/)**
- Cheetah-style RNS-BFV linear layer, with coefficient packing. Steps: local share reduction mod t; the client encrypts its share; the server does an NTT-domain multiply, masks, re-randomizes and floods; then a single secure comparison lifts Z_t→Z_2^64, followed by truncation. Cost: one HE round trip per layer plus one comparison — [prix/he/bfv.py:8-40](../../prix/he/bfv.py)
- Parameters: N=8192, six 31-bit NTT primes (log q ≈ 186), 80-bit flooding. The TenSEAL backend (`seal.py`) is an insecure toy and is rejected. The dealer is still needed for the lift's comparison keys — [docs/security.md:68](../../docs/security.md); `mpc.he_linear` ([docs/modes_and_configuration.md](../../docs/modes_and_configuration.md))
- HE covers linear layers only. There is no HE nonlinearity, and the paper says HE "removes the dealer for linear layers" only — [paper/prix.tex:349](../../paper/prix.tex)

**Fission evaluator**
- `EvaluatorServer`/`EvaluatorClient` support exp, log, reciprocal, inv_sqrt, sqrt, cos, sin, sigmoid, tanh, erf, gelu, silu, softmax, log_softmax, relu and layernorm — [prix/evaluator.py:51-83, 85, 220](../../prix/evaluator.py)
- Values are permuted, not masked, and row-wise ops use an independent column permutation per row — [docs/security.md:71](../../docs/security.md); [prix/approximations/dispatch.py:72](../../prix/approximations/dispatch.py). The paper says "permuted, masked values" — [paper/prix.tex:347](../../paper/prix.tex). This **conflicts** with docs/security.md, which says "not masked".

**Dealers / correlated randomness**
- TTP (online dealer process at rank world_size), offline dealer (`mpc.dealer: true` or `"files"`, single-use bundles with a ledger), and TFP (simulated, insecure, opt-in only) — [docs/security.md:10-20](../../docs/security.md)
- Provider modules: base, ring (ring matmul kernels), tfp, ttp — [prix/provider/](../../prix/provider/base.py)

**RSS3 (experimental)**
- 3-party replicated sharing over Z_2^64, with dealerless `mul`/`matmul` and Party-2-assisted wrap-corrected truncation. Disabled unless `PRIX_EXPERIMENTAL_RSS3=1`, and unused by any preset — [prix/security.py:24-30, 280, 510-527](../../prix/security.py); [docs/security.md:70](../../docs/security.md)
- RSS3's nonlinearities (`ltz`, `relu`, `softmax`) convert `to_additive()`, run the 2PC/N-party additive protocol, and convert back. There is no native 3PC nonlinear protocol — [prix/security.py:585-595](../../prix/security.py)

### Inferences
- PriX has no OT-based / silent-OT (Ferret, VOLE) or PCG-based dealer-free correlation generation for 2PC. A repo-wide grep found no matches for silent/ferret/oblivious transfer. Nonlinearities always require a dealer, except in RSS3 (which delegates nonlinearities to the additive path and so still needs one) and HE linear layers.
- Nothing is implemented from these families: GPU-native FSS beyond XLA, HE-based nonlinearities (e.g., BumbleBee/Nimbus-style), MPC-friendly model substitutions (MPCFormer's 2Quad / ReLU-softmax), or attention-specific protocols beyond online softmax tiling.

### Gaps
- I did not trace whether `chebyshev` sigmoid/tanh or `tailored_haar` are exercised by any preset (neither is selected in any YAML).

## Q3. What LLM-oriented features exist?

### Takeaway
PriX includes:
- an encrypted KV cache (MHA/GQA, and an MLA latent cache)
- greedy generation and private speculative decoding
- DeepSeek-V3-style MoE with oblivious (default) or revealed routing, and MLA
- Megatron-style intra-party tensor parallelism and micro-batch pipelining
- INT8 limb-decomposed ring matmuls
- LoRA, reverse-mode autograd, and SGD/Adam training
- private RAG (oblivious top-k)
- PyTorch/JAX converters
- a model zoo covering BERT, GPT-2, GPT-Neo, Llama, ModernBERT, Gemma 2/3, Qwen3, SmolLM2, ViT/SigLIP and Kimi K2/Moonlight-style MoE

Quantization means INT8 kernels for exact ring arithmetic, not low-bit secure inference protocols.

### Cited Findings
- `KVCache`, `MLAKVCache`, `CachedCausalAttention` (RoPE, MHA/GQA), `CachedDecoderLM`, `generate_cached`, and `speculative_decode`. Speculative decoding leaks the accepted-token count per step; the prefix-AND is oblivious — [prix/nn/generation.py:8-40, 106-439](../../prix/nn/generation.py)
- `MLAttention` (DeepSeek MLA) and `MoE`. In the MoE, `routing="oblivious"` evaluates every expert (costing n_experts/top_k times the expert work), while `routing="revealed"` is insecure and only a cost baseline. `expert_loader` streams experts from disk — [prix/nn/module.py:1505, 1632-1660, 1820-1830](../../prix/nn/module.py)
- Tensor-parallel layers (`ColumnParallelLinear`, `RowParallelLinear`, `ParallelMultiheadAttention`, `ParallelFFN`, `ShardedMoE`, `shard_model_tp`). These add zero inter-party rounds — [prix/nn/sharded.py:56-380](../../prix/nn/sharded.py); [prix/sharding.py:1-14](../../prix/sharding.py)
- Micro-batch pipelining, which overlaps communication with computation (`MicroBatchPipeline`, `pipelined_linear`) — [prix/pipeline.py:1-6, 63-384](../../prix/pipeline.py)
- `Int8Linear`: symmetric per-channel INT8 weights, with the matmul done by radix-256 limb decomposition on INT8 tensor cores/MXUs, preserving exact Z_2^64 arithmetic — [prix/nn/quantized.py:1-87](../../prix/nn/quantized.py)
- LoRA (`LoRALinear`, `inject_lora`) — [prix/nn/lora.py:37-182](../../prix/nn/lora.py)
- Autograd (`value_and_grad`, `grad`, `backward`), gradient rules (grouped conv2d and `dot(weights=...)` are not supported), and SGD/Adam optimizers (Adam's eps defaults to 1e-2 because of fixed-point underflow) — [prix/autograd.py:198-360](../../prix/autograd.py); [prix/gradients.py:302-303, 794-795](../../prix/gradients.py); [prix/optim/__init__.py:1-15](../../prix/optim/__init__.py)
- Private RAG: `ObliviousRetriever`, with q·D^T similarity and oblivious `topk_mask` — [prix/rag.py:8-23](../../prix/rag.py)
- Converters `from_pytorch` and `from_jax`. Unsupported primitives raise `NotImplementedError`, e.g. secret indices, >2-case select and some convolutions — [prix/nn/from_pytorch.py:426](../../prix/nn/from_pytorch.py); [prix/nn/from_jax.py:737-740](../../prix/nn/from_jax.py)
- Model zoo:
  - BERT (tiny/base/large), GPT-2, GPT-Neo, Llama (1B, 8B configs) and ModernBERT — [examples/llms/models/__init__.py](../../examples/llms/models/__init__.py)
  - Single blocks of real 2024–25 checkpoints: Gemma 3 270M, Gemma 2 2B (logit softcapping), Qwen3 0.6B (QK-norm, GQA), SmolLM2 135M, and ViT-B/16 / SigLIP — [examples/llms/models/modern.py:14-26, 367](../../examples/llms/models/modern.py)
  - DeepSeek-V3 / Kimi K2 / Moonlight MoE+MLA blocks — [examples/llms/models/moe.py:1-12](../../examples/llms/models/moe.py)
  - HF weight loading — [examples/llms/models/hf_weights.py](../../examples/llms/models/hf_weights.py)
- Norm prescale calibration for wide activations (e.g., Gemma 3): `calibrate_norm_prescale` — [prix/nn/module.py:843](../../prix/nn/module.py); [prix/config/default.yaml:110](../../prix/config/default.yaml)
- Hardware: JAX on CPU, CUDA GPU, and TPU (bit-exact int8 ring kernels, one chip per party) — [README.md:58](../../README.md)

### Inferences
- These are covered: KV-cache decoding, GQA/MLA, MoE and speculative decoding.
- These are not covered:
  - secure sampling (only greedy argmax is implemented: `_greedy_token`, [prix/nn/generation.py:370](../../prix/nn/generation.py))
  - token pruning, early exit, or KV-cache compression protocols
  - low-bit (e.g., 4-bit/ternary) secure inference
  - long-context/sparse-attention secure protocols beyond online softmax tiling

### Gaps
- The paper says it reports no measured speculative-decoding speedup (a TODO) — [paper/prix.tex:826](../../paper/prix.tex)
- The paper says TPU, multi-accelerator sharding and HE are "implemented but not evaluated" — [paper/prix.tex:688](../../paper/prix.tex)

## Q4. What do the docs, README, baselines README and paper say about limitations, plans, TODOs and related work?

### Takeaway
The code has no roadmap or TODO list; a grep for TODO/FIXME/"future work"/"planned" in prix/, docs/ and README found nothing substantive. The stated limitations are:
- semi-honest security only
- a trusted dealer
- single-block benchmarks with n=16 tokens
- reimplementations rather than original artifacts
- unevaluated TPU/sharding/HE paths
- pre-audit benchmark numbers

The paper's related work names Gazelle, Cheetah, Iron, BOLT, BumbleBee, Nimbus, Grotto, Ripple, MPCFormer, Orca, Piranha, CryptGPU, EzPC/CrypTFlow2/SiRNN/SCI, MP-SPDZ and SPU. Most of these are not implemented as presets.

### Cited Findings
- Related work lists hybrid HE–MPC systems (Gazelle, Cheetah, Iron, BOLT, BumbleBee, Nimbus), FSS work (Boyle et al., LLAMA, SIGMA, Grotto), wavelet LUTs (Wave, Ripple, Curl), SHAFT, PUMA/BOLT polynomials and MPCFormer (distillation). It states "PriX does not propose a new primitive for elementwise functions" — [paper/prix.tex:155-176](../../paper/prix.tex)
- GPU MPC related work: CryptGPU, Piranha, Orca and SIGMA. PriX instead targets GPUs via the XLA compiler — [paper/prix.tex:165-168](../../paper/prix.tex)
- Threat model: two semi-honest computing parties plus a non-colluding dealer ("the setting of CrypTen, SIGMA, Orca, and Curl"). Architecture and shapes are revealed — [paper/prix.tex:211-217](../../paper/prix.tex)
- Malicious security is not provided. It would need SPDZ-style MACs, verifiable truncation and verifiable FSS key evaluation — [paper/prix.tex:680-682](../../paper/prix.tex)
- Limitations: the trusted dealer (2PC key/triple generation is not implemented); benchmarks use single blocks with n=16 tokens on one machine or an emulated network; there is no end-to-end multi-machine full-model latency; comparisons use reimplementations; TPU, sharding and HE are not evaluated — [paper/prix.tex:684-688](../../paper/prix.tex)
- Author TODOs in the paper: run official artifacts for SIGMA/SHAFT/PUMA [paper/prix.tex:631-634](../../paper/prix.tex); add an ideal functionality and simulator sketch [paper/prix.tex:648-649](../../paper/prix.tex); confirm the SIGMA truncation-leakage citation [paper/prix.tex:655](../../paper/prix.tex); add an AES column to the PRG table [paper/prix.tex:675-677](../../paper/prix.tex); add a speculative-decoding speedup [paper/prix.tex:826](../../paper/prix.tex)
- The baselines directory runs the official SHAFT (NDSS'25), SPU/PUMA and SIGMA (PoPETs'24, GPU-MPC) artifacts on BERT-base GLUE subsets (SST-2, MRPC, MNLI) — [baselines/README.md:1-38, 74, 131, 173](../../baselines/README.md). Baseline subdirectories `curl/` and `sci/` also exist — [baselines/](../../baselines/README.md)
- README: "every major MPC method, one API, CPU or GPU". It lists Wave, SIGMA, Curl, PUMA-style polynomials, SHAFT, CrypTen and Fission. It says the HE linear layers "are not yet evaluated", and that benchmark figures predate the security audit — [README.md:10-25, 18, 46](../../README.md)
- docs/security.md: the threat model is semi-honest dishonest-majority 2PC (N-party additive for non-FSS modes). `active_security` is only a Beaver-consistency check — [docs/security.md:3-6](../../docs/security.md)
- Upstream SHAFT has a leakage bug: the opened Fourier mask reveals the input to within one period. PriX fixes it at the same cost — [docs/security.md:63](../../docs/security.md); [paper/prix.tex:661-665](../../paper/prix.tex)
- **Stale paper text (snapshot at `4724761`):**
  - The paper still said `crypten` and `shaft` reproduce local share truncation, and that SplitMix64 is an opt-in debug PRG [paper/prix.tex:643-660, 672-674](../../paper/prix.tex). docs/security.md says both have been completely removed and are rejected [docs/security.md:31, 41, 62](../../docs/security.md).
  - The paper describes the FSS PRG as "Davies–Meyer" [paper/prix.tex:673](../../paper/prix.tex), while the docs say MMO, "not Davies-Meyer" [docs/security.md:28](../../docs/security.md).
  - The paper mentions a `sigma_ext` variant [paper/prix.tex:341](../../paper/prix.tex), which the code renamed to `sigma` [prix/config/config.py:258](../../prix/config/config.py).
- Code-level unsupported items: autograd for grouped conv2d and for `dot(weights=...)` [prix/gradients.py:302, 794](../../prix/gradients.py); the Fission softmax supports only some dims [prix/approximations/activations.py:714](../../prix/approximations/activations.py); nuclear norm is not implemented [prix/approximations/elementary.py:827](../../prix/approximations/elementary.py)

### Inferences
- The paper's related work stops around 2024, plus the 2025 papers BumbleBee, SHAFT, Wave and Fission. It cites no other 2025–2026 MPC-Transformer work, so the gap analysis needs the literature side to list newer protocols.

### Gaps
- `paper/references.bib` was not fully enumerated. Exact years and venues for BumbleBee/Nimbus/Ripple should come from the bib or the literature researcher.

## Q5. Which threat models / deployment settings are NOT covered?

### Takeaway
PriX covers only semi-honest security with a non-colluding dealer (or evaluator). Its main setting is 2PC plus a dealer, with N-party additive sharing for non-FSS modes, and experimental 3PC RSS that still uses the additive path for nonlinearities. These are absent:
- malicious or covert security
- honest-majority 3PC/4PC as a supported mode
- dealer-free 2PC (OT/silent-OT/VOLE/PCG or 2PC FSS key generation)
- full-HE or HE-nonlinearity client-server protocols
- verifiable or robust computation

### Cited Findings
- Semi-honest only. `malicious_audit` and `active_security` are not malicious security — [docs/security.md:3-6, 69](../../docs/security.md); [prix/security.py:13-23](../../prix/security.py); [AGENTS.md "Security invariants"](../../AGENTS.md)
- RSS3 is experimental, opt-in and unused by presets, and its nonlinearities go via additive conversion — [docs/security.md:70](../../docs/security.md); [prix/security.py:585-595](../../prix/security.py)
- The dealer is required. Removing it via 2PC generation is listed as a limitation, not implemented — [paper/prix.tex:685](../../paper/prix.tex). Even `mpc.he_linear` needs the dealer for the lift comparison's keys — [docs/security.md:68](../../docs/security.md)
- FSS modes are 2-party only (they raise with more parties) — [docs/modes_and_configuration.md:5](../../docs/modes_and_configuration.md)
- GPU is supported via JAX/XLA (CUDA) and TPU — [README.md:22, 58](../../README.md); [docs/hardware.md](../../docs/hardware.md). The paper says PriX targets GPUs "through a compiler rather than hand-written kernels" — [paper/prix.tex:168](../../paper/prix.tex)
- Fission requires a third non-colluding party that sees permuted plaintext — [docs/security.md:71](../../docs/security.md)
- Leakage features are opt-in: revealed MoE routing and the speculative-decoding acceptance count — [paper/prix.tex:667-670](../../paper/prix.tex)
- Input ranges are not checked at run time; out-of-domain inputs give silently wrong values — [docs/security.md:72](../../docs/security.md)

### Inferences
- For a 2025–26 gap analysis, PriX does not cover:
  - malicious-secure 2PC/3PC transformer inference
  - honest-majority 3PC (ABY3/Falcon/PUMA-native, SecretFlow-style) or 4PC
  - OT/silent-OT 2PC without a dealer (Cheetah/BumbleBee/BOLT nonlinear protocols, SIRNN-style)
  - HE-heavy client-server protocols (e.g., Nimbus's outer-product packing, NEXUS/THOR-style non-interactive FHE inference)
  - TEE hybrids
  - output-privacy/DP mechanisms
  - verifiable inference
- PriX does cover multi-backend GPU/TPU execution, unlike most reimplementation frameworks.

### Gaps
- I could not confirm from code whether `TTPServer` supports multiple distrusting clients or a dealer-as-a-service deployment beyond `prix.serve(rank=world_size)`.

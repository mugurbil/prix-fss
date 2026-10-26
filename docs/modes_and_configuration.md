# MPC Approximation Modes & Configuration Reference

PriX ships eight presets out of the box (`default` plus seven protocol families), selectable via `mode="default" | "curl" | "wave" | "sigma" | "poly" | "shaft" | "crypten" | "fission"` in `prix.run`, `@prix.mpc.run_multiprocess`, `prix.init`, or `prix.set_mode`.

---

## 1. Overview of the Modes

| Mode Name | Config File | Truncation | Nonlinear Approximations | Reference |
|---|---|---|---|---|
| **`"default"`** *(what you get with no `mode`)* | [`configs/default.yaml`](../configs/default.yaml) | `[EGK+20]` for products (`truncation="egk"`) + SIGMA's 1-round faithful Truncate-Reduce for LUT indexing (`lut_indexing="sigma"`); both are secure 2PC protocols. Division by a public integer (means, pooling) uses local share truncation, which fails with probability about $|v| \cdot 2^{f-64}$ per element | Wave's $\text{bior}(5,3)$ & Haar FSS Wavelet LUTs with 32-knot GeLU/SiLU tables, 48-bit FSS comparisons, length-sized softmax reciprocal and range-extended `inv_sqrt` (`bior_scaled`, variances in $[2^{-16}, 2^{16})$): 3 rounds per LUT; more accurate than 2-round `"wave"` and with less local compute (see [benchmarks](benchmarks.md#2-fss-and-wavelet-modes-default-wave-sigma-curl-shaft) for measured numbers) | Wave (PoPETs 2025) + SIGMA (PoPETs 2024) |
| **`"curl"`** | [`configs/curl.yaml`](../configs/curl.yaml) | `[EGK+20]` probabilistic (`egk`) | Biorthogonal-2.2 & Haar Wavelet LUTs (one-hot correlations) for `exp`, `log`, `reciprocal`, `sqrt`, `inv_sqrt`, `sigmoid`, `tanh`, `erf`, `gelu`, `silu` | [**Curl (CAMLIS 2024)**](https://eprint.iacr.org/2024/1127) |
| **`"wave"`** | [`configs/wave.yaml`](../configs/wave.yaml) | Deterministic DPF/DCF (`wave`) or probabilistic (`wave_prob`) for LUTs; `egk` or `crypten` for products | 2-round Function Secret Sharing (Grotto DPF segment parities + arithmetic DCF + generalized Beaver tuples) with $\text{bior}(5,3)$ & Haar Wavelet LUTs | [**Wave (PoPETs 2025)**](https://doi.org/10.56553/popets-2025-0083) |
| **`"sigma"`** | [`configs/sigma.yaml`](../configs/sigma.yaml) | Faithful Truncate-Reduce (`lut_indexing="sigma"`) + SIGMA's arithmetic right shift for products (`trunc_pr="sigma_ars"`) | Faithful SIGMA two-phase FSS protocols (DPF sign/clip comparisons + $\Pi^{\text{Select}}$ mux + 1-round $\Pi^{\text{TR}}_{n,f}$ + 2-round Grotto DPF 0th-order LUTs, two-table $2^8\times 2^8$ `nexp`, tailored `inv_sqrt`) | [**SIGMA (PoPETs 2024)**](https://doi.org/10.56553/popets-2024-0107) |
| **`"poly"`** | [`configs/poly.yaml`](../configs/poly.yaml) | CrypTen (`crypten`) | Piecewise low-degree polynomials for `gelu`, `silu`, `exp`, `sigmoid`, `tanh`, `erf` (1 batched comparison + degree-4 polynomial, no LUTs) | [**PUMA (arXiv 2023)**](https://arxiv.org/abs/2307.12533), [**Nimbus (NeurIPS 2024)**](https://arxiv.org/abs/2411.15707) |
| **`"shaft"`** | [`configs/shaft.yaml`](../configs/shaft.yaml) | CrypTen (`crypten`) | 1-round trigonometric-triple Fourier series (`gelu`, `silu`, `erf`, `sigmoid`, `tanh`) + constant-round Forward-Euler ODE `softmax` | [**SHAFT (NDSS 2025)**](https://www.ndss-symposium.org/ndss-paper/shaft-secure-handy-accurate-and-fast-transformer-inference/) |
| **`"crypten"`** | [`configs/approximations.yaml`](../configs/approximations.yaml) | CrypTen (`crypten`) | Limit `exp`, Newton–Raphson `reciprocal`/`sqrt`/`inv_sqrt`, Taylor `erf`, sigmoid-based `silu`, standard `softmax` | [**CrypTen (NeurIPS 2021)**](https://arxiv.org/abs/2109.00984) |
| **`"fission"`** | [`configs/fission.yaml`](../configs/fission.yaml) | Fission (`fission`) | Permute-and-reveal to a non-colluding plaintext evaluator party (`EvaluatorServer`, auto-spawned by `prix.run`) | [**Fission (IEEE CNS 2025)**](https://eprint.iacr.org/2025/653) |

---

## 2. Switching Modes in Code

### Whole-Experiment Mode Selection
Pass `mode=` to `@prix.mpc.run_multiprocess` or `prix.run`:
```python
import prix

@prix.mpc.run_multiprocess(world_size=2, mode="wave")
def run_wave():
    x = prix.array([-1.5, 0.0, 1.5])
    return x.gelu().reconstruct()
```

Or switch dynamically inside a process using `prix.set_mode`:
```python
prix.set_mode("curl")      # Curl Wavelet LUTs
prix.set_mode("wave")     # Wave 2-round FSS + bior(5,3)/Haar Wavelet LUTs
prix.set_mode("sigma")    # SIGMA 2-round FSS comparisons + Haar LUTs
prix.set_mode("poly")     # PUMA / Nimbus piecewise low-degree polynomials
prix.set_mode("shaft")    # SHAFT Fourier + ODE
prix.set_mode("crypten")  # CrypTen classic approximations
prix.set_mode("fission")  # Fission evaluator
```

> [!WARNING]
> Fission mode needs an evaluator process, which is only started when the run itself is launched in Fission mode (`prix.run(fn, mode="fission")`, or `evaluator_size>=1`). Switching to `"fission"` with `prix.set_mode` inside a run that was started without an evaluator makes later nonlinearities fail.

---

## 3. Mixing & Customizing Methods via `prix.cfg`

Because `prix.cfg` deep-merges every preset onto `default.yaml`, you can freely mix methods from different papers (for example, combining **SHAFT's ODE Softmax** and **1-round Fourier GeLU** with **Curl's Wavelet LUT LayerNorm/InvSqrt** and **EGK truncation**):

```python
import prix

@prix.mpc.run_multiprocess(world_size=2, mode="curl")
def hybrid_curl_shaft():
    # Base mode is "default" (Wave bior(5,3) FSS LUTs + SIGMA TR indexing + EGK truncation);
    # override GeLU and Softmax to use SHAFT's Fourier & ODE approximations:
    with prix.cfg.temp_override({
        "functions.gelu.method": "fourier",
        "functions.gelu.fs_period": 8,
        "functions.gelu.fs_terms": 8,
        "functions.softmax.method": "ode",
        "functions.softmax.ode_iter_num": 16,
    }):
        x = prix.randn(2, 16, 64)
        return x.gelu().softmax(dim=-1).reconstruct()
```

---

## 4. Key Configuration Options (`prix.cfg`)

| Config Path | Options / Default | Description |
|---|---|---|
| `encoder.precision_bits` | `16` (int) | Fixed-point fractional precision bits ($2^{16} = 65536$). |
| `encoder.truncation` | `"egk"` \| `"crypten"` \| `"fission"` | Fixed-point rescaling ($\gg f$) after **every product** (`matmul`, `mul`, `square`). A $\pm 1$ error here is 1 ULP, so probabilistic protocols are acceptable. *(Formerly `encoder.trunc_method.prod`.)* |
| `encoder.lut_indexing` | `"egk"` \| `"wave"` \| `"wave_prob"` \| `"sigma"` \| `"crypten"` \| `"fission"` | How a secret LUT **input** is reduced to its bin index ($\gg \mathfrak{j}$, where $\mathfrak{j}$ depends on the table, not on $f$) *before* the lookup. Kept separate from `truncation` because a $\pm 1$ error here is a jump to the neighbouring wavelet knot (Curl's boundary error), and because in FSS modes it is fused into the LUT protocol itself rather than being a standalone primitive (`"wave"` = deterministic DPF/DCF; `"wave_prob"` = 0-round local split + $J$-level DPF; `"sigma"` = SIGMA's 1-round faithful $\Pi^{\text{TR}}_{n,f}$ (single-path DCF) followed by a $J$-level DPF LUT; usable with `mode="sigma"` (Haar tables) **and** with `mode="wave"`, where it gives Wave's exact $\text{bior}(5,3)$ accuracy at 3 rounds with less local compute than the 2-round Grotto variant, up to about $5\times$ for `reciprocal`/`inv_sqrt`). |
| `mpc.protocol` | `"beaver"` \| `"fss"` | Underlying comparison & LUT protocol (`"fss"` uses 2-round Function Secret Sharing in `sigma` and `wave` modes). |
| `mpc.provider` | `"TFP"` \| `"TTP"` | Correlated randomness dealer (`TrustedFirstParty` vs. `TrustedThirdParty`). |
| `mpc.dealer` | `False` \| `True` | An offline dealer process ([`prix.dealer`](dealer.md)) occupies rank `world_size` and ships preprocessing bundles before the online phase. |
| `mpc.prng` | `"splitmix64"` \| `"siphash24"` | PRG for Beaver triples and masks. SplitMix64 is fast but not cryptographic; real dealers need `"siphash24"`. |
| `functions.exp.method` | `"bior"` \| `"haar"` \| `"split"` \| `"limit"` \| `"poly"` \| `"fission"` | Exponential approximation (`iterations`, `bior_size_bits`, `lut_max_bits`, `neg_lut_size`). |
| `functions.reciprocal.method` | `"bior"` \| `"haar"` \| `"NR"` \| `"fission"` | Reciprocal $1/x$ (`nr_iters`, `bior_size_bits`, `lut_max_bits`). |
| `functions.inv_sqrt.method` | `"bior"` \| `"haar"` \| `"tailored_haar"` \| `"NR"` \| `"fission"` | Inverse square root $1/\sqrt{x}$ used in `LayerNorm` and `RMSNorm`. |
| `functions.gelu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"fourier"` \| `"erf"` \| `"poly"` \| `"fission"` | GeLU activation. `"bior"`/`"haar"`: ReLU(x) − LUT(\|x\|) on \|x\| < 2^`lut_max_bits` with one batched comparison, exact outside the table (`default`: bior; `sigma`: haar, SIGMA's two-phase protocol). `"*-lut-only"`: one table over [−2^m, 2^m), one round cheaper but **wrong outside that range** (Curl/Wave papers; real ViT FFN inputs reach \|x\| ≈ 46). `fs_period`, `fs_terms` for SHAFT Fourier. |
| `functions.silu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"fourier"` \| `"sigmoid"` \| `"poly"` \| `"fission"` | SiLU / Swish activation; same tail behaviour as GeLU. |
| `functions.sigmoid_tanh.method` | `"bior"` \| `"fourier"` \| `"reciprocal"` \| `"chebyshev"` \| `"poly"` \| `"fission"` | Sigmoid and Tanh activations. |
| `functions.softmax.method` | `"approximation"` \| `"ode"` \| `"fission"` | Softmax (`"ode"` uses SHAFT Forward-Euler ODE with `ode_iter_num`, `ode_ub`, `ode_lb`). |
| `functions.layernorm.method` | `"approximation"` \| `"fission"` | LayerNorm / RMSNorm normalization method. |

---

## 5. Accuracy and Valid Input Ranges

Each mode's approximations are only accurate on a limited input range, and **inputs outside that range are not clamped or flagged: they silently return wrong values.** The table shows the measured error of each function as shipped (default config of each mode, 2 parties, 10 repeats, compared with exact float64 results). Each cell is *median absolute error / typical worst error within one run*; ⚠ marks runs where some output was off by more than 1.

<!-- generated:accuracy_ranges:begin -->
| Function (inputs) | `default` | `wave` | `sigma` | `curl` | `poly` | `shaft` | `crypten` | `fission` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp, [-8, 0] | 1e-4 / 0.0139 | 1e-4 / 0.0139 | 8e-6 / 3e-5 | 3e-4 / 0.142 | 2e-3 / 0.011 | 4e-4 / 2e-3 | 4e-4 / 2e-3 | 4e-6 / 8e-6 |
| exp, [-4, 2] | 3e-3 / 7.39 | 3e-3 / 7.39 | 3e-5 / 7.39 | 9e-3 / 7.39 | 3e-3 / 0.0115 | 1e-3 / 0.0699 | 1e-3 / 0.0795 | 5e-6 / 5e-5 |
| log, [0.1, 50] | 2e-5 / 2.7 | 2e-5 / 2.7 | 3e-3 / 0.215 | 1e-5 / 2.7 | 0.0203 / 0.0358 | 0.0201 / 0.0357 | 0.0201 / 0.0337 | 4e-6 / 6e-5 |
| 1/x, [0.1, 50] | 2e-5 / 1.6e4 | 2e-5 / 1.6e4 | 2e-5 / 1.09 | 6e-6 / 1.6e4 | 9e-5 / 7e-4 | 9e-5 / 6e-4 | 9e-5 / 7e-4 | 3e-6 / 6e-4 |
| 1/sqrt{x}, [0.05, 50] | 2e-5 / 2e-4 | 2e-5 / 2e-4 | 0.124 / 2.89 | 0.125 / 193.21 | 2e-5 / 0.24 | 2e-5 / 0.235 | 2e-5 / 0.235 | 4e-6 / 1e-4 |
| Sigmoid, [-8, 8] | 3e-5 / 5e-4 | 3e-5 / 5e-4 | 4e-4 / 0.0312 | 5e-5 / 4e-3 | 1e-3 / 9e-3 | 0.0187 / 0.5 | 2e-4 / 2e-3 | 4e-6 / 8e-6 |
| Tanh, [-6, 6] | 2e-5 / 1e-3 | 2e-5 / 1e-3 | 3e-4 / 0.0623 | 2e-5 / 1e-2 | 1e-3 / 0.0176 | 0.0351 / 0.093 | 1e-4 / 5e-3 | 3e-6 / 9e-6 |
| Erf, [-4, 4] | 3e-5 / 1e-3 | 3e-5 / 1e-3 | 3e-4 / 0.0703 | 5e-5 / 0.0112 | 2e-3 / 0.015 | 0.0273 / 0.0712 | 0.243 / 3.7e6 | 3e-6 / 8e-6 |
| GeLU, [-6, 6] | 3e-5 / 4e-3 | 1e-4 / 0.0158 | 6e-5 / 4e-3 | 3e-4 / 0.157 | 4e-4 / 4e-3 | 4e-4 / 4e-3 | 0.919 / 1.7e6 | 3e-6 / 1e-5 |
| SiLU, [-8, 8] | 2e-4 / 9e-3 | 9e-4 / 0.0377 | 3e-4 / 6e-3 | 3e-3 / 0.431 | 5e-3 / 0.0148 | 6e-4 / 5e-3 | 6e-4 / 2e-3 | 4e-6 / 8e-6 |
| Softmax (L=32) | 4e-5 / 3e-3 | 4e-5 / 3e-3 | 2e-5 / 2e-3 | 1e-4 / 0.0179 | 6e-4 / 6e-3 | 3e-4 / 0.0523 | 1e-4 / 4e-3 | 4e-6 / 8e-6 |
| LayerNorm (d=64) | 2e-5 / 2e-4 | 2e-5 / 2e-4 | 3e-4 / 3e-3 | 1e-5 / 9e-5 | 9e-6 / 1e-4 | 1e-5 / 2e-4 | 9e-6 / 2e-4 | 4e-6 / 1e-5 |

Each cell is median absolute error / worst-case absolute error over the test grid (10 runs); worst-case values above 1 indicate an input-range violation, not approximation error.
<!-- generated:accuracy_ranges:end -->

**Known limits:**
- **`default` / `wave`:** `exp` assumes non-positive inputs (`all_neg: True`; positive inputs return about 0; Softmax only ever needs $x - \max \le 0$). `reciprocal` and `log` are tabulated on $[0, 64)$ with spacing $1/4$ and are only accurate for $x \gtrsim 1$ (the $[0.1, 1)$ part of the test grid hits the pole; Softmax denominators are $\ge 1$ and the table is widened to the sequence length automatically). `inv_sqrt` is range-extended to variances in $[2^{-16}, 2^{16})$ (`wave`: $[2^{-8}, 2^{16})$); GeLU/SiLU cover $|x| < 8$ / $|x| < 16$. Within those ranges every function is accurate to $\le 10^{-3}$ median error.
- **`sigma`:** same `exp`/`reciprocal` conventions as SIGMA ($f=12$-style tables at $f=16$); its `log` and `reciprocal` tables are coarser (worst error about 0.12 and 0.03 on [1, 50]). `inv_sqrt` keeps SIGMA's two-interval table, which stops at 16 (inputs ≥ 16 are wrong), so **LayerNorm is wrong for row variances of 16 or more** (the `sigma_ext` benchmark variant shows the effect of lifting this).
- **`curl`:** PriX's Curl preset widens the original Curl tables (the Curl reference covers `inv_sqrt` only on [0, 2) and GeLU only on |x| < 4, so LayerNorm with row variances ≥ 2 fails there). With PriX's defaults:
  - `inv_sqrt` covers [0, 16) (`lut_max_bits: 4`), so **LayerNorm is wrong for row variances of 16 or more**.
  - GeLU and SiLU use single tables (`bior-lut-only`) on about [−8, 7.9] and [−16, 15.9] and are **wrong outside them**.
  - `exp` assumes non-positive inputs on [−16, 0] (`all_neg: True`), so positive inputs return about 0, and it is coarse near 0.
  - Reciprocal and log are tabulated on [0, 64) and are inaccurate for inputs near 0.1.
  - Widen a function's range by raising its `lut_max_bits` (and `bior_size_bits` for resolution) via `prix.cfg.temp_override`.
- **`crypten`:** erf uses an 8-term Taylor series, the same as in CrypTen. It is accurate for |x| up to about 1.6 and diverges beyond about 2 (error > 1 at |x| = 2.25), so GeLU, which evaluates erf(x/√2), is wrong for |x| above about 2.5–3. `inv_sqrt` (Newton–Raphson with CrypTen's initial guess) is accurate for about 0.15 ≲ x ≲ 150 and wrong outside (negative above about 200), so real LLM residual streams need `prix.nn.calibrate_norm_prescale` before LayerNorm/RMSNorm. The NR reciprocal is valid up to about 256 (softmax and log-softmax range-reduce larger sums automatically). The same `inv_sqrt` is used by `poly` and `shaft`.
- **`shaft`:** the Fourier series are periodic, so sigmoid and tanh ring near the edge of the period (|x| close to 8 with the defaults). The ODE softmax clips logits to [−4, 12], so additive attention masks do not work; pass masks as `softmax(dim, mask=keep)` (PriX's attention modules and model zoo do).
- **`poly`:** accurate within about 0.02 on the fitted intervals. `exp` is fitted on [−5, 2.5] and returns 0 below −5.
- **`fission`:** exact to float32 precision. The evaluator sees the permuted plaintext values.

Regenerate this table with [`benchmarks/accuracy_sweep.py`](../benchmarks/accuracy_sweep.py) after changing a configuration (raw results: [`benchmarks/results/accuracy_sweep.json`](../benchmarks/results/accuracy_sweep.json)).


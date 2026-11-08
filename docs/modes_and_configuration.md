# MPC Approximation Modes & Configuration Reference

PriX ships ten presets, selectable via `mode=` in `prix.run`, `@prix.mpc.run_multiprocess`, `prix.init`, or `prix.set_mode`: PriX's own `default` and `fss` (2-party FSS with 1-round deferred-shift FuseFSS spline gates and Wave-indexed spline LUTs), and eight presets reproducing published protocol families: `curl`, `wave`, `sigma`, `fusefss` (FuseFSS's fused spline gates on top of `sigma`), `poly`, `shaft`, `crypten` and `fission`. Paper configurations and single-change ablations (for example `sigma_paper`; `fss_lut`, `fss` with `default`'s tables as FSS LUTs; and `puma`, PUMA's approximations on top of `poly`) are variants in [`benchmarks/variants_ablation.py`](../benchmarks/variants_ablation.py), not presets. HE linear layers are a switch on any 2-party preset (`mpc.he_linear: True`, see [HE linear layers](#he-linear-layers)), not a preset. Every preset uses the secure `mpc` defaults (provider `TTP`, PRGs `auto`; see [Security](security.md)).

2-party-only protocols are selected by FSS configurations (`fss`, `wave`, `sigma`, `fusefss`), as well as any configuration with `mpc.protocol: "fss"`, `encoder.lut_indexing: "wave" | "sigma"` or `encoder.trunc_pr: "sigma_ars"`, and these raise `ValueError` with more than 2 parties. PriX's `default` preset (with 2-round `onehot` comparisons and `masked_weights`) supports any $N \ge 2$ computing parties, as do `mode="crypten"`, `mode="shaft"`, `mode="curl"`, and `mode="poly"`.

> `sigma`, `curl`, `wave`, `shaft` and `crypten` are PriX's configurations of each protocol family; each protocol's published settings are variants in `benchmarks/variants_ablation.py`. PriX supports only interactive truncation (`trunc_pr: egk` or `sigma_ars`; see [Truncation security](security.md#truncation-security) for the functionality each realizes) and cryptographic PRGs.

---

## 1. Overview of the Modes

| Mode Name | Config File | Truncation | Nonlinear Approximations | Reference |
|---|---|---|---|---|
| **`"default"`** *(what you get with no `mode`)* | [`prix/config/default.yaml`](../prix/config/default.yaml) | `[EGK+20]` for products (`truncation="egk"`) + exact floor for LUT indexing (`lut_indexing="exact"`). TruncPr is secure under Curl's cutoff-revealing functionality, the exact floor under the standard one ([Truncation security](security.md#truncation-security)). Division by a public integer uses TruncPr too (`Array.div(int)`) | First-order one-hot LUTs built as **first-order Chebyshev-node splines** (`wavelet_method: minimax`: per-bin lines through two Chebyshev nodes, *not* bior(5,3) wavelets); 2-round one-hot comparison and equality (`mpc.cmp: onehot`, `cmp_bits: 48`); length-sized softmax reciprocal; tail-safe GeLU/SiLU ($\mathrm{ReLU}(x) - \mathrm{LUT}(\|x\|)$); range-extended, saturating `inv_sqrt` (`bior_scaled`, variances in $[2^{-16}, 2^{16})$, the $e=20$ window exact to 1 ULP through endpoint tables) batched into one call; masked-weight correlations for static weights (`mpc.masked_weights: True`). Any $N \ge 2$ parties | PriX |
| **`"fss"`** | [`prix/config/fss.yaml`](../prix/config/fss.yaml) | `[EGK+20]` for products (`truncation="egk"`) + Wave's Grotto DPF + arithmetic DCF LUT indexing (`lut_indexing="wave"`) with deferred output shift (`bior_scale_bits: 12`, `bior_defer_shift: True`, boosted by $2(j - f)$ when $j > f$); deferred spline output shift (`spline_scale_bits: 14`, `spline_defer_shift: True`); spline gates read the producing matmul's untruncated output (`matmul_defer_shift: True`) | GeLU, SiLU, erf, sigmoid, tanh and softmax's `exp` as 16-interval 1-round deferred-shift FuseFSS degree-2 spline gates (1 round, 8 B/elem online, 600 B GeLU/SiLU key, 800 B `exp` key; `>> 14` folded into the following linear-layer product); first-order Chebyshev-node spline FSS LUTs and left-sampled Haar tables for the other nonlinearities; shared Round-1 DCF and Wave LUT input mask; 48-bit FSS comparisons; length-sized 2-round softmax reciprocal (40 B/elem); 3-round range-extended saturating `inv_sqrt` (200.62 B/elem, 4096 knots, unshifted per-window depths); 20-round Softmax; 9-round LayerNorm. 2 parties | PriX + Wave (PoPETs 2025) + SIGMA (PoPETs 2024) + FuseFSS (ICML 2026) |
| **`"curl"`** | [`prix/config/curl.yaml`](../prix/config/curl.yaml) | `[EGK+20]` probabilistic (`egk`) | Curl's protocols with PriX's widened tables (`inv_sqrt` on $[0, 16)$, GeLU on $[-8, 8)$) and range-reduced softmax, for real checkpoints | [**Curl (CAMLIS 2024)**](https://eprint.iacr.org/2024/1127) |
| **`"wave"`** | [`prix/config/wave.yaml`](../prix/config/wave.yaml) | Deterministic Grotto DPF/DCF (`wave`) or SIGMA Truncate-Reduce (`sigma`) for LUT indexing; `egk` for products | Wave's Function Secret Sharing (Grotto DPF segment parities + arithmetic DCF + generalized Beaver tuples; 2 rounds for Haar and for bior: the bior tables keep 8 extra output bits (`bior_scale_bits: 8`) and the `>> 8` is deferred into the next product's secure truncation, `bior_defer_shift: True`) with PyWavelets bior2.2 \& mean-sampled Haar LUTs and PriX's range-extended `inv_sqrt` | [**Wave (PoPETs 2025)**](https://doi.org/10.56553/popets-2025-0083) |
| **`"sigma"`** | [`prix/config/sigma.yaml`](../prix/config/sigma.yaml) | Faithful Truncate-Reduce (`lut_indexing="sigma"`) + SIGMA's arithmetic right shift for products (`trunc_pr="sigma_ars"`) | SIGMA's protocols at PriX's common settings: $f = 16$, `fss_bits: 64` (exact comparisons for every share value) | [**SIGMA (PoPETs 2024)**](https://doi.org/10.56553/popets-2024-0107) |
| `"fusefss"` | [`prix/config/fusefss.yaml`](../prix/config/fusefss.yaml) | as `sigma` | `sigma` with GeLU, SiLU, erf, sigmoid, tanh and softmax's exp as FuseFSS fused spline gates (`method: fusefss`, [`prix/fss/spline.py`](../prix/fss/spline.py)): open $x + r$ once, select the active interval of a public partition with one leaf-folded vector-payload DCF on the masked input (threshold $r$, payload $(1, -r, r^2)$, evaluated at every interval start via cyclic summation by parts and coarse interval indexing `spline_frac_bits: 6`, so the key does not grow with the interval count: 1,064 B per GeLU element against `sigma`'s 1,392 B; or 600 B / 8 B online in 1-round deferred-shift mode `encoder.spline_defer_shift: True`), evaluate the interval's degree-2 polynomial locally in the public $x + r$ via Boyle et al. mask re-expansion with wrap-corrected reduced-precision Horner polynomials (`spline_poly_bits: 11` for activations, `12` for `exp`) and 1-coarse-ULP overlapped Chebyshev fits, then one ARS (2 rounds and 16 B/elem against `sigma`'s 6 and 56.3 B for GeLU, at 4.8x lower max GeLU error; with `encoder.matmul_defer_shift: True` the gate also reads the producing matmul's untruncated $2f$ output, so linear + GeLU/SiLU pays no matmul truncation; correct only for $\|x\| < 2^{\text{spline\_input\_bits}} - 2^{-\text{spline\_frac\_bits}}$, or $x \in (-2^{\text{spline\_input\_bits}} + 2^{-\text{spline\_frac\_bits}}, 0]$ for `exp`). FuseFSS's upstream artifact (`ponyyuhan/FuseFSS` @ `6f8dbbe`) evaluates its end-to-end Sigma model operators as dense DPF LUTs of at most 16 input bits (`src/fusefss_sigma_bridge.cu`), reuses a single scalar mask across a batch on GPU, and, for mask-aware gates with more than 16 input bits, stores $r$-dependent payload differences unshared in both keys (`DmpfKey::deltas`), from which one party recovers $r$ ([`baselines/fusefss/`](../baselines/fusefss/README.md)); here PriX implements the true 2PC polynomial spline with per-element CSPRNG masks and dealer-generated vector-DCF correction words | [**FuseFSS (ICML 2026)**](https://arxiv.org/abs/2606.09551) |
| **`"poly"`** | [`prix/config/poly.yaml`](../prix/config/poly.yaml) | `[EGK+20]` TruncPr (`egk`) | PUMA-inspired piecewise low-degree polynomials for `gelu`, `silu`, `exp`, `sigmoid`, `tanh`, `erf` (1 batched comparison + degree-4 polynomial, no LUTs) | [**PUMA (arXiv 2023)**](https://arxiv.org/abs/2307.12533), [**Nimbus (NeurIPS 2024)**](https://arxiv.org/abs/2411.15707) |
| **`"shaft"`** | [`prix/config/shaft.yaml`](../prix/config/shaft.yaml) | `[EGK+20]` (`egk`) | 1-round trigonometric-triple Fourier series (`gelu`, `silu`, `erf`, `sigmoid`, `tanh`) + constant-round Forward-Euler ODE `softmax` | [**SHAFT (NDSS 2025)**](https://www.ndss-symposium.org/ndss-paper/shaft-secure-handy-accurate-and-fast-transformer-inference/) |
| **`"crypten"`** | [`prix/config/crypten.yaml`](../prix/config/crypten.yaml) | `[EGK+20]` (`egk`) | CrypTen's approximations with PriX's range-reduced softmax and interactive EGK truncation in place of CrypTen's local truncation | [**CrypTen (NeurIPS 2021)**](https://arxiv.org/abs/2109.00984) |
| **`"fission"`** | [`prix/config/fission.yaml`](../prix/config/fission.yaml) | Fission (`fission`) | **Not private; needs the opt-in `mpc.allow_fission_reveal: True` (or `PRIX_ALLOW_FISSION_REVEAL=1`).** Permute-and-reveal to a non-colluding plaintext evaluator party (`EvaluatorServer`, auto-spawned by `prix.run`) that computes in float64. Values are permuted, not masked; row-wise ops (softmax, LayerNorm) use an independent column permutation per row | [**Fission (IEEE CNS 2025)**](https://eprint.iacr.org/2025/653) |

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
prix.set_mode("default")  # PriX: spline one-hot LUTs, any number of parties
prix.set_mode("fss")  # PriX: 1-round spline gates + spline FSS LUTs (2 parties)
prix.set_mode("curl")  # Curl Wavelet LUTs
prix.set_mode("wave")  # Wave FSS + PyWavelets bior2.2/Haar LUTs
prix.set_mode("sigma")  # SIGMA 2-round FSS comparisons + Haar LUTs
prix.set_mode("fusefss")  # FuseFSS fused spline gates on top of sigma
prix.set_mode("poly")  # PUMA/BOLT/Nimbus-style piecewise polynomials
prix.set_mode("shaft")  # SHAFT Fourier + ODE
prix.set_mode("crypten")  # CrypTen classic approximations
prix.set_mode("fission")  # Fission evaluator
```

### HE linear layers

`mpc.he_linear: True` evaluates every `nn.Linear` with RNS-BFV homomorphic matmul (Cheetah/BOLT style) on top of any 2-party preset; nonlinearities keep the preset's protocols. Rank 1 (the server) must own the weights. `prix.run(..., mode=...)` reloads the preset, so set the switch around a run without `mode=`:

```python
prix.cfg.set_mode("fss")
with prix.cfg.temp_override({"mpc.he_linear": True}):
    out = prix.run(fn, world_size=2)  # inside fn: model.make_private(src=1)
```

or inside the party with `prix.set_mode("fss", overrides={"mpc.he_linear": True})`. See [Security](security.md#other-components) for the parameters.

Inside a running session, `prix.set_mode` keeps the session's correlated-randomness source (`mpc.provider`, `mpc.simulated_dealer`, `mpc.dealer`) and Fission opt-in (`mpc.allow_fission_reveal`), which are fixed at `prix.init`; only the approximation settings change.

> [!WARNING]
> Fission reveals permuted plaintext activations to its evaluator, so every configuration that uses it (`mode="fission"` or any `functions.<fn>.method: "fission"`) raises `ValueError` unless `mpc.allow_fission_reveal: True` or `PRIX_ALLOW_FISSION_REVEAL=1` is set; `prix.security_profile()` then reports `fission_reveal: True` and `secure: False`. Fission mode also needs an evaluator process, which is started when the run itself is launched with Fission enabled (`prix.run(fn, mode="fission")`, `cfg.functions.<fn>.method = "fission"`, or `evaluator_size>=1`). Calling `prix.set_mode("fission")` inside a running session that has `evaluator_size == 0` raises `ValueError` and preserves the active configuration.

---

## 3. Mixing & Customizing Methods via `prix.cfg`

Each preset file sets only its mode's `encoder` settings, each function's `method`, the parameters those methods read (listed even when they equal the default), and its `mpc` protocol settings. `default.yaml` documents every key and supplies everything else, including the provider, dealer and PRG settings.

Because `prix.cfg` deep-merges every preset onto `default.yaml`, you can freely mix methods from different papers (for example, combining **SHAFT's ODE Softmax** and **1-round Fourier GeLU** with **Curl's Wavelet LUT LayerNorm/InvSqrt** and **EGK truncation**). When you switch a function to a method its preset doesn't select, that method's parameters come from `default.yaml` unless you override them too, so set table sizes and ranges explicitly:

```python
import prix


@prix.mpc.run_multiprocess(world_size=2, mode="curl")
def hybrid_curl_shaft():
    # Base mode is "curl" (bior2.2 wavelet LUTs + EGK truncation);
    # override GeLU and Softmax to use SHAFT's Fourier & ODE approximations:
    with prix.cfg.temp_override(
        {
            "functions.gelu.method": "fourier",
            "functions.gelu.fs_period": 8,
            "functions.gelu.fs_terms": 8,
            "functions.softmax.method": "ode",
            "functions.softmax.ode_iter_num": 16,
        }
    ):
        x = prix.randn(2, 16, 64)
        return x.gelu().softmax(dim=-1).reconstruct()
```

Overrides passed to `prix.cfg.temp_override`, `prix.set_mode`, `prix.init` or `prix.run` raise `ValueError` for a key that no preset defines (e.g. a removed key or a typo), since nothing would read it; `prix.cfg.unknown_keys(overrides)` lists such keys. Pass `strict=True` to `prix.cfg.temp_override(..., strict=True)` (or call `prix.cfg.validate_overrides(overrides, strict=True)`) to also verify that every overridden function parameter is read by the active `functions.<fn>.method`.

---

## 4. Key Configuration Options (`prix.cfg`)

| Config Path | Options / Default | Description |
|---|---|---|
| `encoder.precision_bits` | `16` (int) | Fixed-point fractional precision bits ($2^{16} = 65536$). |
| `encoder.truncation` | `"egk"` \| `"fission"` | Fixed-point rescaling ($\gg f$) after **every product** (`matmul`, `mul`, `square`). A $\pm 1$ error here is 1 ULP, so probabilistic protocols are acceptable. |
| `encoder.lut_indexing` | `"egk"` \| `"exact"` \| `"wave"` \| `"sigma"` \| `"fission"` | How a secret LUT **input** is reduced to its bin index ($\gg \mathfrak{j}$, where $\mathfrak{j}$ depends on the table, not on $f$) *before* the lookup. Kept separate from `truncation` because a $\pm 1$ error here is a jump to the neighbouring knot (Curl's boundary error), and because in FSS modes it is fused into the LUT protocol itself rather than being a standalone primitive (`"wave"` = deterministic DPF/DCF; `"sigma"` = SIGMA's 1-round faithful $\Pi^{\text{TR}}_{n,f}$ (single-path DCF) followed by a $J$-level DPF LUT; usable with `mode="sigma"` (Haar tables) **and** with `mode="wave"`, where it gives Wave's accuracy at one more round with less local compute than the 2-round Grotto variant). `"egk"` rounds the index up with probability equal to the fractional part, so a one-hot first-order lookup often extrapolates the neighbouring bin's line across the bin (Curl's boundary error); `"exact"` (`default`) corrects TruncPr's quotient with one comparison of its remainder (`[rem < 0]`, 2 rounds with `mpc.cmp: onehot`), giving the exact floor without FSS. |
| `encoder.trunc_pr` | `"egk"` \| `"sigma_ars"` | 1-round truncation used by `truncation: egk`, `Array.div(int)` and `lut_shift: exact`: [EGK+20] TruncPr, secure only under Curl's cutoff-revealing functionality, or SIGMA's faithful arithmetic right shift (standard security, larger keys, 2 parties). See [Truncation security](security.md#truncation-security). |
| `encoder.wavelet_method` | `"minimax"` (alias `"spline"`) \| `"pywt"` | **Required in every preset** (raises if missing). How first-order tables are built: `minimax` = PriX's per-bin line through two Chebyshev nodes (a first-order spline, not a wavelet; `default`, `sigma`, `fss`); `pywt` = PyWavelets bior2.2 coefficients (`curl`, `wave`). The table type does not depend on `lut_indexing`. |
| `encoder.haar_sampling` | `"left"` \| `"mean"` \| `"mid"` | How 0th-order (Haar/DPF) tables sample the function: `left` = $f(x_k)$, with $x_0$ replaced by 1 ULP (SIGMA's point samples; `default`, `sigma`, `fss`); `mean` = bin average (PyWavelets Haar coefficient; `curl`, `wave`); `mid` = $f(x_k + h/2)$. Per-function override: `functions.<fn>.haar_sampling`. |
| `encoder.lut_shift` | `"exact"` | Final $\gg j$ of first-order FSS LUT outputs: interactive TruncPr / ARS per `trunc_pr` (+1 round and +8 B per element). |
| `encoder.bior_scale_bits` | `null` \| integer in $[0, j]$ | Extra output scale $s$ of Wave bior LUTs: the slope is rounded at $2^{f+s-j}$ and the output lands at $2^{f+s}$, so the final shift is $\gg s$. `null` (default) means $s = j$, PriX's exact table scaling; `0` is Wave's Figure 6 scaling (no final shift, 2 rounds, about 10x larger error on real FFN activations). Any $s \ge 8$ measured as accurate as $s = j$. |
| `encoder.bior_defer_shift` | `False` \| `True` | Wave bior LUTs return their output at precision $f + s$ instead of shifting (2 rounds and 40 B/elem, Wave's published cost). A following product (`*`, `@`, `nn.Linear`, including masked weights) truncates by $p_x + p_y - f$ in its one TruncPr, so the shift costs nothing there; additions and `cat`/`stack` stay at $f + s$ by upscaling the other operand locally; every nonlinearity and comparison first truncates its input to $f$ (the round the deferral saved). `egk` truncation only. Keep $s$ small (8) for headroom: a next product of magnitude $2^k$ needs $2f + s + k < 61$. |
| `encoder.spline_scale_bits` | `14` \| `null` \| integer | Extra output fractional bits $s$ above `precision_bits` for FuseFSS spline gates when `encoder.spline_defer_shift: True` (gate output lands at $2^{f+s}$, default $16 + 14 = 30$ bits, leaving $\ge 15$ bits of ring headroom for a following $f$-bit GEMM). |
| `encoder.spline_defer_shift` | `False` \| `True` | FuseFSS spline gates (`method: fusefss`) return shares at precision $f + s$ right after opening $x + r$ (**1 round, 8 B/elem online**, 600 B key for GeLU/SiLU, 800 B for `exp`), folding the final shift into the next product's truncation (`*`, `@`, `nn.Linear`, `PipelinedLinearExecutor`, or softmax's `numerator * inv_denominator`); non-product consumers truncate back to $f$ first. `egk` truncation only. |
| `encoder.matmul_defer_shift` | `False` \| `True` | Matmuls and convolutions of two precision-$f$ operands return their output at $2f$ instead of truncating it (on in `fusefss` and `fss`). A FuseFSS spline gate (`method: fusefss`) reads the $2f$ input directly, since its interval index and polynomial already shift the opened $x + r$, so the matmul's truncation (1 round, 8 B/elem and its key) disappears from linear + GeLU/SiLU, as in FuseFSS. A following product truncates by $p_x + p_y - f$ in its one TruncPr; when the operand precisions sum to more than 61 bits (Q @ K^T, both at $2f$) the wider one is truncated first. Additions stay at $2f$; every other nonlinearity and comparison truncates its input first, the round the matmul saved. `egk` truncation only; a gate needs $2f + \text{spline\_input\_bits} + 1 \le 64$. |
| `mpc.protocol` | `"beaver"` (default) \| `"fss"` | Underlying comparison & LUT protocol (`"fss"` uses 2-round Function Secret Sharing in `fss`, `sigma` and `wave` modes). |
| `mpc.cmp` | `"onehot"` (default) \| `"gmw"` | Comparison and equality without FSS ($N \ge 2$ parties). `gmw`: A2B, a carry-lookahead circuit and B2A (8 rounds, about 168 B per element). `onehot` ([`prix/onehot_cmp.py`](../prix/onehot_cmp.py)): open $x + r$, get per-chunk predicates locally from dealer cumulative step bitmasks $\mathrm{cdf}_i[v] = [v < r_i]$, open them masked, and combine them locally with dealer shares of the mask monomials ($C=5$ DP-balanced chunks at $n=48$, widths `(9, 9, 9, 10, 10)`: 2 rounds, $9.125$ B per element, exact for $\|x\| < 2^{\text{cmp\_bits}-1}$; outside that the sign is wrong, nothing leaks). Fused 2-round Beaver-free `ReLU`/`abs`/pairwise `max` ($9.125$ B/elem) and shared-$r$ multi-threshold gating ($11.375$ B/elem for 3-query GeLU/SiLU gates). Under `protocol: fss`, `onehot` replaces only the equality circuit. |
| `mpc.cmp_bits` | `48` (default) | `onehot` comparison width $n$. Dealer material per element with `cmp_chunk_bits: 0`: about 0.3 KB at 32, 0.84 KB at 48, 2.0 KB at 64 bits. |
| `mpc.cmp_chunk_bits` | `0` (default) \| `1..16` | `onehot` chunk width. `0` (default): DP-balanced chunk widths + CDF step bitmasks; `1..16`: fixed chunk width. |
| `mpc.masked_weights` | `True` (default) \| `False` | Products with a static (secret-shared model) weight use masked-weight correlations ($N \ge 2$ parties): the dealer masks the weight instead of seeing it, the mask is opened once per model, and each product opens only the other operand. |
| `mpc.active_security` | `False` (default) \| `True` | Runs `prix.security.verify_beaver_sacrifice` on every `mul`, `matmul`, `conv1d` and `conv2d`: a Beaver-triple consistency check that costs extra rounds and triples. It is **not** malicious security (see [Security](security.md)). |
| `debug.debug_mode` | `False` (default) \| `True` | `repr()` of a `prix.Array` opens and prints its plaintext (a collective that reveals the value to every party). Debugging only. |
| `mpc.fss_bits` | `48` (default) | Bit width of FSS comparisons (exact for $\|x\| < 2^{\text{fss\_bits}-2}$); `sigma` keeps 64, `wave` and `fss` use 48. Prefix comparisons terminate 6 levels early into a 128-bit CDF leaf ($\nu = 7$, `fss_bits - 7` tree CW levels), saving 96 B/key (672.25 B at 48 bits, 928.25 B at 64 bits). |
| `mpc.provider` | `"TTP"` (default) \| `"TFP"` \| `"TFP_INSECURE_SIMULATION"` | Correlated-randomness dealer: `TTP` = a separate dealer process (`TrustedThirdParty`, started by `prix.run`); `TFP` = the **insecure** simulated dealer (`TrustedFirstParty`), refused with 2+ parties unless `mpc.simulated_dealer` is set; `TFP_INSECURE_SIMULATION` = `TFP` + opt-in. A single party always uses `TFP`. See [Security](security.md). |
| `mpc.simulated_dealer` | `False` \| `True` | Explicit opt-in to `TFP` (also `PRIX_SIMULATED_DEALER=1`); logs a security warning and is reported by `prix.security_profile()`. |
| `mpc.allow_fission_reveal` | `False` \| `True` | Explicit opt-in to Fission (`mode="fission"` or any `functions.<fn>.method: "fission"`), whose evaluator sees permuted plaintext activations (also `PRIX_ALLOW_FISSION_REVEAL=1`); reported by `prix.security_profile()` as `fission_reveal`. |
| `mpc.dealer` | `False` \| `True` \| `"files"` | Offline dealer ([`prix.dealer`](dealer.md)). `True`: a dealer process occupies rank `world_size` and ships bundles before the online phase. `"files"`: bundles are loaded from files, no dealer process. Parties only replay bundles. |
| `mpc.prng` | `"auto"` \| `"aes128-ni"` \| `"chacha12"` \| `"siphash24"` | Stream PRG for Beaver triples and masks (128-bit keys). `auto` = AES-128-CTR with AES-NI on the CPU backend, else ChaCha12. |
| `mpc.fss_prg` | `"auto"` \| `"aes128-ni"` \| `"chacha"` \| `"chacha12"` \| `"chacha20"` | PRG for DPF/DCF trees (128-bit seeds). `auto` = fixed-key AES-128 in Matyas-Meyer-Oseas mode with AES-NI on the CPU backend, else ChaCha with `mpc.fss_prg_rounds` (default 12). Explicit AES without AES-NI raises. |
| `mpc.he_linear`, `mpc.he_backend`, `mpc.he_poly_degree`, `mpc.he_num_primes`, `mpc.he_plain_bits`, `mpc.he_flood_bits`, `mpc.he_weight_int_bits` | see [`default.yaml`](../prix/config/default.yaml) | RNS-BFV linear layers ([HE linear layers](#he-linear-layers)): enable (`he_linear`, default `False`), backend (`auto` \| `bfv`), ring degree $N \ge 8192$, number of RNS primes (6), plaintext bits (`auto` = 52, capped at `fss_bits - 3` under FSS so the share lift's comparison stays exact; with one-hot comparisons the lift uses a `plain_bits + 2`-bit comparison regardless of `cmp_bits`), flooding bits ($\ge 40$), public weight bound $\|W\| < 2^{6}$. Packing is always Cheetah coefficient packing. `mpc.he_allow_insecure_toy: True` permits parameters below 128-bit security, for tests only. |
| `functions.exp.method` | `"bior"` \| `"haar"` \| `"split"` \| `"fusefss"` \| `"limit"` \| `"poly"` \| `"puma"` \| `"fission"` | Exponential approximation (`iterations`, `bior_size_bits` or `haar_size_bits` (table size $2^{\text{bits}}$ for `bior` / `haar`), `lut_max_bits`, `neg_lut_size`; `puma`: PUMA's $(1+x/2^8)^{256}$, 0 below `clip_lb` = −14; `fusefss`: spline gate on $[-$`spline_bound`$, 0]$ with geometric intervals, 0 below, needs `all_neg`). |
| `functions.reciprocal.method` | `"bior"` \| `"haar"` \| `"NR"` \| `"spu"` \| `"log"` \| `"fission"` | Reciprocal $1/x$ (`NR`: `nr_iters` from starting point `initial`, `null` = CrypTen's exp-based guess; `bior_size_bits` / `haar_size_bits`, `lut_max_bits`; `spu`: SPU-style normalisation + Newton steps, `spu_iters`, `spu_max_bits`; `log`: $\exp(-\log x)$ with `log_iters` log iterations). `all_pos: True` promises positive inputs and skips the sign extraction (one comparison); `False` computes $\mathrm{sign}(x) / \|x\|$. Softmax and LayerNorm set it themselves. |
| `functions.inv_sqrt.method` | `"bior"` \| `"haar"` \| `"bior_scaled"` \| `"haar_scaled"` \| `"tailored_haar"` \| `"float_lut"` \| `"spu"` \| `"NR"` \| `"fission"` | Inverse square root $1/\sqrt{x}$ used in `LayerNorm` and `RMSNorm`. `*_scaled`: range extension over windows `range_scales`; `saturate` (default `True`) maps $x \ge 2^{\max}$ and $x <$ 1 ULP to the table ends inside the same comparison batch (no extra round); `window_endpoint_tables` builds windows whose inputs lie on knots as exact endpoint tables. `float_lut`: SIGMA's 13-bit float table (`mantissa_bits` 7, `float_max_bits`). `spu`: SPU-style (`spu_iters`, `spu_max_bits`). `tailored_haar`: two Haar tables, one over $[0, 2^a)$ with $2^b$ entries for `tailored_0_lut_max_bits` $= a$ and `tailored_0_haar_size_bits` $= b$, and one set by `tailored_1_lut_max_bits` and `tailored_1_haar_size_bits`. `NR`: Newton–Raphson with `nr_iters` and starting point `nr_initial` (`null`: an exp-based initial guess as in CrypTen); falls back to `functions.sqrt.nr_*` if unset. |
| `functions.gelu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"bior-clip"` \| `"haar-clip"` \| `"fourier"` \| `"erf"` \| `"poly"` \| `"puma"` \| `"fusefss"` \| `"fission"` | GeLU activation. `"bior"`/`"haar"`: ReLU(x) − LUT(\|x\|) on \|x\| < 2^`lut_max_bits` with one batched comparison, exact outside the table (`default`: bior, gate at \|x\| < 4; `sigma`: haar, SIGMA's two-phase protocol). `"*-lut-only"`: one table over [−2^m, 2^m), one round cheaper but **wrong outside that range** (Curl/Wave papers; real ViT FFN inputs reach \|x\| ≈ 46). `"*-clip"`: clip the input to the table range instead of gating. `"puma"`: PUMA's 4-segment polynomial. `fs_period`, `fs_terms` for SHAFT Fourier. Table sizes: `bior_size_bits` / `haar_size_bits`. `"fusefss"`: FuseFSS spline gate (see `spline_*` below), exact tails ($0$ below $-$`spline_bound`, $x$ above). |
| `functions.silu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"bior-clip"` \| `"haar-clip"` \| `"fourier"` \| `"sigmoid"` \| `"poly"` \| `"puma"` \| `"fusefss"` \| `"fission"` | SiLU / Swish activation; same tail behaviour as GeLU (`puma`: $x\cdot\sigma(x)$ with PUMA's exp). |
| `functions.<gelu\|silu\|sigmoid_tanh\|erf\|exp>.spline_*` | integers / float | `method: fusefss` only. `spline_degree` (1 or 2), `spline_intervals` (even for GeLU/SiLU), `spline_bound` (partition range), `spline_input_bits` (inputs must satisfy $\|x\| < 2^{\text{bits}} - 2^{-f_{\text{idx}}}$; the key is one leaf-folded vector DCF of $f_{\text{idx}} + \text{bits}$ internal levels + 2 leaf value CWs where $f_{\text{idx}} = \min(f, \text{spline\_frac\_bits})$, independent of `spline_intervals`; Chebyshev pieces are fitted on 1-coarse-ULP widened intervals $[a_i, a_{i+1} + 2^{-f_{\text{idx}}}]$ around their midpoint and evaluated locally at full $f$-bit precision; online evaluation time grows linearly with `spline_intervals`), `spline_frac_bits` (default 6: coarse comparison fractional bits), `spline_poly_bits` (`null` default = $f$; reduced Horner fractional bits $f_{\text{poly}} \in [f_{\text{idx}}, f]$, set to `11` for activations and `12` for `exp` in `fusefss`, with $2^{f_{\text{poly}} + \text{bits} + 1}$ wrap-around corrected exactly via public binomial-shift tables `(W_lo, W_hi)` at zero extra DCF or online cost), `spline_coeff_bits` (coefficient scale $F = \text{degree}\cdot f_{\text{poly}} + \text{bits}$; needs $F + \log_2 \max\|F(x)\| \le 60$). |
| `functions.sigmoid_tanh.method` | `"bior"` \| `"haar"` \| `"fusefss"` \| `"fourier"` \| `"reciprocal"` \| `"chebyshev"` \| `"poly"` \| `"fission"` | Sigmoid and Tanh activations. Each has its own table range (`sigmoid_lut_max_bits`, `tanh_lut_max_bits`) sharing `bior_size_bits` / `haar_size_bits`; `chebyshev` uses `terms` (series length); `fourier` uses `sigmoid_fs_period`, `sigmoid_fs_terms`, `tanh_fs_period`, `tanh_fs_terms`. |
| `functions.softmax.method` | `"composite"` \| `"ode"` \| `"fission"` | Softmax (`"composite"`: max, `exp`, sum and `reciprocal`, each using the preset's own `functions.<fn>.method`, with the reciprocal range-reduced; `"ode"` uses SHAFT Forward-Euler ODE with `ode_iter_num`, `ode_ub`, `ode_lb`; `ode_clip: True` first clips the logits to $[$`ode_lb`$, $`ode_ub`$]$). |
| `functions.log_softmax.method` | `"composite"` \| `"fission"` | Log-softmax (`"composite"`: max, `exp`, sum and the preset's `log`). |
| `functions.layernorm.method` | `"composite"` \| `"fission"` | LayerNorm / RMSNorm normalization method (`"composite"`: mean, variance and the preset's `inv_sqrt`). `prescale_bits` $s$ (default 0) normalizes $(x - \mu) / 2^s$ before the variance, for very large activations; set it per module with `prix.nn.calibrate_norm_prescale`. |
| `functions.<log\|sqrt\|erf\|trigonometry>.*` | see [`default.yaml`](../prix/config/default.yaml) | Other elementary functions follow the same pattern: `method`, table range `lut_max_bits`, table size `bior_size_bits` / `haar_size_bits`. `log.iter` uses `iterations`, `order` and `exp_iterations` (iterations of the inner `exp`); `sqrt.NR` uses `nr_iters` and `nr_initial`. |
| `communicator.verbose` | `False` (default) \| `True` | Turns on per-call communication logging and statistics at `prix.init` (same as `comm.get().set_verbosity(True)`). |

---

## 5. Accuracy and Valid Input Ranges

Each mode's approximations are only accurate on a limited input range, and **inputs outside that range are not clamped or flagged by default: they silently return wrong values.** For debugging and calibration (offline/measurement only, as probing reconstructs secret inputs), enable the input-domain probe with `PRIX_RANGE_PROBE=1` (`record`), `PRIX_RANGE_PROBE=warn`, or `PRIX_RANGE_PROBE=raise` (or `prix.ringprobe.enable_range(True, mode="record" | "warn" | "raise")` and `prix.ringprobe.range_stats()`).

> [!NOTE]
> These numbers have not yet been regenerated with the current code.

The table shows the measured error of each function as shipped (default config of each mode, 2 parties, 10 repeats, compared with exact float64 results). Each cell is *median absolute error / typical worst error within one run*; ⚠ marks runs where some output was off by more than 1.

<!-- generated:accuracy_ranges:begin -->
| Function (inputs) | `default` | `fss` | `wave` | `sigma` | `curl` | `shaft` | `poly` | `crypten` | `fission` | `puma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp, [-8, 0] | 2e-5 / 9e-4 | 1e-5 / 9e-4 | 3e-4 / 0.014 | 1e-5 / 3e-5 | 4e-4 / 0.142 | 4e-4 / 2e-3 | 2e-3 / 0.011 | 4e-4 / 2e-3 | 4e-6 / 8e-6 | 4e-4 / 1e-3 |
| exp, [-4, 2] | 2e-4 / 7.39 | 2e-4 / 7.39 | 3e-3 / 7.39 | 2e-5 / 7.39 | 9e-3 / 7.39 | 1e-3 / 0.0835 | 3e-3 / 0.0115 | 1e-3 / 0.0835 | 5e-6 / 5e-5 | 9e-4 / 0.061 |
| log, [0.1, 50] | 8e-6 / 0.373 | 1e-5 / 0.373 | 1e-4 / 2.7 | 5e-3 / 8.79 | 2e-5 / 2.7 | 0.0201 / 0.0336 | 0.0197 / 0.0335 | 0.0202 / 0.0349 | 4e-6 / 6e-5 | 0.0202 / 0.0306 |
| 1/x, [0.1, 50] | 6e-6 / 0.54 | 2e-6 / 0.54 | 1e-4 / 1.6e4 | 4e-5 / 6 | 8e-6 / 1.6e4 | 9e-5 / 8e-4 | 9e-5 / 7e-4 | 9e-5 / 7e-4 | 3e-6 / 6e-4 | 1e-6 / 9e-5 |
| 1/sqrt{x}, [0.05, 50] | 6e-6 / 1e-4 | 3e-6 / 2e-4 | 2e-5 / 1e-4 | 1e-4 / 2e-3 | 0.125 / 193.21 | 1e-5 / 3e-4 | 2e-5 / 0.24 | 2e-5 / 0.239 | 4e-6 / 1e-4 | 1e-6 / 5e-5 |
| Sigmoid, [-8, 8] | 4e-6 / 1e-5 | 9e-7 / 6e-6 | 1e-4 / 5e-4 | 5e-4 / 0.0467 | 5e-5 / 4e-3 | 0.0187 / 0.5 | 1e-3 / 9e-3 | 2e-4 / 2e-3 | 4e-6 / 8e-6 | 1e-3 / 9e-3 |
| Tanh, [-6, 6] | 5e-6 / 4e-5 | 2e-6 / 2e-5 | 5e-5 / 1e-3 | 1e-4 / 0.0997 | 2e-5 / 1e-2 | 0.0351 / 0.093 | 1e-3 / 0.0176 | 1e-4 / 4e-3 | 3e-6 / 9e-6 | 1e-3 / 0.0176 |
| Erf, [-4, 4] | 5e-5 / 9e-4 | 5e-5 / 9e-4 | 5e-5 / 1e-3 | 7e-5 / 0.105 | 5e-5 / 0.0112 | 0.0273 / 0.0712 | 2e-3 / 0.015 | 0.243 / 3.0e4 | 3e-6 / 8e-6 | 2e-3 / 0.015 |
| GeLU, [-6, 6] | 2e-5 / 8e-4 | 2e-5 / 8e-4 | 3e-4 / 0.0158 | 3e-5 / 4e-3 | 3e-4 / 0.183 | 4e-4 / 4e-3 | 4e-4 / 4e-3 | 0.919 / 8.1e4 | 3e-6 / 1e-5 | 6e-4 / 0.0113 |
| SiLU, [-8, 8] | 2e-5 / 5e-4 | 2e-5 / 5e-4 | 1e-3 / 0.0377 | 8e-6 / 6e-3 | 3e-3 / 0.431 | 6e-4 / 5e-3 | 5e-3 / 0.0148 | 6e-4 / 2e-3 | 4e-6 / 8e-6 | 1e-3 / 2e-3 |
| Softmax (L=32) | 8e-6 / 3e-4 | 8e-6 / 3e-4 | 9e-5 / 3e-3 | 1e-5 / 0.0144 | 1e-4 / 0.0224 | 3e-4 / 0.0524 | 6e-4 / 6e-3 | 1e-4 / 4e-3 | 4e-6 / 8e-6 | 1e-4 / 4e-3 |
| LayerNorm (d=64) | 1e-5 / 9e-5 | 6e-6 / 6e-5 | 1e-5 / 3e-4 | 5e-4 / 7e-3 | 9e-6 / 1e-4 | 9e-6 / 1e-4 | 1e-5 / 2e-4 | 1e-5 / 2e-4 | 4e-6 / 1e-5 | 2e-6 / 4e-5 |

Each cell is median absolute error / worst-case absolute error over the test grid (10 runs); worst-case values above 1 indicate an input-range violation, not approximation error.
<!-- generated:accuracy_ranges:end -->

**Known limits (current presets):**
- **`default`:** `exp` assumes non-positive inputs (`all_neg: True`; positive inputs return about 0; Softmax only ever needs $x - \max \le 0$). `reciprocal` and `log` are tabulated on $[0, 64)$ with spacing $1/4$ and are only accurate for $x \gtrsim 1$ (the $[0.1, 1)$ part of the test grid hits the pole; Softmax denominators are $\ge 1$ and the table is widened to the sequence length automatically). `inv_sqrt` is range-extended to variances in $[2^{-16}, 2^{16})$ and saturates outside (inputs $\ge 2^{16}$ give $2^{-8}$, inputs below 1 ULP give $2^{f/2}$). GeLU/SiLU evaluate tables on $|x| < 4$ / $|x| < 16$ and are exact (ReLU) outside.
- **`fss`:** comparisons, `reciprocal`, `log`, `sqrt` and `inv_sqrt` use the same tables and ranges as `default`, including 12-bit `inv_sqrt` window tables across $[2^{-16}, 2^{16})$ with exact 1-ULP $e=20$ endpoint lookup (`j_0 = 0`); FSS comparisons are exact for $|x| < 2^{\text{fss\_bits}-2}$ ($2^{30}$ at $f = 16$). `gelu`, `silu`, `erf`, `sigmoid`, `tanh` and `exp` are 1-round deferred-shift `fusefss` spline gates with the same masked-input range bounds as `fusefss`: **wrong for $|x| \ge 128$** on the 14-bit activation gates and below $-4096$ on the 19-bit `exp` gate, with exact tails inside those bounds. The `fss_lut` variant keeps `default`'s tail-safe GeLU/SiLU tables, which are correct for every input.
- **`fusefss`:** everything except the fused gates is `sigma`. The GeLU, SiLU, erf, sigmoid and tanh gates select their interval with a 14-bit comparison on the masked input and are **wrong for $|x| \ge 128$**; the `exp` gate (19-bit) is **wrong below $-4096$** (Softmax only needs $x - \max \le 0$). Inside those bounds the tails outside each spline's fitted interval are exact (0, $x$ or $\pm 1$).
- **`wave`:** same `exp`/`reciprocal` conventions as `default`, with range-extended `inv_sqrt` (Wave's published $[0, 16)$ table makes LayerNorm wrong for row variances of 16 or more). GeLU and SiLU use single tables (`bior-lut-only`) on $[-8, 8)$ and $[-16, 16)$ and are **wrong outside them**. It does not use Wave's insecure local shift: `bior_scale_bits: 0` (Wave's own table scaling) needs no shift but is 4-10x less accurate on every bior function, and `bior_scale_bits: null` with `bior_defer_shift: False` runs the shift as an interactive TruncPr (3 rounds, 48 B/elem). `wave` keeps Wave's 2 rounds: it keeps 8 extra output bits and defers the shift into the next product (a non-product consumer such as LayerNorm, another LUT or a comparison pays one TruncPr round, 8 B/elem).
- **`sigma`:** same `exp`/`reciprocal` conventions as SIGMA, with left-sampled (point) 0th-order tables; its `log` and `reciprocal` tables are coarse. `inv_sqrt` uses SIGMA's 13-bit float table, which covers every positive input (`sigma` at $f=16$ with 64-bit comparisons, with round-to-nearest mantissa). The published $f=12$, 50-bit comparison configuration is available as the `sigma_paper` ablation variant in `benchmarks/variants_ablation.py`.
- **`curl`:** Curl's published tables (`inv_sqrt` only on [0, 2), GeLU only on |x| < 4) fail on real checkpoints, so `curl` widens them:
  - `inv_sqrt` covers [0, 16) (`lut_max_bits: 4`), so **LayerNorm is wrong for row variances of 16 or more**.
  - GeLU and SiLU use single tables (`bior-lut-only`) on about [−8, 8) and [−16, 16) and are **wrong outside them**.
  - `exp` assumes non-positive inputs on [−16, 0] (`all_neg: True`), so positive inputs return about 0, and it is coarse near 0.
  - Reciprocal and log are tabulated on [0, 64) and are inaccurate for inputs near 0.1.
  - Widen a function's range by raising its `lut_max_bits` (and `bior_size_bits` for resolution) via `prix.cfg.temp_override`.
- **`crypten`:** erf uses an 8-term Taylor series, the same as in CrypTen. It is accurate for |x| up to about 1.6 and diverges beyond about 2 (error > 1 at |x| = 2.25), so GeLU, which evaluates erf(x/√2), is wrong for |x| above about 2.5–3. `inv_sqrt` (Newton–Raphson with CrypTen's initial guess) is accurate for about 0.15 ≲ x ≲ 150 and wrong outside (negative above about 200), so real LLM residual streams need `prix.nn.calibrate_norm_prescale` before LayerNorm/RMSNorm. The NR reciprocal is valid up to about 256 (`crypten`'s softmax and log-softmax range-reduce larger sums automatically). The same `inv_sqrt` is used by `poly` and `shaft`. It uses EGK TruncPr, secure under Curl's cutoff-revealing functionality ([Truncation security](security.md#truncation-security)).
- **`shaft`:** the Fourier series are periodic, so sigmoid and tanh ring near the edge of the period (|x| close to 8 with the defaults). The ODE softmax clips logits to [−4, 12], so additive attention masks do not work; pass masks as `softmax(dim, mask=keep)` (PriX's attention modules and model zoo do). It uses EGK TruncPr, secure under Curl's cutoff-revealing functionality ([Truncation security](security.md#truncation-security)).
- **`poly`:** accurate within about 0.02 on the fitted intervals. `exp` is fitted on [−5, 2.5] and returns 0 below −5.
- **`fission`:** the evaluator computes in float64, so results are exact up to the fixed-point encoding. The evaluator sees the permuted plaintext values.

Regenerate this table with [`benchmarks/accuracy_sweep.py`](../benchmarks/accuracy_sweep.py) after changing a configuration (raw results: [`benchmarks/results/accuracy_sweep.json`](../benchmarks/results/accuracy_sweep.json)).


# MPC Approximation Modes & Configuration Reference

PriX ships seven presets reproducing published MPC protocol families, selectable via `mode=` in `prix.run`, `@prix.mpc.run_multiprocess`, `prix.init`, or `prix.set_mode`: `sigma` (2-party FSS with point-sampled Haar LUTs, 13-bit floating-point `inv_sqrt` and standard `sigma_ars` truncation; the mode used when none is given), `fusefss` (FuseFSS's $m$-cutpoint DMPF piecewise-polynomial gates on top of `sigma`), `wave`, `curl`, `poly`, `shaft` and `crypten`. Paper configurations (`sigma_paper` at $f = 12$, 50-bit comparisons; `puma` matching PUMA / BumbleBee's approximations on top of `poly`) are variants in [`benchmarks/variants_ablation.py`](../benchmarks/variants_ablation.py), not presets. HE linear layers are a switch on any 2-party preset (`mpc.he_linear: True`, see [HE linear layers](#he-linear-layers)), not a preset. Every preset uses the secure `mpc` defaults (`mpc.dealer: "online"`, PRGs `"auto"`; see [Security](security.md)).

2-party-only protocols are selected by FSS configurations (`sigma`, `fusefss`, `wave`), as well as any configuration with `mpc.protocol: "fss"`, `encoder.lut_indexing: "wave" | "sigma"` or `encoder.trunc_pr: "sigma_ars"`, and these raise `ValueError` with more than 2 parties. `mode="crypten"`, `mode="shaft"`, `mode="curl"` and `mode="poly"` (Beaver triples and GMW comparisons) support any $N \ge 2$ computing parties. Every preset is deep-merged onto [`prix/config/default.yaml`](../prix/config/default.yaml), which holds the base value of every key and is not itself a mode.

> `curl` matches Curl's published configuration (`jimouris/curl`), while `sigma`, `fusefss`, `wave`, `poly`, `shaft` and `crypten` are PriX's configurations of each protocol family on the shared $\mathbb{Z}_{2^{64}}, f = 16$ substrate; published ring/precision variants are in `benchmarks/variants_ablation.py`. PriX supports only interactive truncation (`trunc_pr: egk` or `sigma_ars`; see [Truncation security](security.md#truncation-security) for the functionality each realizes) and cryptographic PRGs.

---

## 1. Overview of the Modes

| Mode Name | Config File | Truncation | Nonlinear Approximations | Reference |
|---|---|---|---|---|
| **`"sigma"`** *(what you get with no `mode`)* | [`prix/config/sigma.yaml`](../prix/config/sigma.yaml) | Faithful Truncate-Reduce (`lut_indexing="sigma"`) + SIGMA's arithmetic right shift for products (`trunc_pr="sigma_ars"`) | SIGMA's 2-party FSS protocols at PriX's common settings ($f = 16$, `fss_bits: 64` for exact comparisons across the ring): point-sampled Haar DPF tables and SIGMA's scale-invariant 13-bit floating-point `inv_sqrt` table (`float_lut`) | [**SIGMA (PoPETs 2024)**](https://doi.org/10.56553/popets-2024-0107) |
| **`"fusefss"`** | [`prix/config/fusefss.yaml`](../prix/config/fusefss.yaml) | as `sigma`, plus `matmul_defer_shift: True` | `sigma` with GeLU, SiLU, erf, sigmoid, tanh and softmax's `exp` as FuseFSS $m$-cutpoint DMPF degree-2 piecewise-polynomial gates (`dmpf_*`), and softmax's `reciprocal` and LayerNorm's `inv_sqrt` as log-spaced DMPF degree-2 gates (`method: fusefss`, [`prix/fss/fusefss.py`](../prix/fss/fusefss.py)): open $x + r$ once, evaluate the $m$ masked cutpoints via leaf-folded vector DCFs with fresh per-element CSPRNG masks, contract the polynomial in $x + r$ via Horner's rule, and rescale via 1-round $\Pi^{\text{ARS}}$ (2 rounds and 16 B/elem online; with `encoder.matmul_defer_shift: True` the gate folds the preceding linear layer's $2f \to f$ shift directly into the masked boundary and Horner shifts) | [**FuseFSS (ICML 2026)**](https://arxiv.org/abs/2606.09551) |
| **`"wave"`** | [`prix/config/wave.yaml`](../prix/config/wave.yaml) | Deterministic Grotto DPF/DCF (`wave`) or SIGMA Truncate-Reduce (`sigma`) for LUT indexing; `egk` for products | Wave's Function Secret Sharing (Grotto DPF segment parities + arithmetic DCF + generalized Beaver tuples; 2 rounds for Haar and for bior: the bior tables keep 8 extra output bits (`lut_scale_bits: 8`) and the `>> 8` is deferred into the next product's truncation, `lut_defer_shift: True`) with PyWavelets bior2.2 \& mean-sampled Haar LUTs and range-extended `inv_sqrt` | [**Wave (PoPETs 2025)**](https://doi.org/10.56553/popets-2025-0083) |
| **`"curl"`** | [`prix/config/curl.yaml`](../prix/config/curl.yaml) | `[EGK+20]` probabilistic (`egk`) | Curl's published protocols and wavelet tables (`jimouris/curl`): PyWavelets bior2.2 pre-expanded one-hot LUTs (`inv_sqrt` on $[0, 2)$, GeLU on $[-4, 4)$, `exp` on $[-64, 0)$, $2^7$-entry `reciprocal` on $[0, 64)$), 8-round GMW carry-lookahead comparisons, standard Beaver triples (`mpc.masked_weights: False`), and range-reduced softmax | [**Curl (CAMLIS 2024)**](https://eprint.iacr.org/2024/1127) |
| **`"poly"`** | [`prix/config/poly.yaml`](../prix/config/poly.yaml) | `[EGK+20]` TruncPr (`egk`) | PUMA/BumbleBee-style piecewise low-degree polynomials for `gelu`, `silu`, `exp`, `sigmoid`, `tanh`, `erf` (1 batched comparison + degree-4 polynomial, no LUTs) | [**PUMA (arXiv 2023)**](https://arxiv.org/abs/2307.12533), [**BumbleBee (NDSS 2025)**](https://doi.org/10.14722/ndss.2025.230057), [**Nimbus (NeurIPS 2024)**](https://arxiv.org/abs/2411.15707) |
| **`"shaft"`** | [`prix/config/shaft.yaml`](../prix/config/shaft.yaml) | `[EGK+20]` (`egk`) | 1-round trigonometric-triple Fourier series (`gelu`, `silu`, `erf`, `sigmoid`, `tanh`) + constant-round Forward-Euler ODE `softmax` | [**SHAFT (NDSS 2025)**](https://www.ndss-symposium.org/ndss-paper/shaft-secure-handy-accurate-and-fast-transformer-inference/) |
| **`"crypten"`** | [`prix/config/crypten.yaml`](../prix/config/crypten.yaml) | `[EGK+20]` (`egk`) | CrypTen's approximations with PriX's range-reduced softmax and interactive EGK truncation in place of CrypTen's local truncation | [**CrypTen (NeurIPS 2021)**](https://arxiv.org/abs/2109.00984) |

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
prix.set_mode("sigma")  # SIGMA 2-round FSS comparisons + Haar LUTs (default)
prix.set_mode("fusefss")  # FuseFSS DMPF polynomial gates on top of sigma
prix.set_mode("wave")  # Wave FSS + PyWavelets bior2.2/Haar LUTs
prix.set_mode("curl")  # Curl Wavelet LUTs
prix.set_mode("poly")  # PUMA/BumbleBee/BOLT/Nimbus-style piecewise polynomials
prix.set_mode("shaft")  # SHAFT Fourier + ODE
prix.set_mode("crypten")  # CrypTen classic approximations
```

### HE linear layers

`mpc.he_linear: True` evaluates every `nn.Linear` with RNS-BFV homomorphic matmul (Cheetah/BOLT style) on top of any 2-party preset; nonlinearities keep the preset's protocols. Rank 1 (the server) must own the weights. `prix.run(..., mode=...)` reloads the preset, so set the switch around a run without `mode=`:

```python
prix.cfg.set_mode("sigma")
with prix.cfg.temp_override({"mpc.he_linear": True}):
    out = prix.run(fn, world_size=2)  # inside fn: model.make_private(src=1)
```

or inside the party with `prix.set_mode("sigma", overrides={"mpc.he_linear": True})`. See [Security](security.md#other-components) for the parameters.

Inside a running session, `prix.set_mode` keeps the session's correlated-randomness source (`mpc.dealer`, `mpc.simulated_dealer`), which is fixed at `prix.init`; only the approximation settings change.

---

## 3. Mixing & Customizing Methods via `prix.cfg`

Each preset file sets only its mode's `encoder` settings, each function's `method`, the parameters those methods read (listed even when they equal the default), and its `mpc` protocol settings. `default.yaml` documents every key and supplies everything else, including the dealer and PRG settings.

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
| `encoder.truncation` | `"egk"` | Fixed-point rescaling ($\gg f$) after **every product** (`matmul`, `mul`, `square`). A $\pm 1$ error here is 1 ULP, so probabilistic protocols are acceptable. |
| `encoder.lut_indexing` | `"egk"` \| `"exact"` \| `"wave"` \| `"sigma"` | How a secret LUT **input** is reduced to its bin index ($\gg \mathfrak{j}$, where $\mathfrak{j}$ depends on the table, not on $f$) *before* the lookup. Kept separate from `truncation` because a $\pm 1$ error here is a jump to the neighbouring knot (Curl's boundary error), and because in FSS modes it is fused into the LUT protocol itself rather than being a standalone primitive (`"wave"` = deterministic DPF/DCF; `"sigma"` = SIGMA's 1-round faithful $\Pi^{\text{TR}}_{n,f}$ (single-path DCF) followed by a $J$-level DPF LUT; usable with `mode="sigma"` (Haar tables) **and** with `mode="wave"`, where it gives Wave's accuracy at one more round with less local compute than the 2-round Grotto variant). `"egk"` rounds the index up with probability equal to the fractional part, so a one-hot first-order lookup often extrapolates the neighbouring bin's line across the bin (Curl's boundary error); `"exact"` (the `default.yaml` base value) corrects TruncPr's quotient with one comparison of its remainder (`[rem < 0]`), giving the exact floor without FSS. |
| `encoder.trunc_pr` | `"egk"` \| `"sigma_ars"` | 1-round truncation used by `truncation: egk`, `Array.div(int)` and `lut_shift: exact`: [EGK+20] TruncPr, secure only under Curl's cutoff-revealing functionality, or SIGMA's faithful arithmetic right shift (standard security, larger keys, 2 parties). See [Truncation security](security.md#truncation-security). |
| `encoder.haar_sampling` | `"left"` \| `"mean"` \| `"mid"` | How 0th-order (Haar/DPF) tables sample the function: `left` = $f(x_k)$, with $x_0$ replaced by 1 ULP (SIGMA's point samples; `sigma`, `fusefss`); `mean` = bin average (PyWavelets Haar coefficient; `curl`, `wave`); `mid` = $f(x_k + h/2)$. Per-function override: `functions.<fn>.haar_sampling`. |
| `encoder.lut_shift` | `"exact"` | Final $\gg j$ of first-order FSS LUT outputs: interactive TruncPr / ARS per `trunc_pr` (+1 round and +8 B per element). |
| `encoder.lut_scale_bits` | `null` \| integer in $[0, j]$ | Extra output scale $s$ of Wave-indexed first-order LUTs (`bior`): the slope is rounded at $2^{f+s-j}$ and the output lands at $2^{f+s}$, so the final shift is $\gg s$. `null` (default) means $s = j$, PriX's exact table scaling; `0` is Wave's Figure 6 scaling (no final shift, 2 rounds, about 10x larger error on real FFN activations). Any $s \ge 8$ measured as accurate as $s = j$. |
| `encoder.lut_defer_shift` | `False` \| `True` | First-order LUTs (`bior`) return their output at precision $f + s$ instead of shifting (2 rounds and 40 B/elem, Wave's published cost). A following product (`*`, `@`, `nn.Linear`, including masked weights) truncates by $p_x + p_y - f$ in its one TruncPr, so the shift costs nothing there; additions and `cat`/`stack` stay at $f + s$ by upscaling the other operand locally; every nonlinearity and comparison first truncates its input to $f$ (the round the deferral saved). `egk` truncation only. Keep $s$ small (8–12) for headroom: a next product of magnitude $2^k$ needs $2f + s + k < 61$. |
| `encoder.matmul_defer_shift` | `False` \| `True` | Matmuls and convolutions of two precision-$f$ operands return their output at $2f$ instead of truncating it (on in `fusefss`). A FuseFSS DMPF gate (`method: fusefss`) reads the $2f$ input directly, since its interval boundaries and polynomial already shift the opened $x + r$, so the matmul's truncation (1 round, 8 B/elem and its key) disappears from linear + GeLU/SiLU, as in FuseFSS. A following product truncates by $p_x + p_y - f$ in its one TruncPr; when the operand precisions sum to more than 61 bits (Q @ K^T, both at $2f$) the wider one is truncated first. Additions stay at $2f$; every other nonlinearity and comparison truncates its input first, the round the matmul saved. `egk` truncation only; a gate needs $2f + \text{dmpf\_input\_bits} + 1 \le 64$. |
| `mpc.protocol` | `"beaver"` (default) \| `"fss"` | Underlying comparison & LUT protocol (`"fss"` uses 2-round Function Secret Sharing in `sigma`, `fusefss` and `wave` modes). |
| `mpc.masked_weights` | `True` (default) \| `False` | Products with a static (secret-shared model) weight use masked-weight correlations ($N \ge 2$ parties): the dealer masks the weight instead of seeing it, the mask is opened once per model, and each product opens only the other operand. |
| `mpc.active_security` | `False` (default) \| `True` | Runs `prix.security.verify_beaver_sacrifice` on every `mul`, `matmul`, `conv1d` and `conv2d`: a Beaver-triple consistency check that costs extra rounds and triples. It is **not** malicious security (see [Security](security.md)). |
| `debug.debug_mode` | `False` (default) \| `True` | `repr()` of a `prix.Array` opens and prints its plaintext (a collective that reveals the value to every party). Debugging only. |
| `mpc.fss_bits` | `48` (default) | Bit width of FSS comparisons (exact for $\|x\| < 2^{\text{fss\_bits}-2-f}$); `sigma` and `fusefss` keep 64, `wave` uses 48. Prefix comparisons terminate 6 levels early into a 128-bit CDF leaf ($\nu = 7$, `fss_bits - 7` tree CW levels), saving 96 B/key (672.25 B at 48 bits, 928.25 B at 64 bits). |
| `mpc.dealer` | `"online"` (default) \| `"offline"` \| `"files"` \| `"simulated"` | Correlated-randomness dealer ([`prix.dealer`](dealer.md)): `"online"` = a separate dealer process (`OnlineDealerServer`, started at rank `world_size` by `prix.run`); `"offline"` = `OfflineDealerServer` at rank `world_size` pre-generates bundles from a `prix.dealer.Job` upfront and serves party pulls; `"files"` = replay pre-generated `.prixpre` bundles from disk with no dealer process; `"simulated"` = the **insecure** simulated dealer (`SimulatedDealer`), refused with 2+ parties unless `mpc.simulated_dealer` or `PRIX_SIMULATED_DEALER=1` opts in. A single party always uses `SimulatedDealer`. See [Security](security.md). |
| `mpc.simulated_dealer` | `False` \| `True` | Explicit opt-in to `mpc.dealer: "simulated"` (also `PRIX_SIMULATED_DEALER=1`); logs a security warning and is reported by `prix.security_profile()`. |
| `mpc.prng` | `"auto"` \| `"aes128-ni"` \| `"chacha12"` \| `"siphash24"` | Stream PRG for Beaver triples and masks (128-bit keys). `auto` = AES-128-CTR with AES-NI when the session computes on CPU (the `prix.init(device=...)` platform, else JAX's default backend), else ChaCha12. |
| `mpc.fss_prg` | `"auto"` \| `"aes128-ni"` \| `"chacha"` \| `"chacha12"` \| `"chacha20"` | PRG for DPF/DCF trees (128-bit seeds). `auto` = fixed-key AES-128 in Matyas-Meyer-Oseas mode with AES-NI when the session computes on CPU (as for `mpc.prng`), else ChaCha with `mpc.fss_prg_rounds` (default 12). Explicit AES without AES-NI raises. |
| `mpc.he_linear`, `mpc.he_backend`, `mpc.he_poly_degree`, `mpc.he_num_primes`, `mpc.he_plain_bits`, `mpc.he_flood_bits`, `mpc.he_weight_int_bits` | see [`default.yaml`](../prix/config/default.yaml) | RNS-BFV linear layers ([HE linear layers](#he-linear-layers)): enable (`he_linear`, default `False`), backend (`auto` \| `bfv`), ring degree $N \ge 8192$, number of RNS primes (6), plaintext bits (`auto` = 52, capped at `fss_bits - 3` under FSS so the share lift's comparison stays exact), flooding bits ($\ge 40$), public weight bound $\|W\| < 2^{6}$. Packing is always Cheetah coefficient packing. `mpc.he_allow_insecure_toy: True` permits parameters below 128-bit security, for tests only. |
| `functions.exp.method` | `"bior"` \| `"haar"` \| `"split"` \| `"fusefss"` \| `"limit"` \| `"poly"` \| `"puma"` | Exponential approximation (`iterations`, `bior_size_bits` or `haar_size_bits` (table size $2^{\text{bits}}$ for `bior` / `haar`), `lut_max_bits`, `neg_lut_size`; `puma`: PUMA/BumbleBee's $(1+x/2^8)^{256}$, 0 below `clip_lb` = −14; `fusefss`: DMPF gate on $[-$`dmpf_bound`$, 0]$, 0 below, needs `all_neg`). |
| `functions.reciprocal.method` | `"bior"` \| `"haar"` \| `"fusefss"` \| `"NR"` \| `"spu"` \| `"log"` | Reciprocal $1/x$ (`NR`: `nr_iters` from starting point `initial`, `null` = CrypTen's exp-based guess; `bior_size_bits` / `haar_size_bits`, `lut_max_bits`; `spu`: SPU-style normalisation + Newton steps, `spu_iters`, `spu_max_bits`; `log`: $\exp(-\log x)$ with `log_iters` log iterations; `fusefss` (2 parties): log-spaced DMPF degree-2 gate up to $2^{\text{lut\_max\_bits}}$ (saturating above, wrong for $x \ge 2^{\text{dmpf\_input\_bits}}$), or $1/\max(x, 1)$ for a softmax denominator with the range widened to the row length, 2 rounds and 16 B/elem). `all_pos: True` promises positive inputs and skips the sign extraction (one comparison); `False` computes $\mathrm{sign}(x) / \|x\|$. Softmax and LayerNorm set it themselves. |
| `functions.inv_sqrt.method` | `"bior"` \| `"haar"` \| `"bior_scaled"` \| `"haar_scaled"` \| `"tailored_haar"` \| `"float_lut"` \| `"fusefss"` \| `"spu"` \| `"NR"` | Inverse square root $1/\sqrt{x}$ used in `LayerNorm` and `RMSNorm`. `*_scaled`: range extension over windows `range_scales`; `saturate` (default `True`) maps $x \ge 2^{\max}$ and $x <$ 1 ULP to the table ends inside the same comparison batch (no extra round); `window_endpoint_tables` builds windows whose inputs lie on knots as exact endpoint tables. `float_lut`: SIGMA's 13-bit float table (`mantissa_bits` 7, `float_max_bits`). `fusefss` (2 parties): log-spaced DMPF degree-2 gate on $[2^{-f}, 2^{\text{lut\_max\_bits}})$ ([`prix/fss/fusefss.py`](../prix/fss/fusefss.py)), saturating at $2^{-\text{lut\_max\_bits}/2}$ above and wrong for $x \ge 2^{\text{dmpf\_input\_bits}}$ (2 rounds and 16 B/elem online). `spu`: SPU-style (`spu_iters`, `spu_max_bits`). `tailored_haar`: two Haar tables, one over $[0, 2^a)$ with $2^b$ entries for `tailored_0_lut_max_bits` $= a$ and `tailored_0_haar_size_bits` $= b$, and one set by `tailored_1_lut_max_bits` and `tailored_1_haar_size_bits`. `NR`: Newton–Raphson with `nr_iters` and starting point `nr_initial` (`null`: an exp-based initial guess as in CrypTen); falls back to `functions.sqrt.nr_*` if unset. |
| `functions.gelu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"bior-clip"` \| `"haar-clip"` \| `"fourier"` \| `"erf"` \| `"poly"` \| `"puma"` \| `"fusefss"` | GeLU activation. `"bior"`/`"haar"`: ReLU(x) − LUT(\|x\|) on \|x\| < 2^`lut_max_bits` with one batched comparison, exact outside the table (`sigma`: `haar`, SIGMA's two-phase protocol). `"*-lut-only"`: one table over [−2^m, 2^m), one round cheaper but **wrong outside that range** (Curl/Wave papers; real ViT FFN inputs reach \|x\| ≈ 46). `"*-clip"`: clip the input to the table range instead of gating. `"puma"`: PUMA/BumbleBee's 4-segment polynomial. `fs_period`, `fs_terms` for SHAFT Fourier. Table sizes: `bior_size_bits` / `haar_size_bits`. `"fusefss"`: FuseFSS DMPF gate (see `dmpf_*` below), exact tails ($0$ below $-$`dmpf_bound`, $x$ above). |
| `functions.silu.method` | `"bior"` \| `"haar"` \| `"bior-lut-only"` \| `"haar-lut-only"` \| `"bior-clip"` \| `"haar-clip"` \| `"fourier"` \| `"sigmoid"` \| `"poly"` \| `"puma"` \| `"fusefss"` | SiLU / Swish activation; same tail behaviour as GeLU (`puma`: $x\cdot\sigma(x)$ with PUMA's exp). |
| `functions.<gelu\|silu\|sigmoid_tanh\|erf\|exp\|reciprocal\|inv_sqrt>.dmpf_*` | integers / float | `method: fusefss` only. `dmpf_degree` (1 or 2), `dmpf_intervals` (number of interior pieces, even for GeLU/SiLU), `dmpf_bound` (partition bound), `dmpf_input_bits` (inputs must satisfy $\|x\| < 2^{\text{bits}}$; evaluates $m$ leaf-folded vector DCFs across the sorted masked cutpoints), `dmpf_poly_bits` (`null` default = $f$; reduced Horner fractional bits $f_{\text{poly}} \le f$ with exact wrap-around correction), `dmpf_coeff_bits` (coefficient scale $F = \text{degree}\cdot f_{\text{poly}} + \text{bits}$; needs $F + \log_2 \max\|F(x)\| \le 60$). |
| `functions.sigmoid_tanh.method` | `"bior"` \| `"haar"` \| `"fusefss"` \| `"fourier"` \| `"reciprocal"` \| `"chebyshev"` \| `"poly"` | Sigmoid and Tanh activations. Each has its own table range (`sigmoid_lut_max_bits`, `tanh_lut_max_bits`) sharing `bior_size_bits` / `haar_size_bits`; `chebyshev` uses `terms` (series length); `fourier` uses `sigmoid_fs_period`, `sigmoid_fs_terms`, `tanh_fs_period`, `tanh_fs_terms`. |
| `functions.max.method` | `"tree"` (default) \| `"radix4_tree"` \| `"log_reduction"` \| `"double_log_reduction"` \| `"accelerated_cascade"` \| `"pairwise"` | Maximum / argmax reduction. `"tree"`: binary tournament ($2\lceil\log_2 L\rceil$ rounds under 2PC FSS). `"radix4_tree"`: 4-way FSS tournament ($2\lceil\log_4 L\rceil$ rounds under 2PC FSS via 6 batched comparisons and preprocessed one-hot winner tables per 4-tuple, 8 rounds at $L = 128$ against `"tree"`'s 14, at larger key size; falls back to `"tree"` outside 2PC FSS). |
| `functions.softmax.method` | `"composite"` \| `"ode"` | Softmax (`"composite"`: max, `exp`, sum and `reciprocal`, each using the preset's own `functions.<fn>.method`, with the reciprocal range-reduced; `"ode"` uses SHAFT Forward-Euler ODE with `ode_iter_num`, `ode_ub`, `ode_lb`; `ode_clip: True` first clips the logits to $[$`ode_lb`$, $`ode_ub`$]$). |
| `functions.log_softmax.method` | `"composite"` | Log-softmax (`"composite"`: max, `exp`, sum and the preset's `log`). |
| `functions.layernorm.method` | `"composite"` | LayerNorm / RMSNorm normalization method (`"composite"`: mean, variance and the preset's `inv_sqrt`). `prescale_bits` $s$ (default 0) normalizes $(x - \mu) / 2^s$ before the variance, for very large activations; set it per module with `prix.nn.calibrate_norm_prescale`, which picks $s$ so prescaled row variances fall inside the active `inv_sqrt` method's domain and the row's summed squares fit one truncation (mean square below $2^{59 - 2f - \lceil\log_2 d\rceil}$ for row width $d$). |
| `functions.<log\|sqrt\|erf\|trigonometry>.*` | see [`default.yaml`](../prix/config/default.yaml) | Other elementary functions follow the same pattern: `method` (`"bior"` / `"haar"`), table range `lut_max_bits`, table size `bior_size_bits` / `haar_size_bits`. `log.iter` uses `iterations`, `order` and `exp_iterations` (iterations of the inner `exp`); `sqrt.NR` uses `nr_iters` and `nr_initial`. |
| `communicator.verbose` | `False` (default) \| `True` | Turns on per-call communication logging and statistics at `prix.init` (same as `comm.get().set_verbosity(True)`). |

---

## 5. Accuracy and Valid Input Ranges

Each mode's approximations are only accurate on a limited input range, and **inputs outside that range are not clamped or flagged by default: they silently return wrong values.** For debugging and calibration (offline/measurement only, as probing reconstructs secret inputs), enable the input-domain probe with `PRIX_RANGE_PROBE=1` (`record`), `PRIX_RANGE_PROBE=warn`, or `PRIX_RANGE_PROBE=raise` (or `prix.ringprobe.enable_range(True, mode="record" | "warn" | "raise")` and `prix.ringprobe.range_stats()`).

> [!NOTE]
> These numbers have not yet been regenerated with the current code.

The table shows the measured error of each function as shipped (default config of each mode, 2 parties, 10 repeats, compared with exact float64 results). Each cell is *median absolute error / typical worst error within one run*; ⚠ marks runs where some output was off by more than 1.

<!-- generated:accuracy_ranges:begin -->
_Pending: no current results. Regenerate with `benchmarks/run_studies.sh`, then `make tables`._
<!-- generated:accuracy_ranges:end -->

**Known limits (current presets):**
- **`sigma`:** *(default preset)* same `exp`/`reciprocal` conventions as SIGMA, with left-sampled (point) 0th-order tables; its `log` and `reciprocal` tables are coarse. `inv_sqrt` uses SIGMA's 13-bit float table, which covers every positive input (`sigma` at $f=16$ with 64-bit comparisons, with round-to-nearest mantissa). The published $f=12$, 50-bit comparison configuration is available as the `sigma_paper` variant in `benchmarks/variants_ablation.py`.
- **`fusefss`:** everything except the DMPF polynomial gates is `sigma`. The `reciprocal` and `inv_sqrt` DMPF gates are wrong for $x \ge 2^{30}$; the general reciprocal saturates at $1/64$ from $x = 64$ (softmax widens its range to the row length), `inv_sqrt` at $2^{-8}$ from $2^{16}$. The GeLU, SiLU, erf, sigmoid and tanh DMPF gates use `dmpf_input_bits: 7` and are **wrong for $|x| \ge 128$**; the `exp` gate (`dmpf_input_bits: 12`) is **wrong below $-4096$** (Softmax only needs $x - \max \le 0$). Inside those bounds the tails outside each gate's fitted interval are exact (0, $x$ or $\pm 1$).
- **`wave`:** `exp` assumes non-positive inputs (`all_neg: True`; Softmax only needs $x - \max \le 0$); `reciprocal` and `log` are tabulated on $[0, 64)$ and are only accurate for $x \gtrsim 1$ (Softmax widens the reciprocal to the row length), with range-extended `inv_sqrt` (Wave's published $[0, 16)$ table makes LayerNorm wrong for row variances of 16 or more). GeLU and SiLU use single tables (`bior-lut-only`) on $[-8, 8)$ and $[-16, 16)$ and are **wrong outside them**. It does not use Wave's insecure local shift: `lut_scale_bits: 0` (Wave's own table scaling) needs no shift but is 4-10x less accurate on every bior function, and `lut_scale_bits: null` with `lut_defer_shift: False` runs the shift as an interactive TruncPr (3 rounds, 48 B/elem). `wave` keeps Wave's 2 rounds: it keeps 8 extra output bits and defers the shift into the next product (a non-product consumer such as LayerNorm, another LUT or a comparison pays one TruncPr round, 8 B/elem).
- **`curl`:** reproduces Curl's published table sizes and domains (`jimouris/curl` `configs/default.yaml`):
  - `inv_sqrt` covers $[0, 2)$ (`lut_max_bits: 1`, $2^{10}$ entries), so **LayerNorm is wrong for row variances of 2 or more** unless prescaled with `prix.nn.calibrate_norm_prescale` (or overridden with `bior_scaled`).
  - GeLU and SiLU use single tables (`bior-lut-only`) on $[-4, 4)$ (`lut_max_bits: 2`, $2^4$ bins) and $[-16, 16)$ (`lut_max_bits: 4`, $2^4$ bins) and are **wrong outside them**.
  - `exp` assumes non-positive inputs on $[-64, 0]$ (`lut_max_bits: 6`, `bior_size_bits: 5`, `all_neg: True`), so positive inputs return about 0, and its 32 bins have width 2, making it coarse near 0.
  - `reciprocal` ($2^7$ entries) and `log` ($2^8$ entries) are tabulated on $[0, 64)$ and are inaccurate for inputs near 0.1.
  - Widen a function's range by raising its `lut_max_bits` (and `bior_size_bits` for resolution) via `prix.cfg.temp_override`.
- **`crypten`:** erf uses an 8-term Taylor series, the same as in CrypTen. It is accurate for |x| up to about 1.6 and diverges beyond about 2 (error > 1 at |x| = 2.25), so GeLU, which evaluates erf(x/√2), is wrong for |x| above about 2.5–3. `inv_sqrt` (Newton–Raphson with CrypTen's initial guess) is accurate for about 0.15 ≲ x ≲ 150 and wrong outside (negative above about 200), so real LLM residual streams need `prix.nn.calibrate_norm_prescale` before LayerNorm/RMSNorm. The NR reciprocal is valid up to about 256 (`crypten`'s softmax and log-softmax range-reduce larger sums automatically). The same `inv_sqrt` is used by `poly` and `shaft`. It uses EGK TruncPr, secure under Curl's cutoff-revealing functionality ([Truncation security](security.md#truncation-security)).
- **`shaft`:** the Fourier series are periodic, so sigmoid and tanh ring near the edge of the period (|x| close to 8 with the defaults). The ODE softmax clips logits to [−4, 12], so additive attention masks do not work; pass masks as `softmax(dim, mask=keep)` (PriX's attention modules and model zoo do). It uses EGK TruncPr, secure under Curl's cutoff-revealing functionality ([Truncation security](security.md#truncation-security)).
- **`poly`:** accurate within about 0.02 on the fitted intervals. `exp` is fitted on [−5, 2.5] and returns 0 below −5.

Regenerate this table with [`benchmarks/accuracy_sweep.py`](../benchmarks/accuracy_sweep.py) after changing a configuration (raw results: [`benchmarks/results/accuracy_sweep.json`](../benchmarks/results/accuracy_sweep.json)).

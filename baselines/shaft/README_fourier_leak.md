# SHAFT Fourier-series mask leak

SHAFT (Kei et al., NDSS'25; artifact
[`andeskyl/SHAFT`](https://github.com/andeskyl/SHAFT) @ `e7536c9`) evaluates
GELU, erf, SiLU, sigmoid and tanh with one-round trigonometric triples. To
evaluate a `P`-periodic Fourier series it **opens `delta = x - t` in the clear**,
but draws the mask `t` as a *real* number uniform on `[0, P)` and never reduces
it modulo the period. The opening therefore pins the secret input `x` to an
interval of width `P`, and under the TFP provider (the artifact's and this
repo's default) the mask holder recovers `x` **exactly**.

```bash
bash baselines/shaft/run_fourier_leak.sh              # 1000 elements/function, seed 1
bash baselines/shaft/run_fourier_leak.sh --n 4000 --seed 7
```

Needs the SHAFT venv from `baselines/shaft/setup.sh` (the artifact installs as
the `crypten` package). The script drives the artifact's **own**
`generate_trig_triple` and `_fourier_series`, then writes
`baselines/results/shaft_fourier_leak.json`. It exits non-zero unless the TFP
attacker recovers every Fourier argument to <= 1 ULP.

## Where the leak is

1. `_fourier_series` (`crypten/common/functions/approximations.py:473-477`)
   requests a trig triple and opens the masked input:

   ```python
   t, u, v = provider.generate_trig_triple(self.size(), period, terms, ...)
   delta = self - t
   delta = delta.get_plain_text()     # opened to BOTH parties
   ```

2. `TFPProvider.generate_trig_triple` (`crypten/mpc/provider/tfp_provider.py:47`)
   and the TTP path both sample

   ```python
   t = torch.rand(size, device=device) * period   # real, uniform on [0, period)
   ```

   with no `mod period`. So `delta = x - t in (x - P, x]`: the opening leaks
   `x` to within one period. The trig triple is shared `src=0`, so under TFP
   rank 0 holds `t` in plaintext.

## Attack

* **TFP provider (default) — exact recovery.** Rank 0 sees the opened `delta`
  and holds `t`, so `x = delta + t` exactly, for every GELU/erf/SiLU/sigmoid/tanh
  input in the network (for GELU/SiLU the recovered argument is `|x|`, with the
  sign separately revealed by the `relu` gate).
* **Genuine 2PC / TTP — interval recovery.** `get_plain_text()` broadcasts
  `delta` to both parties; `t in [0, P)` is public structure, so each party
  alone learns `x in [delta, delta + P)`. Intersecting with the series'
  validity domain `[-P/2, P/2]` narrows it further.

## Result (seed 1, 1000 elements/function)

Official config periods `P` (`configs/default.yaml`): GELU 8, erf 16, SiLU 16,
sigmoid 5, tanh 4.

| function | `P` | TFP exact (/1000) | max abs err | 2PC interval holds `x` | mean feasible width |
|---|---|---|---|---|---|
| gelu    | 8  | 1000 | 0.0 | 1000 | 3.35 |
| erf     | 16 | 1000 | 0.0 | 1000 | 10.73 |
| silu    | 16 | 1000 | 0.0 | 1000 | 6.63 |
| sigmoid | 5  | 1000 | 0.0 | 1000 | 3.31 |
| tanh    | 4  | 1000 | 0.0 | 1000 | 2.67 |

**5,000 of 5,000** Fourier arguments recovered to 0 ULP under TFP; the 2PC
interval always contains the true input.

## The fix

Open `(x - t) mod P*2^f` with `t` uniform over `Z_{P*2^f}` (a power of two).
This hides `x mod P` perfectly, is all a `P`-periodic series needs, and costs the
same. PriX's `shaft` preset does exactly this: it samples `t <- Z_ring` and
reduces modulo `P*2^f` locally (`prix/approximations/`, preset `shaft`), so the
opened value is uniform and independent of `x mod P`.

## Scope

- **Leaks:** every Fourier-evaluated activation (`gelu_method`, `erf_method`,
  `silu_method`, `sigmoid_tanh_method = "fourier"`), under both TFP (exact) and
  TTP (interval). The ODE softmax path does not use `_fourier_series`.
- **Disclosure:** reported to the authors under Coordinated Vulnerability
  Disclosure; see the paper's Ethics section. PriX ships only the secured
  variant.

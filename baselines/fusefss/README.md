# FuseFSS (ICML 2026) — `ponyyuhan/FuseFSS`

Benchmark harnesses for the official FuseFSS artifact
([`ponyyuhan/FuseFSS`](https://github.com/ponyyuhan/FuseFSS) @ `6f8dbbe`,
Ma, Li and Schmid, ICML 2026).

## CPU benchmark (scalar gates only)

Upstream `ponyyuhan/FuseFSS` gates `GpuSecureSufProgram` (`src/secure_program.cpp`)
and the end-to-end Transformer bridge (`src/fusefss_sigma_bridge.cu`) behind
`#ifdef SUF_HAVE_CUDA`, so CPU execution covers FuseFSS's C++17 interval-LUT
(`lut16`, direct 65,536-entry shared table) and degree-2 DMPF (`spline`, 32-bit
input) scalar gates (`compile_operator_spec` → `gen_interval_lut_v2` →
`eval_interval_lut_v2_cpu`):

```bash
bash baselines/fusefss/setup_cpu.sh
JAX_PLATFORMS=cpu .venv/bin/python baselines/fusefss/run_fusefss_cpu.py \
  --variants lut16,spline --primitives gelu,silu,exp,reciprocal,inv_sqrt
```

## GPU benchmark (CUDA hosts)

Builds `bench_fusefss_gpu`, `bench_fusefss_model`, and the paired end-to-end
`gpu_mpc_vendor/sigma` (`fusefss_official_gpu`) and `gpu_mpc_upstream/sigma`
(`sigma_official_gpu`) binaries:

```bash
bash baselines/fusefss/setup_cuda.sh
.venv/bin/python baselines/fusefss/launch_fusefss_gpu.py \
  --models bert-base --seq-len 128 [--single-gpu]
```

And to compare directly against PriX (`fusefss`, `sigma`, `sigma_paper`)
and official SIGMA:

```bash
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/compare_fss_baselines.py --device cpu --auto-setup
.venv/bin/python benchmarks/compare_fss_baselines.py --device cuda --single-gpu --auto-setup
```

## Comparability notes

1. **Batch scalar mask reuse:** `GpuSecureSufProgram` generates one
   `IntervalLutKeyV2` per vector call (reusing one `r_in` across all `N`
   elements). `run_fusefss_cpu.py` records both amortized `key_bytes_per_elem`
   and un-reused `single_gate_key_bytes`.
2. **1-round open without ARS truncation on scalar DMPF:** Upstream scalar-gate
   `spline` communicates 1 round of `x + r` mod `2^32` (4 B/elem 1P) and yields
   `2f + 16 = 40`-bit shares without interactive ARS truncation, whereas PriX's
   `fusefss` preset (`prix/fss/fusefss.py`) uses fresh per-element masks and
   1-round $\Pi^{\text{ARS}}$ truncation.
3. **Cutpoint boundary handling:** `run_fusefss_cpu.py` runs unmodified upstream
   keys by default (reporting `corrupt_elems` and `mae_interior` alongside raw
   `mae`) and provides opt-in `--fix-dcf-leaf`.

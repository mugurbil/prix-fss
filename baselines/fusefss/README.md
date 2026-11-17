# FuseFSS mask leak

FuseFSS (Ma, Li and Schmid, ICML 2026; artifact
[`ponyyuhan/FuseFSS`](https://github.com/ponyyuhan/FuseFSS) @ `6f8dbbe`)
claims a semi-honest 2PC spline gate whose keys leak only public shape. In the
artifact's mask-aware interval lookup, **one party's key determines the input
mask `r_in`**, and with it every plaintext input `x = x_hat - r_in`.

```bash
bash baselines/fusefss/run_mask_leak.sh            # 1000 trials per width, seed 1
bash baselines/fusefss/run_mask_leak.sh --trials 200 --seed 7
```

The script clones the pinned commit into `baselines/third_party/FuseFSS`,
builds `mask_leak.cpp` against the artifact's own CPU sources with `g++`
(no CUDA or CMake needed; about 2 s end to end), and writes
`baselines/results/fusefss_mask_leak.json`. It exits non-zero unless `r_in`
is recovered in every trial that takes the leaking path.

## Where the leak is

1. `compile_operator_spec` with `mask_aware = true` calls
   `translate_payload_lookup` (`include/suf/operator_spec.hpp:334`). The
   payload of each masked interval is the coefficient vector of the piece's
   polynomial re-expanded at `x_offset = plain - cut = -r_in`
   (`operator_spec.hpp:394`). For degree 2: `(c0 - c1 r + c2 r^2, c1 - 2 c2 r, c2)`.
2. `gen_interval_lut_v2` (`src/interval_lut.cpp`) takes the DCF branch when
   `in_bits > SUF_DIRECT_LUT_BITS` (default 16) and computes
   `deltas[i] = payloads[i] - payloads[i+1]` (`interval_lut.cpp:91`).
3. `gen_dmpf_key` stores them as `key.deltas = deltas` (`src/dmpf.cpp:38`)
   in **both** parties' keys, unshared. Evaluation multiplies each DCF share by
   the plaintext delta (`dmpf.cpp:78`).

`GpuSecureSufProgram` builds its key on the host with exactly these calls
(`src/secure_program.cpp`, `OperatorSpecification` constructor) and then
uploads it, so the GPU path holds the same key.

## Attack

The attacker sees only party 0's `key.dmpf.deltas` and the public spec. The
masked rows are the spec's pieces in cyclic order, starting at the piece that
contains `-r` (18 hypotheses). For each hypothesis, word 1 of one delta gives
the linear equation `2 dc2 * (-r) = d1 - dc1 (mod 2^64)`. That fixes `r` up to
`v2(2 dc2)` top bits. The few remaining candidates are checked against every
word of every delta.

## Result (2026-11-04)

Degree-2 GeLU spline, 18 pieces (16 uniform on [-4, 4), 0 below, x above),
f = 12, coefficient scale `2^(2f + 16 - kf)`, 1000 uniform `r` per width:

| `in_bits` | DCF path | `deltas` identical in both keys | `r` recovered | unique candidate |
|---|---|---|---|---|
| 64 (`GpuSecureSufProgram` default) | 1000 | 1000 | 1000 | 1000 |
| 48 | 1000 | 1000 | 1000 | 1000 |
| 32 | 1000 | 1000 | 1000 | 1000 |
| 24 | 1000 | 1000 | 1000 | 1000 |
| 16 | 0 (direct table) | — | — | — |

## Scope

- **Leaks:** any mask-aware gate with `in_bits > 16` and degree ≥ 1. That
  includes the default `in_bits = 64` of `GpuSecureSufProgram`
  (`OperatorSpecification` API, `bench_fusefss_gpu --secure --mask-aware`).
  A degree-0 gate leaks less: its deltas are `r`-independent constants, but
  their order still reveals which interval `-r` falls in.
- **Does not leak this way:** `in_bits <= 16`. There the direct-table branch
  secret-shares a full `2^in_bits` table instead (`interval_lut.cpp:43-70`).
  This covers the Sigma bridge's dense-LUT operators (`src/fusefss_sigma_bridge.cu:604`
  requires `in_bits <= 16`) and `bench_fusefss_model` (`in_bits = ceil(log2 intervals)`).
- **Not tested:** `PaperStrictSharedX`. That mode separately reconstructs
  `x = x_hat - r_in` in plaintext on the host (`secure_program.cpp:467`).
- PriX's DMPF port (`prix/fss/fusefss.py`, preset `fusefss`,
  `tests/test_security.py::TestFusefssKeyMasking`) and single-DCF spline gate
  (`prix/fss/spline.py`, preset `spline`,
  `tests/test_spline.py::TestSplineKeyMasking`) pass the payload differences as
  vector-DCF payloads, so they reach a party only inside correction words
  masked under the other party's seed.

---

## Performance & accuracy benchmarks (CPU & GPU)

### CPU benchmark (scalar gates only)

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

### GPU benchmark (CUDA hosts)

Builds `bench_fusefss_gpu`, `bench_fusefss_model`, and the paired end-to-end
`gpu_mpc_vendor/sigma` (`fusefss_official_gpu`) and `gpu_mpc_upstream/sigma`
(`sigma_official_gpu`) binaries:

```bash
bash baselines/fusefss/setup_cuda.sh
.venv/bin/python baselines/fusefss/launch_fusefss_gpu.py \
  --models bert-base --seq-len 128 [--single-gpu]
```

And to compare directly against PriX (`spline`, `fusefss`, `sigma`, `sigma_paper`)
and official SIGMA:

```bash
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/compare_fss_baselines.py --device cpu --auto-setup
.venv/bin/python benchmarks/compare_fss_baselines.py --device cuda --single-gpu --auto-setup
```

### Additional upstream findings & comparability notes

1. **Upstream `dcf.hpp:149` cutpoint leaf-sign bug (`run_dcf_leaf_bug.sh`):**
   `keygen_dcf_lt` tracks control bit `t1` in a local `u8` variable without
   updating bit `0` of `s1.lo`, then checks `if ((s1.lo & 1ULL) == 1ULL)`
   instead of `if (t1 == 1)` when signing leaf correction word `g`. Both
   `eval_dcf_lt_cpu` and CUDA `eval_dcf_lt_device` flip `s_keep.lo ^= 1ULL` and
   read `seed_lsb`, so whenever the last tree level has `t1 == 1` and
   `t_cw == 1` (~25% of keys) and a masked input `x_hat` hits an exact
   cutpoint, `eval_dcf_lt_*` outputs ~`2^63` garbage. Reproduce standalone with:
   ```bash
   bash baselines/fusefss/run_dcf_leaf_bug.sh   # writes baselines/results/fusefss_dcf_leaf_bug.json
   ```
   `run_fusefss_cpu.py` keeps unmodified upstream keys by default (reporting
   `corrupt_elems` and `mae_interior` alongside raw `mae`) and provides opt-in
   `--fix-dcf-leaf`.
2. **Batch scalar mask reuse:** `GpuSecureSufProgram` generates one
   `IntervalLutKeyV2` per vector call (reusing one `r_in` across all `N`
   elements). `run_fusefss_cpu.py` records both amortized `key_bytes_per_elem`
   and un-reused `single_gate_key_bytes`.
3. **1-round open without ARS truncation on scalar spline:** Scalar-gate `spline`
   communicates 1 round of `x + r` mod `2^32` (4 B/elem 1P) and yields
   `2f + 16 = 40`-bit shares without interactive ARS truncation.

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
- PriX's port (`prix/fss/spline.py`, preset `fusefss`) passes the payload
  differences as vector-DCF payloads, so they reach a party only inside
  correction words masked under the other party's seed
  (`tests/test_security.py::TestSplineKeyMasking`).

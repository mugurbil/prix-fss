# Systematic bug-finding and correctness verification for PriX

> [!NOTE]
> Code facts below were checked against the working tree at commit `74eaa4b` (branch `security`, 2026-11-07). Since then on `main` (`4791537`), [`pyproject.toml`](../../pyproject.toml) added `hypothesis` with [`tests/test_properties.py`](../../tests/test_properties.py), [`tests/test_mode_ranges.py`](../../tests/test_mode_ranges.py) added `fusefss` & `fss_spline`, [`tests/test_feature_matrix.py`](../../tests/test_feature_matrix.py) added `fss` & `wave`, and `fss`'s `inv_sqrt` was upgraded from 10-bit to 12-bit per-window `bior_scaled`. `tests/test_training.py` (`fss`/`fusefss`) and `ringprobe.py` insecure opt-in gating remain open. See [`../prix_codebase_audit_approach.md`](../prix_codebase_audit_approach.md).

Citations use repo-relative `file:line`. "Leads" are **unverified**: no test was written or run to confirm any of them. No test suite was run during this snapshot pass. This session made about 15 tool calls, so the web literature review is shallow.

## Q1. Which testing techniques suit numerical MPC code like PriX?

### Takeaway
The best oracle is a plaintext reference. Differential testing against NumPy/JAX/PyTorch (per op and end to end), with tolerances derived from `precision_bits`, should be the backbone. Hypothesis-driven edge-value generation, metamorphic relations, and dealer/replay equivalence add oracles for bugs that a plaintext comparison alone misses. Mutation testing then grades whether the tolerances are tight enough to catch anything.

### Cited Findings
- MPCDiff (NDSS 2024) does differential testing of MPC-hardened DL models against their plaintext versions. It found over 1,000 inputs with largely deviant outputs in MPC frameworks from Meta, Alibaba, Cape Privacy and OpenMined, and it localizes and repairs the faulty computation units. — [NDSS MPCDiff](https://ndss-symposium.org/ndss-paper/mpcdiff-testing-and-repairing-mpc-hardened-deep-learning-models)
- MT-MPC (FSE 2024) does metamorphic testing of MPC compilers. It reported 4,772 inputs causing erroneous compilations in three popular MPC compilers and 13 confirmed bugs. — [FSE 2024 MT-MPC](https://2024.esec-fse.org/details/fse-2024-research-papers/120/Metamorphic-Testing-of-Secure-Multi-Party-Computation-MPC-Compilers)
- BabelFuzz generates seed programs from an IR that can be translated into several MPC languages, which gives it a differential oracle. It found 27 new logic bugs across four MPC compilers. — summarized in search results for [sol.sbc.org.br](https://sol.sbc.org.br/index.php/eres/article/download/40378/40147) (I only saw the search snippet, not the primary paper)
- DT-SIM does property-based testing of MPC *security*. It is grey-box and tested GMW and Beaver-triple generators with injected bugs. — [review of DT-SIM, arXiv 2403.04991](https://themoonlight.io/review/dt-sim-property-based-testing-for-mpc-security) (secondary source)
- HEDiff (ICSE 2025) does differential testing of FHE-hardened models against plaintext, guided by the plaintext model's margin, so it targets inputs near decision boundaries. Eidolon does noise-aware fuzzing of FHE libraries through equivalence-expression transformations and found 20 unknown bugs, 12 of which received CVEs. — [HEDiff PDF](https://daoyuan14.github.io/papers/ICSE25_HEDiff.pdf); [Eidolon (DOI 10.1145/3808109)](https://www.citedrive.com/en/discovery/eidolon-perform-noise-aware-fuzzing-on-fhe-libraries-via-equivalence-expression-transformation/)
- coverage.py can measure multiprocessing children with `concurrency = multiprocessing`, `parallel = True`, `sigterm = True` and `patch = subprocess`, followed by `coverage combine`. It also has a manual fallback: set `COVERAGE_PROCESS_START` and add a `.pth` file that calls `coverage.process_startup()`. — [coverage.py subprocess docs](https://coverage.readthedocs.io/en/latest/subprocess.html)
- PriX already has a docs-vs-code range oracle. `tests/test_mode_ranges.py` checks every nonlinearity in 9 modes on a 129-point linspace grid against NumPy, with per-mode tolerances (`TOL`, `MODE_TOL`). The whole class is `@slow`, so it is skipped under `PRIX_SLOW_TESTS=0`. — `tests/test_mode_ranges.py:22-26,28-38,66-121`

### Inferences
Recommended techniques, in priority order for PriX:
1. **Error-budget differential tests.** Compare each `Array` op against float64 NumPy, with tolerance `k·2^-f` for linear ops plus a documented per-function table error for LUTs. Use relative tolerance for `inv_sqrt`, `reciprocal` and `div`. Grids should include (a) the documented endpoints exactly, (b) one ULP inside and outside each bin and table edge, and (c) real-checkpoint activations from `prix.nn.calibrate_norm_prescale`. The current 129-point linspace rarely lands on bin boundaries, which is where Curl-style ±1 index errors show up.
2. **Hypothesis property tests** on the pure ring kernels, which are jit functions of int64 shares and need no party processes, so they are fast. Candidates: `_egk_pre_reveal`/`_egk_post_reveal`, `_truncate_post*`, `_wraps_*`, `b2a`, `_spk_*`, `_bior_lut_gather_dot`, and the onehot CDF combine. Simulate both parties in one process by splitting a plaintext `x` into `(s, x-s)` with `s` uniform over int64. Generate values with `st.integers(-2**63, 2**63-1)` plus explicit `@example` values: 0, ±1, ±2^(f-1), ±2^(ℓ-1)±1, 2^63-1, -2^63, and values on a bin edge ±1 ULP. Properties to assert: `trunc(x) ∈ {floor(x/2^m), floor(x/2^m)+1}` for |x| < 2^(ℓ-1); `b2a(a2b(x)) == x`; `ltz(x) == (x<0)` for |x| < 2^(cmp_bits-1); `lut(x) == table[floor(x)]`. This tests protocol algebra without the multiprocess cost.
3. **Metamorphic relations,** which need no reference implementation: `gelu(x) - gelu(-x) = x`; `softmax(x + c) = softmax(x)`; `layernorm(a·x + b) ≈ layernorm(x)`; `(x·y)·z ≈ x·(y·z)` within budget; permutation equivariance of row-wise ops; `x @ W` under masked weights equal to unmasked; and batch/chunk invariance (the same result whether a tensor is evaluated as one batch or as micro-batches through `pipeline.py`).
4. **Equivalence oracles across execution paths.** Use the same seed or the same inputs under TTP, TFP, record→replay, `mpc.dealer: True`, `fused=0/1` and world_size 2 versus 3. With seeds fixed the outputs should be bit-identical where the protocol is deterministic; otherwise they should agree within budget and with identical round and byte counts. The TFP/TTP cost-equality regression test already exists (AGENTS.md). Extend it to replay and the offline dealer.
5. **Cross-mode differential.** Run the same op on all presets, inside the intersection of their documented ranges, and flag any mode that is an outlier relative to the others. This catches config-merge bugs where a preset silently picks up `default.yaml` sizes.
6. **Mutation testing** (mutmut or cosmic-ray) restricted to `prix/protocols.py`, `prix/circuit.py`, `prix/onehot_cmp.py`, `prix/fss/*.py` and `prix/luts.py`, run with the fast in-process property tests from item 2. Party-spawning tests are too slow for full mutation runs at about one minute per file. Surviving mutants such as `>> m` changed to `>> (m-1)`, or a `+1` dropped in a carry, reveal tolerances that are too loose.
7. **Coverage** with the multiprocessing settings above. Because `prix.run` falls back to `spawn`, it needs the `.pth`/`COVERAGE_PROCESS_START` route. Use it to find dead branches, for example the non-fused `ltz` path and `world_size>=3` paths.

### Gaps
- I did not run mutmut, cosmic-ray or coverage on PriX, so their runtime cost with spawn-based party processes and XLA compilation is unmeasured.
- I did not read the BabelFuzz and DT-SIM primary papers. Their numbers come from search snippets and a secondary review.

## Q2. How have other MPC/FHE frameworks found bugs?

### Takeaway
Published bug-finding for MPC and FHE is almost entirely differential (against plaintext or other compilers) or metamorphic. Real bugs in fixed-point MPC frameworks cluster in scaling and division, in ≥3-party paths, and in sign or precision loss on encoding: the same classes PriX is exposed to.

### Cited Findings
- CrypTen #308: division produced wrap-around errors in 3+ party settings, traced to a change in scaling logic. It was fixed in PR #313 (merged 2021-09-28), and the maintainers added 3PC tests to `test_mpc.py` "to ensure bugs like this won't be reproduced again". — [CrypTen #308](https://github.com/facebookresearch/CrypTen/issues/308)
- CrypTen #304: a trained model's CrypTen loss differed from plaintext. A maintainer attributed this to 16-bit fixed point and approximations, and the issue was closed as fixed by #313. This shows a real bug can initially be dismissed as "expected approximation error". — [CrypTen #304](https://github.com/facebookresearch/CrypTen/issues/304)
- The SecretFlow SPU changelog records fixes for a SEMI2K division wrong answer, for fxp division accuracy on normally distributed inputs, and for `pphlo.ConstOp` possibly losing the sign bit after encoding. — [SPU changelog](https://data.safetycli.com/changelogs/secretflow/) (aggregator; I did not check the primary GitHub releases)
- A user reported wrong SPU results for an rsqrt-of-sum pattern when |x| is very small (FM64, 18 fraction bits), with no resolution posted. — [CSDN blog](https://blog.csdn.net/sunxi1900/article/details/140088102) (anecdotal)
- MPCDiff, MT-MPC, BabelFuzz, HEDiff and Eidolon all use plaintext or cross-implementation differential and metamorphic oracles (see Q1).

### Inferences
- The CrypTen #308 pattern (a scaling bug visible only at ≥3 parties) maps directly to PriX. `_truncate` has a separate 2PC branch versus a `_wraps` path for N>2 (`prix/protocols.py:444-466`), and `ltz` has a fused 2PC path versus a generic path (`prix/circuit.py:503-559`). Every N-party path needs its own tests.
- The PriX analogue of the "sign bit lost on encoding" and "small-|x| rsqrt" reports is the known fss `inv_sqrt` 10-bit problem: up to 31% error for x < 2^-14, documented in `docs/modes_and_configuration.md:178`. Small-magnitude grids belong in every reciprocal and rsqrt test.

### Gaps
- I did not systematically mine the MP-SPDZ or SPU GitHub issue trackers. The search returned little directly, so the bug taxonomy above is from a small sample.

## Q3. What do PriX's tests cover, and what is missing?

### Takeaway
PriX's tests are strong on security invariants and on documented ranges, but the range test is slow-only. The dealer × mode × world-size matrix is sparse. There is no property-based testing (no Hypothesis anywhere), and edge-value or wraparound inputs are not systematically generated.

### Cited Findings (from local grep/reads)
- There are about 15.7k test lines. Test-function counts (grep `def test`): `test_benchmarks` 46, `test_regressions` 42, `test_he` 37, `test_security` 33, `test_runtime` 26, `test_numerics` 23, `test_baselines` 23, `test_onehot_cmp` 12, `test_prix` 11, `test_dealer` 7, `test_preprocessing` 7. `test_mode_ranges` has 0 `def test` because its tests are generated per mode. — `wc -l tests/*.py`, `grep -c "def test" tests/*.py`
- `hypothesis` appears nowhere in `tests/` or `pyproject.toml`. No coverage or mutmut configuration exists in `pyproject.toml` or the `Makefile`. — grep results
- `tests/test_feature_matrix.py` covers only 6 (mode, provider, world_size, fused) configs, all `crypten` or `default`. There are no FSS modes, no `wave`, `sigma`, `curl`, `shaft`, `poly` or `fusefss`, and no replay or offline-dealer configs. — `tests/test_feature_matrix.py:23-31`
- `tests/test_mode_ranges.py` MODES omits `fusefss`, a preset listed in the docs. Its range table only lists restrictions for `curl`, `crypten`, `poly` and `shaft`, and tests `wave` GeLU on [-6, 6] although the docs say wave GeLU/SiLU are `bior-lut-only` on [-8, 8)/[-16, 16). That fits within the grid, but the test never probes the table edge. — `tests/test_mode_ranges.py:28-38,66-87`; `docs/modes_and_configuration.md:20,180`
- References to TFP or `simulated_dealer` appear 82 times in tests. Only 14 occurrences of `world_size=3/4/5` exist across all tests. Replay/preprocessing tests appear in `test_preprocessing`, `test_dealer`, `test_regressions`, `test_security`, `test_integration`, `test_training` and `test_feature_matrix`. — grep results

### Inferences
Concrete coverage holes to fill, highest value first:
1. **FSS modes × dealers × replay.** No matrix test runs `sigma`, `wave`, `fss` or `fusefss` under record/replay plus `mpc.dealer: True` plus TFP. FSS keys go through `pure_callback` AES kernels (`prix/fss/primitives.py:394,438,489`), which is exactly the kind of state that record/replay can desynchronize.
2. **`fusefss` in `test_mode_ranges`.** It has a sharp documented domain (|x| < 2^spline_input_bits − 2^-spline_frac_bits) that is untested at the boundary.
3. **N ≥ 3 for non-FSS modes** (`default`, `poly`, `shaft`, `curl`), covering truncation, `div`, `ltz` and the onehot comparison. Compare the CrypTen #308 precedent.
4. **Edge inputs:** exact bin edges, ±1 ULP, |x| near 2^(cmp_bits-1) (default 48) and 2^(fss_bits-2), zero, negative zero after encoding, and empty or 0-d tensors. `_evaluate_bior_lut` has a separate branch for 0-d tensors (`prix/protocols.py:1017-1030`).
5. **Run `test_mode_ranges` on PRs in a reduced form,** for example 3 modes × 16 points. Right now it never runs in the `changed` tier.

### Gaps
- I did not measure line or branch coverage. A quick coverage run was skipped because each party-spawning file takes about a minute and spawn needs the `.pth` setup.
- I did not enumerate the full mode × op × dealer matrix from every test file, only from grep and two files.

## Q4. Leads: suspicious spots in high-risk code (ALL UNVERIFIED)

### Takeaway
Six code spots look worth a targeted property test. The most promising are relative-error growth in division by a non-power-of-two, the narrow 1-bit headroom in EGK, cached mutable NumPy arrays, and the separately rounded bior coefficients.

### Cited Findings (code locations; reasoning is mine)
- **L1: `_secure_int_div`, `prix/protocols.py:816-836`.** For a non-power-of-two `d`, `r = round(2^k/d)` with `k = f + 4 + ceil(log2 d)`, and the result is `(x·r) >> k`. The rounding error in `r` gives a *relative* error of about 2^-(f+5) in the quotient, so for |x/d| ≫ 1 the absolute error grows past 1 ULP. My rough estimate is about 8 ULP for x≈1000, d=3. Also `x·r` must stay below 2^61 for the EGK input bound (`ring_bits=62`), which caps |x| near 2^25 real at f=16. This is unverified, and the error may be acceptable by design. Test idea: Hypothesis over x ∈ [−2^20, 2^20] and d ∈ [2, 4096], asserting a relative and absolute budget, especially for the mean over hidden dims and the softmax / sequence-length division.
- **L2: EGK headroom, `prix/protocols.py:470-503`.** `k=64` with `ring_bits=62` (also used by `div`) leaves `k - ring_bits - 1 = 1` bit of slack, so correctness depends on |x| < 2^(ℓ-1) and on how `b` and `r'` are sampled. A boundary property test at |x| = 2^61 − 1, 2^61, and the negative counterparts would confirm the documented bound. `ringprobe.egk_fail_prob` exists (`prix/ringprobe.py:293`), which suggests the authors know a failure probability exists. Check that tests cover it.
- **L3: `_evaluate_bior_lut` rounding, `prix/protocols.py:1006-1009`.** `c0 = round(l0 >> bias)` and `d = round((l1-l0) >> bias)` are rounded independently, so `c0 + d` can differ from `round(l1 >> bias)` by 1 unit. The interpolated value at the right end of a bin is then 1 unit away from the next bin's start, a discontinuity at every knot. It is probably within budget, but a property test on bin edges would show whether it ever exceeds 1 ULP after the deferred shift (`bior_defer_shift`).
- **L4: Mutable cache, `prix/approximations/dispatch.py:423`.** `@functools.lru_cache` `_cached_fourier_coeffs` returns NumPy arrays. If any caller mutates them in place (for example scaling to fixed point with `*=`), later calls get corrupted coefficients, which would make results depend on test order. Grep the callers for in-place ops. Other `lru_cache` uses to check the same way: `prix/encoder.py:47`, `prix/fss/spline.py:683,928`, `prix/random.py:1063,1074`. Also check any cache whose key omits a `cfg` value it reads, which would go stale after `set_mode`.
- **L5: `b2a` precision only scales up, `prix/circuit.py:476-482`.** If `target_prec < self.precision`, nothing happens and the value is silently mislabelled. This is probably unreachable because binary shares have precision 0, but an `assert` or test would pin it.
- **L6: A fused-path condition repeated in several places**: `not provider.tracing and len(provider.tuple_cache) == 0` (`prix/protocols.py:868-873`, `prix/circuit.py:505-509`). The fused path and the unfused path draw different provider requests. Record/replay matches by signature (`prix/preprocessing.py:330-365`), so a program whose tuple-cache state differs between record and replay would hit `PreprocessingMismatch`, which is safe but a usability bug. Worse would be a fused/unfused choice that differs *between parties*, which would desynchronize them. Test idea: record with a warm tuple cache, then replay with a cold one.
- **L7: `_truncate` in the 2PC branch,** `prix/protocols.py:435-466`. `corr_factor` for array `y` uses `jnp.int64(1 << 62) // y_arr`, while the scalar path uses exact Python ints. Divergence for non-power-of-two `y` between the scalar and array forms is cheap to test.

### Inferences
- L1 and L2 are the leads most likely to be real numerical bugs. L4 is the one most likely to cause flaky, order-dependent failures. L6 is mainly a robustness issue.

### Gaps
- I did not read `prix/fss/wave.py`, `prix/fss/spline.py`, `prix/onehot_cmp.py`, `prix/dealer.py`, `prix/launcher.py` or `prix/communicator/*` in depth. They remain unreviewed high-risk areas: AES `pure_callback` determinism, dealer bundle ordering, shared-memory transport races and TCP framing. I only grepped launcher start-method handling (`prix/launcher.py:50-93`, auto-selects fork unless JAX or OpenMP is live).

## Q5. Which JAX-specific bug classes apply to PriX?

### Takeaway
PriX's ring code depends on int64 wraparound, arithmetic `>>` and occasional uint64 bitcasts under `jax_enable_x64`. The main risks are silent dtype promotion or weak-type changes, jit tracing of Python-int arguments, and cross-party nondeterminism in host callbacks.

### Cited Findings (local)
- There are 317 occurrences of `uint64` casts in `prix/`. `b2a` builds `1 << i` multipliers in uint64 and bitcasts them to int64 so that `1<<63` wraps correctly (`prix/circuit.py:469-472`). — grep; `prix/circuit.py`
- The EGK kernels are `@jax.jit` with `ring_bits`, `m` and `is_rank0` passed as ordinary traced arguments, not static ones; the call sites pass `int(...)`. — `prix/protocols.py:469-503,879-897`
- FSS evaluation uses `jax.pure_callback` into C AES kernels. — `prix/fss/primitives.py:394,438,489`; `prix/fss/wave.py:127`
- There are 74 `static_argnums`/`static_argnames` uses in `prix/`. — grep

### Inferences
- **Promotion:** mixing `jnp.uint64` with `int64`, or with Python ints ≥ 2^63, promotes to float64 or raises under the JAX type-promotion lattice, so wraparound would be lost silently. Add a lint or test that runs every kernel with `jax.numpy_dtype_promotion('strict')` to surface implicit promotions.
- **Shifts by traced amounts:** `jnp.int64(1) << (ring_bits - 1)` with traced `ring_bits` is fine, but shifts ≥ 64 are implementation-defined in XLA. A property test for m ∈ {0, 1, 62, 63} would catch this, as in L2 and L5.
- **Retracing and stale statics:** the 74 static-arg sites are where config-dependent constants get baked in. Each config value that a jitted kernel reads from `cfg` *inside* the function (instead of receiving it as an argument) is a stale-compilation risk after `set_mode`. To find these, grep for `cfg.` inside `@jax.jit` bodies.
- **Nondeterminism:** XLA CPU reductions on int64 are exact, so they are order-independent. But `pure_callback` threads and OpenMP (the AES library) must be deterministic across parties, and any float64 step such as table building or the Fission evaluator could differ across machines or BLAS backends. A test that runs the same computation twice and checks identical revealed outputs and identical byte counts would detect this.
- **Start method:** AGENTS.md already warns that forking with live JAX or OpenMP deadlocks. The launcher auto-detects this (`prix/launcher.py:64-93`). Add a test that imports torch and JAX in the parent, then calls `prix.run`, with a timeout.
- **PRNG reuse:** the main guard is the single-use bundle with its consumed-bundle cache (`prix/preprocessing.py:30-48`). A test could assert that two consecutive `prix.run` calls with identical config produce different shares, so that no seed is reused.

### Gaps
- I did not check whether `jax_numpy_dtype_promotion='strict'` currently passes on the codebase.

## Q6. How could PriX check LUT input ranges at run time?

### Takeaway
PriX already has a debug range probe (`PRIX_RANGE_PROBE=record|warn|raise`, `prix.ringprobe.enable_range`). It reconstructs secret inputs and checks them against each function's domain, but it is wired into only `activations.py` and `elementary.py`. The work is to extend it to every LUT, comparison, FSS and spline site, and to use it in tests.

### Cited Findings (local)
- The docs describe `PRIX_RANGE_PROBE=1` (record), `warn` and `raise`, plus `prix.ringprobe.enable_range(True, mode=...)` and `range_stats()`, for debugging and calibration only, because probing reconstructs secret inputs. — `docs/modes_and_configuration.md:150`
- `ringprobe.record_range(tag, arr_or_share, lo, hi, scale=None, inclusive_hi=False)` is called 13 times in `prix/approximations/activations.py` and 14 times in `prix/approximations/elementary.py`, and nowhere else. — `prix/ringprobe.py:589`; grep
- Truncation outcomes have probes too (`record_trunc_outcome`, `egk_fail_prob`, `trunc_first_failure`). — `prix/ringprobe.py:293-513`

### Inferences
- **Extend the call sites** to `reductions.py` (softmax and LayerNorm inner calls), `prix/fss/spline.py` (the `spline_input_bits` bound), `prix/fss/wave.py`, the `onehot_cmp` |x| < 2^(cmp_bits-1) bound, the FSS-comparison |x| < 2^(fss_bits-2) bound, and the `bior_defer_shift` headroom condition `2f + s + k < 61` (`docs/modes_and_configuration.md:118`).
- **Use the probe in tests:** run `test_mode_ranges`, the GLUE and model tests, and the real-checkpoint calibration with `PRIX_RANGE_PROBE=raise`, so any documented-range violation fails loudly. Also add negative tests asserting that out-of-range inputs *do* raise.
- **Keep it insecure-only:** the probe reveals inputs, so it should be refused unless `simulated_dealer` or a debug flag is set, consistent with the TFP opt-in rule in AGENTS.md. Check whether `enable_range` currently enforces that. I did not verify this.
- **Secure alternative (costly):** a one-bit secure range-check flag (two comparisons against lo and hi, OR'd and revealed only as an aggregate count) would give production-safe "N elements out of range" telemetry. It leaks only the count, which the threat model must accept explicitly.

### Gaps
- I did not verify whether `enable_range` refuses to run under TTP without an insecure opt-in.
- I did not check whether any existing test runs with `PRIX_RANGE_PROBE=raise`.

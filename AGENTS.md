# AGENTS.md

PriX runs Transformers under secure multi-party computation (MPC) in JAX/XLA, with one API over many published protocols (`mode=`). It is a research prototype with a companion paper, so **security claims and reported numbers matter as much as the code**. Because the software is not yet published, **do not add backward-compatibility aliases, deprecated config keys, or legacy fallback shims**—update callers and tests directly when renaming or cleaning up APIs and configuration keys.

Read before changing the matching area: `docs/security.md` (threat model, dealers, PRGs), `docs/modes_and_configuration.md` (presets, config keys, valid input ranges), `docs/provenance.md` (benchmark rules).

## Commands

```bash
source .venv/bin/activate                # Python 3.12; dev install: pip install -e ".[torch,test]"

JAX_PLATFORMS=cpu python -m pytest tests/test_<area>.py -q   # one file
make test                                                    # full test suite (each file in its own process)

SMOKE=1 bash benchmarks/run_studies.sh <stage>               # study code path on tiny inputs; results go to /tmp
```

- Always set `JAX_PLATFORMS=cpu` unless testing an accelerator. Most tests spawn party processes and compile XLA kernels, so even two small files take about a minute. `import prix` caches compiled kernels in `~/.cache/prix/jax` (`JAX_COMPILATION_CACHE_DIR` overrides, `PRIX_COMPILATION_CACHE=0` disables).
- `make test` runs `tests/run.py`, which runs every `tests/test_*.py` file in its own process in parallel (`--jobs`) and kills a file after `--timeout`.
- Pushes and PRs run the full test suite and `make_tables --check` on Python 3.12 (with `/tmp/jax_cache` cached across runs); manual `workflow_dispatch` runs can test Python 3.10–3.13.
- Style follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) through Ruff, configured in `pyproject.toml`: 80 columns, Google docstrings, one import per line. Install it with `pip install -e ".[lint]"`. `make lint` writes nothing; `make format` rewrites files. CI enforces `make lint` on Python 3.12; run `make format` before committing.

## Layout

| Path | Purpose |
|---|---|
| `prix/__init__.py` | Public API, session lifecycle (`init`, `uninit`, `serve`, `set_mode`), PRG agreement, `security_profile()` |
| `prix/runtime/` | `launcher.py` (`prix.run` / `run_multiprocess`), `io.py` (pickle-free share/weight I/O), `jit.py` (`prng_jit`, `locked_jit`, compile lock), `csrc_loader.py` (hardened AES C library build/load), `metal_loader.py` (Apple Silicon Metal/Accelerate build/load) |
| `prix/array.py`, `prix/tensor_ops.py`, `prix/protocols.py`, `prix/circuit.py` | `prix.Array`: secret-shared tensor, tensor views/reductions, arithmetic ring protocols/truncation, and `Ptype.binary` SPK/A2B/B2A circuits + GMW comparisons |
| `prix/comparisons.py` | Unified comparison dispatcher across FSS, Step, and GMW (`prix/circuit.py`) |
| `prix/step/` | $N$-party Step protocols (`kernels`, `comparisons`, `truncation` for 3-round/2-round $\Pi_{\mathsf{Cmp}}$ comparisons, Beaver-free ReLU, multi-threshold gating, and faithful deterministic ARS) |
| `prix/approximations/` | Nonlinearities (`dispatch`, `elementary`, `activations`, `reductions`, `luts`) dispatched on `cfg.functions.<fn>.method`; table construction |
| `prix/fss/` | DPF/DCF protocols (`primitives`, `comparisons`, `truncation`, `wave`, `wave_gated`, `wave_full`, `spline`, `fusefss`, `grotto`, `embedding`) |
| `prix/dealer/` | Correlated randomness (`base`, `kernels`, `fss_kernels`, `simulated`, `online_client`, `online_server`, `offline`, `staging`, `codec`, `bundle_replay`, `bundle_gen`) |
| `prix/ring.py` | 64-bit fixed-point ring matmul kernels (int8-digit exact matmul for TPU/GPU) |
| `prix/random.py`, `prix/csrc/aes_prng.c` | PRGs (AES-NI, ChaCha, SipHash); the C library is compiled on first use into `~/.cache/prix`, so `gcc` is needed for AES |
| `prix/communicator/` | Transports: `process` (shared memory), `tcp` (HMAC auth, mTLS required between hosts) on the `peer_communicator` base; `wire.py` is the pickle-free format; `lockstep.py` runs independent round generators so they share rounds |
| `prix/nn/` | Split layers (`base`, `linear`, `attention`, `norm`, `conv`, `activations`, `losses`, `moe`, `generation`, `sharded`, `from_pytorch`, `from_jax`), plus `experimental/` (`lora`, `quantized`, `flash_attention`, `rag`) |
| `prix/models/` | Private Transformer, vision, and MoE architectures (`bert`, `gpt`, `llama`, `modern_bert`, `modern`, `moe`, `inkling`) and Hugging Face weight loading (`hf`) |
| `prix/autograd/`, `prix/optim/` | Reverse-mode autograd (`engine`, `rules`) and private optimizers |
| `prix/he/` | RNS-BFV linear layers (`ntt`, `bfv`, `linear`; enabled via `mpc.he_linear`) |
| `prix/distributed/`, `prix/diagnostics/` | Micro-batch pipelining (`pipeline`), device sharding (`sharding`), profiling (`profiling`), ring-width probes (`ringprobe`), transcript/Beaver audit (`security`) |
| `prix/config/` | Preset YAML files and the config loader |
| `benchmarks/` | Study drivers, `model_registry.py`, `provenance.py`, `make_tables.py`, committed `results/` |
| `baselines/` | External comparisons (SIGMA, FuseFSS, SPU/PUMA, SHAFT); see its README |
| `examples/` | Tutorial and Colab notebooks plus multi-party TCP example |
| `paper/` | Active companion LaTeX papers for publication (`prix.tex`, `spline.tex`); `system.tex` and `comparison.tex` are unpublished drafts (do not cite as separate published papers or maintain as active targets); `paper/tables/` is generated |

## How a computation runs

1. `prix.run(fn, world_size=2, mode=...)` starts one process per party, plus a dealer at rank `world_size` (when `mpc.dealer in ("online", "offline")`), then sends each the config snapshot.
2. `prix.init` sets up the communicator, exchanges resolved PRG tags and seeds, and refuses insecure settings.
3. `Array` ops call `prix.get_dealer()` for correlated randomness, then communicate. Nonlinearities pick their protocol from `prix.cfg`.
4. Protocols run as fused XLA kernels over whole tensors, not per-element Python. Keep new work in that shape: `@jit` kernels, no Python loops over elements. Independent sub-protocols can share rounds through `prix.communicator.lockstep` (`step_lt_multi_gen`, `step_ars_batch_gen`, `_bior_lut_open_gen`): a round generator yields async handles and makes no blocking communication between yields.
5. `prix.dealer` (`bundle_replay.py` / `offline.py`) intercepts dealer calls to separate the offline and online phases, so a new dealer method must work under record/replay and under `OnlineDealerServer`.

## Configuration

- Each preset is deep-merged onto `default.yaml`, which holds every key's base value and is not a mode; names map to files in `PrixConfig._PRESET_FILES`, and no mode means `spline` (`PrixConfig.DEFAULT_MODE`), PriX's own 2-party FSS preset (spline gates, `spline_lut` tables, `sigma_ars` truncation). `step` is PriX's $N$-party non-FSS preset (Step comparisons, Step-ARS truncation, exact indexing, `bior` tables with exact tails). `sigma`, `fusefss`, `wave`, `grotto`, `curl`, `poly`, `shaft` and `crypten` hold PriX's settings for each published protocol family, with interactive truncation under the standard functionality: every preset shifts no opened value locally (outputs independent of the masks), FSS presets truncate with SIGMA's ARS and non-FSS presets with Step-ARS and exact LUT indexing, and each has a `<preset>_prob` variant with probabilistic TruncPr (`spline_prob` and `fusefss_prob` also take the coarse-index and folded-matmul local shifts that Curl's cutoff-revealing functionality permits; non-FSS `_prob` variants except `step_prob` also index LUTs with TruncPr, as upstream). Upstream baseline comparisons (`benchmark_prix_vs_crypten.py`, `curl_gmw`, `puma`) run the TruncPr variants. Presets without FSS compare with $N$-party Step comparisons (`prix/step/`, `mpc.cmp_bits: 48`): all five (`step`, `curl`, `poly`, `shaft`, `crypten`) inherit `mpc.cmp: "step_sum"` (2-round weighted chunk-sum $\Pi^{\mathsf{sum}}_{\mathsf{Cmp}}$) and set `encoder.truncation: "step_ars_sum"` (2-round $\Pi^{\mathsf{sum}}_{\mathsf{Trunc}}$), with ring-monomial 2-round `"step_2r"`, compact-key 3-round $\Pi^{(3)}_{\mathsf{Cmp}}$ (`mpc.cmp: "step_3r"`, ablated in `step_3r` and `curl_3r`), and the optional 8-round GMW circuit (`mpc.cmp: "gmw"` in `prix/circuit.py`) selectable. `puma`, `sigma_paper` and the spline ablations and controls (`table*`, `spline_prob`, `spline_narrow`, `spline_grotto`, `fusefss_matched`, `*_prob` (including `step_prob`), `step_2r`, `step_3r`, `curl_3r`, `curl_gmw`, `sigma_mid`, `sigma_big`) are variants in `benchmarks/variants_ablation.py`, and HE linear layers are the `mpc.he_linear` switch, not presets.
- A new preset needs a `_PRESET_FILES` entry, a file in `prix/config/`, and an entry in every mode list that `tests/test_numerics.py::TestPresetLists` checks. Lookup table methods include `haar` (0th-order point-sampled tables) and `bior*` (`bior_size_bits`, PyWavelets `bior2.2` / `bior(5,3)` wavelet coefficients).
- A preset holds only its mode's `encoder` settings, methods, the parameters those methods read (even when equal to the default) and `mpc` protocol settings; `tests/test_numerics.py` enforces this with a method-to-keys table, which a new method must extend. Other values come from `default.yaml`, so an override that switches `method` on a preset must also set that method's sizes.
- A new config key belongs in `docs/modes_and_configuration.md`. In a session, `set_mode` deliberately keeps `dealer` and `simulated_dealer`.

## Security invariants

Do not weaken these for convenience, including in tests or benchmarks:

- `mpc.dealer: "simulated"` (`SimulatedDealer`) gives each party the other's randomness. It needs an explicit opt-in (`mpc.simulated_dealer`, `PRIX_SIMULATED_DEALER=1`) and is for cost measurement only. Tests opt in per case; benchmarks use `provenance.use_simulated_dealer()` in the parent process.
- `mpc.dealer: "online"` (`OnlineDealerServer`) is the default. Its dealer must never see inputs or weights: static weights use masked-weight correlations.
- PRGs are cryptographic with 128-bit OS-entropy seeds (`auto`, `aes128-ni`, `chacha12`, `siphash24`; FSS trees also `chacha20`); every other PRG is rejected, including tags agreed with peers; an explicit AES request without AES-NI raises rather than falling back.
- Insecure local truncation (`encoder.truncation: "crypten"`, `encoder.truncation: "local"`, `encoder.lut_indexing: "crypten"`) is unconditionally rejected, and `encoder.lut_indexing` accepts only the interactive methods in `prix.LUT_INDEXING_METHODS`. PriX uses interactive truncation: `encoder.truncation: "prob"` (probabilistic TruncPr, secure only under Curl's cutoff-revealing functionality; Li et al. 2023 show it misses the standard one), `"sigma_ars"` / `"sigma_ars_floor"` (standard, 2 parties), or `"step_ars*"` (standard, any $N \ge 2$). Don't describe `prob` as secure without naming that functionality.
- Offline bundles are single-use. The transport stays pickle-free, multi-host TCP requires rank-bound TLS (`tls=False` is an explicit, recorded opt-in), and TLS covers the dealer too.
- Describe guarantees as semi-honest with a non-colluding dealer. `malicious_audit` and `active_security` are not malicious security.
- A protocol must keep its faithful online cost (rounds and bytes) under all four dealer modes (`online`, `offline`, `files`, `simulated`); parity has a regression test.

## Numbers and benchmarks

- **Never hand-edit generated content:** `paper/tables/*`, `docs/provenance.md`, and `<!-- generated:NAME:begin/end -->` blocks in `README.md` and `docs/`. Commit a results file, then run `make tables`.
- **Any `benchmarks/make_tables.py` run without `--check` or `--no-docs` rewrites tracked files.** `--check` writes nothing and compares against the working tree.
- `make_tables.py` refuses results lacking provenance or using an insecure PRG, and exits 2.
- No results are committed until the studies are rerun with `benchmarks/run_studies.sh`. `make_tables.py` deletes tables whose results are missing and marks docs blocks as pending; the paper's `\res{}`, `\restable` and `\resfig` render a red TBD for them, and `plot_paper.py` removes figures without results.
- Drivers record `provenance.variant_env()` inside each variant, in the party process, after overrides are applied. Timing runs abort on load above `--max-load`.
- Don't start FULL study stages without being asked: they run for hours to days, and they write into `benchmarks/results/` by default.

## Pitfalls

- **Worker functions must be module-level.** `prix.run` falls back to `spawn` once JAX or an OpenMP pool (the AES library, torch) is live in the parent, and forking there deadlocks. Don't force `fork`; `PRIX_START_METHOD` overrides it for debugging.
- **Ranges are not checked at run time.** LUT modes return silently wrong values outside their documented domains, so test on realistic ranges, including real-checkpoint activations (`prix.nn.calibrate_norm_prescale`, `prix.nn.calibrate_activation_range`). The `spline` activation gates wrap for $|x| \ge 2^{12}$.
- **Fixed-point results are approximate.** Assert within tolerances derived from `encoder.precision_bits` and the table, and expect probabilistic truncation to be off by small amounts.
- `jax_enable_x64` is switched on at `import prix`; the ring is 64-bit `DATATYPE`.
- `tests/test_security.py`, `test_numerics.py`, `test_runtime.py`, `test_benchmarks.py` and `test_he.py` pin security and validity invariants, so a failure there usually means a real invariant broke.

## Change checklist

- **No backward-compatibility shims.** PriX is unpublished: remove old names cleanly rather than keeping aliases or fallback code paths.
- Add a regression test. Exercise every affected mode with `prix.run(fn, world_size=2, mode=...)`, under the default `online` dealer and, where relevant, opted-in `simulated`.
- Update `docs/` for API or config changes. Version bumps touch both `pyproject.toml` and `prix/__init__.py` (`tests/test_regressions.py` checks they match).
- External PRs are for substantial, pre-discussed contributions; small fixes go through issues (`CONTRIBUTING.md`).

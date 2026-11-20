# Official third-party baselines on PriX's task

This directory runs the **official artifacts** of SHAFT, SPU/PUMA and SIGMA on the same task as
PriX's GLUE benchmark (`benchmarks/benchmark_glue.py`):

| | PriX GLUE runs |
|---|---|
| checkpoints | `textattack/bert-base-uncased-{SST-2,MRPC,MNLI}` (12 layers, d=768, HF cache) |
| data | `SetFit/sst2/dev.jsonl`, `SetFit/mrpc/validation.jsonl`, `SetFit/mnli/validation_matched.jsonl` |
| tokenization | checkpoint tokenizer (bert-base-uncased vocab, lower-case), `padding="max_length"`, `truncation=True` |
| seq_len | parameter; PriX GLUE uses 64, latency runs use 128 |
| examples | a shared subset file `baselines/subsets/<name>.json` (row indices into the split file) |
| MNLI | textattack's head emits classes in a different order: logits are permuted by `(1, 2, 0)` (same as PriX) |

Everything third-party (clones, venvs, Python toolchains, caches) goes to the **untracked**
`baselines/third_party/` (see `baselines/.gitignore`); raw run outputs to `baselines/runs/`;
final JSON results to `baselines/results/`.

## Layout

```
baselines/
  common/glue_task.py      task definition, subset selection, tokenization digest, result schema (stdlib+numpy)
  common/env.sh            shared shell helpers (uv download, pinned clones)
  make_subsets.py          writes baselines/subsets/*.json
  subsets/                 committed subsets (head-128, head-4 smoke, stratified-1000 MNLI, full splits)
  shaft/setup.sh           SHAFT venv (Python 3.10, torch 2.0.1+cpu, transformers 4.45.0)
  shaft/run_shaft_glue.py  SHAFT private inference driver
  spu/setup.sh             SPU venv (Python 3.11, spu 0.9.5 wheel, jax 0.4.34, flax, transformers 4.45.0)
  spu/run_puma_glue.py     SPU/PUMA driver (sim or nodectl); loads PUMA's runtime config (bench_bert/3pc.json)
                           and hack_gelu/hack_softmax from the pinned puma_benchmarks clone at run time
  sigma/setup_cpu.sh       build SIGMA C++/sytorch/LLAMA CPU harness (rootless, no CUDA)
  sigma/bench_sigma_cpu.cpp  3-process (DEALER, SERVER, CLIENT) SIGMA CPU TCP loopback harness
  sigma/run_sigma_cpu.py   SIGMA CPU primitives/sublayers/models runner (with float64 MAE)
  sigma/setup_cuda.sh      build SIGMA on a CUDA host (auto-detects nvcc/GPU_ARCH/Eigen3)
  sigma/launch_sigma.sh    run P0/P1 (each = dealer pass + online) on 1-2 GPUs (--single-gpu) or 2 hosts
  sigma/parse_sigma_logs.py  SIGMA dealer.txt/evaluator.txt -> JSON
  sigma/export_sigma_weights.py  HF checkpoint + subset embeddings -> sytorch format (+ numpy check)
  results/smoke_cpu.json   smoke-run results (schema below)
  fusefss/setup_cpu.sh     build FuseFSS CPU library, run upstream ctest, build bench_fusefss_cpu
  fusefss/bench_fusefss_cpu.cpp  dealer + 2PC TCP loopback scalar-gate CPU harness
  fusefss/run_fusefss_cpu.py     FuseFSS CPU lut16/spline gate runner (with float64 MAE)
  fusefss/setup_cuda.sh    build FuseFSS CUDA core, gate benches & paired GPU-MPC binaries
  fusefss/launch_fusefss_gpu.py  run paired FuseFSS/SIGMA GPU binaries (supports --single-gpu)
  fusefss/run_mask_leak.sh FuseFSS artifact mask leak: one party's key recovers r_in (CPU, g++; see fusefss/README.md)
  results/fusefss_mask_leak.json  its result
  fusefss/run_dcf_leaf_bug.sh  FuseFSS dcf.hpp:149 cutpoint leaf-sign corruption PoC (CPU, g++; see fusefss/README.md)
  results/fusefss_dcf_leaf_bug.json  its result
  shaft/run_fourier_leak.sh  SHAFT artifact Fourier leak: opened delta recovers x (TFP exact; see shaft/README_fourier_leak.md)
  results/shaft_fourier_leak.json  its result
```

## Shared subsets

```bash
# PriX venv (has transformers); records sha256 of the split file and of the tokenized batch (seq 64 & 128)
PYTHONPATH=$PWD python baselines/make_subsets.py --tasks sst2,mrpc,mnli --method head --n 128
PYTHONPATH=$PWD python baselines/make_subsets.py --tasks mnli --method stratified --n 1000 --seed 0
PYTHONPATH=$PWD python baselines/make_subsets.py --tasks sst2,mrpc,mnli --method random --n 256 --seed 1
```

* `head` = first N rows (what PriX's tables used so far; label-skewed, e.g. SST-2 head-128 is 73/55);
* `random` = N rows uniformly without replacement (`random.Random(seed)`), sorted;
* `stratified` = class quotas proportional to the split (largest remainder), uniform within class.
* N ≥ split size (or N = 0) always gives the full split, named `<task>_head_nfull`.

Every driver re-tokenizes with its own transformers version and **fails** if the digest differs
from the one in the subset file (`--no-token-check` to override), so all systems see identical token
ids. PriX can consume the same files: `glue_task.load_subset(name)["indices"]` (see "Requests" in the
work-package report: `benchmark_glue.py --subset-file`).

## Result schema

Drivers write PriX's `glue_cpu.json` layout,
`{"_meta", "runs": {<tag>: {"model", "meta", "seq_len", "n_samples", "subset", "variants": {<system>: res}}}}`,
where `<tag>` is `bert_base_sst2_n128_s64` for head subsets (identical to benchmark_glue tags) and
`bert_base_mnli_stratified_n1000_seed0_s64` otherwise. `res` has every benchmark_glue key
(`task_acc`, `plaintext_acc`, `acc_delta`, `agreement`, `finite_frac`, `logit_mae`, `logit_nmae`,
`logit_max_err`, `total_time_s`, `time_per_sample_s`, `rounds_per_batch`, `online_bytes_1p_batch`,
`online_mb_per_sample`, `plaintext_f1`, `task_f1`, `layer_*` = null) plus Wilson 95% CIs
(`task_acc_ci95`, `agreement_ci95`), per-example `indices`, `labels`, `mpc_logits`, `plain_logits`,
`mpc_preds`, `plain_preds`, `per_example_time_s`, and provenance (`system`, `commit`/`spu_version`,
`threat_model`, `ring`, `frac_bits`, `mode`, ...). `plain_logits` are fp32 logits of the same
checkpoint in the baseline's own framework (PyTorch for SHAFT, Flax for PUMA).

---

## Grotto (CCS'23): piece selection on the authors' code

* **Source:** the protocol repository the paper names (`github.com/DigitalLibertiesLab/grotto`) is not
  public (HTTP 404, not in Software Heritage). Its DPF library `DigitalLibertiesLab/libdpf` @
  `92f5fe193aa14455199a6ece02c0acd9e7978ab4` ships Grotto's prefix-parity evaluation
  (`include/grotto/prefix_parity.hpp`) and gadget definitions, so the selection compute, which
  dominates a Grotto gate, can run on the authors' code; the online protocol (sign correction,
  ABY2.0-style products, networking) cannot.
* **Install / run:** `bash baselines/grotto/setup.sh`, then
  `OMP_NUM_THREADS=8 baselines/third_party/grotto-build/bench_prefix_parity 4096 5`
  (one party, N elements, M = 18 / 98 / 330 / 391 cyclically shifted endpoints of a 64-bit DPF:
  PriX's GeLU pieces, Grotto Table 1's 64-bit sigmoid and inverse sqrt, PriX's inv_sqrt gate).
* **Compare with** `benchmark_fss_modes.py --modes spline,spline_grotto,grotto --primitives gelu,inv_sqrt`;
  PriX times the whole gate for both parties on one host, so give the upstream kernel half the cores.

## SHAFT (NDSS'25) — `andeskyl/SHAFT`

* **Pinned commit:** `e7536c94d256a7437f543c0a47fa2208247c91e2` (2026-10-06).
* **Install:** `bash baselines/shaft/setup.sh` (downloads `uv`, Python 3.10, creates
  `third_party/venvs/shaft` with torch 2.0.1+cpu / torchvision 0.15.2 (README pins the cu118 builds
  of the same versions), SHAFT (`pip install .`, it installs as the `crypten` package),
  transformers 4.45.0 (README pins tag v4.45.0), onnx 1.14.1, numpy<2).
* **Run:**
  ```bash
  baselines/third_party/venvs/shaft/bin/python baselines/shaft/run_shaft_glue.py \
      --subset sst2_head_n128 --seq-len 64 --mode mpc --provider TFP --threads 6
  ```
  `--mode mpc` = 2 party processes (+ a TTP dealer process with `--provider TTP`) with real
  (gloo, localhost) communication; `--mode acc` = upstream's `--acc` (single process, same
  fixed-point arithmetic, no communication). `--padding dynamic` (default, as upstream) runs each
  example at its own token length; `--padding max_length` runs at `--seq-len` (use it for latency
  at a fixed length; HF's `finfo.min` mask bias is replaced by `--mask-bias`, default −1e4).
  `--cfg key=json` overrides SHAFT config values (results are then no longer "official").
* **What the driver keeps from upstream** (`examples/text-classification/run_glue_private.py`):
  `crypten.nn.from_pytorch(HF BertForSequenceClassification)`, secret-shared `input_ids`,
  `attention_mask`, `token_type_ids` (private embedding via SHAFT's one-hot lookup), batch 1,
  SHAFT `configs/default.yaml` (ODE softmax with clipping, Fourier-series GELU/erf/tanh, NR
  reciprocal / inverse sqrt).
* **Deviations (all needed for task equality):** PriX's subset and tokenization (truncation at
  `--seq-len`; padding then stripped, which is exactly equivalent to PriX's padded + masked
  forward), textattack *uncased* checkpoints instead of `andeskyl/bert-base-cased-*`, `device=cpu`
  (upstream hard-codes `cuda`), inputs shared by rank 1 and the model by rank 0 (upstream shares
  both from rank 0; costs are identical), eager attention for the ONNX export.
* **Threat model / ring:** CrypTen 2PC semi-honest. `TFP` (upstream default, our default) lets
  rank 0 generate all correlations itself: **not secure against rank 0**, a cost model only. `TTP`
  (separate trusted dealer = PriX's 2PC + dealer) is **broken upstream for the private embedding**:
  `TTPClient.generate_one_hot_pair` reduces each party's PRSS share of `r` mod vocab locally while
  the dealer builds `one_hot((Σ r_i) mod vocab)`, so the looked-up rows are wrong (garbage logits in
  our runs; pinned by `tests/test_baselines.py`). Use TTP for cost only (it needs 4×
  the rounds of TFP: 5985 vs 1497 for a 10-token example). Ring Z_2^64, 16 fractional bits (= PriX).
* **Accuracy caveat (official artifact fails on this checkpoint):** SHAFT/CrypTen LayerNorm uses
  `inv_sqrt` = 5 Newton steps from `y0 = 2.2·exp(−x/2−0.2)+0.2−x/1024`, accurate only for
  variances in ≈[0.1, 200]. The textattack BERT-base LayerNorm inputs have variances in
  [2.4e−3, 1.5e3] (max |x| ≈ 1000 in the outlier dimension 308); the iteration diverges above
  ≈250 and the logits blow up to ~1e9 (see smoke results). PriX's own CrypTen/SHAFT emulation uses a
  range-extended LayerNorm, so it is *stronger* than the official SHAFT artifact on this task; the
  paper must not present official-SHAFT accuracy on these checkpoints as SHAFT's design accuracy
  without saying this.
* **Security caveat (confirmed in upstream):** SHAFT's Fourier-series
  evaluation opens `delta = x − t` with `t ~ U[0, period)` drawn as a *real* number and encoded in
  fixed point (`tfp_provider.py`, `ttp_provider.py`, `approximations.py::_fourier_series`), without
  any reduction modulo the period. `delta ∈ (x − P, x]`, so every opening reveals the GELU/erf input
  to within one period (P = 8 for GELU, 16 for erf). A secure variant would open `(x − t) mod P·2^f`
  with `t` uniform over `Z_{P·2^f}` (P·2^f a power of two), which hides `x mod P` perfectly and
  is all a P-periodic series needs. Under TFP rank 0 additionally knows `t` and so learns `x`
  exactly. `baselines/shaft/run_fourier_leak.sh` demonstrates it against the artifact's own
  `generate_trig_triple` / `_fourier_series` (`baselines/shaft/README_fourier_leak.md`): 5,000 of
  5,000 GELU/erf/SiLU/sigmoid/tanh arguments recovered to 0 ULP under TFP, and the 2PC
  `[delta, delta+P)` interval always contains the input. Report SHAFT's numbers as "as published";
  its security is weaker than PriX's.
* **Comparable:** accuracy/agreement/logit error on identical inputs; per-example latency and
  communication on the same CPU host (CrypTen's counters are rank 0's sends+receives).
  **Not comparable:** SHAFT's paper timings are GPU (cu118) with TFP; PriX starts from
  plaintext embeddings computed by the data owner while SHAFT does the embedding lookup privately
  (extra one-hot cost, ≈ vocab × seq_len per example); rounds under TTP include dealer requests.

## SPU / PUMA — `secretflow/spu` + `AntCPLab/puma_benchmarks`

* **Pinned:** `spu==0.9.5` wheel from PyPI (manylinux x86_64; source closest to it is tag
  `0.9.5rc2` = `2ad9980bc09e6f1f77c2569710a14b2213c24c9f`, no final 0.9.5 tag exists upstream);
  PUMA artifact `AntCPLab/puma_benchmarks@df36d1ec5b51e6ee47f8959cef629d0ad7010ea8`.
* **Install:** `bash baselines/spu/setup.sh` (Python 3.11 venv: spu 0.9.5, jax/jaxlib 0.4.34 (newest
  the wheel allows), flax 0.10.0, transformers 4.45.0, torch 2.4.1+cpu for `from_pt=True`).
  No Bazel build is needed.
* **Run:**
  ```bash
  baselines/third_party/venvs/spu/bin/python baselines/spu/run_puma_glue.py \
      --subset sst2_head_n128 --seq-len 64 --mode sim --approx puma
  ```
  `--mode sim`: three ABY3 parties as threads in one process over SPU's in-memory link (numerics
  identical to a networked run; no network cost in the timing; the program is compiled once).
  `--mode nodectl`: real 3PC through SPU's `examples/python/utils/distributed.py` with the node
  addresses of the default config (write it with `run_puma_glue.py --write-config baselines/third_party/puma_3pc.json`,
  then start the 5 nodes with
  `cd baselines/third_party/spu && ../venvs/spu/bin/python -m examples.python.utils.nodectl --config ../puma_3pc.json up`;
  needs `grpcio` in the venv; **not smoke-tested**).
* **PUMA configuration** (from `bench_bert/3pc.json` and `bench_bert.py`): ABY3, FM64,
  `fxp_exp_mode=0` (Taylor), `fxp_exp_iters=5`, default `fxp_fraction_bits` (18 for FM64),
  `enable_optimize_denominator_with_broadcast=True`; PUMA's `hack_gelu` (piecewise polynomial on
  [-4, -1.95, 3]) and `hack_softmax` (max-subtracted exp, clipped at −14). Visibility as upstream:
  `input_ids` secret, parameters secret, `attention_mask`/`token_type_ids` public.
* **Upstream defect the driver works around (switchable):** in `bench_bert.py` both hack context
  managers default to `enabled=False` and are entered without `enabled=True` (and Flax BERT binds
  `ACT2FN['gelu']` at module setup), so the script as written runs SPU's generic exact GELU, whose
  `erf` is badly wrong on BERT-base's FFN inputs (max abs error 5e3 on layer-0 inputs) and the
  logits collapse (SST-2 example 0: [−0.11, 0.26] vs plaintext [3.63, −3.33]). `--approx puma`
  (default) applies PUMA's replacements as the paper describes; `--approx spu` reproduces the script
  as written. Driver pitfall (fixed): jax caches traces per function object, so the plaintext
  reference and the SPU program must be traced from different function objects, or SPU silently
  reuses the unpatched trace. `--mask-bias` (default 0 = Flax's `finfo.min`) is optional; SPU
  handles Flax's mask correctly with PUMA's clipped softmax (verified).
* **Threat model / ring:** **3-party honest-majority** semi-honest replicated secret sharing (ABY3),
  no dealer — *not* PriX's 2PC + dealer (any 2 of 3 parties colluding learn everything; no party
  alone does). Ring Z_2^64 with 18 fractional bits (vs PriX f=16).
* **Comparable:** accuracy/agreement on identical inputs; operation-level fidelity of PUMA's
  approximations. **Not comparable:** latency in `sim` mode (no network; three parties share one
  host's cores); different trust assumption (3PC HM); private embedding lookup (secret-index gather)
  that PriX does not perform.

## SIGMA (PoPETs'24) — GPU-MPC `experiments/sigma`

* **Pinned:** `github.com/mpc-msri/GPU-MPC` now returns 404; GPU-MPC lives in
  `mpc-msri/EzPC/GPU-MPC` @ `f24bf3e022dde3493cf0ffe3ebd92dd73936b734` (2024-05-31).
* **Build (CPU, rootless):**
  `bash baselines/sigma/setup_cpu.sh` (unpacks `libeigen3-dev` locally, compiles `sytorch`/`llama` CPU static library and `bench_sigma_cpu`, leaves `baselines/third_party/ezpc/GPU-MPC` clean).
* **Run (CPU):**
  `JAX_PLATFORMS=cpu .venv/bin/python baselines/sigma/run_sigma_cpu.py --models bert_base --repeats 5`
  Runs 3 OS processes (`1=DEALER`, `2=SERVER`, `3=CLIENT`) over TCP loopback using `LlamaTransformer<u64>` (`Z_2^50` / `Z_2^37` for `bert_tiny`, `f=12`, OpenMP + AES-NI PRG).
* **Build (CUDA host only; auto-detects `nvcc`/`GPU_ARCH`):**
  `bash baselines/sigma/setup_cuda.sh [--correctness]` (or pass `CUDA_VERSION=... GPU_ARCH=...`; installs `cmake` via `uv` and unpacks `libeigen3-dev` rootlessly if absent, builds CUTLASS + sytorch, then `make sigma`). Upstream tested Ubuntu 20.04, CUDA 11.7, CMake 3.27, g++-9.
* **Run (GPU):** `bash baselines/sigma/launch_sigma.sh --party both --gpus 0,1 --seq-len 128 --reps 3`
  (or `--single-gpu` for 1-GPU Colab T4/L4/A100 — also auto-selected when only 1 GPU is visible — or `--party 0|1 --peer <ip>` on two hosts; `--netem lan|wan` applies the
  same `tc` shaping as PriX's `run_network.sh`. Each party process runs SIGMA's dealer pass
  (`SIGMAKeygen`, keys in CPU RAM, ≈20 GB key buffer for bert-base) followed by the online 2PC;
  there is no separate dealer process in the artifact. `parse_sigma_logs.py` turns
  `dealer.txt`/`evaluator.txt` into `baselines/results/sigma_latency.json` (online time = slower
  party, per-op time/comm breakdown, key size, medians over reps).
* **Weights:** the released binary runs **all-zero weights on an all-zero input** (`net->zero()`,
  `input.zero()`), so only latency/communication/key size are comparable. sytorch can load real
  weights; `export_sigma_weights.py` writes the textattack checkpoint in sytorch's load order
  (verified in numpy against HF: max relative logit error 3.5e-6 on 4 SST-2 examples at seq 128),
  plus the subset's input embeddings and the pooler/classifier head. Running SIGMA on them would
  additionally need a small `sigma.cu` change (call `net->load(weights)` instead of `net->zero()`,
  read the input instead of `input.zero()`, dump the output) **and** the semantics differ: SIGMA's
  BERT has **no attention mask** (`attnMask="none"`) and no pooler/classifier in MPC, supports only
  power-of-two sequence lengths, and SST-2 at seq 128 is 82% padding. Even in fp32 plaintext,
  dropping the mask changes SST-2 head-128 accuracy from 94.5% to 57.0% (agreement 56%; MRPC:
  88.3% → 84.4%, agreement 91%). GLUE accuracy from SIGMA's BERT is therefore not meaningful; use
  PriX's `sigma` preset for fidelity and the official artifact for latency only.
* **Threat model / ring:** 2PC semi-honest + trusted dealer (FSS keys) — same as PriX. Z_2^64
  storage with bw = 50-bit effective ring for bert-base, scale 12 fractional bits (vs PriX f=16).
* **FSS PRG (cache-timing exposure):** the DPF/DCF tree PRG is software AES-128 with lookup
  tables in shared memory (`GPU-MPC/fss/gpu_aes_shm.cu`, read from the copy vendored in
  `third_party/FuseFSS`). It is keyed with the **secret tree seed**: `applyAESPRG*` runs a fresh
  key schedule on each seed and encrypts small counters, so it is not fixed-key MMO like PriX's
  `aes128-ni`. The round T-table `t0_s[256][32]` and the S-box are copied once per warp lane
  (`[value][threadIdx.x & 31]`), so the cipher rounds do not cause seed-dependent bank conflicts.
  The key-schedule tables `t4_0S..t4_3S[256]` exist **once**, though, and are indexed by bytes of
  the seed-derived round key: the bank conflicts in key expansion depend on the secret seed. That
  is the channel of published shared-memory timing attacks on GPU AES (Jiang, Fei, Kaeli,
tables on GPU AES (Jiang, Fei, Kaeli,
  HPCA 2016 and GLSVLSI 2017; verify these citations). The attacker in that model shares the GPU
  (co-tenant, time-slicing, MIG) or times kernels remotely; it is not the MPC peer, which never
  runs the other party's kernels. The dealer is the most exposed role: it expands both parties'
  seeds. No attack on SIGMA itself has been shown here. PriX runs no table-based AES: AES-NI on
  CPU and constant-time ChaCha12 (ARX) on GPU.

## FuseFSS (ICML 2026) — `ponyyuhan/FuseFSS`

See [fusefss/README.md](fusefss/README.md) for setup, security findings, and caveats.
* **CPU (scalar gates only):**
  `bash baselines/fusefss/setup_cpu.sh` followed by
  `JAX_PLATFORMS=cpu .venv/bin/python baselines/fusefss/run_fusefss_cpu.py --variants lut16,spline`.
  Upstream gates `GpuSecureSufProgram` and the Transformer bridge behind `#ifdef SUF_HAVE_CUDA`, so CPU benchmarks evaluate FuseFSS's C++17 interval-LUT (`lut16`) and degree-2 DMPF (`spline`) gates across a dealer process and two TCP loopback parties.
* **GPU (CUDA host):**
  `bash baselines/fusefss/setup_cuda.sh` followed by
  `.venv/bin/python baselines/fusefss/launch_fusefss_gpu.py --models bert-base --seq-len 128 [--single-gpu]`.

## Unified PriX vs. SIGMA / FuseFSS comparison

```bash
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/compare_fss_baselines.py --device cpu --smoke
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/compare_fss_baselines.py --device cpu --auto-setup
.venv/bin/python benchmarks/compare_fss_baselines.py --device cuda --single-gpu --auto-setup
```

Runs PriX (`spline`, `fusefss`, `sigma`, `sigma_paper` via `benchmark_fss_modes.py --online-only`) alongside official SIGMA and FuseFSS on CPU or CUDA, normalizes directional 1-party communication (`Total Comm / 2` for GPU logs), and prints a side-by-side table with ring/scope caveats.

---

## Smoke runs on this host (CPU, 24 cores, shared with other jobs)

All numbers from `baselines/results/smoke_cpu.json` (SST-2 `sst2_head_n4`, plus 2 MNLI examples),
measured while other jobs kept the load average at 30–35 on 24 cores, so wall times are inflated
by roughly 1.5–2×. "diverged" = examples with a logit error > 10 (`diverged_frac`).

| system / mode | seq | n | agreement | diverged | logit MAE | s / example | rounds (rank 0) | online bytes (rank 0) |
|---|---|---|---|---|---|---|---|---|
| SHAFT TFP, 2PC processes, 6 thr/party | 64 (dynamic: 10/34/19/23 tok) | 4 | 4/4 | **2/4** | 3.7e8 | 130 (65–174) | 1,497 (10-tok ex.) | 2.15 GB (10-tok ex.) |
| SHAFT TTP, 2PC + dealer process | 64 (10 tok) | 1 | 0/1 | 1/1 | 1.5e9 | 120 | 5,985 | 2.31 GB |
| SHAFT TTP, fixed length | 128 | 1 | 0/1 | 0/1 | 5.8 | 809 | 5,985 | 14.4 GB |
| PUMA (SPU ABY3 sim, `--approx puma`) | 64 | 4 | 4/4 | 0/4 | 0.042 | 82 (49–123) | – | – |
| PUMA, MNLI | 64 | 2 | 2/2 | 0/2 | 0.036 | 56 | – | – |
| PUMA | 128 | 1 | 1/1 | 0/1 | 0.006 | 129 | – | – |
| PUMA `--approx spu` (upstream script as written) | 64 | 1 | 0/1 | 0/1 | 3.67 | 162 | – | – |

* SHAFT's counts match upstream's own numbers for BERT-base at 128 tokens (`examples/ttp-test`:
  TFP 1,496 rounds; TTP 5,980 rounds / 13.4 GB). Setup (ONNX export + encrypt) ≈ 14–17 s, compile
  of the SPU program ≈ 35–75 s (once per seq_len), both excluded from s/example.
* SHAFT's divergence is the LayerNorm `inv_sqrt` domain problem described above and is
  input-dependent and randomized (the same 10-token example gave [0.54, −0.44] in one TFP run and
  ~1e9 in another; plaintext [3.63, −3.33]).
* SIGMA: not runnable here (no GPU). The weight export was verified on CPU (max relative logit
  error 3.5e−6, 4/4 argmax agreement vs HF with an all-ones mask, seq 128).

## Full-run cost estimate

Full GLUE validation = 872 (SST-2) + 408 (MRPC) + 9,815 (MNLI-m) = 11,095 examples.

| system | per example (idle-host guess) | full GLUE, 1 job | practical plan |
|---|---|---|---|
| SHAFT TFP, seq ≤ 64 dynamic | ~70–100 s with 6 threads/party | ~250–300 h | 3 concurrent jobs × 8 cores: ~4 days. Accuracy is dominated by LayerNorm divergence, so a stratified-1000 MNLI + full SST-2/MRPC (2,280 ex.) ≈ 2 days of one job is enough to document it. |
| SHAFT, seq 128 latency | ~8–13 min | – | 5–10 examples for a latency table (~1–2 h). |
| PUMA sim, seq 64 | ~45–60 s (batch 1) | ~150–180 h | Use `--batch-size 8–16` (upstream evaluates the whole split as one batch) and 3 concurrent jobs: est. 1.5–2.5 days; MNLI stratified-1000 + SST-2 + MRPC ≈ 1 day. |
| PUMA sim, seq 128 latency | ~90–130 s | – | sim has no network; for a latency table use `--mode nodectl` on 3 hosts or apply netem to the 5 local nodes. |
| SIGMA, seq 128 | seconds per inference on an A100-class GPU (see SIGMA's Table 3), ≈ 20 GB key buffer per party | – | 3–5 reps per network setting on 1 host / 2 GPUs: < 1 GPU-hour including the build. |

These are extrapolations from the loaded-host smoke runs above; rerun one 16-example batch on an
idle host before booking machine time.

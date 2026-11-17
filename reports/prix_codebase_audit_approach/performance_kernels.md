# PriX performance: where time and memory go, and whether custom GPU/TPU kernels pay off

> [!NOTE]
> Scope note: this covers the PriX source at commit `74eaa4b` (branch `security`), the committed benchmark JSONs in `benchmarks/results/` (see [`docs/provenance.md`](../../docs/provenance.md) and [`fss_modes_cpu_intel_xeon.json`](../../benchmarks/results/fss_modes_cpu_intel_xeon.json)), one local CPU microbenchmark (run 2026-11-07, `JAX_PLATFORMS=cpu`), and a few external sources. Since `74eaa4b`, [`prix/__init__.py`](../../prix/__init__.py) has enabled persistent XLA compilation caching by default (`9a10038`), and `fusefss` / `fss_spline` were optimized via C AES-NI frontier VDCF & deferred shifts. Full CryptGPU/Piranha/SIGMA PDFs and Pallas/`jax.ffi` docs remain under Gaps. See [`../prix_codebase_audit_approach.md`](../prix_codebase_audit_approach.md).

Caveat on the data: AGENTS.md says committed results are mostly **pre-audit** (simulated dealer, SplitMix64, old presets). The GPU files (`fss_modes_gpu*.json`) record `fss_prg: splitmix64`, so they are pre-audit. The `*_intel_xeon.json` CPU files record `fss_prg: aes128`/`chacha`, so they look post-audit. Use the numbers to see structure, not as current headline figures.

## 1. 64-bit ring matmul on GPU/TPU: what XLA does, what PriX does, what others do

### Takeaway
Plain XLA int64 `dot` is very slow, because no backend has int64 GEMM hardware. PriX already avoids it. It uses float64 limb splitting (3x22-bit limbs, 6 GEMMs; or 4x16-bit, 10 GEMMs) on CPU and on datacenter GPUs, and int8-digit GEMMs (int8 x int8 -> int32) on TPU and consumer GPUs. These are the same tricks CrypTen and CryptGPU use, and CROSS uses a related one for TPU HE. A custom matmul kernel would add little except on consumer GPUs and TPUs, where the int8 path's GEMM count is the cost to attack.

### Cited Findings
- Local measurement (this machine, CPU, 2026-11-07). A native `jnp.matmul` on int64 takes 102 ms for 128x768x768 and 671 ms for 128x768x3072. PriX's `ring._int64_matmul` (f64 limbs) takes 3.9 ms and 14.2 ms, gives bit-identical results, and is **26-47x faster**. An fp32 GEMM of the same shape takes 0.3-0.6 ms, so the limb path costs about 13-24x one fp32 GEMM. Script: inline in this session; it uses `prix.provider.ring._int64_matmul`. — [prix/provider/ring.py](../../prix/provider/ring.py)
- PriX ring matmul design, from `prix/provider/ring.py`:
  - For K <= 512 it uses 3 limbs of 22 bits, which is 6 float64 GEMMs (CrypTen's 22-bit variant needs more). For K > 512 it uses 4x16-bit limbs, which is 10 GEMMs. Chunks are exact for K <= 2^21 because every limb product stays below 2^53.
  - On GPU the limbs are stacked to run a single `cublasDgemmStridedBatched`.
  - On TPU, and on GPUs without fast FP64, `_int64_matmul_int8` splits each operand into 8 signed int8 digits and runs int8 x int8 -> int32 GEMMs (`preferred_element_type=jnp.int32`).
  - `_gpu_has_fast_fp64()` uses a device-name allowlist (V100/A100/H100/H200/B100/B200/MI2/MI3). T4, L4, A10 and RTX cards take the int8 path.
  - Grouped int8 convolutions "were observed to be inexact on TPU", so each group runs separately.
  - All of this is in [ring.py](../../prix/provider/ring.py).
- CrypTen splits each 64-bit value into four 16-bit components (10 pairwise products), or three 22-bit components (6 products), and runs the products as floating-point GEMMs on GPU. — [CrypTen paper, arXiv 2109.00984](https://arxiv.org/pdf/2109.00984) (as described in [Spin, arXiv 2402.02320](https://arxiv.org/pdf/2402.02320))
- CryptGPU builds a 64-bit integer from four floating-point components and uses tensor cores for the float ops. Piranha implements integer kernels on CUTLASS, and its evaluation found them faster than CryptGPU's. Spin uses native int64/int128 CUDA kernels. — [Spin, arXiv 2402.02320](https://arxiv.org/pdf/2402.02320)
- On A100, Spin's 64-bit integer matmul kernel was about 2.4x faster than Piranha's CUTLASS kernel for matrices under 1000x1000, and about the same for larger ones. — [Spin, arXiv 2402.02320](https://arxiv.org/pdf/2402.02320) (via search-result summary; not verified in the full PDF)
- On TPUs, CROSS (HPCA 2026) observes that HE needs 32-bit modular arithmetic, which lands on the slow vector unit and leaves the int8 MXU idle. Its "Basis-Aligned Transformation" converts high-precision modular arithmetic into dense INT8 matmuls, with Barrett reduction built from multiply/add/shift. It reports up to 161x over many-core CPU and 5x over V100 on TPUv4. On TPU v6e it reports higher throughput per watt than WarpDrive, FIDESlib, FAB, HEAP and Cheddar. Code: github.com/EfficientPPML/CROSS and google/jaxite. — [CROSS, arXiv 2501.07047](https://arxiv.org/abs/2501.07047)
- Committed A100 vs T4 results (pre-audit, `fss_modes_gpu.json` vs `fss_modes_gpu_t4.json`, mode `default`):
  - BERT-base: 492 ms on A100 vs 841 ms on T4.
  - BERT-large: 545 ms vs 1158 ms.
  - inv_sqrt primitive: 173 ms vs 1090 ms.
  - The CPU Xeon file `fss_modes_cpu.json` has BERT-base at 4945 ms, about 10x the A100.
  - Source: [benchmarks/results/fss_modes_gpu.json](../../benchmarks/results/fss_modes_gpu.json), [fss_modes_gpu_t4.json](../../benchmarks/results/fss_modes_gpu_t4.json)

### Inferences
- The int64 matmul problem is already solved at the algorithm level. With the f64 path at roughly 6-10 GEMM equivalents per ring matmul (vs about 4 for an ideal 32-bit two-limb scheme), the remaining headroom is about 1.5-2.5x on matmul time alone.
- The int8 path on TPU is costlier. 8 digits per operand gives up to 36 digit-pair products for the lower triangle mod 2^64, versus 6-10 f64 GEMMs. Two cheaper options:
  - A Karatsuba-style or CROSS-style digit regrouping.
  - Using bf16/fp32 MXU passes with 8-bit digits accumulated in fp32, which is exact while K * 2^16 < 2^24, i.e. K <= 256 per chunk.
  - Both are expressible in plain JAX; neither needs a Pallas kernel.
- PriX should measure whether the T4 slowdown comes from matmul or from FSS. On the T4, inv_sqrt (FSS-heavy, no matmul) is 6.3x slower than on the A100, while BERT is only 1.7x slower. That points at FSS/elementwise int64 work on consumer GPUs, not matmul, as the gap.
- A custom CUTLASS int matmul via `jax.ffi` would be the Piranha/Spin approach. Spin's data says the advantage over a CUTLASS baseline shrinks to about 1x at large sizes, so expected gains over cuBLAS DGEMM-strided-batched on datacenter GPUs are small. That makes it a poor first investment.

### Gaps
- I did not run on GPU or TPU, so the split between limb matmul time and the rest of a BERT layer on accelerators is unmeasured. Committed GPU results have no per-op breakdown.
- I could not retrieve CryptGPU's or Piranha's own reported matmul speedups; the Piranha figure above is relative, via Spin.
- I did not verify how XLA:GPU lowers int64 `dot`. My CPU number shows it is about 26-47x slower than limbs on CPU; GPU behaviour was not measured.

## 2. Custom AES/DPF kernels: worth it? AES vs ChaCha on TPU

### Takeaway
PriX's DPF/DCF evaluation is already a level-by-level, whole-tensor, vectorized computation. On CPU it calls an AES-NI C library through `jax.pure_callback`. On GPU/TPU it uses ChaCha implemented in JAX (`fori_loop`/`scan` over tree levels). Committed CPU results show **no measurable end-to-end difference between AES-128 and ChaCha8/12** (BERT-base 3.45-3.61 s), so the PRG is not the bottleneck at current sizes. A custom AES kernel is not justified. ChaCha is the right PRG for TPU and GPU, since it is pure 32-bit add/rotate/xor and maps to vector units with no tables.

### Cited Findings
- PRG selection: `fss_prg: auto` resolves to `aes128-ni` on the CPU backend when AES-NI is available, and otherwise to `chacha<fss_prg_rounds>` (default 12). An explicit AES request without AES-NI raises. All AES FSS primitives are `jax.pure_callback`s into `prix/csrc/aes_prng.c` (`_aes128_dpf_eval_lt_jax`, `_aes128_dcf_eval_arith_jax`, `_aes128_vdcf_eval_jax`, `_aes128_spline_eval_jax`, `_aes128_grotto_parities_jax`, and others). They run on the host, so they cannot run on GPU/TPU without a device-to-host copy. — [prix/fss/primitives.py](../../prix/fss/primitives.py) lines 95-215, 363-925
- ChaCha in JAX: `_chacha_core` unrolls `rounds//2` double rounds in Python at trace time, and `_rotl32` does the rotations. Tree traversal uses `jax.lax.scan`/`fori_loop` over levels. Locations:
  - [comparisons.py](../../prix/fss/comparisons.py) lines 99, 135, 205, 226
  - [spline.py](../../prix/fss/spline.py) lines 152, 232, 534
  - [truncation.py](../../prix/fss/truncation.py) lines 89, 145
  - A comment at primitives.py:304 notes an optimization barrier inside `fori_loop` bodies is "~4x slower than letting XLA" fuse.
- The Wave/Grotto parity path (`prix/fss/wave.py` line 66) is an **unrolled Python `for lvl in range(J)` loop** with `barrier=True`. It is small (J=5), but it adds to trace and compile time on accelerators.
- Committed PRG ablation (`fss_prg_*_cpu_intel_xeon.json`, mode `default`):

  | PRG | gelu | sigmoid | inv_sqrt | BERT-base |
  |---|---|---|---|---|
  | AES-128 (AES-NI) | 29.8 ms | 44.0 ms | 215.6 ms | 3550 ms |
  | ChaCha8 | 35.9 ms | 42.3 ms | 209.5 ms | 3455 ms |
  | ChaCha12 | 29.5 ms | 36.7 ms | 209.1 ms | 3608 ms |
  | ChaCha20 | 36.0 ms | 90.7 ms | 206.5 ms | 4193 ms |

  Differences are within noise, except that ChaCha20 is about 18% slower on BERT. — [`fss_prg_aes128_cpu_intel_xeon.json`](../../benchmarks/results/fss_prg_aes128_cpu_intel_xeon.json), [`fss_prg_chacha8_cpu_intel_xeon.json`](../../benchmarks/results/fss_prg_chacha8_cpu_intel_xeon.json), [`fss_prg_chacha12_cpu_intel_xeon.json`](../../benchmarks/results/fss_prg_chacha12_cpu_intel_xeon.json), [`fss_prg_chacha20_cpu_intel_xeon.json`](../../benchmarks/results/fss_prg_chacha20_cpu_intel_xeon.json)
- Facebook GPU-DPF (ASPLOS '24) implements the BGI Eurocrypt'14 DPF on GPU with AES-128, Salsa20 and ChaCha20 PRFs. V100 throughput in DPFs/sec, 16x32-bit values per entry:

  | Table entries | AES-128 | Salsa20 | ChaCha20 |
  |---|---|---|---|
  | 16,384 | 52,536 | 145,646 | 139,590 |
  | 65,536 | 15,392 | 54,892 | 56,120 |
  | 262,144 | 3,967 | 16,650 | 16,086 |
  | 1M | 923 | 3,894 | 4,054 |

  **ChaCha/Salsa are about 2.7-4.4x faster than AES on GPU.** The repo says GPU DPF eval is more than an order of magnitude faster than multi-core CPU, and the repo is archived. — [GPU-DPF GitHub](https://www.github.com/facebookresearch/GPU-DPF); [arXiv 2301.10904](https://arxiv.org/pdf/2301.10904)
- The GPU-DPF paper describes DPF evaluation as compute-bound because of its cryptographic instruction mix. It reports more than 20x over optimized CPU PIR from GPU alone, and up to 100k queries/s on one V100 (more than 100x) with co-design. — [arXiv 2301.10904](https://arxiv.org/pdf/2301.10904)
- Orca (S&P 2024) reports GPU FSS protocols about an order of magnitude faster than CPU FSS. Once compute was optimized, **reading large FSS keys from SSD became the bottleneck**, and it reduced key storage by up to 5x. It reports 26x over Piranha on CIFAR-10 training with 98x less communication. — [Orca, Microsoft Research](https://www.microsoft.com/en-us/research/?p=951414); [Orca PDF](https://www.csa.iisc.ac.in/~arkapravab/papers/SP2024_Orca.pdf)
- SIGMA (PoPETs 2024) reports GPU-accelerated FSS protocols for Softmax/GeLU/SiLU, 11-19x lower latency than the prior preprocessing+GPU state of the art, GPT-2 in 1.6 s and LLaMA2-13B in 44 s. — [ePrint 2023/1269](https://eprint.iacr.org/2023/1269)
- FSS key material in PriX is large. The committed GPU default-mode gelu uses 792 key bytes per element (1320 at L=128) against 72 online bytes per element. — [fss_modes_gpu.json](../../benchmarks/results/fss_modes_gpu.json)

### Inferences
- On TPU, AES would have to be bitsliced (TPUs have no AES instructions and no fast byte-gather S-box lookups), so it would be far slower than ChaCha. Keep `auto` -> ChaCha on TPU and GPU. GPU-DPF's own numbers support this on GPU as well.
- A Pallas/Triton DPF kernel could still help on accelerators. The XLA ChaCha path materializes per-level 64-bit seed tensors in HBM, while a fused kernel keeps the seed tree in registers/SMEM/VMEM across all levels (this is GPU-DPF's design point). Expected gain: by analogy to GPU-DPF's "order of magnitude over CPU", perhaps 2-5x on the DPF portion over XLA-fused ChaCha. That figure is speculative; PriX must profile first. It only pays if DPF eval dominates accelerator time, which the inv_sqrt-on-T4 outlier (1090 ms) suggests is plausible for FSS-heavy modes.
- Orca's lesson matters for PriX too. Once the PRG is fast, key bytes (about 0.8-1.3 KB/element) set the memory and bandwidth cost, which matches prior benchmark observations that fusefss OOMs at L=128 on 15 GB. Reducing key size, or streaming keys in chunks, likely beats a faster PRG.
- On CPU the AES path is a host `pure_callback`. It blocks XLA fusion and adds a host round-trip per call. The table above shows ChaCha-in-XLA is just as fast, so the callback path could be simplified without loss.

### Gaps
- No per-op profile of DPF eval vs the rest on GPU/TPU exists in committed results.
- I found no published TPU DPF/FSS implementation, nor TPU ChaCha throughput figures.
- I did not read SIGMA's GPU AES implementation details, whether table-based or bitsliced.

## 3. Gains available without custom kernels (compile, memory, overlap, rounds)

### Takeaway
The likely larger wins are compile time (persistent cache, fewer retraces, `scan` instead of unrolled loops), peak memory (chunking FSS key tensors and intermediates, buffer donation), and overlapping communication with compute. At `74eaa4b`, PriX used no `donate_argnums`, no `jax.checkpoint`, and no persistent compilation cache in library code (default compilation caching has since landed in `9a10038`).

### Cited Findings
- A grep of `prix/` at `74eaa4b` for `donate`, `remat`, `checkpoint(` and `compilation_cache` found only one hit: a `"remat"` name in `prix/nn/from_jax.py:648`, which is a converter mapping, not a use. (Subsequently, `prix/__init__.py` enabled persistent XLA compilation caching by default in `9a10038`.) Previously, AGENTS.md told users to set `JAX_COMPILATION_CACHE_DIR` manually. — PriX source grep; [AGENTS.md](../../AGENTS.md)
- `_fss_jit` builds a separate `jax.jit` per resolved `(fss_prg, prng)` tag. With `eager_aes=True` and concrete arguments it runs eagerly, so AES callbacks stay outside traced graphs. — [primitives.py](../../prix/fss/primitives.py) lines 174-215
- Prior project notes record that FSS compile takes minutes on GPU (the persistent cache fixes reruns), and fusefss sublayers/models at L=128 OOM on a 15 GB machine.
- CPU end-to-end numbers (`fss_modes_cpu.json`, default mode):
  - Sublayers: gelu_128x3072 1940 ms, softmax_12x128x128 1206 ms, layernorm_128x768 109 ms.
  - Models: BERT-base 4945 ms, bert_base_16 1614 ms.
  - So nonlinearities, not matmuls, dominate CPU time. Given the local measurement above (about 14 ms per 128x768x3072 ring matmul), the matmuls in one BERT-base layer total well under 100 ms.
  - Source: [fss_modes_cpu.json](../../benchmarks/results/fss_modes_cpu.json)
- Existing profiling: `prix/profiling.py` offers `profile(sync=True)` and `offline_online(step)`. It wraps provider calls with an interceptor and syncs device results at phase boundaries, giving per-provider-call wall times, rounds and bytes. It has no JAX-profiler/perfetto integration. — [prix/profiling.py](../../prix/profiling.py)
- `prix/pipeline.py` already implements micro-batch pipelining, a form of comm/compute overlap. — [AGENTS.md layout table](../../AGENTS.md)

### Inferences (each needs measurement)
- **Compile time:** Compile time is minutes on GPU. Three fixes:
  - (a) Enable the persistent cache by default, e.g. set `jax_compilation_cache_dir` in `prix.init` when unset. This is near-zero cost and turns every rerun after the first into a cache hit.
  - (b) Replace the unrolled Python level loops (`wave.py:66`, and the Python-unrolled ChaCha rounds if compile is the issue) with `lax.scan`/`fori_loop`. Unrolling multiplies HLO size by J or rounds.
  - (c) Bucket shapes (pad sequence lengths to a few sizes) so that generation and variable-length inputs don't retrace per length.
- **Memory:** FSS eval holds about 0.8-1.3 KB of key per element plus per-level seed tensors. Chunking the element axis inside large ops (a `lax.map` over chunks, or the existing K-chunking idea applied to elementwise FSS) bounds peak memory at the cost of a few extra kernel launches, with no added rounds. This targets the L=128 OOM directly. Donating input buffers in large jitted protocol steps saves one copy of the largest tensor.
- **Overlap:** Rounds are fixed by the protocol. A transformer layer has independent work, though (e.g. the Q/K/V matmuls, and FSS on one head while another head is in communication). Issuing async sends (`reveal_packed_bits(..., async_op=True)` exists) and running independent branches in parallel can hide latency in LAN/WAN settings. That is a scheduling change, not a kernel.

### Gaps
- I did not measure compile time per primitive or count retraces. That needs `jax.log_compiles` or `jax.monitoring` on a small run.
- I did not measure peak memory per op (`jax.profiler.device_memory_profile`).

## 4. Pallas, Mosaic GPU, `jax.ffi` status (2026) and the profiling-first decision rule

### Takeaway
Pallas lowers to Mosaic GPU on GPUs and to Mosaic on TPUs. Mosaic GPU APIs are documented as highly unstable and change weekly. JAX 0.11.0 (July 2026) added Ampere MMA and `cp.async`. I could not confirm integer-dtype coverage (uint32/uint64) for Pallas TPU, or the current `jax.ffi` guide details. A kernel should be written only after profiling shows a single fused op dominates and XLA's version is far below its roofline.

### Cited Findings
- On GPUs, Pallas lowers to Mosaic GPU; on TPUs, Pallas lowers to Mosaic. — [Pallas quickstart](https://docs.jax.dev/en/latest/pallas/quickstart.html)
- The Mosaic GPU module docs warn that its APIs are highly unstable and may change weekly. — [jax.experimental.pallas.mosaic_gpu](https://docs.jax.dev/en/latest/jax.experimental.pallas.mosaic_gpu.html)
- JAX 0.11.0 (2026-07-16) adds Ampere MMA support (`pallas.mosaic_gpu.mma`) and `cp.async`. The 0.9.2 notes add Mosaic GPU atomics. Neither entry mentions integer types. — [Pallas CHANGELOG](https://docs.jax.dev/en/latest/_sources/pallas/CHANGELOG.md)
- The A100 benchmark metadata shows PriX ran on jax 0.11.1. — [gpu_nvidia_a100-sxm4-40gb.json](../../benchmarks/results/gpu_nvidia_a100-sxm4-40gb.json)
- The CROSS kernels for TPU are written in JAX (google/jaxite), which shows that int8-MXU tricks for modular arithmetic can be expressed at the JAX level. — [CROSS](https://arxiv.org/abs/2501.07047)

### Inferences: recommended methodology and decision rule
1. **Profile first.** Run one BERT-base layer at L=128 on the target accelerator with:
   - `jax.profiler.trace(...)`, viewed in Perfetto or TensorBoard.
   - `XLA_FLAGS=--xla_dump_to=... --xla_dump_hlo_as_text` to check fusion and int64 emulation.
   - `jax.log_compiles=True` for retraces.
   - `prix.profiling.profile()` for per-protocol wall time, rounds and bytes.
   Split time into compile, matmul, FSS PRG, other elementwise, communication wait, and host callbacks.
2. **Fix the free wins first:** persistent cache, shape bucketing, scan-ify unrolled loops, chunking for peak memory, async comm overlap.
3. **Decision rule for a custom kernel.** Write one only if all four hold:
   - (a) one op (likely DPF/DCF tree eval with ChaCha on GPU, or int8-digit matmul on TPU) is at least about 30% of steady-state online+offline time after step 2;
   - (b) XLA's version reaches under about 30% of the hardware's integer-op or HBM roofline;
   - (c) a fused kernel can plausibly remove HBM traffic, e.g. keeping DPF seed levels on chip;
   - (d) the kernel can be validated bit-exactly against the existing JAX path under TTP and TFP, with identical rounds and bytes (AGENTS.md invariant).
   Otherwise stay in XLA.
4. **Kernel route if justified.**
   - GPU: Triton-backed Pallas or `jax.ffi` CUDA for DPF eval, following the GPU-DPF design with ChaCha, not AES.
   - TPU: Pallas-Mosaic for DPF only after confirming 32-bit integer vector ops are supported.
   - Matmul: improve the digit decomposition in pure JAX before any kernel.
   - Rough expected gains: about 1.5-2.5x on matmul (fewer GEMMs) and maybe 2-5x on the DPF portion (speculative). Each kernel costs weeks of engineering plus a maintenance burden from unstable Mosaic APIs.

### Gaps
- Pallas TPU support for uint32/uint64 elementwise ops and shifts: not confirmed.
- `jax.ffi` current API: not fetched. It is known to exist as the successor to custom-call, but not verified here.
- No PriX accelerator profile exists, so every kernel gain estimate is speculative until step 1 is run.

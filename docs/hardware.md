# Supported Hardware

PriX runs bit-exact $\mathbb{Z}_{2^{64}}$ secure multi-party computation across **CPU**, **NVIDIA GPU (CUDA)**, **AMD GPU (ROCm)**, **Google TPU**, and **Apple Silicon (Metal & Accelerate)**. Because every backend computes identical mod-$2^{64}$ ring arithmetic and interoperable PRNG streams, parties on different hardware backends can participate in the same MPC session (for example, `device=["tpu:0", "cpu"]` or `device=["metal", "cpu"]`).

| Platform | `device=` | Ring matmul (`PRIX_MATMUL_IMPL=auto`) | Default PRG (`"auto"`) | Multi-party placement |
|---|---|---|---|---|
| **CPU** (x86-64 / ARM64) | `"cpu"` | AVX-512DQ / AVX2 (x86-64) or ARM64 NEON C/OpenMP/pthreads `uint64` SIMD (`prix_cpu_int64_matmul`) | `aes128-ni` (hardware AES / ARMv8 Crypto, else `chacha12`) | Shared host CPU; optional disjoint core sets via `pin_cores=True` |
| **NVIDIA GPU (CUDA)** | `"cuda"` / `"cuda:<id>"` | Float64 limbs (V100/A100/H100/H200/B100/B200/GH200, T4) or int8 TensorCore GEMMs (Ampere+ throttled-FP64, e.g. L4/L40/A10/RTX) | `chacha12` | Pins 1 GPU per party via `CUDA_VISIBLE_DEVICES` when enough GPUs exist; shares a single GPU otherwise |
| **AMD GPU (ROCm)** | `"rocm"` / `"rocm:<id>"` | Float64 limbs (unthrottled on Instinct MI50/MI60/MI100/MI200/MI300/MI350; override with `PRIX_MATMUL_IMPL=int8` on RDNA 3/4) | `chacha12` | Pins 1 GPU per party via `ROCR_VISIBLE_DEVICES` when enough GPUs exist; shares a single GPU otherwise |
| **Google TPU** | `"tpu"` / `"tpu:<chip>"` | Balanced int8-digit MXU GEMMs (`_int64_matmul_int8`) | `chacha12` | Auto-pins party *r* → chip *r* via `TPU_VISIBLE_CHIPS`; overflow parties run on CPU |
| **Apple Silicon** (macOS ARM64) | `"metal"` (or `"mps"`) | 32×32 tiled `uint64` MSL GEMM on Metal GPU ($M > 1$), ARM64 NEON SIMD (`M == 1` / small), optional `mps_f32` or Accelerate AMX (`accelerate`) | `aes128-ni` (8-way fused ARMv8 Crypto) or ChaCha12 NEON/Metal | Keeps 64-bit JAX on CPU; offloads large ring matmul/conv/FSS via XLA FFI & unified memory (`spawn`) |

---

## CPU (x86-64 & ARM64)

CPU works out of the box with `pip install prix-jax` (or `pip install -e .` from source) and requires no extra JAX plugin.

- **Ring kernels:** On x86-64 CPUs with AVX-512DQ (`vpmullq`) or AVX2 (`vpmuludq`) and on ARM64 CPUs with NEON (`vmlal_u32`), exact mod-$2^{64}$ matrix multiplications automatically dispatch via runtime detection to a tiled `uint64` SIMD kernel in `prix/csrc/aes_prng.c` (`prix_cpu_int64_matmul`); when forced via `PRIX_MATMUL_IMPL=f64`, PriX uses signed balanced 22-bit float64 limbs (`_int64_matmul_exact`: 6 GEMMs per $K \le 2048$ chunk). Convolutions use native int64 XLA kernels.
- **Cryptographic PRGs & FSS:** `prix/csrc/aes_prng.c` compiles on first use into `~/.cache/prix` (requires `gcc` or `clang`, otherwise falls back to ChaCha12). It uses x86-64 AES-NI / AVX-512 VAES (parallelized with OpenMP on Linux/x86) and 8-way fused ARMv8 Crypto AES + NEON ChaCha12 (parallelized with ephemeral `pthreads` on macOS Apple Silicon and OpenMP on Linux ARM64). Tune thread count with `PRIX_AES_THREADS` (default `min(8, cores)`).
- **Core pinning & cache:** Pass `pin_cores=True` to `prix.run` (or set `PRIX_PIN_CORES=1`) to give each local process a disjoint CPU set and sized thread pools. Compiled XLA kernels are cached in `~/.cache/prix/jax` (`JAX_COMPILATION_CACHE_DIR` overrides; `PRIX_COMPILATION_CACHE=0` disables).

---

## NVIDIA GPU (CUDA)

Install JAX with CUDA support:

```bash
pip install -U "jax[cuda12]"
```

Try it in Colab: [06 Protocols on GPU](../examples/06_colab_protocols_gpu.ipynb) · [07 PriX vs. CrypTen on GPU](../examples/07_colab_prix_vs_crypten_gpu.ipynb).

- **Ring kernels:** `PRIX_MATMUL_IMPL=auto` selects at trace time:
  - **Float64 limbs (`f64`)** on datacenter GPUs with unthrottled FP64 (V100, A100, A800, H100, H800, H200, GH200, B100, B200) and pre-Ampere GPUs such as Tesla T4 (where XLA's cuBLASLt int8 GEMM does not compile);
  - **Balanced int8 TensorCore GEMMs (`int8`)** on Ampere+ GPUs with throttled FP64 (e.g., L4, L40, A10, RTX).
- **Fused correlated randomness & PRGs:** Correlated randomness and Beaver preprocessing run as fused on-device XLA kernels by default (`PRIX_FUSED_KERNELS=0` forces the host NumPy path). `"auto"` PRGs resolve to `chacha12` on GPU.
- **Per-party placement & multi-GPU sharding:** `device="cuda"` pins party *r* to GPU *r* via `CUDA_VISIBLE_DEVICES` when at least `world_size` GPUs are visible (`PRIX_CUDA_DEVICES` overrides detection); on a single-GPU host all local parties share the GPU (PriX sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` at import time to prevent OOM). For intra-party sharding across multiple GPUs per party, see [Multi-device & GCP](gcp_multidevice.md).

---

## AMD GPU (ROCm)

Install JAX with AMD ROCm support on Linux (matching your installed ROCm runtime; see [ROCm JAX](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/jax-install.html)):

```bash
pip install -U "jax[rocm]"
```

- **Ring kernels:** `PRIX_MATMUL_IMPL=auto` selects **float64 limbs (`f64`)** on AMD GPUs—optimal on datacenter Instinct GPUs with unthrottled FP64 (MI50/MI60, MI100/`gfx908`, MI210/MI250/`gfx90a`, MI300/MI325/`gfx942`, MI350/`gfx950`), and safe on consumer RDNA GPUs. On RDNA 3/4 GPUs (`gfx11*`/`gfx12*`) with throttled FP64, you can opt in to balanced int8 GEMMs via `PRIX_MATMUL_IMPL=int8`.
- **Fused correlated randomness & PRGs:** Correlated randomness and Beaver preprocessing run as fused on-device XLA kernels by default (`PRIX_FUSED_KERNELS=0` forces the host NumPy path). `"auto"` PRGs resolve to `chacha12` on GPU.
- **Allocator & per-party placement:** PriX avoids the CUDA-only `cuda_async` allocator on ROCm hosts (defaulting to `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_ALLOCATOR=default`; set `XLA_PYTHON_CLIENT_ALLOCATOR=platform` if multiple local parties sharing a single small-VRAM GPU hit OOM). `device="rocm"` pins party *r* to GPU *r* via `ROCR_VISIBLE_DEVICES` (clearing `HIP_VISIBLE_DEVICES` to prevent double-indexing) when at least `world_size` GPUs are visible from KFD topology (`/sys/class/kfd/kfd/topology/nodes`), `ROCR_VISIBLE_DEVICES`, or `PRIX_ROCM_DEVICES`; on a single-GPU host all local parties share the GPU. Intra-party multi-GPU sharding works via `prix.distributed.sharding`.
- **Note:** AMD ROCm support uses pure XLA/JAX kernels and has not yet been benchmarked in CI.

---

## Google TPU

PriX runs on Cloud TPUs (and Colab TPU runtimes) with bit-exact $\mathbb{Z}_{2^{64}}$ arithmetic. Try it: [`examples/08_colab_tpu.ipynb`](../examples/08_colab_tpu.ipynb).

### Ring kernels

TPUs have no float64 hardware and no native int64 matrix units, so the float64-limb matmul used on CPU/datacenter GPU (`_int64_matmul_exact`) cannot be used. On TPU, ring matmuls and convolutions use **int8 digit GEMMs** on the MXU (`_int64_matmul_int8`, `_ring_conv`):

- each int64 operand is split into 8 balanced radix-256 digits in $[-128, 127]$ ($x \equiv \sum_i d_i 256^i \bmod 2^{64}$);
- only digit products with $i + j < 8$ survive mod $2^{64}$ (36 of 64);
- diagonal $s = i + j$ is **one** int8 × int8 → int32 GEMM over the K-concatenation of its $s + 1$ digit pairs (8 GEMMs per matmul, 8 convs per convolution; grouped convolutions run as one ungrouped convolution per group, since int8 grouped convolutions were inexact on a Colab TPU);
- the contraction is chunked at $K \le 2^{13}$ so int32 accumulators never overflow (the exact bound, attained when every digit is $-128$, is $8 \cdot K \cdot 2^{14} \le 2^{31} - 1$).

Check a TPU with `python benchmarks/tpu_check.py` (exactness vs. a host reference, plus timings).

### TPU chip placement

`libtpu` lets only one process own a TPU chip. `prix.run` / `@prix.mpc.run_multiprocess` therefore pin each local party to its own chip via `TPU_VISIBLE_CHIPS` (the TPU analogue of `CUDA_VISIBLE_DEVICES`). Chips are detected from `/dev/accel*` / `/dev/vfio/*` without initializing JAX; override with `PRIX_TPU_CHIPS=<n>`. Setting `JAX_PLATFORMS=cpu` disables automatic TPU placement.

> [!IMPORTANT]
> Launch parties **before** running any JAX computation on the TPU in the parent process: a parent that holds the TPU prevents the parties from claiming chips (PriX raises an error explaining this).

Single-chip runtimes (v5e-1, v6e-1) host one TPU party; the other runs on the host CPU (expect the TPU party to spend most of its time waiting for the CPU party). For an all-TPU deployment, run one party per TPU VM over TCP (see [Transports](transports.md)) or shard multiple TPU chips per party (see [Multi-device & GCP](gcp_multidevice.md)); a party that owns a whole VM uses its TPU automatically.

### TPU notes & limitations

- Correlated randomness and Beaver preprocessing run as fused on-device kernels on TPU (as on NVIDIA/AMD GPU; `PRIX_FUSED_KERNELS=0` forces the host NumPy path). Both paths draw identical PRNG streams, so TPU and CPU parties interoperate (`tests/test_fused.py`). Their 64-bit PRNG arithmetic is emulated on 32-bit TPU lanes.
- `mpc.prng` / `mpc.fss_prg: "auto"` resolve to `chacha12` on TPU. An explicit `aes128-ni` setting on a TPU party runs the C kernels through host callbacks.
- Grouped convolutions are unrolled per group, so very large group counts (e.g., depthwise convolutions over hundreds of channels) compile slowly.

---

## Apple Silicon (Metal & Accelerate)

On macOS ARM64 (Apple Silicon), PriX keeps JAX on CPU (`jax_enable_x64=True`) so every share, ring operation, and fixed-point decode retains full 64-bit semantics (Apple Silicon GPUs lack FP64 hardware, the official `jax-metal` PJRT plugin is stalled at JAX 0.4.x, and the Apple Neural Engine does not expose exact 64-bit integer accumulators or bitwise PRG ops). Heavy compute kernels are compiled on demand into `~/.cache/prix` with Apple Clang (`prix/csrc/metal_backend.mm`, `prix/csrc/metal_kernels.metal`) with **no extra Python dependencies**:

- **CPU + AMX (macOS ARM64):** `prix/csrc/aes_prng.c` automatically parallelizes 8-way fused ARMv8 Crypto hardware AES, NEON ChaCha12, NEON `uint64` matmul, and NEON non-FSS `lut_dot` across P-cores via ephemeral `pthreads`, and Apple Accelerate (persistent GCD-parallel balanced 22-bit `cblas_dgemm` on AMX, 6 GEMMs per $K \le 2048$ chunk via XLA FFI) is available via `PRIX_MATMUL_IMPL=accelerate`.
- **Metal GPU (`device="metal"` or `PRIX_DEVICE=metal`; `"mps"` is accepted as an alias):** Offloads large bit-exact mod-$2^{64}$ ring matmuls ($M > 1$ and ops $\ge 2^{18}$ via zero-copy unified-memory `newBufferWithBytesNoCopy` and XLA CPU FFI; decode $M = 1$ and smaller matmuls stay on NEON CPU SIMD `prix_cpu_int64_matmul`) and convolutions (32×32 4×4-register-blocked native tiled `uint64` MSL GEMM by default, with 36-pair batched balanced-int8 FP32 `MPSMatrixMultiplication` exact for $K \le 512$ chunks selectable via `PRIX_METAL_MATMUL_IMPL=mps_f32`), plus ChaCha12 stream PRNG (Metal GPU above threshold, zero-copy NEON XLA FFI below) and ChaCha12/20 FSS tree generation and evaluation (DPF, DCF, vDCF, fused spline gates, Grotto segment/window parities, one-hot DPF) when ChaCha is active. Under `device="metal"`, `"auto"` PRGs leverage Apple Silicon's unified memory and resolve to hardware ARMv8 Crypto `"aes128-ni"` when available (pairing Metal GPU matmuls with hardware AES FSS, and automatically negotiating Metal `"chacha12"` with CUDA/ROCm/TPU peers), parties launch with `"spawn"` for ObjC/Metal fork safety, and Metal parties interoperate bit-for-bit with CPU/CUDA/ROCm/TPU parties (e.g., `device=["metal", "cpu"]`).

| Environment Variable | Options / Default | Description |
|---|---|---|
| `PRIX_DEVICE` | `"metal"` \| unset | Default session device when `device=None` (e.g., `PRIX_DEVICE=metal`). |
| `PRIX_MATMUL_IMPL` | `"auto"` \| `"simd"` \| `"avx512"` \| `"avx2"` \| `"f64"` \| `"int8"` \| `"metal"` \| `"accelerate"` | Overrides ring matmul implementation in `prix/ring.py`. |
| `PRIX_METAL_MATMUL_IMPL` | `"auto"` \| `"msl_u64"` \| `"mps_f32"` | Selects Metal ring matmul kernel (`auto` uses native tiled `msl_u64`). |
| `PRIX_METAL_MIN_ELEMS` | `4096` (int) | Minimum element count for Metal PRNG/FSS dispatch (`0` forces Metal on all sizes). |
| `PRIX_METAL_MIN_OPS` | `262144` (int) | Minimum $B\cdot M\cdot K\cdot N$ ops for Metal matmul/conv dispatch (`0` forces Metal on all sizes). |
| `PRIX_HELPER_METAL` | `0` (default) \| `1` | Allows the dealer helper process to also use Metal GPU (defaults to CPU). |

---

## Device placement, mixed backends & profiling

Pass `device=` to `prix.run` or `@prix.mpc.run_multiprocess` to place local parties:

| `device=` | Placement |
|---|---|
| `None` (default) | On a TPU host: party *r* → chip *r*, overflow parties → CPU; elsewhere uses `PRIX_DEVICE` if set (e.g. `"metal"`), else default JAX backend |
| `"cpu"` | Every process on CPU (`JAX_PLATFORMS=cpu`) |
| `"cuda"` | Pins party *r* → GPU *r* via `CUDA_VISIBLE_DEVICES` when at least `world_size` GPUs are visible; shares GPU on single-GPU hosts |
| `"rocm"` | Pins party *r* → AMD GPU *r* via `ROCR_VISIBLE_DEVICES` when at least `world_size` GPUs are visible; shares GPU on single-GPU hosts |
| `"tpu"` | Party *r* → chip *r*, overflow parties → CPU; raises if no TPU chips are found |
| `"metal"` (or `"mps"`) | Every party uses Apple Silicon Metal GPU offload on top of 64-bit CPU JAX; raises outside macOS ARM64 |
| `["tpu:0", "cpu", ...]` / `["metal", "cpu"]` / `["cuda:0", "cuda:1"]` / `["rocm:0", "rocm:1"]` | Explicit per-party placement (`"tpu"` / `"cuda"` / `"rocm"` pick the next free local chip/GPU) |

- **Dealer placement:** Online and offline dealer processes (`OnlineDealerServer` / `OfflineDealerServer`) run on CPU by default (`PRIX_HELPER_PLATFORMS` overrides JAX platforms; `PRIX_HELPER_METAL=1` enables Metal for the dealer on Apple Silicon).
- **Mixed-backend PRG negotiation:** Parties exchange their resolved PRG tags at `prix.init`. When every party asked for `"auto"` but they resolved differently (for example, a CPU party with AES-NI and a CUDA, ROCm, TPU, or Metal party), all parties automatically negotiate `chacha12` so their streams match bit-for-bit.
- **Profiling:** `prix.diagnostics.profiling` splits each party's wall-clock time into communication wait, correlated-randomness generation, and local compute (plus rounds and bytes), which shows whether an accelerator party is on the critical path:

```python
import prix.diagnostics.profiling as profiling


def party():
    ...
    with profiling.profile() as prof:
        y = model(x).reconstruct()
    return [
        p.row() for p in prof.gather()
    ]  # collective: one PartyProfile per party
```

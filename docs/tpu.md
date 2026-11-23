# PriX on TPU

PriX runs on Cloud TPUs (and Colab TPU runtimes) with bit-exact $\mathbb{Z}_{2^{64}}$ arithmetic.
Try it: [`examples/08_colab_tpu.ipynb`](../examples/08_colab_tpu.ipynb).

## Ring kernels

TPUs have no float64 hardware and no native int64 matrix units, so the float64-limb matmul used
on CPU/GPU (`_int64_matmul_exact`) cannot be used. On TPU, ring matmuls and convolutions use
**int8 digit GEMMs** on the MXU (`_int64_matmul_int8`, `_ring_conv`):

* each int64 operand is split into 8 balanced radix-256 digits in $[-128, 127]$
  ($x \equiv \sum_i d_i 256^i \bmod 2^{64}$);
* only digit products with $i + j < 8$ survive mod $2^{64}$ (36 of 64);
* diagonal $s = i + j$ is **one** int8 × int8 → int32 GEMM over the K-concatenation of its
  $s + 1$ digit pairs (8 GEMMs per matmul, 8 convs per convolution; grouped convolutions run as
  one ungrouped convolution per group, since int8 grouped convolutions were inexact on a Colab TPU);
* the contraction is chunked at $K \le 2^{13}$ so int32 accumulators never overflow
  (the exact bound, attained when every digit is $-128$, is $8 \cdot K \cdot 2^{14} \le 2^{31} - 1$).

The kernel is chosen at trace time: `PRIX_MATMUL_IMPL=auto` (default; int8 on TPUs and on
GPUs with throttled FP64 and compute capability >= 8.0, such as L4; float64 limbs elsewhere,
including A100/H100 and pre-Ampere GPUs such as T4, where XLA's cuBLASLt int8 GEMM does not
compile), `int8` or `f64`. Both are bit-exact, so parties may use different backends.

Check a TPU with `python benchmarks/tpu_check.py` (exactness vs. a host reference, plus timings).

## Device placement

libtpu lets only one process own a TPU chip. `prix.run` / `@prix.mpc.run_multiprocess` therefore
pin each local party to its own chip via `TPU_VISIBLE_CHIPS` (the TPU analogue of
`CUDA_VISIBLE_DEVICES`):

| `device=` | placement |
|---|---|
| `None` (default) | on a TPU host: party *r* → chip *r*, parties beyond the chip count → CPU; elsewhere unchanged |
| `"tpu"` | as above, error if no chips are found |
| `"cpu"` | every process on CPU (`JAX_PLATFORMS=cpu`) |
| `["tpu:0", "cpu", ...]` | explicit, one entry per party (`"tpu"` = next free chip) |

Dealer (`OnlineDealerServer` / `OfflineDealerServer`) processes always run on CPU. Chips are detected from `/dev/accel*` /
`/dev/vfio/*` without initializing JAX; override with `PRIX_TPU_CHIPS=<n>`. Setting
`JAX_PLATFORMS=cpu` disables automatic TPU placement.

> [!IMPORTANT]
> Launch parties **before** running any JAX computation on the TPU in the parent process: a parent
> that holds the TPU prevents the parties from claiming chips (PriX raises an error explaining this).

Single-chip runtimes (v5e-1, v6e-1) host one TPU party; the other runs on the host CPU. For an
all-TPU deployment, run one party per TPU VM over TCP (see [Transports](transports.md)); a party
that owns a whole VM uses its TPU automatically.

## Profiling

`prix.diagnostics.profiling` splits each party's wall-clock time into communication wait, correlated-randomness
generation and local compute (plus rounds and bytes), which shows whether an accelerator party is
actually on the critical path:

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

On a single-chip runtime the CPU party is the bottleneck, so expect the TPU party to spend most of
its time waiting.

## Known limitations

* Correlated randomness and Beaver pre-processing run as fused on-device kernels on TPU (as on GPU;
  `PRIX_FUSED_KERNELS=0` forces the host NumPy path). Both paths draw identical PRNG streams, so TPU and
  CPU parties interoperate (`tests/test_fused.py`). Their 64-bit PRNG arithmetic is emulated on 32-bit TPU lanes.
* `mpc.prng` / `mpc.fss_prg: "auto"` resolve to ChaCha12 off the CPU backend (AES-128 needs the
  host AES-NI library). The parties exchange their resolved tags at `prix.init`; when every party
  asked for `"auto"` but they resolved differently (e.g. a CPU party with AES-NI and a TPU party),
  all of them use ChaCha. An explicit AES setting on a TPU party runs the C kernels through host
  callbacks.
* Grouped convolutions are unrolled per group, so very large group counts (e.g. depthwise
  convolutions over hundreds of channels) compile slowly.

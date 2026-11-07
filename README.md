<p align="center"><img width="35%" src="https://raw.githubusercontent.com/mugurbil/prix/main/prix.png" alt="PriX logo" /></p>

[![PyPI version](https://img.shields.io/pypi/v/prix-jax.svg)](https://pypi.org/project/prix-jax/)
[![Tests](https://github.com/mugurbil/prix/actions/workflows/tests.yml/badge.svg)](https://github.com/mugurbil/prix/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mugurbil/prix/blob/main/examples/01_quickstart_mpc_basics.ipynb)
[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mugurbil/prix/blob/main/LICENSE)
[![Contributing](https://img.shields.io/badge/contributing-guide-brightgreen.svg)](https://github.com/mugurbil/prix/blob/main/CONTRIBUTING.md)
--------------------------------------------------------------------------------

**Fast private Transformer inference in JAX: every major MPC method, one API, CPU or GPU.**

PriX lets a model owner and a data owner run modern Transformers such as Gemma 3, Qwen3, ModernBERT and mixture-of-experts models with Kimi K2's architecture together without either side seeing the other's weights or inputs, using secure multi-party computation (MPC).

<p align="center"><img src="https://raw.githubusercontent.com/mugurbil/prix/main/docs/figures/llm_latency.png" alt="GPT-2 block latency, CrypTen vs PriX, CPU and GPU, five modes" width="95%"/></p>
<!-- generated:hero_caption:begin -->
<p align="center"><sub>One GPT-2 block, 2 parties, same protocols on both sides: up to 9.7× faster on CPU and 2.5× on a T4 GPU. <a href="docs/benchmarks.md">More benchmarks</a></sub></p>
<!-- generated:hero_caption:end -->
<p align="center"><sub>Benchmark figures on this page and in the docs predate the 2027 security audit (simulated dealer, SplitMix64 PRG, old presets) and are being regenerated with <code>benchmarks/run_studies.sh</code>; see <a href="docs/benchmarks.md">Benchmarks</a>.</sub></p>

## Why PriX?

- **Fast.** MPC protocols compile into fused XLA kernels, with architecture-aware 64-bit ring matmuls (INT8 TensorCore or FP64 4-limb GEMM), AES-NI FSS key generation and evaluation (4-way interleaved, OpenMP-parallel), and asynchronous micro-batch software pipelining (`prix.pipeline`). No per-operation Python overhead.
- **Every method, one API.** [Wave](https://doi.org/10.56553/popets-2025-0083), [SIGMA](https://doi.org/10.56553/popets-2024-0107), [FuseFSS](https://arxiv.org/abs/2606.09551), [Curl](https://eprint.iacr.org/2024/1127), [PUMA](https://arxiv.org/abs/2307.12533)-style polynomials, [SHAFT](https://www.ndss-symposium.org/ndss-paper/shaft-secure-handy-accurate-and-fast-transformer-inference/), [CrypTen](https://arxiv.org/abs/2109.00984) and [Fission](https://eprint.iacr.org/2025/653) are one `mode=` argument away, so comparing papers fairly is a `for` loop, not a port.
<!-- generated:default_claim:begin -->
- **Strong default.** On BERT-base the default preset needs 8% fewer rounds, 4% less online traffic, 55% smaller keys and 2.1× less CPU time than SIGMA with the same range-extended LayerNorm, at comparable accuracy (block MAE 0.00021 vs. 0.0007), and it stays accurate on real checkpoints where SIGMA's published configuration does not ([details](docs/benchmarks.md#2-fss-and-wavelet-modes-default-wave-sigma-curl-shaft)).
<!-- generated:default_claim:end -->
- **Familiar.** `prix.nn` follows `torch.nn`, and existing models convert directly. Migration guides cover [PyTorch](docs/migrate_pytorch.md), [JAX](docs/migrate_jax.md) and [CrypTen](docs/migrate_crypten.md).

```python
import prix


@prix.mpc.run_multiprocess(world_size=2)
def demo():
    x = prix.array([[1.0, -0.5, 2.0]], src=0)  # party 0's input
    w = prix.array(
        [[0.5, 1.0], [-1.0, 0.25], [0.8, -0.5]], src=1
    )  # party 1's weights
    return (x @ w).gelu().softmax(dim=-1).reconstruct()


if __name__ == "__main__":  # prix.run spawns processes that re-import this file
    print(demo())
```

> [!WARNING]
> **Research prototype, not for real secrets.** PriX is secure against semi-honest (honest-but-curious) parties only, with a trusted, non-colluding dealer. By default `prix.run` starts a real dealer process (`mpc.provider: "TTP"`), and all PRGs are cryptographic (`mpc.prng` / `mpc.fss_prg: "auto"`: AES-128 with AES-NI on CPU, otherwise ChaCha12; 128-bit seeds). The simulated dealer (`TFP`, which gives every party the other's randomness) is **insecure** and only runs after an explicit opt-in (`mpc.simulated_dealer: true` or `PRIX_SIMULATED_DEALER=1`, for cost benchmarks); `prix.security_profile()` reports what a session uses. Offline dealing is available through `prix.dealer`. Multi-host runs need `transport="tcp"` with a shared random `session` secret (≥ 16 characters) and, on untrusted networks, mutual TLS (one certificate per rank, including the dealer, `CN=prix-rank-<r>`, or pinned fingerprints). `prix.security.malicious_audit()` is a transcript *consistency check* for debugging; it does not protect against a malicious party. `prix.security.RSS3Share` (3-party replicated sharing) is experimental and opt-in (`PRIX_EXPERIMENTAL_RSS3=1`). The hybrid HE linear layers (`mpc.he_linear: True`, `prix.he`) use a 128-bit RNS-BFV backend but are not yet evaluated. See [Security](docs/security.md).

## Installation

From PyPI:
```bash
pip install prix-jax
```
From source:
```bash
git clone https://github.com/mugurbil/prix.git && cd prix && pip install -e .
```
Python 3.10–3.13; JAX on CPU, CUDA (`pip install "jax[cuda12]"`) or TPU (bit-exact int8 ring kernels, one chip per party; see [PriX on TPU](docs/tpu.md)).

## Quickstart

**Switch methods without touching model code**
```python
import prix


def eval_gelu():
    return prix.array([-2.0, -0.5, 0.0, 0.5, 2.0]).gelu().reconstruct()


if __name__ == "__main__":
    for mode in [
        "default",
        "fss",
        "curl",
        "wave",
        "sigma",
        "fusefss",
        "poly",
        "shaft",
        "crypten",
        "fission",
    ]:
        out = prix.run(eval_gelu, world_size=2, mode=mode)
        print(f"[{mode:>8}]", out.round(4))
```

**Private Transformers with `prix.nn`**
```python
import prix
import prix.nn as nn


class Block(nn.Module):
    def __init__(self, d=768, h=12, ffn=3072):
        super().__init__()
        self.attn, self.ln1, self.ln2 = (
            nn.MultiheadAttention(d, h),
            nn.LayerNorm(d),
            nn.LayerNorm(d),
        )
        self.fc1, self.act, self.fc2 = (
            nn.Linear(d, ffn),
            nn.GELU(),
            nn.Linear(ffn, d),
        )

    def forward(self, x):
        x = self.ln1(x + self.attn(x, x, x))
        return self.ln2(x + self.fc2(self.act(self.fc1(x))))


@prix.mpc.run_multiprocess(world_size=2)
def run():
    model = Block().make_private(src=0)  # model owner = party 0
    x = prix.randn(1, 128, 768)  # secret-shared input
    return model(x).reconstruct().shape


if __name__ == "__main__":
    print(run())
```

**Private training**
```python
model = nn.Sequential(
    nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)
).make_private(src=0)
model.train()
opt = prix.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
loss = nn.CrossEntropyLoss()(
    model(x), y
)  # x, y: secret-shared batch and one-hot labels
loss.backward()
opt.step()
```
**Private mixture of experts (Kimi K2 / Moonlight / DeepSeek-V3)**: `prix.nn.MLAttention` and `prix.nn.MoE` with secret top-k routing (no expert choice is revealed); `examples/llms/models/moe.py` loads real Moonlight layers.

PyTorch models convert with `prix.nn.from_pytorch(net)` and JAX models (Flax, Equinox, Haiku) with `prix.nn.from_jax(apply_fn, params, x)`; see the [PyTorch](docs/migrate_pytorch.md) and [JAX](docs/migrate_jax.md) guides. `prix.preprocessing` separates the offline and online phases ([quickstart](docs/quickstart.md#8-offline--online-timing-prixpreprocessing)).

Every approximation, truncation and bit-width is tunable through `prix.cfg`; see [Modes & configuration](docs/modes_and_configuration.md).

## Documentation

| | |
|---|---|
| [Paper (PDF)](paper/prix.pdf) · [LaTeX](paper/prix.tex) | *PriX: Private Accelerated Transformers via Secure Multi-Party Computation in JAX* |
| [Quickstart](docs/quickstart.md) | First private computation, secret sharing, choosing a mode, dealers, `prix.nn`, training. |
| Migrating from [PyTorch](docs/migrate_pytorch.md) · [JAX](docs/migrate_jax.md) · [CrypTen](docs/migrate_crypten.md) | Converting models, API equivalents, and what changes under MPC. |
| [Modes & configuration](docs/modes_and_configuration.md) | Every preset, every `prix.cfg` knob, valid input ranges per function. |
| [Benchmarks](docs/benchmarks.md) | CPU/GPU speedups, FSS protocol study with key sizes (pre-audit numbers, being regenerated). Reproduce with `benchmarks/run_studies.sh`; every number traces to a results file ([provenance](docs/provenance.md)). |
| [Transports & multi-host](docs/transports.md) | Peer-to-peer TCP with session authentication and optional rank-bound mTLS, shared memory, LAN/WAN emulation, communication counters, core pinning. |
| [Offline dealer](docs/dealer.md) | TTP vs. offline dealer vs. simulated dealer; public traces, single-use bundles shipped as files or over TCP, masked static weights, offline costs. |
| [PriX on TPU](docs/tpu.md) | int8-digit ring kernels, per-party chip placement, `prix.profiling`, [TPU Colab](examples/07_tpu.ipynb). |
| [Security](docs/security.md) | Threat model, dealer sources, PRGs, `prix.security_profile()`, transport, HE and input-range caveats. |
| [API reference](docs/api_reference.md) | `prix.*`, `prix.Array`, `prix.nn`. |
| Colab notebooks | [01 MPC basics](examples/01_quickstart_mpc_basics.ipynb) · [02 Nonlinearity ablations](examples/02_approximations_and_ablations.ipynb) · [03 Transformers & LLMs](examples/03_private_transformers_and_llms.ipynb) · [04 Private training](examples/04_private_training.ipynb) · [05 PriX vs. CrypTen on GPU](examples/05_prix_vs_crypten_gpu.ipynb) · [06 FSS modes on GPU](examples/06_fss_modes_gpu.ipynb) · [07 TPU](examples/07_tpu.ipynb) |

Tests: `make test-changed` (relevant to your diff), `make test-quick` or `make test-full`; see `CONTRIBUTING.md`.

## Citing PriX

```bibtex
@misc{ugurbil2026prix,
  author       = {Mehmet Ugurbil},
  title        = {{PriX}: Private Accelerated Transformers via Secure Multi-Party Computation in {JAX}},
  howpublished = {Cryptology ePrint Archive},
  year         = {2026},
  url          = {https://github.com/mugurbil/prix}
}
```

PriX implements protocols from CrypTen (Knott et al., NeurIPS 2021), SIGMA (Gupta et al., PoPETs 2024), FuseFSS (Ma et al., ICML 2026), Wave (Reis et al., PoPETs 2025), Curl (Santos et al., CAMLIS 2024), PUMA (Dong et al., 2023), SHAFT (Kei & Chow, NDSS 2025), Fission (Ugurbil et al., IEEE CNS 2025) and TruncPr (Escudero et al., CRYPTO 2020); full citations are in the [paper](paper/prix.pdf).

Research prototype; not production-ready. Use at your own risk.

This is an independent personal research project and is not an official Google product or project.

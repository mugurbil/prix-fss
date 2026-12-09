<p align="center"><img width="35%" src="https://raw.githubusercontent.com/mugurbil/prix/main/prix.png" alt="PriX logo" /></p>

[![Tests](https://github.com/mugurbil/prix/actions/workflows/tests.yml/badge.svg)](https://github.com/mugurbil/prix/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mugurbil/prix/blob/main/examples/01_quickstart_mpc_basics.ipynb)
[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/mugurbil/prix/blob/main/LICENSE)
[![Contributing](https://img.shields.io/badge/contributing-guide-brightgreen.svg)](https://github.com/mugurbil/prix/blob/main/CONTRIBUTING.md)
--------------------------------------------------------------------------------

**Fast private Transformer inference in JAX: every major MPC method, one API — CPU, NVIDIA/AMD GPU, Google TPU, or Apple Silicon.**

PriX lets a model owner and a data owner run modern Transformers such as Gemma 3, Qwen3, ModernBERT and sparse mixture-of-experts models (Kimi K2 / Moonlight, Inkling-2-Mini) together without either side seeing the other's weights or inputs, using secure multi-party computation (MPC).

## Why PriX?

- **Fast.** MPC protocols compile into fused XLA kernels, with architecture-aware 64-bit ring matmuls (INT8 TensorCore / TPU MXU, FP64 4-limb GEMM, or Apple Silicon Metal `uint64` / Accelerate AMX), AES-NI / ARM64 Crypto and Metal ChaCha FSS key generation and evaluation (4-way interleaved, OpenMP/pthreads-parallel on CPU), asynchronous micro-batch software pipelining (`prix.distributed.pipeline`), and intra-party multi-device sharding (`prix.distributed.sharding`). No per-operation Python overhead.
- **Every method, one API.** PriX's default single-DCF `spline` gates and $N$-party `step` preset plus [SIGMA](https://doi.org/10.56553/popets-2024-0107), [FuseFSS](https://arxiv.org/abs/2606.09551), [Wave](https://doi.org/10.56553/popets-2025-0083), [Grotto](https://doi.org/10.1145/3576915.3623147), [Curl](https://eprint.iacr.org/2024/1127), [PUMA](https://arxiv.org/abs/2307.12533)-style polynomials, [SHAFT](https://www.ndss-symposium.org/ndss-paper/shaft-secure-handy-accurate-and-fast-transformer-inference/) and [CrypTen](https://arxiv.org/abs/2109.00984) are one `mode=` argument away, so comparing papers fairly is a `for` loop, not a port.
<!-- generated:fss_claim:begin -->
- **Accurate and cheap.** On a BERT-base block SplineX (`spline`) needs 31% fewer rounds, 52% less online traffic, 16% smaller keys and 1.6× less CPU time than SIGMA, with lower block error (NMAE 0.0013 vs. 0.0057) ([details](docs/benchmarks.md)).
<!-- generated:fss_claim:end -->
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
> **Research prototype, not for real secrets.** PriX is secure against semi-honest (honest-but-curious) parties only, with a trusted, non-colluding dealer. By default `prix.run` starts a real online dealer process (`mpc.dealer: "online"`), and all PRGs are cryptographic (`mpc.prng` / `mpc.fss_prg: "auto"`: AES-128 with AES-NI / ARM64 Crypto on CPU, otherwise ChaCha12; 128-bit seeds). The simulated dealer (`mpc.dealer: "simulated"`, which gives every party the other's randomness) is **insecure** and only runs after an explicit opt-in (`mpc.simulated_dealer: true` or `PRIX_SIMULATED_DEALER=1`, for cost benchmarks); `prix.security_profile()` reports what a session uses. Offline dealing (`mpc.dealer: "offline"` or `"files"`) is available through `prix.dealer`. Multi-host runs require `transport="tcp"` with a shared random `session` secret (≥ 16 characters) and mutual TLS (one certificate per rank, including the dealer, `CN=prix-rank-<r>`, or pinned fingerprints; `tls=False` is an explicit, recorded opt-in for isolated networks). `prix.diagnostics.security.malicious_audit()` is a transcript *consistency check* for debugging and `cfg.mpc.active_security` is a Beaver-consistency check; neither protects against a malicious party. The hybrid HE linear layers (`mpc.he_linear: True`, `prix.he`) use a 128-bit RNS-BFV backend but are not yet evaluated. See [Security](docs/security.md).

## Installation

```bash
pip install prix-jax
# or from source:
git clone https://github.com/mugurbil/prix.git && cd prix && pip install -e .
```
Python 3.10–3.13 (imported as `import prix`); runs on CPU, NVIDIA GPU (`pip install "jax[cuda12]"`), AMD GPU (`pip install "jax[rocm]"`), Google TPU (bit-exact int8 ring kernels, one chip per party), and Apple Silicon (`device="metal"`, native Metal/Accelerate kernels compiled on first use with Apple Clang); see [Supported hardware](docs/hardware.md). Optional extras: `pip install "prix-jax[torch]"` (or `pip install -e ".[torch,test,lint]"` from source) for `prix.nn.from_pytorch`, pytest/Hypothesis, and Ruff. A C compiler (`gcc` / `clang`) builds the native AES PRG library into `~/.cache/prix` on first use (otherwise ChaCha12 is used).

## Quickstart

**Switch methods without touching model code**
```python
import prix


def eval_gelu():
    return prix.array([-2.0, -0.5, 0.0, 0.5, 2.0]).gelu().reconstruct()


if __name__ == "__main__":
    for mode in [
        "spline",
        "sigma",
        "fusefss",
        "wave",
        "grotto",
        "step",
        "curl",
        "poly",
        "shaft",
        "crypten",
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
**Private mixture of experts & modern Transformers**: `prix.nn.MLAttention` and `prix.nn.MoE` with secret top-k routing (no expert choice is revealed), private FSS embeddings (`prix.nn.Embedding`), and KV-cached decoding (`prix.nn.generate_cached`); `prix.models` includes BERT, ModernBERT, GPT-2, LLaMA, Gemma 2/3, Qwen3, ViT, Kimi K2 / Moonlight (`prix.models.moe`), and Inkling-2-Mini (`prix.models.inkling`).

PyTorch models convert with `prix.nn.from_pytorch(net)` and JAX models (Flax, Equinox, Haiku) with `prix.nn.from_jax(apply_fn, params, x)`; see the [PyTorch](docs/migrate_pytorch.md) and [JAX](docs/migrate_jax.md) guides. `prix.dealer` (`record` / `replay`) separates the offline and online phases ([quickstart](docs/quickstart.md#8-offline--online-timing-prixdealer)).

Every approximation, truncation and bit-width is tunable through `prix.cfg`; see [Modes & configuration](docs/modes_and_configuration.md).

## Documentation

| | |
|---|---|
| [Framework Paper (PDF)](paper/system.pdf) · [LaTeX](paper/system.tex) | *PriX: Secure Multi-Party Computation for Modern Machine Learning in JAX/XLA* |
| [Spline Protocol Paper (PDF)](paper/spline.pdf) · [LaTeX](paper/spline.tex) | *PriX: Accurate Private Transformers with Piece-Independent Spline Gates* |
| [Comparison Paper (PDF)](paper/comparison.pdf) · [LaTeX](paper/comparison.tex) | *Two-Round Secure Comparison over $\mathbb{Z}_{2^\ell}$ from Correlated Randomness* |
| [Quickstart](docs/quickstart.md) | First private computation, secret sharing, choosing a mode, dealers, `prix.nn`, training. |
| Migrating from [PyTorch](docs/migrate_pytorch.md) · [JAX](docs/migrate_jax.md) · [CrypTen](docs/migrate_crypten.md) | Converting models, API equivalents, and what changes under MPC. |
| [Modes & configuration](docs/modes_and_configuration.md) | Every preset, every `prix.cfg` knob, valid input ranges per function. |
| [Extending PriX](docs/extending_prix.md) | 1-file protocol plugins (`@register_approximation`, `@register_correlation`, `register_preset`), `prix.simulate()`, `breakdown()`, `estimate_cost()`, and `diff_plaintext()`. |
| [Benchmarks](docs/benchmarks.md) | CPU/GPU speedups, FSS protocol study with key sizes. Reproduce with `benchmarks/run_studies.sh`; every number traces to a results file ([provenance](docs/provenance.md)). |
| [Transports & multi-host](docs/transports.md) | Peer-to-peer TCP with session authentication and rank-bound mTLS, shared memory, LAN/WAN emulation, communication counters, core pinning. |
| [Multi-device & GCP](docs/gcp_multidevice.md) | Intra-party multi-GPU/TPU sharding (`prix.distributed.sharding`, `prix.nn.sharded`) and multi-instance GCP deployments. |
| [Dealers (online, offline, files)](docs/dealer.md) | Online dealer vs. offline dealer vs. bundle files vs. simulated dealer; public traces, single-use bundles shipped as files or over TCP, masked static weights, offline costs. |
| [Supported hardware](docs/hardware.md) | CPU, NVIDIA GPU (CUDA), AMD GPU (ROCm), Google TPU, and Apple Silicon (Metal / Accelerate): bit-exact ring kernels, per-party placement, mixed-backend runs, and `prix.diagnostics.profiling`. |
| [Security](docs/security.md) | Threat model, dealer sources, PRGs, `prix.security_profile()`, transport, HE and input-range caveats. |
| [API reference](docs/api_reference.md) | `prix.*`, `prix.Array`, `prix.nn`, `prix.distributed.pipeline`. |
| [Tutorials](examples/README.md) *(local CPU or Colab)* | [01 MPC basics](examples/01_quickstart_mpc_basics.ipynb) · [02 Nonlinearity ablations](examples/02_approximations_and_ablations.ipynb) · [03 Transformers & LLMs](examples/03_private_transformers_and_llms.ipynb) · [04 Real Hugging Face model](examples/04_real_model_accuracy.ipynb) · [05 Private training](examples/05_private_training.ipynb) · [09 Research workbench](examples/09_research_workbench.ipynb) |
| Colab GPU & TPU demos | [06 Protocols on GPU](examples/06_colab_protocols_gpu.ipynb) · [07 PriX vs. CrypTen on GPU](examples/07_colab_prix_vs_crypten_gpu.ipynb) · [08 TPU](examples/08_colab_tpu.ipynb) |

Tests & lint: `make test`, `make lint` / `make format`; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing PriX

```bibtex
@misc{ugurbil2026prix,
  author       = {Mehmet Ugurbil},
  title        = {{PriX}: Secure Multi-Party Computation for Modern Machine Learning in {JAX/XLA}},
  howpublished = {arXiv},
  year         = {2026},
  url          = {https://github.com/mugurbil/prix}
}
```

PriX implements protocols from CrypTen (Knott et al., NeurIPS 2021), Grotto (Storrier et al., CCS 2023), SIGMA (Gupta et al., PoPETs 2024), Curl (Santos et al., CAMLIS 2024), Wave (Reis et al., PoPETs 2025), SHAFT (Kei & Chow, NDSS 2025), FuseFSS (Ma et al., ICML 2026), PUMA (Dong et al., 2023) and TruncPr (Escudero et al., CRYPTO 2020); full citations are in the [framework paper](paper/system.pdf) and the [spline protocol paper](paper/spline.pdf).

Research prototype; not production-ready. Use at your own risk.

This is an independent personal research project and is not an official Google product or project.

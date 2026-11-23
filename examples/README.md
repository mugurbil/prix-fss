# PriX Examples

## Tutorials (run locally on CPU or in Google Colab)

These notebooks skip `pip install` automatically when `prix` is already installed in your local environment (e.g., `pip install -e .`), and install it on demand in a fresh Colab runtime.

| Notebook | Topic |
|---|---|
| [01_quickstart_mpc_basics.ipynb](01_quickstart_mpc_basics.ipynb) | Secret sharing (`prix.array`), arithmetic, matmuls, comparisons, and `@prix.mpc.run_multiprocess` |
| [02_approximations_and_ablations.ipynb](02_approximations_and_ablations.ipynb) | Comparing `gelu`, `silu`, and `softmax` across every PriX preset and tuning `prix.cfg` |
| [03_private_transformers_and_llms.ipynb](03_private_transformers_and_llms.ipynb) | Building and running a private Transformer block with `prix.nn` |
| [04_real_model_accuracy.ipynb](04_real_model_accuracy.ipynb) | Private inference on a fine-tuned Hugging Face BERT checkpoint (SST-2) and LayerNorm calibration |
| [05_private_training.ipynb](05_private_training.ipynb) | Private model training with autograd and `prix.optim` |

## Colab Accelerator Demos (GPU / TPU)

These notebooks are intended to be opened in Google Colab with a GPU or TPU runtime selected. To run the same benchmarks on your own Linux GPU or Cloud TPU machine, invoke the scripts under `benchmarks/` directly (see [docs/benchmarks.md](../docs/benchmarks.md) and [docs/tpu.md](../docs/tpu.md)).

| Notebook | Runtime | Topic |
|---|---|---|
| [06_colab_protocols_gpu.ipynb](06_colab_protocols_gpu.ipynb) | Colab GPU (T4 / L4 / A100) | Online latency, rounds, communication, key size, and MAE across all presets on a BERT-base block |
| [07_colab_prix_vs_crypten_gpu.ipynb](07_colab_prix_vs_crypten_gpu.ipynb) | Colab GPU (T4 / L4 / A100) | Head-to-head GPU comparison of PriX vs. PyTorch Curl / CrypTen |
| [08_colab_tpu.ipynb](08_colab_tpu.ipynb) | Colab TPU (v5e-1 / v6e-1 / v2-8) | Bit-exact int8-digit ring kernels, per-party TPU chip placement, and profiling |

## Scripts and Model Zoo

- [multi_party_tcp.py](multi_party_tcp.py): Multi-host / multi-process TCP example (with certificate generation helper for mTLS).
- [llms/models/](llms/models/): Private Transformer architectures (BERT, ModernBERT, GPT-2, LLaMA, MoE) and Hugging Face weight loaders.
- [colab_setup.py](colab_setup.py): Helper invoked by the GPU Colab notebooks to match JAX CUDA plugins to the Colab driver.

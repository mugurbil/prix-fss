# Migrating from PyTorch

`prix.nn.from_pytorch` converts a `torch.nn.Module`, weights included, into a PriX module that runs under MPC. You can also write models directly with `prix.nn`, whose API follows `torch.nn`. New to PriX? Start with the [Quickstart](quickstart.md).

```bash
pip install "prix-jax[torch]"
# or from source:
git clone https://github.com/mugurbil/prix.git && cd prix && pip install -e ".[torch]"
```

## Convert a model

```python
import numpy as np
import prix
import torch


def worker():
    net = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)
    )
    model = prix.nn.from_pytorch(net).make_private(
        src=0
    )  # party 0 owns the weights
    x = prix.array(
        np.ones((1, 4), dtype=np.float32), src=1
    )  # party 1 owns the input
    return model(x).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

The module's `forward` is traced with `torch.fx` (no ONNX). Supported:

- **Layers:** Linear, Conv1d/2d, BatchNorm1d/2d, LayerNorm, RMSNorm, Embedding, MultiheadAttention with `batch_first=True`, activations, softmax / log-softmax, dropout, pooling, Flatten.
- **Tensor functions and methods:** arithmetic, matmul, reshape / view / flatten / transpose / permute, cat / stack, sum / mean and similar.

Anything else raises `NotImplementedError` naming the node, so a model is either converted faithfully or not at all. Because `torch.fx` traces symbolically, control flow that depends on tensor values can't be converted.

## Equivalents

| PyTorch | PriX |
|---|---|
| `torch.tensor(x)` | `prix.array(x, src=owner)` |
| `torch.randn(1, 8, 32)` | `prix.randn(1, 8, 32)` |
| `t.numpy()`, `t.item()` | `t.reconstruct()` opens the value to all parties; `t.reconstruct(dst=r)` opens it to party `r` only |
| `torch.nn.Linear`, `torch.nn.Module`, ... | `prix.nn.Linear`, `prix.nn.Module`, ... |
| `model.load_state_dict(sd)` | same, before `.make_private(src=owner)` |
| `torch.optim.SGD`, `torch.optim.Adam` | `prix.optim.SGD`, `prix.optim.Adam` |
| `loss.backward()`, `opt.step()`, `opt.zero_grad()` | same; call `model.train()` after `make_private()` |
| `torch.no_grad()` | `prix.no_grad()` |
| `torch.save`, `torch.load` | `prix.save(obj, f, src)`, `prix.load(f, src)` (no pickle) |

## What changes under MPC

- **Every value has an owner.** `src` says which party provides an array or the weights. The value of `src` decides what stays private, so choose it deliberately.
- **Opening a value reveals it.** `reconstruct()` is a disclosure. Avoid it on intermediate values unless the protocol is meant to reveal them.
- **No secret-dependent control flow.** `if x > 0:` on a secret isn't possible without opening it. Use `prix.where(cond, a, b)`, which computes both branches.
- **Values are fixed-point.** The default is 16 fractional bits in a 64-bit ring, so results are approximate and very small values round to zero.
- **Nonlinearities have valid input ranges.** Outside them, table-based modes return silently wrong values and nothing is checked at run time. See [valid input ranges](modes_and_configuration.md). Real checkpoints can have large activations; `prix.nn.calibrate_norm_prescale(model, inputs)` sets LayerNorm / RMSNorm prescaling from plaintext inputs, and `prix.nn.calibrate_activation_range(model, inputs)` checks the largest GeLU / SiLU / sigmoid / tanh input against the active gate's domain (the `spline` gates are wrong for $|x| \ge 2^{12}$) and raises when it comes within one bit of it. Run both before `model.make_private()`.
- **Training is more limited.** Prefer SGD with momentum: Adam's squared gradients can underflow 16-bit fixed point, which is why `prix.optim.Adam` defaults to `eps=1e-2`. `nn.CrossEntropyLoss` takes one-hot labels.
- **Workers must be module-level.** Once torch or JAX is live in the parent, `prix.run` starts parties with `spawn`, so define worker functions at module level and call them under `if __name__ == "__main__":`. Don't force `fork`, which deadlocks there.
- **Devices are JAX's (plus native Metal on Apple Silicon).** `module.to(device)` and `device=` on `prix.array` work, but which CPU, NVIDIA GPU, or Google TPU backends exist depends on your JAX install, not your PyTorch one. On Apple Silicon, PriX keeps JAX on 64-bit CPU and offloads ring/FSS kernels to the Metal GPU via `prix.run(..., device="metal")` (or `"mps"`; see [Supported hardware](hardware.md#apple-silicon-metal--accelerate)).

## Keeping weights private

In the example above both parties build `net` with their own random initialization, and only party 0's values are shared. In a deployment, load the real checkpoint on the owner only, and have the other parties build the same architecture with placeholder weights:

```python
import numpy as np
import prix
import torch


def worker():
    net = torch.nn.Linear(4, 2)
    if prix.communicator.get().get_rank() == 0:
        checkpoint = torch.nn.Linear(
            4, 2
        ).state_dict()  # stand-in for torch.load("checkpoint.pt")
        net.load_state_dict(checkpoint)
    model = prix.nn.from_pytorch(net).make_private(src=0)
    x = prix.array(np.ones((1, 4), dtype=np.float32), src=1)
    return model(x).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

The same applies to inputs: only the `src` party's value is shared. Running parties on separate machines requires [`transport="tcp"`](transports.md).

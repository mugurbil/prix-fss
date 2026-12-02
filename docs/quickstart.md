# PriX Quickstart

PriX runs machine-learning models under secure multi-party computation (MPC): a model owner and a data owner compute together without either seeing the other's weights or inputs. This guide takes you from installation to private training.

Already have code? See the migration guides for [PyTorch](migrate_pytorch.md), [JAX](migrate_jax.md) and [CrypTen](migrate_crypten.md).

> [!WARNING]
> PriX is a research prototype, secure against semi-honest parties only, with a non-colluding dealer. Don't use it for real secrets. See [Security](security.md).

## 1. Installation

```bash
pip install prix-jax
# or from source:
git clone https://github.com/mugurbil/prix.git && cd prix && pip install -e .
```

For NVIDIA GPU (CUDA 12) or AMD GPU (ROCm) acceleration on Linux:
```bash
pip install -U "jax[cuda12]"  # NVIDIA GPU (Linux / Google Colab)
pip install -U "jax[rocm]"    # AMD GPU (Linux ROCm)
```

On Apple Silicon (macOS ARM64), no extra Python package is needed: pass `device="metal"` (or set `PRIX_DEVICE=metal`) to compile and use PriX's native Metal GPU kernels alongside 64-bit CPU JAX. For CPU, NVIDIA GPU, AMD GPU, Google TPU, and Apple Silicon setup, see [Supported hardware](hardware.md).

Compiled kernels are cached in `~/.cache/prix/jax` (`$PRIX_CACHE_DIR/jax` if set, or `JAX_COMPILATION_CACHE_DIR`), so the first run of a mode compiles and later runs start in seconds. `PRIX_COMPILATION_CACHE=0` turns the cache off.

## 2. Your first private computation

`prix.mpc.run_multiprocess` starts one process per party and runs the function in each. Define worker functions at module level and call them under a `__main__` guard, because PriX may start parties with `spawn`.

```python
import prix


@prix.mpc.run_multiprocess(world_size=2)
def demo():
    # Party 0 provides x; party 1 provides y
    x = prix.array([1.0, -2.0, 3.0], src=0)
    y = prix.array([0.5, 4.0, -1.0], src=1)

    z = (x * y + 1.0).relu()
    return z.reconstruct()


if __name__ == "__main__":
    print(demo())  # approximately [1.5, 0.0, 0.0]
```

`prix.run(fn, world_size=2)` does the same for an undecorated function and returns its result. Results are approximate because values are fixed-point.

## 3. Secret sharing

With `world_size=2`, every `prix.Array` is split across party 0 and party 1:

- **Arithmetic shares (`ptype=prix.mpc.arithmetic`, default)**: fixed-point values $\lfloor x \cdot 2^{b} \rfloor \pmod{2^{64}}$ split additively ($b = 16$ bits of precision by default). Addition and public scaling need no communication; private multiplication and matrix multiplication take 1 round using Beaver triples.
- **Binary shares (`ptype=prix.mpc.binary`)**: 64-bit integers split with XOR. XOR needs no communication and AND takes 1 round; outside the FSS modes, private comparisons (`>`, `<`, `relu`) use a carry-lookahead circuit.

## 4. Choosing a protocol

`mode=` selects the protocol family, and model code stays the same:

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
        print(
            f"[{mode:>8}]",
            prix.run(eval_gelu, world_size=2, mode=mode).round(4),
        )
```

> [!IMPORTANT]
> Input ranges are not checked at run time, and table-based modes return silently wrong values outside their documented domains. Check [valid input ranges](modes_and_configuration.md) for your mode, and test on realistic data.

Passing `mode=` (or `cfg_file=`) to `prix.run` / `run_multiprocess` reloads that preset in full for that run, which replaces earlier `prix.cfg` changes (your own `prix.cfg` is left unchanged afterwards). To combine a preset with your own overrides, call `prix.set_mode(...)` first, then apply the overrides, then call `prix.run` without `mode=`:

```python
import prix


def multiply():
    x = prix.array([1.0, -2.0, 3.0], src=0)
    y = prix.array([0.5, 4.0, -1.0], src=1)
    return (x * y).reconstruct()


if __name__ == "__main__":
    prix.set_mode("curl")
    with prix.cfg.temp_override({"encoder.precision_bits": 20}):
        print(prix.run(multiply, world_size=2))
```

Modes that use FSS (`spline`, `sigma`, `fusefss` and `wave`) support exactly 2 parties and raise `ValueError` with more. Every preset and setting is described in [Modes & configuration](modes_and_configuration.md).

## 5. Where correlated randomness comes from

Beaver triples, random bit shares and wavelet LUT shares come from the dealer configured by `prix.cfg.mpc.dealer`:

- **`"online"` (default)**: `prix.run` automatically starts a dedicated online dealer process (`OnlineDealerServer`, rank `world_size`) that distributes correlated randomness to the parties during the run. A single party (`world_size=1`) needs no dealer and uses `SimulatedDealer` silently.
- **`"offline"` / `"files"`** ([`prix.dealer`](dealer.md)): pre-generates preprocessing bundles before the online phase—either served by `OfflineDealerServer` (`prix.dealer.Job`) or loaded directly from `.prixpre` files.
- **`"simulated"`**: a *simulated* dealer (`SimulatedDealer`). The parties expand shared PRG seeds locally, so no extra process runs and no key material is sent. Its online communication and computation equal a real dealer's, so it is useful for cost benchmarks, but it is **insecure** because each party can compute the other's masks and keys. PriX refuses it with two or more parties unless you opt in with `mpc.simulated_dealer: True` or `PRIX_SIMULATED_DEALER=1`, and then logs a security warning.

`prix.security_profile()` inside a party tells you which source is active ([Security](security.md)).

## 6. Private neural networks (`prix.nn`)

Define models with `prix.nn.Module` subclasses or `prix.nn.Sequential`, load weights with `.load_state_dict(...)` if needed, and call `.make_private(src=0)` to secret-share all parameters:

```python
import prix
import prix.nn as nn


@prix.mpc.run_multiprocess(world_size=2, mode="shaft")
def private_attention():
    attn = nn.MultiheadAttention(embed_dim=32, num_heads=4).make_private(src=0)
    x = prix.randn(1, 8, 32)  # (batch=1, seq=8, embed_dim=32)
    y = attn(x, x, x)
    return y.reconstruct().shape


if __name__ == "__main__":
    print(private_attention())  # (1, 8, 32)
```

Existing models convert with [`prix.nn.from_pytorch`](migrate_pytorch.md) and [`prix.nn.from_jax`](migrate_jax.md).

## 7. Private training (`backward`, `prix.optim`)

Every `prix.Array` operation is differentiable. Call `model.train()` after `make_private()` so the parameters require gradients. Gradients are computed with the active mode's own approximations, so training works in every preset:

```python
import numpy as np
import prix
import prix.nn as nn


@prix.mpc.run_multiprocess(world_size=2, mode="crypten")
def train():
    model = nn.Sequential(
        nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)
    ).make_private(src=0)
    model.train()
    x = prix.array(
        np.random.randn(32, 4).astype(np.float32), src=1
    )  # data owner
    y = prix.array(
        np.eye(2, dtype=np.float32)[np.random.randint(0, 2, 32)], src=1
    )
    opt = prix.optim.SGD(model.parameters(), lr=0.5, momentum=0.5)
    for _ in range(10):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        opt.step()
    return loss.reconstruct()


if __name__ == "__main__":
    print(train())
```

Prefer SGD (with momentum) over Adam: Adam's squared gradients can underflow 16-bit fixed point, which is why `prix.optim.Adam` defaults to `eps=1e-2`.

## 8. Offline / online timing (`prix.dealer`)

In a deployment, correlated randomness is generated before the inputs arrive. To measure only the online phase, record a step once and replay it:

```python
import numpy as np
import prix
import prix.dealer
import prix.nn as nn


@prix.mpc.run_multiprocess(world_size=2)
def timed():
    model = nn.Linear(4, 2).make_private(src=0)
    x = prix.array(np.ones((1, 4), dtype=np.float32), src=1)
    step = lambda: model(x).reconstruct()
    pre = prix.dealer.record(step)  # offline: stores this party's randomness
    with prix.dealer.replay(pre):  # online: no randomness is generated
        return step()


if __name__ == "__main__":
    print(timed())
```

`prix.diagnostics.profiling.offline_online(step)` returns both phases' per-party profiles, and `benchmarks/benchmark_fss_modes.py --online-only` reports online-only latencies. `record` runs `step` once and stores *fresh* randomness that this dry run never used; a recording can be replayed only once, and every party must replay the same one (`bundle_id`).

## Next steps

- [Modes & configuration](modes_and_configuration.md): every preset and setting, with valid input ranges.
- [Security](security.md): threat model, dealers and PRGs.
- [Transports & multi-host](transports.md): running parties on separate machines.
- [Colab notebooks](../examples/): MPC basics, Transformers and training.

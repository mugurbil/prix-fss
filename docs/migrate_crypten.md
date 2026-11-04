# Migrating from CrypTen

Most CrypTen code ports by replacing `crypten` with `prix`, because PriX keeps the same entrypoints and compatibility aliases. New to PriX? Start with the [Quickstart](quickstart.md).

## Smallest port

```python
import prix


@prix.mpc.run_multiprocess(
    world_size=2, mode="crypten"
)  # was: @crypten.mpc.run_multiprocess(world_size=2)
def demo():
    x = prix.cryptensor([1.0, 2.0], src=0)  # was: crypten.cryptensor(...)
    y = prix.cryptensor([3.0, 4.0], src=1)
    return (x * y).get_plain_text()


if __name__ == "__main__":
    print(demo())
```

`mode="crypten"` selects CrypTen's approximations with PriX's secure EGK truncation and range-reduced softmax. Use `mode="crypten_paper"` to reproduce CrypTen's published settings (with secure EGK truncation in place of CrypTen's insecure local truncation, which PriX does not support). Remove `mode=` to use PriX's default preset, and see [Modes & configuration](modes_and_configuration.md) for the others.

## Side by side

| Concept | CrypTen | PriX |
|---|---|---|
| **Import** | `import crypten` | `import prix` |
| **Initialize** | `crypten.init()` | `prix.init(mode="crypten")` *(or handled by `@prix.mpc.run_multiprocess`)* |
| **Multi-process decorator** | `@crypten.mpc.run_multiprocess(world_size=2)` | `@prix.mpc.run_multiprocess(world_size=2, mode="crypten")` |
| **Functional runner** | `MultiProcessLauncher(2, fn).start()` | `result = prix.run(fn, world_size=2, mode="crypten")` |
| **Encrypt tensor** | `crypten.cryptensor(x, src=0)` | `prix.array(x, src=0)` *(alias: `prix.cryptensor`)* |
| **Is it encrypted?** | `crypten.is_encrypted_tensor(x)` | `prix.is_encrypted_array(x)` *(alias: `prix.is_encrypted_tensor`)* |
| **Decrypt tensor** | `x_enc.get_plain_text()` | `x_enc.reconstruct()` *(alias: `x_enc.get_plain_text()`)* |
| **Reveal raw ring element** | `x_enc.reveal()` | `x_enc.reveal()` |
| **Share type** | `crypten.mpc.arithmetic` / `crypten.mpc.binary` | `prix.mpc.arithmetic` / `prix.mpc.binary` |
| **Switch approximations** | Edit the config file | `prix.set_mode("shaft")` or `prix.run(fn, mode="shaft")` |
| **Temporary config override** | `with cfg.temp_override({...}):` | `with prix.cfg.temp_override({...}):` |
| **Neural network modules** | `import crypten.nn as nn` | `import prix.nn as nn` |
| **Encrypt neural network** | `model.encrypt(src=0)` | `model.encrypt(src=0)` |
| **Import a PyTorch model** | `crypten.nn.from_pytorch(net, dummy_input)` | `prix.nn.from_pytorch(net)` |
| **Training** | `model.train()`, `loss.backward()`, `model.update_parameters(lr)` | same; plus `prix.optim.SGD` / `prix.optim.Adam` |
| **Gradients** | `x.requires_grad`, `x.grad`, `crypten.no_grad()` | `x.requires_grad`, `x.grad`, `prix.no_grad()` |
| **Save / load** | `crypten.save(obj, f, src)`, `crypten.load_from_party(f, src)` | `prix.save(obj, f, src)`, `prix.load(f, src)` *(alias: `prix.load_from_party`)*; `prix.save_shares` / `prix.load_shares` |

## What behaves differently

- **A real dealer is the default.** PriX uses `mpc.provider: "TTP"` and starts the dealer process for you. CrypTen's default, `TFP`, gives each party the other's randomness, so PriX refuses it with two or more parties unless you opt in for cost measurement (`mpc.simulated_dealer: True`). See [Offline dealer](dealer.md) and [Security](security.md).
- **PRGs are cryptographic.** Non-cryptographic PRGs are rejected.
- **The default preset isn't CrypTen's.** Without `mode="crypten"`, the same code runs PriX's default preset, so accuracy and costs differ. Input ranges differ as well; see [valid input ranges](modes_and_configuration.md).
- **FSS modes are 2-party only.** The default preset and `mode="crypten"` run with any number of parties, but the FSS modes (`fss`, `sigma`, `sigma_paper`, `wave`, `wave_paper`) and `hybrid_he` raise `ValueError` for `world_size=3` or more.
- **`crypten` and `crypten_paper` differ in softmax and defaults.** Both use secure EGK truncation in place of CrypTen's local truncation. `crypten` adds PriX's range-reduced softmax; `crypten_paper` keeps CrypTen's published approximations and unreduced softmax.
- **`from_pytorch` traces with `torch.fx`, not ONNX.** `dummy_input` is optional; when given, the module is run on it once to check it executes. See [Migrating from PyTorch](migrate_pytorch.md).
- **Save and load don't use pickle.** Files are NumPy `.npz` archives plus a JSON description of the nesting, so they hold arrays, numbers, strings, `None` and nested dicts, lists and tuples, not arbitrary objects.
- **Protocols run on JAX/XLA.** `prix.Array` wraps JAX arrays rather than `torch.Tensor`, so code that reaches into PyTorch tensors directly needs porting.
- **Workers must be module-level.** Once JAX or an OpenMP pool is live in the parent, `prix.run` starts parties with `spawn`, so call them under `if __name__ == "__main__":`.

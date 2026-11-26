# Migrating from CrypTen

Most CrypTen code ports by replacing `crypten` with `prix` and renaming a few functions (`cryptensor` → `array`, `get_plain_text` → `reconstruct`; see the table below). New to PriX? Start with the [Quickstart](quickstart.md).

## Smallest port

```python
import prix


@prix.mpc.run_multiprocess(
    world_size=2, mode="crypten"
)  # was: @crypten.mpc.run_multiprocess(world_size=2)
def demo():
    x = prix.array([1.0, 2.0], src=0)  # was: crypten.cryptensor(...)
    y = prix.array([3.0, 4.0], src=1)
    return (x * y).reconstruct()  # was: .get_plain_text()


if __name__ == "__main__":
    print(demo())
```

`mode="crypten"` selects CrypTen's approximations with PriX's deterministic Step-ARS truncation (`encoder.truncation: "step_ars"`, the standard truncation functionality) and range-reduced softmax. The `crypten_prob` variant in `benchmarks/variants_ablation.py` uses probabilistic `TruncPr` (`encoder.truncation: "prob"`, 1 round instead of 2) instead, which is secure under Curl's cutoff-revealing functionality, not the standard one ([Truncation security](security.md#truncation-security)). CrypTen's insecure local truncation is not supported. Remove `mode=` to use PriX's default preset, and see [Modes & configuration](modes_and_configuration.md) for the others.

## Side by side

| Concept | CrypTen | PriX |
|---|---|---|
| **Import** | `import crypten` | `import prix` |
| **Initialize** | `crypten.init()` | `prix.init(mode="crypten")` *(or handled by `@prix.mpc.run_multiprocess`)* |
| **Multi-process decorator** | `@crypten.mpc.run_multiprocess(world_size=2)` | `@prix.mpc.run_multiprocess(world_size=2, mode="crypten")` |
| **Functional runner** | `MultiProcessLauncher(2, fn).start()` | `result = prix.run(fn, world_size=2, mode="crypten")` |
| **Secret-share tensor** | `crypten.cryptensor(x, src=0)` | `prix.array(x, src=0)` |
| **Is it secret-shared?** | `crypten.is_encrypted_tensor(x)` | `prix.is_private_array(x)` |
| **Reconstruct tensor** | `x_enc.get_plain_text()` | `x_enc.reconstruct()` |
| **Reveal raw ring element** | `x_enc.reveal()` | `x_enc.reveal()` |
| **Share type** | `crypten.mpc.arithmetic` / `crypten.mpc.binary` | `prix.mpc.arithmetic` / `prix.mpc.binary` |
| **Switch approximations** | Edit the config file | `prix.set_mode("shaft")` or `prix.run(fn, mode="shaft")` |
| **Temporary config override** | `with cfg.temp_override({...}):` | `with prix.cfg.temp_override({...}):` |
| **Correlated-randomness dealer** | `cfg.mpc.provider = "TTP"` / `"TFP"`, `crypten.mpc.get_default_provider()` | `cfg.mpc.dealer = "online"` *(default)* \| `"offline"` \| `"files"` \| `"simulated"` *(needs `mpc.simulated_dealer = True`)*; `prix.get_dealer()` |
| **Offline preprocessing** | `provider.trace()` / `provider.fill_cache()` | `prix.dealer.trace()` + `generate()` *(or `record()` / `replay()`)* |
| **Neural network modules** | `import crypten.nn as nn` | `import prix.nn as nn` |
| **Secret-share neural network** | `model.encrypt(src=0)` / `model.decrypt()` | `model.make_private(src=0)` / `model.make_public()` |
| **Import a PyTorch model** | `crypten.nn.from_pytorch(net, dummy_input)` | `prix.nn.from_pytorch(net)` |
| **Training** | `model.train()`, `loss.backward()`, `model.update_parameters(lr)` | same; plus `prix.optim.SGD` / `prix.optim.Adam` |
| **Gradients** | `x.requires_grad`, `x.grad`, `crypten.no_grad()` | `x.requires_grad`, `x.grad`, `prix.no_grad()` |
| **Save / load** | `crypten.save(obj, f, src)`, `crypten.load_from_party(f, src)` | `prix.save(obj, f, src)`, `prix.load(f, src)`; `prix.save_shares` / `prix.load_shares` |

## What behaves differently

- **A real dealer is the default.** PriX defaults to `mpc.dealer: "online"` and starts the dealer process (`OnlineDealerServer`) for you. CrypTen's `cfg.mpc.provider` (`"TTP"` / `"TFP"`) and in-memory `TupleProvider` cache (`fill_cache`) are not used (use `cfg.mpc.dealer` and `prix.dealer` bundles instead). Because CrypTen's default `TFP` gives each party the other's randomness, PriX refuses its equivalent (`mpc.dealer: "simulated"`) with two or more parties unless you opt in for cost measurement (`mpc.simulated_dealer: True`). See [Dealers](dealer.md) and [Security](security.md).
- **PRGs are cryptographic.** Non-cryptographic PRGs are rejected.
- **The default preset isn't CrypTen's.** Without `mode="crypten"`, the same code runs PriX's default `spline` preset (2 parties), so accuracy and costs differ. Input ranges differ as well; see [valid input ranges](modes_and_configuration.md).
- **FSS modes are 2-party only.** `mode="crypten"`, `curl`, `poly` and `shaft` run with any number of parties, but the FSS modes (`spline`, `sigma`, `fusefss`, `wave`, `grotto`) raise `ValueError` for `world_size=3` or more.
- **`crypten` uses PriX's range-reduced softmax.** CrypTen's own softmax inverts the sum of exponentials directly, so its Newton–Raphson reciprocal fails once a row's sum exceeds about 256; PriX widens the reciprocal's range to the row length instead. It also uses interactive deterministic Step-ARS truncation in place of CrypTen's local truncation.
- **`from_pytorch` traces with `torch.fx`, not ONNX.** `dummy_input` is optional; when given, the module is run on it once to check it executes. See [Migrating from PyTorch](migrate_pytorch.md).
- **Save and load don't use pickle.** Files are NumPy `.npz` archives plus a JSON description of the nesting, so they hold arrays, numbers, strings, `None` and nested dicts, lists and tuples, not arbitrary objects.
- **Protocols run on JAX/XLA.** `prix.Array` wraps JAX arrays rather than `torch.Tensor`, so code that reaches into PyTorch tensors directly needs porting.
- **Workers must be module-level.** Once JAX or an OpenMP pool is live in the parent, `prix.run` starts parties with `spawn`, so call them under `if __name__ == "__main__":`.

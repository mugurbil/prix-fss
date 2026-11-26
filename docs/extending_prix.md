# Extending PriX: 1-File Protocol Plugins

PriX lets you prototype and benchmark a new MPC nonlinearity, correlated-randomness primitive, or full protocol preset in a **single Python file**—without editing PriX's config loader, approximation dispatchers, dealer RPC handlers, or replay codec.

Every registered plugin works automatically with:

- all four dealer modes (`online`, `offline`, `files`, and opted-in `simulated`),
- single-process development via `prix.simulate(...)` and multi-process runs via `prix.run(...)`,
- hierarchical per-op cost profiling (`prix.diagnostics.breakdown()`),
- zero-compute symbolic cost estimation (`prix.diagnostics.estimate_cost()`), and
- layer-by-layer plaintext divergence debugging (`prix.diagnostics.diff_plaintext()`).

---

## 1. Custom Approximations (`@prix.register_approximation`)

Register a new method name for any built-in nonlinearity (`gelu`, `silu`, `sigmoid`, `tanh`, `erf`, `exp`, `log`, `reciprocal`, `inv_sqrt`, `sqrt`, `cossin`, `cos`, `sin`, `softmax`, `log_softmax`, `layernorm`, `max`):

```python
import prix


@prix.register_approximation(
    "gelu",
    "my_cubic",
    params={"my_alpha": 0.044715, "my_bound": 4.0},
    two_party_only=False,
)
def my_cubic_gelu(x):
    alpha = float(prix.cfg.functions.gelu.my_alpha)
    # Use any existing PriX Array operations (comparisons, Beaver mul, trunc, etc.)
    x3 = x.square() * x
    inner = (x + x3 * alpha) * 0.7978845608
    return x * (inner.tanh() + 1.0) * 0.5
```

- `params` declares the plugin's config keys and their default values under `cfg.functions.<fn>.*`, so `cfg.temp_override(..., strict=True)` accepts them automatically.
- `two_party_only=True` enforces `world_size == 2` at `prix.init` / `prix.run` / `prix.simulate` / `estimate_cost`, matching PriX's FSS invariants.
- Inside a multi-process `prix.run()` worker, PriX automatically imports any importable plugin modules registered in the parent process. For multi-host TCP deployments, import the plugin module on every host (including the dealer host); PriX never deserializes code over the network.

---

## 2. Custom Correlated Randomness (`@prix.dealer.register_correlation`)

If your protocol needs a new preprocessing correlation (e.g., a custom Beaver-style tuple, lookup mask, or FSS key), register a single dealer generator function:

```python
import jax.numpy as jnp
import numpy as np

import prix
import prix.communicator as comm
from prix.dealer import DealerRNG
from prix.dealer import register_correlation


def _cube_key_bits(world_size, shape):
    # Each party receives shares of (r, r^2, r^3): 3 * 64 bits per element.
    n = int(np.prod(shape)) if len(shape) else 1
    return 64 * 3 * n


@register_correlation("generate_cube_triple", key_bits=_cube_key_bits)
def _gen_cube_triple(world_size: int, rng: DealerRNG, shape):
    r = rng.ring(shape)
    r2 = r * r
    r3 = r2 * r
    r_sh = rng.share_additive(r)
    r2_sh = rng.share_additive(r2)
    r3_sh = rng.share_additive(r3)
    return [(r_sh[p], r2_sh[p], r3_sh[p]) for p in range(world_size)]
```

The generator receives `(world_size, rng, *args, **kwargs)` and returns a list of length `world_size` containing party `p`'s share tuple (plain NumPy/JAX arrays, ints, floats, bytes, tuples, dicts—everything supported by PriX's pickle-free `wire.py` codec).

Call it from any protocol via `prix.get_dealer().generate_cube_triple(shape)`:

```python
@prix.register_approximation("gelu", "cubic_corr", params={})
def cubic_corr_gelu(x):
    r_sh, r2_sh, r3_sh = prix.get_dealer().generate_cube_triple(x.size())
    delta = comm.get().all_reduce(x.share - r_sh, op="sum")
    is_r0 = comm.get().get_rank() == 0
    # [x^3] = [r^3] + 3*d*[r^2] + 3*d^2*[r] + d^3
    d2 = delta * delta
    d3 = d2 * delta
    x3_sh = r3_sh + 3 * delta * r2_sh + 3 * d2 * r_sh + (d3 if is_r0 else 0)
    x3 = prix.Array.from_shares(
        x3_sh, precision=3 * x.precision, device=x.device
    )
    x3 = x3.trunc_pr(62, 2 * x.precision)
    x3.precision = x.precision
    return x * 0.5 + x3 * 0.044715
```

Because `register_correlation` wires your primitive into `OnlineDealerServer`, `OnlineDealer`, `SimulatedDealer`, `ReplayDealer`, `RANDOMNESS_METHODS`, and `_SymbolicDealer`:

- `mpc.dealer="online"` serves it through the separate `OnlineDealerServer` process with pickle-free wire serialization.
- `prix.dealer.trace()` / `generate()` / `OfflineDealerServer` / `replay()` record and replay it identically with zero extra glue.
- `prix.diagnostics.estimate_cost()` accounts for its exact online rounds, online bytes, and `key_bits` preprocessing bytes.

> [!NOTE]
> **Security invariant:** Custom correlations never receive secret inputs or model weights on the dealer, and the dealer RPC allowlist only executes functions registered locally in that process.

---

## 3. Custom Presets (`prix.register_preset`)

Bundle your method choices and parameters into a named preset that merges cleanly onto any built-in base preset (or `default.yaml`):

```python
prix.register_preset(
    "my_paper",
    {
        "functions.gelu.method": "my_cubic",
        "functions.gelu.my_alpha": 0.044715,
    },
    base="spline",
)
```

Now `mode="my_paper"` works everywhere built-in modes work: `prix.simulate(..., mode="my_paper")`, `prix.run(..., mode="my_paper")`, `prix.set_mode("my_paper")`, `prix.diagnostics.estimate_cost(..., modes=["spline", "my_paper"])`, and `prix.diagnostics.diff_plaintext(..., mode="my_paper")`.

---

## 4. Fast Research Inner Loop

### Iterate in milliseconds with `prix.simulate()`

`prix.simulate()` runs all parties (plus the `OnlineDealerServer` when `dealer="online"`) as isolated threads in a single process—no `spawn` overhead, full support for lambdas/closures/notebooks, optional deterministic `seed=`, and instant deadlock/desync detection via `trace_comm=True`:

```python
out = prix.simulate(
    lambda: prix.array([-2.0, 0.0, 2.0]).gelu().reconstruct(),
    world_size=2,
    mode="my_paper",
    seed=42,
    trace_comm=True,
)
```

> [!WARNING]
> `prix.simulate()` is for local development and debugging only (`prix.security_profile()["secure"]` is always `False`). Use `prix.run()` with real multi-process isolation and OS-entropy seeds for benchmarks and paper numbers.

### Profile per-op cost (`breakdown`) & estimate large models (`estimate_cost`)

```python
import prix.nn as nn
from prix.diagnostics import breakdown, diff_plaintext, estimate_cost, meta_init

# 1. Zero-compute symbolic cost comparison across modes (even 7B+ models)
with meta_init():
    block = nn.Sequential(nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768))

report = estimate_cost(
    block,
    (1, 128, 768),
    modes=["spline", "sigma", "my_paper"],
    network="wan",
)
print(report.summary())
print(report.to_latex())

# 2. Layer-by-layer numerical accuracy vs. float64 plaintext reference
import jax

diff = diff_plaintext(
    lambda: nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16)),
    lambda: jax.random.normal(jax.random.PRNGKey(0), (2, 16)),
    mode="my_paper",
    reference_dtype="float64",  # or "float32"
)
print(diff.summary())
if (bad := diff.first_divergence(max_abs=1e-2)) is not None:
    print(f"First divergence at {bad.path}: max_abs={bad.max_abs_err:.3e}")
```

### Debug rank desyncs & deadlocks (`debug.trace_comm`)

If asymmetric control flow causes ranks to call different collectives or send mismatched shapes, enable `trace_comm=True` in `prix.simulate()` (or `debug.trace_comm: True` / `PRIX_TRACE_COMM=1` in `prix.run()`). PriX raises `prix.RankDesyncError` showing the exact operation, tensor shape, and Python stack frame of both ranks.

---

## 5. Custom Comparisons, Truncations, Autograd & Mixed-Protocol Scopes

### Custom comparisons (`@prix.register_comparison`) & truncations (`@prix.register_truncation`)

Register a new comparison backend selectable via `mpc.cmp` by implementing only `ltz(x, nbits=None, widen=False)` (PriX automatically synthesizes `relu`, `eqz`, `ltz_and_abs_lt`, `lt_multi`, and `max_pairwise` unless overridden):

```python
@prix.register_comparison("my_cmp")
def my_ltz(x, nbits=None, widen=False): ...


@prix.register_truncation("my_trunc")
def my_trunc(x, ring_bits, m): ...
```

> [!NOTE]
> `register_truncation` refuses to register insecure local-truncation names (`"crypten"`, `"local"`) or overwrite built-in truncation protocols.

### Differentiable custom approximations (`backward=` & `@prix.autograd.register_rule`)

Pass `backward=lambda x, y, grad_out: ...` directly to `@prix.register_approximation(...)` to define a custom reverse-mode derivative when that method is active (otherwise PriX falls back to the function's built-in derivative rule). You can also register or override rules for any `Array` method with `@prix.autograd.register_rule(op_name, ...)`.

### Mixed-protocol scopes (`prix.override_mode` & `Module.set_mode`)

Assign different protocols to different layers or subblocks without mutating global config:

```python
model.attn.set_mode("spline")
model.ffn.set_mode("poly")

# Or inline inside a forward pass:
with prix.override_mode("sigma"):
    h = x.gelu()
```

Both `prix.diagnostics.breakdown()` and `prix.diagnostics.estimate_cost()` track mixed-protocol scopes automatically.

### Round-coalescing batching (`prix.open_all`, `prix.batch_open`, `prix.batch_ltz`, `prix.batch_relu`, `prix.batch_trunc`)

Pack independent openings, truncations, or comparisons into a single communication pass:

```python
with prix.batch_open() as batch:
    hq, hk, hv = batch.add(q), batch.add(k), batch.add(v)
# All three reconstructed in 1 round:
q_plain, k_plain, v_plain = hq.value, hk.value, hv.value

# Pack multiple shapes into one comparison pass:
lt_q, lt_k = prix.batch_ltz([q, k])
```

---

## 6. Verification, Range Auditing, Roofline & Pareto Sweeps

### Automated protocol verification (`prix.testing`)

Verify accuracy vs. `float64`, dealer parity (`online`/`offline`/`simulated`), symbolic cost parity, autograd gradients, and statistical view-independence in one line:

```python
rep = prix.testing.verify_approximation(
    "gelu",
    "my_cubic",
    check_autograd=True,
).assert_passed()
print(rep.summary())
```

> [!NOTE]
> The `view_independence` check is a statistical bug-catching smoke test (it catches accidental unmasked openings or plaintext shares), **not** a formal cryptographic security proof.

### Range auditing & auto-calibration (`audit_ranges`, `audit_model_ranges`, `calibrate`)

Detect silent LUT domain violations, spline gate wraps (`|x| >= 2^12`), and truncation failures, and auto-calibrate norm prescales, gate widths, and `precision_bits`:

```python
audit = prix.diagnostics.audit_model_ranges(model, sample_x, mode="spline")
print(audit.summary())

cal = prix.diagnostics.calibrate(
    model, sample_x, mode="spline", target_max_err=1e-2
)
print(cal.summary())
```

### Compute + communication roofline & Pareto sweeps (`estimate_cost(..., hardware=...)`, `sweep`)

Combine network latency/bandwidth with local compute throughput (`"cpu"`, `"gpu"`, `"tpu"`, or `prix.diagnostics.calibrate_hardware()`), and sweep accuracy-vs-latency Pareto frontiers into CSV/JSON/LaTeX tables:

```python
hw = prix.diagnostics.calibrate_hardware()
report = prix.diagnostics.sweep(
    model,
    sample_x,
    [
        "spline",
        "sigma",
        {
            "label": "spline-f14",
            "mode": "spline",
            "overrides": {"encoder.precision_bits": 14},
        },
    ],
    network="wan",
    hardware=hw,
)
print(report.summary())
print(report.to_latex(pareto_only=True))
```

---

## 7. Training, Generation, Mixed-Protocol Search & PyTorch 2.x Import

### Private training cost & gradient debugging (`estimate_training_cost`, `diff_gradients`)

```python
from prix.diagnostics import diff_gradients, estimate_training_cost

t_est = estimate_training_cost(
    model,
    (4, 64),
    optimizer="sgd",
    mode="spline",
    network="wan",
    hardware="cpu",
)
print(t_est.summary())  # separate forward / backward / optimizer rows

g_diff = diff_gradients(
    make_model, make_input, mode="spline", reference_dtype="float64"
)
print(g_diff.summary())
```

### Autoregressive LLM generation & speculative decoding (`estimate_generation_cost`)

```python
from prix.diagnostics import estimate_generation_cost, meta_init
from prix.nn import CachedDecoderLM

with meta_init():
    target = CachedDecoderLM(
        vocab_size=32000, dim=1024, n_layers=12, n_heads=16
    )
    draft = CachedDecoderLM(vocab_size=32000, dim=1024, n_layers=2, n_heads=16)

gen = estimate_generation_cost(
    target,
    prompt_len=128,
    gen_len=64,
    mode="spline",
    network="wan",
    hardware="gpu",
    draft_model=draft,
    gamma=4,
    accept_rate=0.75,
)
print(gen.summary())
```

### Automated mixed-protocol search (`optimize_protocols`)

```python
from prix.diagnostics import optimize_protocols

plan = optimize_protocols(
    model,
    sample_x,
    base_mode="spline",
    candidate_modes=("poly", "sigma"),
    objective="preproc_bytes_l128",
    max_abs_err=0.05,
    apply=True,
)
print(plan.summary())
```

### PyTorch 2.x `torch.export` importer (`prix.nn.from_torch_export`)

Models using `F.scaled_dot_product_attention`, `nn.RMSNorm`, GQA, or RoPE slicing can be converted directly with `prix.nn.from_torch_export(torch_mod, dummy_input)` (or automatically via `prix.nn.from_pytorch(torch_mod, dummy_input)`).

See [examples/09_research_workbench.ipynb](../examples/09_research_workbench.ipynb) for an interactive walkthrough of the complete research workflow.

# Migrating from JAX

`prix.nn.from_jax` runs any function of the form `fn(params, *inputs)` under MPC, whichever library built it: Flax, Equinox or plain JAX. PriX itself runs on JAX/XLA, so your JAX installation and device setup carry over. New to PriX? Start with the [Quickstart](quickstart.md).

## Convert a model

```python
import jax
import jax.numpy as jnp
import numpy as np
import prix


def apply(params, x):
    return jax.nn.gelu(x @ params["w"] + params["b"])


def worker():
    params = {"w": jnp.ones((4, 2)), "b": jnp.zeros(2)}
    example = jnp.zeros((1, 4))
    model = prix.nn.from_jax(apply, params, example).make_private(
        src=0
    )  # party 0 owns the weights
    x = prix.array(
        np.ones((1, 4), dtype=np.float32), src=1
    )  # party 1 owns the input
    return model(x).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

The function is traced once with `jax.make_jaxpr` on the example inputs. Each leaf of `params` becomes a parameter of the returned `prix.nn.Module`, secret-shared by `.make_private()` and trainable after `.train()`.

## Flax and Equinox

Pass the library's apply function and its parameters. Other libraries, such as Haiku, work the same way through their `apply(params, *inputs)`.

**Flax NNX:** split the parameters from the graph definition.

```python
from flax import nnx
import jax.numpy as jnp
import numpy as np
import prix


def worker():
    example = jnp.zeros((1, 4))
    net = nnx.Linear(4, 2, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(net)
    apply = lambda p, x: nnx.merge(graphdef, p)(x)
    model = prix.nn.from_jax(apply, params, example).make_private(src=0)
    return model(
        prix.array(np.ones((1, 4), dtype=np.float32), src=1)
    ).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

**Flax Linen:**

```python
import flax.linen as fnn
import jax
import jax.numpy as jnp
import numpy as np
import prix


def worker():
    example = jnp.zeros((1, 4))
    net = fnn.Dense(2)
    params = net.init(jax.random.PRNGKey(0), example)
    model = prix.nn.from_jax(net.apply, params, example).make_private(src=0)
    return model(
        prix.array(np.ones((1, 4), dtype=np.float32), src=1)
    ).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

**Equinox:** split the arrays from the static structure.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import prix


def worker():
    example = jnp.zeros((4,))
    net = eqx.nn.Linear(4, 2, key=jax.random.PRNGKey(0))
    params, static = eqx.partition(net, eqx.is_array)
    apply = lambda p, x: eqx.combine(p, static)(x)
    model = prix.nn.from_jax(apply, params, example).make_private(src=0)
    return model(prix.array(np.ones(4, dtype=np.float32), src=1)).reconstruct()


if __name__ == "__main__":
    print(prix.run(worker, world_size=2))
```

## What converts

- **Arithmetic:** add, sub, mul, div, neg, integer_pow, square, max / min (ReLU patterns), `dot_general` (any contraction and batch dimensions), `conv_general_dilated` (any layout).
- **Nonlinear:** exp, log, logistic, tanh, erf, erfc, rsqrt, sqrt, comparisons, select_n.
- **Reductions:** reduce_sum, reduce_max, reduce_min (secure max), cumsum.
- **Structure:** reshape, transpose, broadcast_in_dim, squeeze, expand_dims, concatenate, slice, pad, rev, gather / dynamic_slice with public indices, convert_element_type, stop_gradient.
- **Calls:** jit, pjit, closed_call, custom_jvp_call and custom_vjp_call are evaluated recursively.

`jax.nn.relu`, `silu`, `sigmoid` and `gelu` are recognised by name and use the active mode's approximations. Written-out softmax (`jax.nn.softmax`) and exact GeLU are also recognised. Computations on public values only (shapes, index arithmetic, constants) run as ordinary JAX. Unsupported primitives raise `NotImplementedError` naming the primitive, so a model is either converted faithfully or not at all.

## Limits

- **Shapes are fixed** by the example inputs. Convert again for a different input shape.
- **Closed-over arrays are treated as weights** and secret-shared. Pass `private_consts=False` if they are public.
- **`jax.nn.gelu(approximate=True)`** is evaluated as exact GeLU; they differ by at most 3e-4.
- **Mask constants** (`-inf`, `finfo.min`, ...) are replaced by the mode's safe mask value. SHAFT's ODE softmax only honours masks passed through `prix.Array.softmax(mask=...)`, which traced `where` masks are not.
- **A bare `exp` of positive inputs** follows the mode's `exp`, and LUT presets tabulate `x <= 0` only.

## What changes under MPC

- **Every value has an owner.** `src` says which party provides an array or the weights. Only that party's values are shared, so in a deployment the other parties can use placeholder weights of the same shape.
- **Opening a value reveals it.** `.reconstruct()` is a disclosure, so avoid it on intermediate values.
- **`jax.jit`, `jax.grad` and `jax.vmap` don't apply to `prix.Array`.** Protocols are already compiled to XLA kernels. Use `loss.backward()` or `prix.value_and_grad` for gradients, and see the [Quickstart](quickstart.md#7-private-training-backward-prixoptim) for training.
- **No secret-dependent control flow.** Tracing already rules out branching on traced values. Use `jnp.where`, which converts, or `prix.where`.
- **Values are fixed-point.** The default is 16 fractional bits in a 64-bit ring, so results are approximate. `jax_enable_x64` is switched on at `import prix`, which affects other JAX code in the process.
- **Nonlinearities have valid input ranges.** Outside them, table-based modes return silently wrong values and nothing is checked at run time. See [valid input ranges](modes_and_configuration.md).
- **Workers must be module-level.** Once JAX is live in the parent, `prix.run` starts parties with `spawn`, so define worker functions at module level and call them under `if __name__ == "__main__":`.

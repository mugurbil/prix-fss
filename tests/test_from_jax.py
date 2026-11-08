#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.nn.from_jax: plain-JAX models evaluated privately match JAX."""

import functools
import unittest

import numpy as np

import prix


def _init(seed, *shapes, scale=0.5):
    rng = np.random.default_rng(seed)
    return [
        rng.uniform(-scale, scale, size=s).astype(np.float32) for s in shapes
    ]


def _models():
    import jax
    import jax.numpy as jnp

    def mlp(p, x):
        h = jax.nn.gelu(x @ p["w1"] + p["b1"], approximate=False)
        h = jax.nn.relu(h) + 0.1 * jax.nn.silu(h)
        return jax.nn.sigmoid(h @ p["w2"] + p["b2"])

    def cnn(p, x):  # Flax layout: NHWC images, HWIO kernels
        y = jax.lax.conv_general_dilated(
            x,
            p["k"],
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        y = jnp.where(
            y > 0, y, 0.1 * y
        )  # leaky ReLU through select_n with a secret predicate
        return jnp.mean(y, axis=(1, 2)) @ p["w"]

    def attn(
        p, x
    ):  # one pre-LN causal attention block with inline softmax and LayerNorm
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        h = (x - m) * jax.lax.rsqrt(v + 1e-5) * p["g"]
        q, k, vv = h @ p["wq"], h @ p["wk"], h @ p["wv"]
        s = jnp.einsum("btd,bsd->bts", q, k) / np.sqrt(q.shape[-1])
        t = x.shape[1]
        s = jnp.where(jnp.tril(jnp.ones((t, t), bool)), s, -30.0)
        a = jax.nn.softmax(s, axis=-1)
        return x + jnp.einsum("bts,bsd->btd", a, vv) @ p["wo"]

    def embed(
        p, ids_dummy, x
    ):  # public-index gather (an embedding lookup) + secret input
        return jnp.take(p["emb"], jnp.array([3, 0, 3]), axis=0) + x

    d = 6
    return {
        "mlp": (
            mlp,
            dict(
                zip(
                    ["w1", "b1", "w2", "b2"],
                    _init(0, (4, 8), (8,), (8, 3), (3,)),
                    strict=True,
                )
            ),
            [(2, 4)],
            2e-2,
        ),
        "cnn": (
            cnn,
            dict(zip(["k", "w"], _init(1, (3, 3, 2, 4), (4, 3)), strict=True)),
            [(2, 5, 5, 2)],
            3e-2,
        ),
        "attn": (
            attn,
            dict(
                zip(
                    ["g", "wq", "wk", "wv", "wo"],
                    _init(2, (d,), (d, d), (d, d), (d, d), (d, d)),
                    strict=True,
                )
            ),
            [(1, 5, d)],
            4e-2,
        ),
        "embed": (embed, {"emb": _init(3, (5, 4))[0]}, [(3,), (3, 4)], 1e-3),
    }


def _party(name):
    import jax.numpy as jnp

    fn, params, shapes, _ = _models()[name]
    xs = [
        np.random.default_rng(10 + i).uniform(-1, 1, size=s).astype(np.float32)
        for i, s in enumerate(shapes)
    ]
    ref = np.asarray(fn(params, *[jnp.asarray(x) for x in xs]))
    model = prix.nn.from_jax(fn, params, *xs).make_private(src=0)
    y = model(*[prix.array(x, src=1) for x in xs])
    return np.asarray(y.reconstruct()), ref


def _train_party():
    import jax

    fn, params, shapes, _ = _models()["mlp"]
    x = (
        np.random.default_rng(0)
        .uniform(-1, 1, size=shapes[0])
        .astype(np.float32)
    )
    model = prix.nn.from_jax(fn, params, x).make_private(src=0)
    model.train()
    (model(prix.array(x, src=1)) * 1.0).sum().backward()
    got = [np.asarray(p.grad.reconstruct()) for p in model.parameters()]
    leaves = jax.tree_util.tree_leaves(params)
    ref = jax.grad(
        lambda ps: fn(
            jax.tree_util.tree_unflatten(
                jax.tree_util.tree_structure(params), ps
            ),
            x,
        ).sum()
    )([np.asarray(lf, np.float64) for lf in leaves])
    return got, [np.asarray(r) for r in ref]


def _run(fn, mode="crypten"):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        return prix.run(fn, world_size=2, timeout=900)


class TestFromJax(unittest.TestCase):
    def test_models_crypten(self):
        for name in ("mlp", "cnn", "attn", "embed"):
            y, ref = _run(functools.partial(_party, name))
            tol = _models_tol(name)
            np.testing.assert_allclose(
                y, ref, atol=tol * (1 + np.abs(ref).max()), err_msg=name
            )

    def test_models_default(self):
        for name in ("mlp", "attn"):
            y, ref = _run(functools.partial(_party, name), mode="default")
            tol = 2 * _models_tol(name)
            np.testing.assert_allclose(
                y,
                ref,
                atol=tol * (1 + np.abs(ref).max()),
                err_msg=f"default/{name}",
            )

    def test_training_gradients(self):
        got, ref = _run(_train_party)
        for g, r in zip(got, ref, strict=True):
            np.testing.assert_allclose(g, r, atol=3e-2 * (1 + np.abs(r).max()))

    def test_unsupported(self):
        self.assertIn("fft", _run(_unsupported_party))


def _odd(p, x):
    import jax.numpy as jnp

    return jnp.fft.fft(x @ p).real


def _unsupported_party():
    m = prix.nn.from_jax(
        _odd, np.ones((3, 3), np.float32), np.ones((2, 3), np.float32)
    ).make_private(src=0)
    try:
        m(prix.array(np.ones((2, 3), np.float32), src=1))
    except NotImplementedError as e:
        return str(e)
    return ""


try:
    import flax  # noqa: F401

    HAVE_FLAX = True
except ImportError:
    HAVE_FLAX = False


def _flax_party():
    import flax.linen as fnn
    import jax
    import jax.numpy as jnp

    class Net(fnn.Module):
        @fnn.compact
        def __call__(self, x):
            h = fnn.LayerNorm()(x)
            h = fnn.MultiHeadDotProductAttention(
                num_heads=2, deterministic=True
            )(h, h)
            x = x + h
            h = fnn.gelu(fnn.Dense(16)(fnn.LayerNorm()(x)), approximate=False)
            return x + fnn.Dense(8)(h)

    x = (
        np.random.default_rng(0)
        .uniform(-1, 1, size=(1, 5, 8))
        .astype(np.float32)
    )
    net = Net()
    params = net.init(jax.random.PRNGKey(0), jnp.asarray(x))
    ref = np.asarray(net.apply(params, jnp.asarray(x)))
    model = prix.nn.from_jax(net.apply, params, x).make_private(src=0)
    return np.asarray(model(prix.array(x, src=1)).reconstruct()), ref


@unittest.skipUnless(HAVE_FLAX, "needs flax")
class TestFromFlax(unittest.TestCase):
    def test_flax_transformer_block(self):
        y, ref = _run(_flax_party, mode="default")
        np.testing.assert_allclose(y, ref, atol=4e-2 * (1 + np.abs(ref).max()))


def _nnx_party():
    from flax import nnx
    import jax.numpy as jnp

    x = np.random.default_rng(0).uniform(-1, 1, size=(3, 6)).astype(np.float32)

    class Net(nnx.Module):
        def __init__(self, rngs):
            self.fc1 = nnx.Linear(6, 8, rngs=rngs)
            self.fc2 = nnx.Linear(8, 4, rngs=rngs)

        def __call__(self, xx):
            return self.fc2(nnx.gelu(self.fc1(xx), approximate=False))

    graphdef, params = nnx.split(Net(nnx.Rngs(0)))

    def fn(p, xx):
        return nnx.merge(graphdef, p)(xx)

    ref = np.asarray(fn(params, jnp.asarray(x)))
    model = prix.nn.from_jax(fn, params, x).make_private(src=0)
    return np.asarray(model(prix.array(x, src=1)).reconstruct()), ref


@unittest.skipUnless(HAVE_FLAX, "needs flax")
class TestFromFlaxNnx(unittest.TestCase):
    def test_nnx_mlp(self):
        y, ref = _run(_nnx_party, mode="default")
        np.testing.assert_allclose(y, ref, atol=3e-2 * (1 + np.abs(ref).max()))


try:
    import equinox  # noqa: F401

    HAVE_EQX = True
except ImportError:
    HAVE_EQX = False


def _eqx_party():
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    x = np.random.default_rng(0).uniform(-1, 1, size=(3, 6)).astype(np.float32)
    mlp = eqx.nn.MLP(
        6, 4, 8, 2, activation=jax.nn.relu, key=jax.random.PRNGKey(0)
    )
    params, static = eqx.partition(mlp, eqx.is_array)

    def fn(p, xx):
        return jax.vmap(eqx.combine(p, static))(xx)

    ref = np.asarray(fn(params, jnp.asarray(x)))
    model = prix.nn.from_jax(fn, params, x).make_private(src=0)
    return np.asarray(model(prix.array(x, src=1)).reconstruct()), ref


@unittest.skipUnless(HAVE_EQX, "needs equinox")
class TestFromEquinox(unittest.TestCase):
    def test_equinox_mlp(self):
        y, ref = _run(_eqx_party, mode="default")
        np.testing.assert_allclose(y, ref, atol=3e-2 * (1 + np.abs(ref).max()))


def _models_tol(name):
    return {"mlp": 2e-2, "cnn": 3e-2, "attn": 4e-2, "embed": 1e-3}[name]


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.autograd: every backward rule against jax.grad on the plaintext."""

import functools
import unittest
import zlib

import jax
import jax.numpy as jnp
import numpy as np

import prix

jax.config.update("jax_enable_x64", True)


def _xent(z, t):
    return -jnp.sum(jax.nn.log_softmax(z, axis=-1) * t) / z.shape[0]


def _ln(x, w, b):
    m = jnp.mean(x, -1, keepdims=True)
    v = jnp.mean((x - m) ** 2, -1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * w + b


def _conv(x, k, stride, pad):
    return jax.lax.conv_general_dilated(
        x,
        k,
        (stride, stride),
        [(pad, pad), (pad, pad)],
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )


def _maxpool(x):
    return jax.lax.reduce_window(
        x, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID"
    )


def _avgpool(x):
    return (
        jax.lax.reduce_window(
            x, 0.0, jax.lax.add, (1, 1, 2, 2), (1, 1, 2, 2), "VALID"
        )
        / 4.0
    )


_IDX = np.array([2, 0, 2])
_GIDX = np.array([[0, 1, 1, 3], [2, 2, 0, 1], [3, 0, 0, 0]])
_A = np.linspace(-1, 1, 12).reshape(4, 3).astype(np.float32)

# name: (prix fn, jnp fn, input specs [(shape, lo, hi)], tolerance)
CASES = {
    "add_mul_bcast": (
        lambda x, y: (x + y) * y - x,
        lambda x, y: (x + y) * y - x,
        [((3, 4), -2, 2), ((1, 4), -2, 2)],
        1e-2,
    ),
    "rsub_neg_scalar": (
        lambda x: (2.0 - x) * 3.0 + (-x),
        lambda x: (2.0 - x) * 3.0 + (-x),
        [((3, 4), -2, 2)],
        1e-2,
    ),
    "matmul": (
        lambda x, w: x @ w,
        lambda x, w: x @ w,
        [((2, 3, 4), -1, 1), ((4, 5), -1, 1)],
        1e-2,
    ),
    "matmul_1d": (
        lambda v, w: v @ w,
        lambda v, w: v @ w,
        [((4,), -1, 1), ((4, 5), -1, 1)],
        1e-2,
    ),
    "rmatmul_public": (
        lambda x: _A @ x,
        lambda x: _A @ x,
        [((3, 2), -1, 1)],
        1e-2,
    ),
    "div": (
        lambda x, y: x / 3.0 + x / y,
        lambda x, y: x / 3.0 + x / y,
        [((3, 4), -2, 2), ((3, 4), 1, 2)],
        2e-2,
    ),
    "square": (lambda x: x.square(), lambda x: x**2, [((3, 4), -2, 2)], 1e-2),
    "sum_mean": (
        lambda x: (
            x.sum(dim=1, keepdim=True) * x.mean(0)
            + x.sum()
            + x.mean(dim=(0, 1))
        ),
        lambda x: x.sum(1, keepdims=True) * x.mean(0) + x.sum() + x.mean(),
        [((3, 4), -1, 1)],
        2e-2,
    ),
    "cumsum": (
        lambda x: x.cumsum(1),
        lambda x: jnp.cumsum(x, 1),
        [((3, 4), -1, 1)],
        1e-2,
    ),
    "shapes": (
        lambda x: (
            x.reshape(4, 3)
            .transpose(0, 1)
            .permute(1, 0)
            .flatten()
            .unsqueeze(0)
            .expand(2, 12)
            .repeat(1, 2)
            .flip(1)
            .roll(3, 1)
        ),
        lambda x: jnp.roll(
            jnp.flip(
                jnp.tile(
                    jnp.broadcast_to(
                        x.reshape(4, 3).T.T.reshape(-1)[None], (2, 12)
                    ),
                    (1, 2),
                ),
                1,
            ),
            3,
            1,
        ),
        [((3, 4), -1, 1)],
        1e-2,
    ),
    "index": (
        lambda x: (
            x[_IDX] * 2.0
            + x.index_select(0, _IDX)
            + x.narrow(1, 1, 2).pad((1, 1))[:3]
            + x.gather(0, _GIDX[:3])
        ),
        lambda x: (
            x[_IDX] * 2.0
            + x[_IDX]
            + jnp.pad(x[:, 1:3], ((0, 0), (1, 1)))[:3]
            + jnp.take_along_axis(x, _GIDX[:3], 0)
        ),
        [((4, 4), -1, 1)],
        1e-2,
    ),
    "cat_stack_split": (
        lambda x, y: (
            prix.cat([x, y], dim=1).sum(0)
            + prix.stack([x, y]).sum(0).sum(0).repeat(2)
            + x.split(2, dim=1)[1].sum()
        ),
        lambda x, y: (
            jnp.concatenate([x, y], 1).sum(0)
            + jnp.tile(jnp.stack([x, y]).sum(0).sum(0), 2)
            + x[:, 2:].sum()
        ),
        [((3, 4), -1, 1), ((3, 4), -1, 1)],
        1e-2,
    ),
    "exp": (lambda x: x.exp(), jnp.exp, [((3, 4), -3, 0)], 3e-2),
    "log": (lambda x: x.log(), jnp.log, [((3, 4), 1, 3)], 3e-2),
    "reciprocal": (
        lambda x: x.reciprocal(),
        lambda x: 1.0 / x,
        [((3, 4), 1, 3)],
        3e-2,
    ),
    "sqrt": (lambda x: x.sqrt(), jnp.sqrt, [((3, 4), 1, 3)], 3e-2),
    "inv_sqrt": (lambda x: x.inv_sqrt(), jax.lax.rsqrt, [((3, 4), 1, 3)], 3e-2),
    "sigmoid": (lambda x: x.sigmoid(), jax.nn.sigmoid, [((3, 4), -3, 3)], 3e-2),
    "tanh": (lambda x: x.tanh(), jnp.tanh, [((3, 4), -2, 2)], 3e-2),
    "erf": (lambda x: x.erf(), jax.scipy.special.erf, [((3, 4), -2, 2)], 3e-2),
    "gelu": (
        lambda x: x.gelu(),
        lambda x: jax.nn.gelu(x, approximate=False),
        [((3, 4), -2, 2)],
        3e-2,
    ),
    "silu": (lambda x: x.silu(), jax.nn.silu, [((3, 4), -3, 3)], 3e-2),
    "relu": (lambda x: x.relu(), jax.nn.relu, [((3, 4), -2, 2)], 1e-2),
    "softmax": (
        lambda x: x.softmax(dim=-1),
        lambda x: jax.nn.softmax(x, -1),
        [((3, 5), -2, 2)],
        3e-2,
    ),
    "log_softmax": (
        lambda x: x.log_softmax(dim=-1),
        lambda x: jax.nn.log_softmax(x, -1),
        [((3, 5), -2, 2)],
        5e-2,
    ),
    "layernorm": (
        lambda x, w, b: _prix_ln(x, w, b),
        _ln,
        [((3, 6), -2, 2), ((6,), 0.5, 1.5), ((6,), -0.5, 0.5)],
        5e-2,
    ),
    "max": (
        lambda x: x.max(dim=1)[0],
        lambda x: jnp.max(x, 1),
        [((3, 5), -2, 2)],
        1e-2,
    ),
    "conv2d": (
        lambda x, k: x.conv2d(k, stride=2, padding=1),
        lambda x, k: _conv(x, k, 2, 1),
        [((2, 2, 5, 5), -1, 1), ((3, 2, 3, 3), -1, 1)],
        2e-2,
    ),
    "conv1d": (
        lambda x, k: x.conv1d(k, padding=1),
        lambda x, k: jax.lax.conv_general_dilated(
            x, k, (1,), [(1, 1)], dimension_numbers=("NCH", "OIH", "NCH")
        ),
        [((2, 2, 6), -1, 1), ((3, 2, 3), -1, 1)],
        2e-2,
    ),
    "pools": (
        lambda x: x.max_pool2d(2) + x.avg_pool2d(2),
        lambda x: _maxpool(x) + _avgpool(x),
        [((1, 2, 4, 4), -2, 2)],
        2e-2,
    ),
    "cross_entropy": (
        lambda z: z.cross_entropy(_T),
        lambda z: _xent(z, _T),
        [((4, 3), -2, 2)],
        3e-2,
    ),
    "bce_logits": (
        lambda z: z.binary_cross_entropy_with_logits(_B),
        lambda z: jnp.mean(jax.nn.softplus(z) - _B * z),
        [((6,), -2, 2)],
        3e-2,
    ),
    "evaluate_embed": (
        lambda w: prix.array(_EIDX, precision=0, src=1).evaluate_embed(w),
        lambda w: w[_EIDX],
        [((7, 5), -1, 1)],
        1e-2,
    ),
}
_T = np.eye(3, dtype=np.float32)[[0, 2, 1, 2]]
_B = np.array([0, 1, 1, 0, 1, 0], dtype=np.float32)
_EIDX = np.array([[2, 0, 2], [6, 2, 1]], dtype=np.int64)


def _prix_ln(x, w, b):
    from prix.approximations import layernorm

    return layernorm(x, w, b, eps=1e-5)


def _inputs(name):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    xs = [
        rng.uniform(lo, hi, size=shape).astype(np.float32)
        for shape, lo, hi in CASES[name][2]
    ]
    return xs, rng


def _party(names):
    out = {}
    for name in names:
        fn = CASES[name][0]
        xs, rng = _inputs(name)
        arrs = [prix.array(x, src=0, requires_grad=True) for x in xs]
        y = fn(*arrs)
        c = rng.uniform(-1, 1, size=np.shape(y.share)).astype(np.float32)
        loss = (y * c).sum()
        loss.backward()
        # The JAX reference is computed here, in the party process:
        # initializing JAX in the test runner would make later fork-based
        # tests deadlock.
        out[name] = (
            [np.asarray(a.grad.reconstruct()) for a in arrs],
            _reference(name),
        )
    return out


def _reference(name):
    _, jfn, specs, _ = CASES[name]
    xs, rng = _inputs(name)
    xs64 = [jnp.asarray(x, dtype=jnp.float64) for x in xs]
    y = jfn(*xs64)
    c = jnp.asarray(
        rng.uniform(-1, 1, size=np.shape(y)).astype(np.float32),
        dtype=jnp.float64,
    )
    grads = jax.grad(
        lambda *a: jnp.sum(jfn(*a) * c), argnums=tuple(range(len(xs)))
    )(*xs64)
    return [np.asarray(g) for g in grads]


def _run(mode, names):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        return prix.run(
            functools.partial(_party, names), world_size=2, timeout=900
        )


NONLINEAR = [
    "exp",
    "log",
    "reciprocal",
    "sqrt",
    "inv_sqrt",
    "sigmoid",
    "tanh",
    "erf",
    "gelu",
    "silu",
    "relu",
    "softmax",
    "log_softmax",
    "layernorm",
    "max",
    "pools",
    "cross_entropy",
    "bce_logits",
    "evaluate_embed",
]
LINEAR = [n for n in CASES if n not in NONLINEAR]


class TestAutograd(unittest.TestCase):
    def _compare(self, got, names, mode, scale=1.0):
        for name in names:
            tol = CASES[name][3] * scale
            grads, refs = got[name]
            for i, (g, r) in enumerate(zip(grads, refs, strict=True)):
                np.testing.assert_allclose(
                    g,
                    r,
                    atol=tol * (1 + np.abs(r).max()),
                    err_msg=f"{mode}/{name}/arg{i}",
                )

    def test_linear_ops(self):
        self._compare(_run("crypten", LINEAR), LINEAR, "crypten")

    def test_nonlinear_crypten(self):
        self._compare(_run("crypten", NONLINEAR), NONLINEAR, "crypten")

    def test_nonlinear_default(self):
        self._compare(
            _run("fusefss", NONLINEAR), NONLINEAR, "fusefss", scale=2.0
        )

    def test_nonlinear_poly(self):
        names = [
            n for n in NONLINEAR if n not in ("log",)
        ]  # poly's log is CrypTen's
        self._compare(_run("poly", names), names, "poly", scale=2.0)


def _misc_party():
    x = prix.array(
        np.array([1.0, -2.0, 3.0], dtype=np.float32), src=0, requires_grad=True
    )
    res = {}
    # Accumulation over two backward passes.
    (x * 2.0).sum().backward()
    (x * 3.0).sum().backward()
    res["accum"] = np.asarray(x.grad.reconstruct())
    # no_grad: no tape.
    with prix.no_grad():
        y = x * 2.0
    res["no_grad"] = (y.requires_grad, y._node is None)
    # detach stops gradients.
    x.grad = None
    z = (x.detach() * x).sum()
    z.backward()
    res["detach"] = np.asarray(x.grad.reconstruct())
    # Inference arrays never record.
    w = prix.array(np.ones(3, dtype=np.float32), src=1)
    res["inference"] = ((w * w)._node is None, (w * w).requires_grad)
    # In-place ops on arrays that require grad are rejected.
    try:
        x.add_(1.0)
        res["inplace"] = False
    except RuntimeError:
        res["inplace"] = True
    # Gradients with respect to discrete embedding indices are rejected.
    idx_grad = prix.array(
        np.array([0, 1], dtype=np.int64),
        precision=0,
        src=0,
        requires_grad=True,
    )
    try:
        idx_grad.evaluate_embed(np.ones((3, 2), dtype=np.float32))
        res["embed_idx_grad"] = False
    except NotImplementedError:
        res["embed_idx_grad"] = True
    return res


class TestAutogradMisc(unittest.TestCase):
    def test_misc(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            r = prix.run(_misc_party, world_size=2, timeout=300)
        np.testing.assert_allclose(r["accum"], [5.0, 5.0, 5.0], atol=1e-3)
        self.assertEqual(r["no_grad"], (False, True))
        np.testing.assert_allclose(r["detach"], [1.0, -2.0, 3.0], atol=1e-3)
        self.assertEqual(r["inference"], (True, False))
        self.assertTrue(r["inplace"])
        self.assertTrue(r["embed_idx_grad"])

    def test_three_parties(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            got = prix.run(
                functools.partial(_party, ["matmul", "relu"]),
                world_size=3,
                timeout=600,
            )
        TestAutograd._compare(
            self, got, ["matmul", "relu"], "crypten/3pc", scale=2.0
        )


if __name__ == "__main__":
    unittest.main()

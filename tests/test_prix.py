#!/usr/bin/env python3

import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix.config import cfg
from prix.encoder import DATATYPE
from prix.encoder import FixedPointEncoder
from prix.launcher import MultiProcessLauncher
from prix.random import PRNGGenerator
from prix.random import chebyshev_series
from prix.random import generate_kbit_random_tensor
from prix.random import generate_permutation
from prix.random import generate_random_ring_element

# Fission reveals permuted plaintext to its evaluator; tests opt in per case.
fission_opt_in = mock.patch.dict(os.environ, {"PRIX_ALLOW_FISSION_REVEAL": "1"})


def _fss_lut_overrides():
    """Overrides of the `fss_lut` variant (benchmarks/variants_ablation)."""
    bench = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "benchmarks"
    )
    if bench not in sys.path:
        sys.path.insert(0, bench)
    from variants_ablation import ABLATION_VARIANTS

    return dict(ABLATION_VARIANTS["fss_lut"][1])


def _run_mpc(fn, world_size=2, evaluator_size=0, cfg_file=None):
    launcher = MultiProcessLauncher(
        world_size, evaluator_size, fn, None, cfg_file=cfg_file
    )
    launcher.start()
    launcher.join()
    launcher.terminate()


def _worker_encoder_and_random():
    enc = FixedPointEncoder(precision_bits=16)
    vals = jnp.array([-3.5, 0.0, 1.25, 42.125], dtype=jnp.float32)
    encoded = enc.encode(vals)
    assert encoded.dtype == DATATYPE
    decoded = enc.decode(encoded)
    np.testing.assert_allclose(np.asarray(decoded), np.asarray(vals), atol=1e-4)

    g1 = PRNGGenerator(seed=12345)
    g2 = PRNGGenerator(seed=12345)
    r1 = generate_random_ring_element((4, 4), generator=g1)
    r2 = generate_random_ring_element((4, 4), generator=g2)
    assert jnp.array_equal(r1, r2)

    kbit = generate_kbit_random_tensor((100,), bitlength=8, generator=g1)
    assert jnp.all((kbit >= 0) & (kbit < 256))

    perm, inv_perm = generate_permutation(16, generator=g1)
    arr = jnp.arange(16)
    assert jnp.array_equal(arr[perm][inv_perm], arr)

    coeffs = chebyshev_series(jnp.tanh, 4.0, 10)
    assert coeffs.shape == (10,)


def _worker_arithmetic():
    x_val = jnp.array([[1.5, -2.0], [0.5, 3.25]], dtype=jnp.float32)
    y_val = jnp.array([[2.0, 4.0], [-1.0, 0.5]], dtype=jnp.float32)

    x = prix.array(x_val, src=0)
    y = prix.array(y_val, src=1)

    np.testing.assert_allclose(x.reconstruct(), x_val, atol=1e-3)
    np.testing.assert_allclose((x + y).reconstruct(), x_val + y_val, atol=1e-3)
    np.testing.assert_allclose((x - y).reconstruct(), x_val - y_val, atol=1e-3)
    np.testing.assert_allclose((-x).reconstruct(), -x_val, atol=1e-3)
    np.testing.assert_allclose((x * y).reconstruct(), x_val * y_val, atol=1e-2)
    np.testing.assert_allclose((x @ y).reconstruct(), x_val @ y_val, atol=1e-2)
    np.testing.assert_allclose(x.square().reconstruct(), x_val**2, atol=1e-2)
    np.testing.assert_allclose((x / 2.0).reconstruct(), x_val / 2.0, atol=1e-3)

    # Reductions & shape manipulations
    np.testing.assert_allclose(x.sum().reconstruct(), jnp.sum(x_val), atol=1e-3)
    np.testing.assert_allclose(
        x.mean(dim=1).reconstruct(), jnp.mean(x_val, axis=1), atol=1e-3
    )
    np.testing.assert_allclose(
        x.var(dim=1, unbiased=False).reconstruct(),
        jnp.var(x_val, axis=1),
        atol=2e-2,
    )
    np.testing.assert_allclose(
        x.cumsum(dim=0).reconstruct(), jnp.cumsum(x_val, axis=0), atol=1e-3
    )
    np.testing.assert_allclose(
        x.trace().reconstruct(), jnp.trace(x_val), atol=1e-3
    )
    np.testing.assert_allclose(
        x.roll(1, dims=0).reconstruct(),
        jnp.roll(x_val, 1, axis=0),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        x.flip(0).reconstruct(), jnp.flip(x_val, axis=0), atol=1e-3
    )

    cat_xy = prix.cat([x, y], dim=0)
    np.testing.assert_allclose(
        cat_xy.reconstruct(),
        jnp.concatenate([x_val, y_val], axis=0),
        atol=1e-3,
    )
    stack_xy = prix.stack([x, y], dim=0)
    np.testing.assert_allclose(
        stack_xy.reconstruct(), jnp.stack([x_val, y_val], axis=0), atol=1e-3
    )
    s0, s1 = cat_xy.split(2, dim=0)
    np.testing.assert_allclose(s0.reconstruct(), x_val, atol=1e-3)
    np.testing.assert_allclose(s1.reconstruct(), y_val, atol=1e-3)


def _worker_binary_and_comparisons():
    a_val = jnp.array([-2.5, 0.0, 1.5, 3.0], dtype=jnp.float32)
    b_val = jnp.array([-1.0, 0.0, 2.0, 1.0], dtype=jnp.float32)

    a = prix.array(a_val)
    b = prix.array(b_val)

    # Binary conversions
    a_bin = a.to(prix.Ptype.binary)
    a_back = a_bin.to(prix.Ptype.arithmetic, precision=a.encoder.precision_bits)
    np.testing.assert_allclose(a_back.reconstruct(), a_val, atol=1e-3)

    # Comparisons
    np.testing.assert_allclose(
        (a < b).reconstruct(), (a_val < b_val).astype(jnp.float32), atol=1e-3
    )
    np.testing.assert_allclose(
        (a <= b).reconstruct(),
        (a_val <= b_val).astype(jnp.float32),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        (a > b).reconstruct(), (a_val > b_val).astype(jnp.float32), atol=1e-3
    )
    np.testing.assert_allclose(
        (a >= b).reconstruct(),
        (a_val >= b_val).astype(jnp.float32),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        (a == b).reconstruct(),
        (a_val == b_val).astype(jnp.float32),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        (a != b).reconstruct(),
        (a_val != b_val).astype(jnp.float32),
        atol=1e-3,
    )

    # Sign, abs, relu, hardtanh, where
    nz_val = jnp.array([-2.5, -0.5, 1.5, 3.0], dtype=jnp.float32)
    nz = prix.array(nz_val)
    np.testing.assert_allclose(
        nz.sign().reconstruct(), jnp.sign(nz_val), atol=1e-3
    )
    np.testing.assert_allclose(
        nz.abs().reconstruct(), jnp.abs(nz_val), atol=1e-2
    )
    np.testing.assert_allclose(
        nz.relu().reconstruct(), jax.nn.relu(nz_val), atol=1e-2
    )
    np.testing.assert_allclose(
        nz.hardtanh(-1.0, 2.0).reconstruct(),
        jnp.clip(nz_val, -1.0, 2.0),
        atol=2e-2,
    )

    cond = a < b
    w = prix.where(cond, a, b)
    np.testing.assert_allclose(
        w.reconstruct(), jnp.where(a_val < b_val, a_val, b_val), atol=2e-2
    )

    # Max, min, argmax, argmin
    mat_val = jnp.array([[1.0, 4.0, 2.0], [5.0, -1.0, 3.0]], dtype=jnp.float32)
    mat = prix.array(mat_val)
    np.testing.assert_allclose(
        mat.max().reconstruct(), jnp.max(mat_val), atol=2e-2
    )
    np.testing.assert_allclose(
        mat.min().reconstruct(), jnp.min(mat_val), atol=2e-2
    )
    max_row, _ = mat.max(dim=1)
    np.testing.assert_allclose(
        max_row.reconstruct(), jnp.max(mat_val, axis=1), atol=2e-2
    )
    argmax_idx = mat.argmax(dim=1, one_hot=False)
    np.testing.assert_allclose(
        argmax_idx.reconstruct(), jnp.argmax(mat_val, axis=1), atol=1e-3
    )


def _worker_approximations():
    pos_val = jnp.array([1.0, 1.5, 2.0, 3.0], dtype=jnp.float32)
    pos = prix.array(pos_val)

    inv_sqrt_val = jnp.array([0.25, 0.5, 1.0, 1.5], dtype=jnp.float32)
    inv_sqrt_in = prix.array(inv_sqrt_val)

    neg_val = jnp.array([-2.0, -1.5, -0.5, -0.1], dtype=jnp.float32)
    neg = prix.array(neg_val)

    x_val = jnp.array([-0.8, -0.4, 0.4, 0.8], dtype=jnp.float32)
    x = prix.array(x_val)

    with cfg.temp_override(
        {"functions.exp.all_neg": True, "functions.exp.bior_size_bits": 8}
    ):
        np.testing.assert_allclose(
            neg.exp().reconstruct(), jnp.exp(neg_val), rtol=0.05, atol=0.05
        )
    with cfg.temp_override(
        {"functions.exp.all_neg": False, "functions.exp.bior_size_bits": 8}
    ):
        np.testing.assert_allclose(
            x.exp().reconstruct(), jnp.exp(x_val), rtol=0.08, atol=0.08
        )
    np.testing.assert_allclose(
        pos.log().reconstruct(), jnp.log(pos_val), rtol=0.05, atol=0.05
    )
    np.testing.assert_allclose(
        pos.reciprocal().reconstruct(), 1.0 / pos_val, rtol=0.05, atol=0.05
    )
    np.testing.assert_allclose(
        pos.sqrt().reconstruct(), jnp.sqrt(pos_val), rtol=0.05, atol=0.05
    )
    np.testing.assert_allclose(
        inv_sqrt_in.inv_sqrt().reconstruct(),
        1.0 / jnp.sqrt(inv_sqrt_val),
        rtol=0.05,
        atol=0.05,
    )
    np.testing.assert_allclose(
        x.sigmoid().reconstruct(),
        jax.nn.sigmoid(x_val),
        rtol=0.05,
        atol=0.05,
    )
    np.testing.assert_allclose(
        x.tanh().reconstruct(), jnp.tanh(x_val), rtol=0.05, atol=0.05
    )
    np.testing.assert_allclose(
        x.erf().reconstruct(),
        jax.scipy.special.erf(x_val),
        rtol=0.05,
        atol=0.05,
    )
    np.testing.assert_allclose(
        x.gelu().reconstruct(),
        jax.nn.gelu(x_val, approximate=False),
        rtol=0.1,
        atol=0.1,
    )
    with cfg.temp_override({"functions.silu.bior_size_bits": 7}):
        np.testing.assert_allclose(
            x.silu().reconstruct(), jax.nn.silu(x_val), rtol=0.08, atol=0.08
        )
    np.testing.assert_allclose(
        x.sin().reconstruct(), jnp.sin(x_val), rtol=0.05, atol=0.05
    )
    np.testing.assert_allclose(
        x.cos().reconstruct(), jnp.cos(x_val), rtol=0.05, atol=0.05
    )

    sm = x.softmax(dim=0).reconstruct()
    np.testing.assert_allclose(
        sm, jax.nn.softmax(x_val, axis=0), rtol=0.05, atol=0.03
    )
    lsm = x.log_softmax(dim=0).reconstruct()
    np.testing.assert_allclose(
        lsm, jax.nn.log_softmax(x_val, axis=0), rtol=0.08, atol=0.08
    )

    # Power, norm, and 2D pooling
    np.testing.assert_allclose(pos.pow(2).reconstruct(), pos_val**2, atol=2e-2)
    np.testing.assert_allclose(pos.pow(3).reconstruct(), pos_val**3, atol=5e-2)
    np.testing.assert_allclose(x.pow(5).reconstruct(), x_val**5, atol=2e-2)
    np.testing.assert_allclose(
        x.norm(p=2, dim=0).reconstruct(),
        jnp.linalg.norm(x_val, ord=2, axis=0),
        atol=5e-2,
    )
    img_val = jnp.arange(16, dtype=jnp.float32).reshape(1, 1, 4, 4) / 4.0 - 1.5
    img = prix.array(img_val)
    ap = img.avg_pool2d(2, stride=2).reconstruct()
    aap = img.adaptive_avg_pool2d((2, 2)).reconstruct()
    np.testing.assert_allclose(
        ap, jnp.array([[[[-0.875, -0.375], [1.125, 1.625]]]]), atol=1e-2
    )
    np.testing.assert_allclose(aap, ap, atol=1e-2)
    mp = img.max_pool2d(2, stride=2, padding=1).reconstruct()
    np.testing.assert_allclose(
        mp,
        jnp.array(
            [[[[-1.5, -1.0, -0.75], [0.5, 1.0, 1.25], [1.5, 2.0, 2.25]]]]
        ),
        atol=2e-2,
    )

    ln_in_val = jnp.array(
        [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 1.0, 2.0]], dtype=jnp.float32
    )
    ln_in = prix.array(ln_in_val)
    ln_out = ln_in.layernorm().reconstruct()
    mean = jnp.mean(ln_in_val, axis=-1, keepdims=True)
    var = jnp.var(ln_in_val, axis=-1, keepdims=True)
    ln_ref = (ln_in_val - mean) / jnp.sqrt(var + 1e-5)
    np.testing.assert_allclose(ln_out, ln_ref, rtol=0.05, atol=0.05)


def _worker_fission():
    x_val = jnp.array(
        [[-1.0, 0.5, 1.5, 2.0], [0.2, -0.5, 1.0, 0.8]], dtype=jnp.float32
    )
    x = prix.array(x_val)

    np.testing.assert_allclose(x.exp().reconstruct(), jnp.exp(x_val), atol=2e-2)
    np.testing.assert_allclose(
        x.gelu().reconstruct(),
        jax.nn.gelu(x_val, approximate=False),
        atol=2e-2,
    )
    np.testing.assert_allclose(
        x.silu().reconstruct(), jax.nn.silu(x_val), atol=2e-2
    )
    np.testing.assert_allclose(
        x.tanh().reconstruct(), jnp.tanh(x_val), atol=2e-2
    )
    np.testing.assert_allclose(
        x.softmax(dim=-1).reconstruct(),
        jax.nn.softmax(x_val, axis=-1),
        atol=2e-2,
    )

    ln_out = x.layernorm().reconstruct()
    mean = jnp.mean(x_val, axis=-1, keepdims=True)
    var = jnp.var(x_val, axis=-1, keepdims=True)
    ln_ref = (x_val - mean) / jnp.sqrt(var + 1e-5)
    np.testing.assert_allclose(ln_out, ln_ref, atol=5e-2)


def _worker_online_dealer():
    assert prix.get_dealer().NAME == "online"
    x_val = jnp.array([[1.5, -2.0], [0.5, 3.0]], dtype=jnp.float32)
    y_val = jnp.array([[2.0, 1.0], [-1.0, 2.0]], dtype=jnp.float32)

    x = prix.array(x_val)
    y = prix.array(y_val)

    np.testing.assert_allclose((x * y).reconstruct(), x_val * y_val, atol=1e-2)
    np.testing.assert_allclose((x @ y).reconstruct(), x_val @ y_val, atol=1e-2)
    np.testing.assert_allclose(x.square().reconstruct(), x_val**2, atol=1e-2)
    np.testing.assert_allclose(
        (x < y).reconstruct(), (x_val < y_val).astype(jnp.float32), atol=1e-3
    )
    np.testing.assert_allclose(
        x.gelu().reconstruct(),
        jax.nn.gelu(x_val, approximate=False),
        atol=0.1,
    )
    with cfg.temp_override({"functions.gelu.method": "fourier"}):
        np.testing.assert_allclose(
            x.gelu().reconstruct(),
            jax.nn.gelu(x_val, approximate=False),
            atol=5e-2,
        )


def _worker_shaft_and_poly():
    x_val = jnp.array([-3.5, -1.5, -0.5, 0.0, 0.5, 1.5, 3.5], dtype=jnp.float32)
    x = prix.array(x_val)

    # SHAFT Fourier-series approximations
    with cfg.temp_override({"functions.gelu.method": "fourier"}):
        np.testing.assert_allclose(
            x.gelu().reconstruct(),
            jax.nn.gelu(x_val, approximate=False),
            atol=3e-2,
        )
    with cfg.temp_override({"functions.silu.method": "fourier"}):
        np.testing.assert_allclose(
            x.silu().reconstruct(), jax.nn.silu(x_val), atol=4e-2
        )
    with cfg.temp_override({"functions.erf.method": "fourier"}):
        np.testing.assert_allclose(
            x.erf().reconstruct(), jax.scipy.special.erf(x_val), atol=6e-2
        )
    with cfg.temp_override({"functions.sigmoid_tanh.method": "fourier"}):
        np.testing.assert_allclose(
            x.tanh().reconstruct(), jnp.tanh(x_val), atol=6e-2
        )
        np.testing.assert_allclose(
            x.sigmoid().reconstruct(), jax.nn.sigmoid(x_val), atol=6e-2
        )

    # Piecewise polynomial approximations (PUMA / Nimbus)
    with cfg.temp_override({"functions.gelu.method": "poly"}):
        np.testing.assert_allclose(
            x.gelu().reconstruct(),
            jax.nn.gelu(x_val, approximate=False),
            atol=2e-2,
        )
    with cfg.temp_override({"functions.silu.method": "poly"}):
        np.testing.assert_allclose(
            x.silu().reconstruct(), jax.nn.silu(x_val), atol=3e-2
        )
    with cfg.temp_override({"functions.sigmoid_tanh.method": "poly"}):
        np.testing.assert_allclose(
            x.tanh().reconstruct(), jnp.tanh(x_val), atol=2e-2
        )
        np.testing.assert_allclose(
            x.sigmoid().reconstruct(), jax.nn.sigmoid(x_val), atol=2e-2
        )
    with cfg.temp_override({"functions.erf.method": "poly"}):
        np.testing.assert_allclose(
            x.erf().reconstruct(), jax.scipy.special.erf(x_val), atol=2e-2
        )
    exp_val = jnp.array(
        [-4.0, -2.0, -0.5, 0.0, 0.5, 1.5, 2.0], dtype=jnp.float32
    )
    exp_in = prix.array(exp_val)
    with cfg.temp_override(
        {"functions.exp.method": "poly", "functions.exp.all_neg": False}
    ):
        np.testing.assert_allclose(
            exp_in.exp().reconstruct(), jnp.exp(exp_val), atol=3e-2
        )
    neg_exp_val = jnp.array([-4.0, -2.0, -1.0, -0.2, 0.0], dtype=jnp.float32)
    neg_exp_in = prix.array(neg_exp_val)
    with cfg.temp_override(
        {"functions.exp.method": "poly", "functions.exp.all_neg": True}
    ):
        np.testing.assert_allclose(
            neg_exp_in.exp().reconstruct(), jnp.exp(neg_exp_val), atol=3e-2
        )

    # SHAFT constant-round ODE softmax
    sm_val = jnp.array(
        [[-1.0, 0.0, 1.0, 2.0], [0.5, 1.5, -0.5, 0.0]], dtype=jnp.float32
    )
    sm_in = prix.array(sm_val)
    with cfg.temp_override({"functions.softmax.method": "ode"}):
        sm_out = sm_in.softmax(dim=-1).reconstruct()
    np.testing.assert_allclose(
        sm_out, jax.nn.softmax(sm_val, axis=-1), atol=5e-2
    )


def _worker_nn_and_llms():
    from examples.llms.models.bert import BertModel
    from examples.llms.models.gpt2 import GPT
    from examples.llms.models.llama import Llama
    from examples.llms.models.modern_bert import ModernBertModel

    # Basic nn layers
    lin = prix.nn.Linear(4, 3)
    x_plain = jnp.ones((2, 4), dtype=jnp.float32) * 0.25
    plain_out = lin(x_plain)
    lin.make_private()
    x = prix.array(x_plain)
    out = lin(x)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out.reconstruct(), plain_out, atol=1e-2)

    # Small BERT forward pass
    bert = BertModel(
        vocab_size=16, emb_size=8, seq_len=4, n_heads=2, n_layers=1, full=False
    ).make_private()
    x_emb = prix.array(jnp.ones((1, 4, 8), dtype=jnp.float32) * 0.1)
    y_bert = bert(x_emb).reconstruct()
    assert y_bert.shape == (1, 4, 8) and bool(jnp.all(jnp.isfinite(y_bert)))

    # Small GPT forward pass
    gpt = GPT(
        embed_dim=8,
        num_heads=2,
        num_blocks=1,
        vocab_size=16,
        seq_len=4,
        full=False,
    ).make_private()
    y_gpt = gpt(x_emb).reconstruct()
    assert y_gpt.shape == (1, 4, 8) and bool(jnp.all(jnp.isfinite(y_gpt)))

    # Small ModernBert forward pass
    mbert = ModernBertModel(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        seq_len=4,
        n_heads=2,
        n_layers=1,
        full=False,
    ).make_private()
    y_mbert = mbert(x_emb).reconstruct()
    assert y_mbert.shape == (1, 4, 8) and bool(jnp.all(jnp.isfinite(y_mbert)))

    # Small Llama forward pass
    llama = Llama(
        embed_dim=8,
        head_dim=2,
        n_layers=1,
        n_kv_heads=2,
        vocab_size=16,
        multiple_of=4,
        ffn_dim_multiplier=1.0,
        seq_len=4,
        full=False,
        cache=True,
    ).make_private()
    y_llama = llama(x_emb).reconstruct()
    assert y_llama.shape == (1, 4, 8) and bool(jnp.all(jnp.isfinite(y_llama)))


def _worker_ergonomics(scale):
    z = prix.zeros(2, 3)
    o = prix.ones(2, 3)
    f = prix.full((2, 3), scale)
    a = prix.arange(3)
    e = prix.eye(3)
    np.testing.assert_allclose(z.reconstruct(), np.zeros((2, 3)), atol=1e-3)
    np.testing.assert_allclose(o.reconstruct(), np.ones((2, 3)), atol=1e-3)
    np.testing.assert_allclose(
        f.reconstruct(), np.full((2, 3), scale), atol=1e-3
    )
    np.testing.assert_allclose(
        a.reconstruct(), np.arange(3, dtype=np.float32), atol=1e-3
    )
    np.testing.assert_allclose(
        e.reconstruct(), np.eye(3, dtype=np.float32), atol=1e-3
    )
    return (o + f).gelu().reconstruct()


@prix.mpc.run_multiprocess(world_size=2, mode="shaft")
def _decorated_shaft_worker():
    x = prix.array([-1.0, 0.0, 1.0])
    return x.gelu().reconstruct()


class TestPrix(unittest.TestCase):
    def test_01_encoder_and_random(self):
        _run_mpc(_worker_encoder_and_random)

    def test_02_arithmetic_ops(self):
        _run_mpc(_worker_arithmetic)

    def test_03_binary_and_comparisons(self):
        _run_mpc(_worker_binary_and_comparisons)

    def test_04_wavelet_luts(self):
        # fss with first-order spline FSS LUTs (the fss_lut variant), whose
        # exp also takes positive inputs
        import yaml

        with open(cfg.resolve_config_path("fss")) as f:
            preset = yaml.safe_load(f)
        for key, val in _fss_lut_overrides().items():
            node = preset
            *path, leaf = key.split(".")
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = val
        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False
        ) as f:
            yaml.safe_dump(preset, f)
            lut_cfg = f.name
        try:
            _run_mpc(_worker_approximations, cfg_file=lut_cfg)
        finally:
            os.remove(lut_cfg)

    def test_05_approximations(self):
        approx_cfg = cfg.resolve_config_path("crypten")
        _run_mpc(_worker_approximations, cfg_file=approx_cfg)

    @fission_opt_in
    def test_06_fission_evaluator(self):
        fission_cfg = cfg.resolve_config_path("fission")
        _run_mpc(
            _worker_fission,
            world_size=2,
            evaluator_size=1,
            cfg_file=fission_cfg,
        )

    def test_07_online_dealer(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False
        ) as f:
            fss_cfg = cfg.resolve_config_path("fss")
            with open(fss_cfg) as src:
                content = src.read()
            f.write(content)
            dealer_cfg = f.name
        try:
            _run_mpc(
                _worker_online_dealer,
                world_size=2,
                evaluator_size=0,
                cfg_file=dealer_cfg,
            )
        finally:
            if os.path.exists(dealer_cfg):
                os.remove(dealer_cfg)

    @fission_opt_in
    def test_08_nn_and_llms(self):
        fission_cfg = cfg.resolve_config_path("fission")
        _run_mpc(
            _worker_nn_and_llms,
            world_size=2,
            evaluator_size=1,
            cfg_file=fission_cfg,
        )

    def test_09_shaft_and_poly(self):
        shaft_cfg = cfg.resolve_config_path("shaft")
        _run_mpc(_worker_shaft_and_poly, cfg_file=shaft_cfg)

    def test_11_launch_after_jax_initialized(self):
        # Regression test: forking after the parent's XLA runtime has done real
        # work can deadlock the children. 'auto' must detect this and fall back
        # to 'spawn', and the spawn path must support closures and propagate
        # the parent's config.
        from prix.launcher import _resolve_start_method

        x = jnp.ones((512, 512), dtype=jnp.float32)
        (x @ x).block_until_ready()
        self.assertEqual(_resolve_start_method("auto"), "spawn")
        self.assertEqual(_resolve_start_method("fork"), "fork")
        with self.assertRaises(ValueError):
            _resolve_start_method("threads")

        scale = 3.0

        def closure(v):
            a = prix.array(np.array([1.0, -2.0, 0.5], dtype=np.float32))
            return (a * v * scale).relu().reconstruct()

        out = prix.run(closure, 2.0, world_size=2, timeout=180)
        np.testing.assert_allclose(out, [6.0, 0.0, 3.0], atol=1e-3)

        with cfg.temp_override({"functions.gelu.method": "poly"}):
            method = prix.run(
                lambda: prix.cfg.functions.gelu.method,
                world_size=2,
                start_method="spawn",
                timeout=180,
            )
        self.assertEqual(method, "poly")

    @fission_opt_in
    def test_10_researcher_ergonomics(self):
        for mode in ("crypten", "shaft", "curl", "fission"):
            prix.set_mode(mode)
        prix.set_mode("fss")

        out_dec = _decorated_shaft_worker()
        # Verify prix.run with args and auto-evaluator in fission mode
        out_fission = prix.run(
            _worker_ergonomics, 2.5, world_size=2, mode="fission"
        )
        prix.set_mode("fss")

        # Compare against NumPy/erf reference without initializing JAX here.
        def _np_gelu(x):
            x = np.asarray(x, dtype=np.float64)
            return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

        np.testing.assert_allclose(
            out_dec, _np_gelu([-1.0, 0.0, 1.0]), atol=5e-2
        )
        np.testing.assert_allclose(
            out_fission, _np_gelu(np.full((2, 3), 3.5)), atol=5e-2
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

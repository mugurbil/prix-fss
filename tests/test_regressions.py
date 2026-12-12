#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests across presets and features."""

import os
import sys
import unittest

import numpy as np

import prix
import prix.nn as nn


def _large_return():
    # ~800 KB result: the launcher must read the queue before join.
    return prix.array(np.ones(200_000, np.float32)).reconstruct()


def _matmul_1d():
    v = np.array([1.0, 2.0, 3.0], np.float32)
    w = np.array([0.5, -1.0, 2.0], np.float32)
    m = np.arange(6, dtype=np.float32).reshape(3, 2) / 4
    m2 = np.arange(6, dtype=np.float32).reshape(2, 3) / 4
    out = {}
    for name, (a, b) in {"vv": (v, w), "vm": (v, m), "mv": (m2, v)}.items():
        priv = np.asarray((prix.array(a) @ prix.array(b)).reconstruct())
        pub_r = np.asarray(
            (prix.array(a) @ b).reconstruct()
        )  # private @ public
        pub_l = np.asarray(
            (a @ prix.array(b)).reconstruct()
        )  # public @ private
        out[name] = (priv, pub_r, pub_l, a @ b)
    # NumPy array on left of +, -, * must defer to PriX reflected operators.
    for name, fn in {
        "radd": lambda a, b: a + b,
        "rsub": lambda a, b: a - b,
        "rmul": lambda a, b: a * b,
    }.items():
        got = np.asarray(fn(v, prix.array(w)).reconstruct())
        out[name] = (got, got, got, fn(v, w))
    return out


def _mha_vs_plaintext():
    tokens = (np.random.RandomState(1).randn(1, 8, 32) * 0.5).astype(np.float32)
    mha = nn.MultiheadAttention(32, 4)
    plain = np.asarray(mha(tokens, tokens, tokens))
    x = prix.array(tokens, src=1)
    return np.asarray(mha.make_private(src=0)(x, x, x).reconstruct()), plain


def _online_dealer_trig_and_rpc():
    assert prix.get_dealer().NAME == "online"
    dealer = prix.get_dealer()
    # The trig-triple mask t is uniform over the whole ring (perfect masking
    # of x - t), and u, v are sin/cos of t mod P*2^f
    t, u, v = dealer.generate_trig_triple((32,), 8.0, 8)
    t_raw = np.asarray(prix.comm.get().all_reduce(t.share))
    # P[all in [0, 2^61)] = 8^-32
    assert np.any((t_raw < 0) | (t_raw >= (1 << 61)))
    u_raw = np.asarray(prix.comm.get().all_reduce(u.share))
    t_mod = (t_raw % (8 << 16)) / 65536.0
    np.testing.assert_allclose(
        u_raw[0] / 65536.0, np.sin(2 * np.pi * t_mod / 8.0), atol=1e-3
    )
    # Verify disallowed RPC is rejected on client before wire send
    rejected = False
    if prix.comm.get().get_rank() == 0:
        try:
            prix.dealer.OnlineDealerClient.get().request(
                "_get_additive_PRSS", "cpu", (4,)
            )
        except ValueError:
            rejected = True
    else:
        rejected = True
    return bool(rejected)


def _sigma_fss_checks():
    c = prix.comm.get()
    c.set_verbosity(True)
    x_np = np.linspace(-6.0, 6.0, 128, dtype=np.float32)
    x = prix.array(x_np, src=0)

    c.reset_communication_stats()
    y = x.relu()
    relu_rounds, relu_bytes = c.comm_rounds, c.comm_bytes
    relu_out = np.asarray(y.reconstruct())

    from prix.approximations import _ltz_and_abs_lt

    c.reset_communication_stats()
    ltz, check, neg_part = _ltz_and_abs_lt(x, 4.0, return_neg_part=True)
    way3_rounds, way3_bytes = c.comm_rounds, c.comm_bytes
    ltz_out = np.asarray(ltz.reconstruct())
    chk_out = np.asarray(check.reconstruct())
    neg_out = np.asarray(neg_part.reconstruct())

    emb = nn.Embedding(64, 16)
    idx_np = np.array([0, 7, 19, 63], dtype=np.int64)
    emb_plain = np.asarray(emb(idx_np))
    idx_enc = prix.array(idx_np, precision=0, src=1)
    emb.make_private(src=0)
    c.reset_communication_stats()
    emb_out = emb(idx_enc)
    emb_bytes = c.comm_bytes
    emb_got = np.asarray(emb_out.reconstruct())

    return {
        "x_np": x_np,
        "relu": (relu_rounds, relu_bytes, relu_out),
        "way3": (way3_rounds, way3_bytes, ltz_out, chk_out, neg_out),
        "emb": (emb_bytes, emb_got, emb_plain),
    }


def _wave_fss_lut_checks():
    c = prix.comm.get()
    c.set_verbosity(True)
    x_np = np.linspace(-3.5, 3.5, 128, dtype=np.float32)
    x = prix.array(x_np, src=0)

    c.reset_communication_stats()
    y_bior = x.gelu()
    bior_rounds, bior_bytes = c.comm_rounds, c.comm_bytes
    bior_out = np.asarray(y_bior.reconstruct())

    with prix.cfg.temp_override(
        {
            "functions.gelu.method": "haar-lut-only",
            "functions.gelu.haar_size_bits": 8,
        }
    ):
        c.reset_communication_stats()
        y_haar = x.gelu()
        haar_rounds, haar_bytes = c.comm_rounds, c.comm_bytes
        haar_out = np.asarray(y_haar.reconstruct())

    return {
        "x_np": x_np,
        "bior": (bior_rounds, bior_bytes, bior_out),
        "haar": (haar_rounds, haar_bytes, haar_out),
    }


def _wave_defer_checks():
    """Deferred bior shift: 2-round LUT, then every kind of consumer."""
    import jax

    c = prix.comm.get()
    c.set_verbosity(True)
    f = int(prix.cfg.encoder.precision_bits)
    rng = np.random.default_rng(3)
    x_np = np.linspace(-3.5, 3.5, 128, dtype=np.float32)
    z_np = rng.uniform(-2, 2, 128).astype(np.float32)
    w_np = rng.uniform(-0.5, 0.5, (128, 8)).astype(np.float32)
    x = prix.array(x_np, src=0)
    z = prix.array(z_np, src=0)
    lin = nn.Linear(128, 8)
    lin_w = np.asarray(jax.device_get(lin.weight))
    lin_b = np.asarray(jax.device_get(lin.bias))
    lin.make_private(src=1)
    lin(x.reshape(1, 128))  # dealer opens the masked weights once, at first use

    def cost(fn):
        c.reset_communication_stats()
        out = fn()
        return c.comm_rounds, c.comm_bytes, out

    r, b, y = cost(x.gelu)
    out = {"x": x_np, "z": z_np, "w": w_np, "lin_w": lin_w, "lin_b": lin_b}
    out["lut"] = (r, b, y.precision - f, np.asarray(y.reconstruct()))
    ref_mul = cost(lambda: z * z)[0]  # rounds of a product at precision f
    for name, fn in (
        ("mul_priv", lambda: y * z),
        ("rmul_priv", lambda: z * y),
        ("mul_pub", lambda: y * 0.5),
        ("matmul_pub", lambda: y.reshape(1, 128) @ w_np),
        ("rmatmul_pub", lambda: w_np.T @ y.reshape(128, 1)),
        ("linear", lambda: lin(y.reshape(1, 128))),
        ("square", lambda: y.square()),
        ("add", lambda: y + z),
        ("cat", lambda: prix.cat([z, y])),
        ("gelu", lambda: y.gelu()),
        ("relu", lambda: y.relu()),
        ("ltz", lambda: y < 0),
    ):
        r, b, v = cost(fn)
        out[name] = (r, b, v.precision, np.asarray(v.reconstruct()))
    out["ref_mul"] = ref_mul
    return out


def _fusefss_fold_checks():
    """Deferred GEMM shift: costs of each consumer of a 2f matmul output."""
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    c = prix.comm.get()
    c.set_verbosity(True)
    rng = np.random.default_rng(11)
    x_np = rng.normal(0, 1, (16, 32)).astype(np.float32)
    w_np = rng.uniform(-0.4, 0.4, (32, 24)).astype(np.float32)
    b_np = rng.uniform(-0.5, 0.5, (24,)).astype(np.float32)
    v_np = rng.uniform(-0.4, 0.4, (24, 8)).astype(np.float32)
    x = prix.array(x_np, src=0)
    w = prix.array(w_np, src=1)
    v = prix.array(v_np, src=1)
    out = {"x": x_np, "w": w_np, "b": b_np, "v": v_np}

    def cost(fn):
        reset_preproc_stats()
        c.reset_communication_stats()
        y = fn()
        return (
            c.comm_rounds,
            c.comm_bytes,
            get_preproc_stats()["bytes"],
            y.precision,
            np.asarray(y.reconstruct()),
        )

    out["h"] = cost(lambda: x @ w + b_np)
    h = x @ w + b_np
    h_pub = x @ w_np
    for name, fn in (
        ("gelu", lambda: (x @ w + b_np).gelu()),
        ("silu_pub", lambda: (x @ w_np).silu()),
        ("h_gelu", lambda: h.gelu()),
        ("h_relu", lambda: h.relu()),
        ("h_matmul", lambda: h @ v),
        ("h_hT", lambda: h @ h.t()),
        ("h_add", lambda: h + h_pub),
        ("h_softmax", lambda: h.softmax(dim=-1)),
    ):
        out[name] = cost(fn)
    return out


def _fusefss_sigma_ars_ignores_worker():
    """Verify `fusefss` under `sigma_ars` ignores `matmul_defer_shift`."""
    from prix.fss import fusefss

    rng = np.random.default_rng(23)
    x_np = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)
    w_np = rng.normal(0.0, 0.5, size=(8, 4)).astype(np.float32)
    z = prix.array(x_np, src=0) @ prix.array(w_np, src=1)
    accepted = fusefss.accepts_input_precision(
        fusefss.params_from_cfg(prix.cfg.functions.gelu),
        32,
        int(prix.cfg.encoder.precision_bits),
    )
    return (
        int(z.precision),
        accepted,
        np.asarray(z.reconstruct()),
        x_np @ w_np,
    )


def _fusefss_checks():
    """FuseFSS DMPF gates: one opening + one truncation per nonlinearity."""
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    c = prix.comm.get()
    c.set_verbosity(True)
    rng = np.random.default_rng(0)
    out = {}
    for name, arr, fn in (
        ("gelu", np.linspace(-6, 6, 256, dtype=np.float32), "gelu"),
        ("silu", np.linspace(-12, 12, 256, dtype=np.float32), "silu"),
        ("sigmoid", np.linspace(-8, 8, 256, dtype=np.float32), "sigmoid"),
        ("tanh", np.linspace(-8, 8, 256, dtype=np.float32), "tanh"),
        ("erf", np.linspace(-6, 6, 256, dtype=np.float32), "erf"),
        ("exp", np.linspace(-20, 0, 256, dtype=np.float32), "exp"),
        ("softmax", rng.normal(0, 3, (4, 64)).astype(np.float32), "softmax"),
    ):
        a = prix.array(arr, src=0)
        reset_preproc_stats()
        c.reset_communication_stats()
        y = a.softmax(dim=-1) if fn == "softmax" else getattr(a, fn)()
        out[name] = (
            arr,
            np.asarray(y.reconstruct()),
            c.comm_rounds,
            c.comm_bytes,
            get_preproc_stats()["bytes"] * 8,
        )
    return out


def _split_nexp_and_dynamic_lut():
    x_np = np.linspace(-6.0, 0.0, 65, dtype=np.float32)
    x = prix.array(x_np, src=0)
    with prix.cfg.temp_override(
        {"functions.exp.method": "split", "functions.exp.all_neg": True}
    ):
        split_out = np.asarray(x.exp().reconstruct())
    # Verify changing lut_max_bits via temp_override updates LUT automatically.
    g_np = np.array([-5.0, 5.0], dtype=np.float32)
    g = prix.array(g_np, src=0)
    with prix.cfg.temp_override({"functions.gelu.lut_max_bits": 2}):
        _ = np.asarray(g.gelu().reconstruct())
    with prix.cfg.temp_override({"functions.gelu.lut_max_bits": 3}):
        g_wide = np.asarray(g.gelu().reconstruct())
    with prix.cfg.temp_override({"functions.gelu.method": "haar"}):
        g_haar = np.asarray(
            prix.array(np.array([-1.0, 0.5, 1.5], np.float32))
            .gelu()
            .reconstruct()
        )
    with prix.cfg.temp_override({"functions.silu.method": "bior-lut-only"}):
        s_blo = np.asarray(
            prix.array(np.array([-1.0, 0.5, 1.5], np.float32))
            .silu()
            .reconstruct()
        )
    return split_out, np.exp(x_np), g_wide, g_haar, s_blo


def _three_party_ops():
    x_np = np.array([-2.0, 0.5, 3.0, 4.0], dtype=np.float32)
    y_np = np.array([1.0, -1.0, 2.0, 0.5], dtype=np.float32)
    div_np = np.array([2, 2, 4, 4], dtype=np.int64)
    x = prix.array(x_np, src=0)
    y = prix.array(y_np, src=1)
    # Non-scalar integer divisor in 3-party mode
    div_out = np.asarray(x.div(div_np).reconstruct())
    return (
        np.asarray((x + y).reconstruct()),
        np.asarray((x * y).reconstruct()),
        np.asarray((x < y).reconstruct()),
        np.asarray(x.relu().reconstruct()),
        div_out,
    )


def _dense_mode_sweep():
    grid = np.linspace(-1.75, 1.75, 64, dtype=np.float32)
    rs = np.random.RandomState(7)
    logits = (rs.randn(4, 16) * 1.5).astype(np.float32)
    ln_in = (rs.randn(4, 16) * 0.8 + 0.5).astype(np.float32)
    x = prix.array(grid, src=0)
    sm = np.asarray(prix.array(logits, src=0).softmax(dim=-1).reconstruct())
    ln = np.asarray(prix.array(ln_in, src=0).layernorm().reconstruct())
    return {
        "grid": grid,
        "logits": logits,
        "ln_in": ln_in,
        "gelu": np.asarray(x.gelu().reconstruct()),
        "silu": np.asarray(x.silu().reconstruct()),
        "sigmoid": np.asarray(x.sigmoid().reconstruct()),
        "tanh": np.asarray(x.tanh().reconstruct()),
        "erf": np.asarray(x.erf().reconstruct()),
        "softmax": sm,
        "layernorm": ln,
    }


class TestRegressions(unittest.TestCase):
    def test_large_return_value(self):
        out = prix.run(_large_return, world_size=2, timeout=180)
        self.assertEqual(out.shape, (200_000,))
        np.testing.assert_allclose(out, 1.0, atol=1e-3)

    def test_matmul_with_1d_operands(self):
        for name, (priv, pub_r, pub_l, ref) in prix.run(
            _matmul_1d, world_size=2, timeout=180
        ).items():
            for got in (priv, pub_r, pub_l):
                self.assertEqual(got.shape, ref.shape, name)
                np.testing.assert_allclose(got, ref, atol=1e-2, err_msg=name)

    def test_run_mode_does_not_change_caller_config(self):
        before = prix.cfg.encoder.lut_indexing
        prix.run(_large_return, world_size=2, mode="curl", timeout=180)
        self.assertEqual(prix.cfg.encoder.lut_indexing, before)

    def test_multihead_attention_matches_plaintext(self):
        for mode in ("wave", "sigma", "shaft"):
            got, plain = prix.run(
                _mha_vs_plaintext, world_size=2, mode=mode, timeout=180
            )
            self.assertEqual(got.shape, plain.shape)
            np.testing.assert_allclose(got, plain, atol=2e-2, err_msg=mode)

    def test_nn_layers_accept_plaintext(self):
        x = np.linspace(-2, 2, 12, dtype=np.float32).reshape(3, 4)
        for layer in (
            nn.ReLU(),
            nn.GELU(),
            nn.SiLU(),
            nn.Tanh(),
            nn.Sigmoid(),
            nn.Softmax(-1),
            nn.LogSoftmax(-1),
            nn.Hardtanh(),
            nn.LayerNorm(4),
        ):
            self.assertEqual(
                np.asarray(layer(x)).shape, x.shape, type(layer).__name__
            )

    def test_online_dealer_hardening_and_trig_triple(self):
        prev_dealer = prix.cfg.mpc.dealer
        try:
            prix.cfg.mpc.dealer = "online"
            rejected = prix.run(
                _online_dealer_trig_and_rpc, world_size=2, timeout=180
            )
            self.assertTrue(rejected)
        finally:
            prix.cfg.mpc.dealer = prev_dealer

    def test_lut_cache_hardening(self):
        import os
        import stat

        from prix.approximations import LookupTables

        cdir = LookupTables._safe_cache_dir()
        st = os.lstat(cdir)
        self.assertTrue(stat.S_ISDIR(st.st_mode))
        self.assertEqual(st.st_mode & 0o077, 0)
        p1 = LookupTables._cache_path(
            "bior", "test", 4, 6, False, function=lambda x: x + 1.0
        )
        p2 = LookupTables._cache_path(
            "bior", "test", 4, 6, False, function=lambda x: x + 2.0
        )
        self.assertNotEqual(p1, p2)

    def test_split_nexp_and_dynamic_lut_override(self):
        split_out, ref, g_wide, g_haar, s_blo = prix.run(
            _split_nexp_and_dynamic_lut,
            world_size=2,
            mode="curl",
            timeout=180,
        )
        np.testing.assert_allclose(split_out, ref, atol=0.07)
        np.testing.assert_allclose(
            g_wide, np.array([0.0, 5.0], dtype=np.float32), atol=0.15
        )
        pts = np.array([-1.0, 0.5, 1.5], dtype=np.float64)
        from scipy.special import erf

        gelu_ref = 0.5 * pts * (1.0 + erf(pts / np.sqrt(2.0)))
        silu_ref = pts / (1.0 + np.exp(-pts))
        # curl's mean-sampled 0th-order GeLU table: 2^5 bins on [-4, 4), so
        # h = 0.25; the points sit on bin edges, where exact-floor indexing
        # is off by up to max|GeLU'| * h / 2 ~ 1.13 * 0.125.
        np.testing.assert_allclose(g_haar, gelu_ref, atol=0.15)
        np.testing.assert_allclose(s_blo, silu_ref, atol=0.15)

    def test_three_party_mpc_and_nonscalar_div(self):
        add_o, mul_o, lt_o, relu_o, div_o = prix.run(
            _three_party_ops, world_size=3, mode="crypten", timeout=180
        )
        x_np = np.array([-2.0, 0.5, 3.0, 4.0], dtype=np.float32)
        y_np = np.array([1.0, -1.0, 2.0, 0.5], dtype=np.float32)
        div_np = np.array([2, 2, 4, 4], dtype=np.float32)
        np.testing.assert_allclose(add_o, x_np + y_np, atol=1e-3)
        np.testing.assert_allclose(mul_o, x_np * y_np, atol=1e-2)
        np.testing.assert_allclose(
            lt_o, (x_np < y_np).astype(np.float32), atol=1e-3
        )
        np.testing.assert_allclose(relu_o, np.maximum(x_np, 0.0), atol=1e-2)
        np.testing.assert_allclose(div_o, x_np / div_np, atol=1e-2)

    def test_dense_accuracy_and_range_invariants_all_modes(self):
        from scipy.special import erf

        for mode, atol in (
            ("curl", 0.08),
            ("wave", 0.08),
            ("sigma", 0.08),
            ("poly", 0.03),
            ("shaft", 0.07),
            ("crypten", 0.08),
        ):
            res = prix.run(
                _dense_mode_sweep, world_size=2, mode=mode, timeout=180
            )
            g = res["grid"].astype(np.float64)
            logits = res["logits"].astype(np.float64)
            ln_in = res["ln_in"].astype(np.float64)
            gelu_ref = 0.5 * g * (1.0 + erf(g / np.sqrt(2.0)))
            silu_ref = g / (1.0 + np.exp(-g))
            sig_ref = 1.0 / (1.0 + np.exp(-g))
            tanh_ref = np.tanh(g)
            erf_ref = erf(g)
            ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            sm_ref = ex / np.sum(ex, axis=-1, keepdims=True)
            ln_ref = (ln_in - ln_in.mean(-1, keepdims=True)) / np.sqrt(
                ln_in.var(-1, keepdims=True) + 1e-5
            )

            gelu_atol = 0.25 if mode in ("curl", "sigma") else atol
            silu_atol = 0.50 if mode in ("curl", "sigma") else atol
            gelu_med_tol = 0.05 if mode in ("curl", "sigma") else 0.03
            silu_med_tol = 0.05 if mode in ("curl", "sigma") else 0.03
            self.assertLess(
                float(np.median(np.abs(res["gelu"] - gelu_ref))),
                gelu_med_tol,
                f"{mode}:gelu_med",
            )
            self.assertLess(
                float(np.median(np.abs(res["silu"] - silu_ref))),
                silu_med_tol,
                f"{mode}:silu_med",
            )
            np.testing.assert_allclose(
                res["gelu"], gelu_ref, atol=gelu_atol, err_msg=f"{mode}:gelu"
            )
            np.testing.assert_allclose(
                res["silu"], silu_ref, atol=silu_atol, err_msg=f"{mode}:silu"
            )
            np.testing.assert_allclose(
                res["sigmoid"], sig_ref, atol=atol, err_msg=f"{mode}:sigmoid"
            )
            # sigma: SIGMA-faithful left-sampled 0th-order tables (tanh uses
            # SIGMA's 14-bit LUT, while erf stays 8-bit with error up to ~0.11).
            np.testing.assert_allclose(
                res["tanh"], tanh_ref, atol=atol, err_msg=f"{mode}:tanh"
            )
            zeroth_atol = 0.12 if mode == "sigma" else atol
            np.testing.assert_allclose(
                res["erf"], erf_ref, atol=zeroth_atol, err_msg=f"{mode}:erf"
            )
            # curl: its one-hot LUT index is truncated with TruncPr, which
            # rounds up with probability equal to the dropped fraction, and
            # exp's bins are 2 wide, so a neighbouring bin moves a large
            # entry by up to ~0.3 (0.28 observed in 40 runs) while the mean
            # error stays near 0.03. The mean is the sensitive check.
            if mode == "curl":
                self.assertLess(
                    float(np.mean(np.abs(res["softmax"] - sm_ref))),
                    0.06,
                    "curl:softmax_mean",
                )
            sm_atol = 0.5 if mode == "curl" else atol
            np.testing.assert_allclose(
                res["softmax"], sm_ref, atol=sm_atol, err_msg=f"{mode}:softmax"
            )
            np.testing.assert_allclose(
                res["layernorm"], ln_ref, atol=atol, err_msg=f"{mode}:layernorm"
            )

            # Range invariants: softmax in [0, 1] (sum ~1); sigmoid in [0, 1].
            self.assertTrue(
                np.all((res["softmax"] >= -0.02) & (res["softmax"] <= 1.02)),
                mode,
            )
            sm_sum_atol = 0.10 if mode == "curl" else 0.06
            np.testing.assert_allclose(
                res["softmax"].sum(axis=-1),
                1.0,
                atol=sm_sum_atol,
                err_msg=f"{mode}:sm_sum",
            )
            self.assertTrue(
                np.all((res["sigmoid"] >= -0.05) & (res["sigmoid"] <= 1.05)),
                mode,
            )
            self.assertTrue(
                np.all((res["tanh"] >= -1.05) & (res["tanh"] <= 1.05)), mode
            )

    def test_packaging_and_config_sync(self):
        import os

        repo_root = os.path.normpath(
            os.path.join(os.path.dirname(prix.__file__), "..")
        )
        pyproject_path = os.path.join(repo_root, "pyproject.toml")
        req_path = os.path.join(repo_root, "requirements.txt")
        if os.path.exists(pyproject_path) and os.path.exists(req_path):
            try:
                import tomllib
            except ImportError:
                tomllib = None
            if tomllib is not None:
                with open(pyproject_path, "rb") as f:
                    pyproject = tomllib.load(f)
                self.assertEqual(
                    pyproject["project"]["version"], prix.__version__
                )
                py_deps = set(pyproject["project"]["dependencies"])
                with open(req_path, encoding="utf-8") as f:
                    req_deps = {
                        line.strip()
                        for line in f
                        if line.strip()
                        and not line.startswith("#")
                        and not line.startswith("pytest")
                    }
                self.assertEqual(py_deps, req_deps)

    def test_sigma_fss_protocol(self):
        for dlr in ("simulated", "online"):
            self._sigma_fss_protocol(dlr)

    def _sigma_fss_protocol(self, dlr):
        res = _run_preset(
            _sigma_fss_checks, "sigma", {"mpc.dealer": dlr}, timeout=180
        )
        x_np = res["x_np"]
        relu_rounds, relu_bytes, relu_out = res["relu"]
        self.assertEqual(relu_rounds, 2)
        self.assertEqual(
            relu_bytes, 128 * 8 + 16
        )  # 8.125 B/elem with 64-to-1 bit packing
        np.testing.assert_allclose(relu_out, np.maximum(x_np, 0.0), atol=1e-4)

        way3_rounds, way3_bytes, ltz_out, chk_out, neg_out = res["way3"]
        self.assertEqual(way3_rounds, 2)
        self.assertEqual(
            way3_bytes, 128 * 8 + 32
        )  # 8.25 B/elem with 2 packed bits/elem
        np.testing.assert_allclose(
            ltz_out, (x_np < 0).astype(np.float32), atol=1e-4
        )
        np.testing.assert_allclose(
            chk_out, (np.abs(x_np) < 4.0).astype(np.float32), atol=1e-4
        )
        np.testing.assert_allclose(neg_out, np.minimum(x_np, 0.0), atol=1e-4)

        emb_bytes, emb_got, emb_plain = res["emb"]
        # Static-weight triple: 4 indices (32B) + 4*64 one-hot (2048B) opened.
        # A real dealer also opens masked W - b once at setup (8192B).
        self.assertEqual(
            emb_bytes,
            4 * 8 + 4 * 64 * 8 + (64 * 16 * 8 if dlr == "online" else 0),
            dlr,
        )
        np.testing.assert_allclose(emb_got, emb_plain, atol=1e-3)

    def test_wave_fss_lut_protocol(self):
        from scipy.special import erf

        for dlr in ("simulated", "online"):
            res = _run_preset(
                _wave_fss_lut_checks,
                "wave",
                {"mpc.dealer": dlr},
                timeout=180,
            )
            x64 = res["x_np"].astype(np.float64)
            gelu_ref = 0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0)))

            bior_rounds, bior_bytes, bior_out = res["bior"]
            # Wave's 2 rounds (8 B R1 + 40 B R2 with GeLU's linear tail,
            # Section 6.2): the preset defers the final >> s into the next
            # product's secure truncation.
            self.assertEqual(bior_rounds, 2, f"{dlr}:bior_rounds")
            self.assertEqual(bior_bytes, 128 * 48, f"{dlr}:bior_bytes")
            np.testing.assert_allclose(
                bior_out, gelu_ref, atol=0.015, err_msg=f"{dlr}:bior_acc"
            )

            haar_rounds, haar_bytes, haar_out = res["haar"]
            self.assertEqual(haar_rounds, 2, f"{dlr}:haar_rounds")
            self.assertEqual(
                haar_bytes, 128 * 24, f"{dlr}:haar_bytes"
            )  # 24 B/elem (8B R1 + 16B R2)
            np.testing.assert_allclose(
                haar_out, gelu_ref, atol=0.03, err_msg=f"{dlr}:haar_acc"
            )

    def test_wave_bior_deferred_shift(self):
        # encoder.lut_defer_shift: Wave's 2 rounds / 48 B per element; the
        # >> s rides on the next product's truncation, and any other consumer
        # pays it first, so every result is at the right scale.
        from scipy.special import erf

        def gelu(v):
            v = v.astype(np.float64)
            return 0.5 * v * (1.0 + erf(v / np.sqrt(2.0)))

        f = int(prix.cfg.encoder.precision_bits)
        results = {}
        for dlr in ("simulated", "online"):
            res = _run_preset(
                _wave_defer_checks,
                "wave",
                {
                    "mpc.dealer": dlr,
                    "encoder.lut_defer_shift": True,
                    "encoder.lut_scale_bits": 8,
                },
                timeout=300,
            )
            results[dlr] = res
            x, z, w = res["x"], res["z"], res["w"].astype(np.float64)
            g = gelu(x)
            rounds, nbytes, extra, y = res["lut"]
            self.assertEqual((rounds, nbytes, extra), (2, 128 * 48, 8), dlr)
            np.testing.assert_allclose(y, g, atol=0.015, err_msg=dlr)
            lin = res["lin_w"].astype(np.float64) @ g + res["lin_b"]
            refs = {
                "mul_priv": (g * z, 0.05),
                "rmul_priv": (g * z, 0.05),
                "mul_pub": (0.5 * g, 0.01),
                "matmul_pub": (g @ w, 0.2),
                "rmatmul_pub": ((w.T @ g)[:, None], 0.2),
                "linear": (lin[None, :], 0.2),
                "square": (g * g, 0.1),
                "add": (g + z, 0.015),
                "cat": (np.concatenate([z, g]), 0.015),
                "gelu": (gelu(g), 0.03),
                "relu": (np.maximum(g, 0), 0.015),
                "ltz": ((g < -0.015).astype(np.float64), None),
            }
            mul_rounds = res["ref_mul"]
            for name, (ref, tol) in refs.items():
                r, _, prec, got = res[name]
                msg = f"{dlr}:{name}"
                if name == "ltz":
                    # |gelu| < tol near its minimum and zero: sign is fuzzy.
                    sure = np.abs(g) > 0.015
                    np.testing.assert_array_equal(
                        got[sure], (g < 0)[sure].astype(np.float64), msg
                    )
                    continue
                np.testing.assert_allclose(
                    got.reshape(ref.shape), ref, atol=tol, err_msg=msg
                )
                if name in (
                    "mul_priv",
                    "rmul_priv",
                    "linear",
                    "matmul_pub",
                    "square",
                ):
                    # The deferred >> s folds into the product's truncation.
                    self.assertEqual(prec, f, msg)
                if name in ("mul_priv", "rmul_priv"):
                    self.assertEqual(r, mul_rounds, msg)
                if name in ("add", "cat"):
                    self.assertEqual(prec, f + 8, msg)  # still deferred
        # A real dealer runs the same online protocol as the simulated one.
        for name, v in results["simulated"].items():
            if isinstance(v, tuple):
                self.assertEqual(v[:3], results["online"][name][:3], name)

    def test_fusefss_folds_gemm_shift(self):
        # encoder.matmul_defer_shift with truncation="prob" (fusefss_prob): a
        # matmul output stays at 2f and the GeLU/SiLU gate reads it directly, so
        # matmul + GeLU costs the gate's 2 rounds and no matmul truncation.
        # Every other consumer pays the one truncation the matmul would have.
        from scipy.special import erf

        def gelu(v):
            return 0.5 * v * (1 + erf(v / np.sqrt(2)))

        results = {}
        for dlr in ("simulated", "online"):
            for fold in (True, False):
                results[dlr, fold] = _run_preset(
                    _fusefss_fold_checks,
                    "fusefss",
                    {
                        "mpc.dealer": dlr,
                        "encoder.truncation": "prob",
                        "encoder.matmul_defer_shift": fold,
                    },
                    timeout=600,
                )
        for dlr in ("simulated", "online"):
            on, off = results[dlr, True], results[dlr, False]
            x, w, b, v = (on[k].astype(np.float64) for k in "xwbv")
            h = x @ w + b
            refs = {
                "h": h,
                "gelu": gelu(h),
                "silu_pub": (x @ w) / (1 + np.exp(-(x @ w))),
                "h_gelu": gelu(h),
                "h_relu": np.maximum(h, 0),
                "h_matmul": h @ v,
                "h_hT": h @ h.T,
                "h_add": h + x @ w,
                "h_softmax": np.exp(h - h.max(-1, keepdims=True))
                / np.exp(h - h.max(-1, keepdims=True)).sum(-1, keepdims=True),
            }
            for name, ref in refs.items():
                msg = f"{dlr}:{name}"
                tol = 0.05 if name == "h_hT" else 0.01
                np.testing.assert_allclose(
                    on[name][4], ref, atol=tol, err_msg=msg
                )
                np.testing.assert_allclose(
                    off[name][4], ref, atol=tol, err_msg=msg
                )
            self.assertEqual(on["h"][3], 32, f"{dlr}: matmul output at 2f")
            self.assertEqual(off["h"][3], 16, dlr)
            self.assertEqual(on["h"][0], off["h"][0] - 1, dlr)
            # matmul + GeLU: one round, 8 B/elem and the truncation key fewer.
            n = 16 * 24
            for name in ("gelu", "silu_pub"):
                msg = f"{dlr}:{name}"
                self.assertEqual(on[name][0], off[name][0] - 1, msg)
                self.assertEqual(on[name][1], off[name][1] - n * 8, msg)
                if (
                    dlr == "simulated"
                ):  # key accounting is the simulated dealer's
                    self.assertLess(on[name][2], off[name][2], msg)
                self.assertEqual(on[name][3], 16, msg)

            # Any other consumer pays the truncation the matmul skipped, so
            # matmul + consumer costs what it did; a following product folds
            # it into its own truncation and saves it.
            def total(res, name):
                return res["h"][0] + res[name][0], res["h"][1] + res[name][1]

            for name in ("h_relu", "h_softmax"):
                msg = f"{dlr}:{name}"
                self.assertEqual(total(on, name), total(off, name), msg)
                self.assertEqual(on[name][3], 16, msg)
            r_on, b_on = total(on, "h_matmul")
            r_off, b_off = total(off, "h_matmul")
            self.assertEqual((r_on, b_on), (r_off - 1, b_off - n * 8), dlr)
            self.assertEqual(on["h_matmul"][3], 16, dlr)
            # 2f @ 2f would need 64 fractional bits: one operand is
            # truncated first.
            self.assertEqual(on["h_hT"][3], 16, dlr)
            self.assertEqual(on["h_add"][3], 32, dlr)  # still deferred
        # A real dealer runs the same online protocol as the simulated one.
        for name, val in results["simulated", True].items():
            if isinstance(val, tuple):
                self.assertEqual(
                    val[:2], results["online", True][name][:2], name
                )

    def test_fusefss_sigma_ars_ignores_matmul_defer_shift(self):
        # Under default sigma_ars, DMPF gates and GEMMs refuse deferred 2f
        # gate inputs even if matmul_defer_shift=True is requested.
        gemm_prec, accepted, got, ref = _run_preset(
            _fusefss_sigma_ars_ignores_worker,
            "fusefss",
            {"encoder.matmul_defer_shift": True},
            timeout=600,
        )
        self.assertEqual(gemm_prec, 16)
        self.assertFalse(accepted)
        np.testing.assert_allclose(got, ref, atol=2e-3)

    def test_fusefss_dmpf_gates(self):
        # FuseFSS (preset fusefss): each nonlinearity is an m-cutpoint DMPF
        # gate: open x + r (1 round, 8 B), local vDCF interval selection and
        # Horner evaluation, then SIGMA's input-gap ARS (1 round, 8 B).
        from scipy.special import erf

        from prix.fss import fusefss

        refs = {
            "gelu": (lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2))), 2e-3),
            "silu": (lambda v: v / (1 + np.exp(-v)), 4e-3),
            "sigmoid": (lambda v: 1 / (1 + np.exp(-v)), 4e-3),
            "tanh": (np.tanh, 8e-3),
            "erf": (erf, 5e-3),
            "exp": (np.exp, 3e-3),
        }
        results = {}
        for dlr in ("simulated", "online"):
            res = _run_preset(
                _fusefss_checks, "fusefss", {"mpc.dealer": dlr}, timeout=600
            )
            results[dlr] = res
            for name, (fn, tol) in refs.items():
                x, y, rounds, nbytes, _ = res[name]
                np.testing.assert_allclose(
                    y, fn(x.astype(np.float64)), atol=tol, err_msg=dlr + name
                )
                self.assertEqual(rounds, 3, f"{dlr}:{name}:rounds")
                self.assertEqual(nbytes, x.size * 24, f"{dlr}:{name}:bytes")
            x, y, _, _, _ = res["softmax"]
            e = np.exp(x - x.max(-1, keepdims=True))
            np.testing.assert_allclose(
                y, e / e.sum(-1, keepdims=True), atol=0.03, err_msg=dlr
            )
        # A real dealer runs the same online protocol as the simulated one.
        for name, v in results["simulated"].items():
            self.assertEqual(v[2:4], results["online"][name][2:4], name)
        # Key accounting (simulated): 18 vector DCFs of 24 bits (22 internal
        # levels + 4-way leaf for 7 input, 16 polynomial and 1 sign bit) per
        # GeLU element (root seeds derived from the pairwise dealer stream)
        # plus the ARS key.
        bits = fusefss.fusefss_key_bits(256, 18, 3, 24)
        self.assertEqual(bits, 256 * (18 * (22 * 128 + 26 * 3 * 64) + 4 * 64))
        self.assertGreaterEqual(results["simulated"]["gelu"][4], bits)
        self.assertLess(results["simulated"]["gelu"][4], 256 * 19000 * 8)

    def test_prng_cpu_gpu_stream_sync_and_siphash(self):
        from prix.random import PRNGGenerator
        from prix.random import _generate_kbit_jit
        from prix.random import _prg_raw
        from prix.random import _przs_jit

        # Verify CPU (next_uint64) and device (next_offset) streams match
        # bit-for-bit for SipHash-2-4, including MSB seeds.
        seed_a = 0xFEDCBA9876543210
        seed_b = 0x89ABCDEF01234567
        shape = (7, 13)
        n = int(np.prod(shape))
        for prng_mode, prg_tag in (("siphash24", "siphash24"),):
            with prix.cfg.temp_override({"mpc.prng": prng_mode}):
                g_cpu = PRNGGenerator(seed=seed_a)
                g_dev = PRNGGenerator(seed=seed_a)
                for _ in range(3):
                    cpu_val = g_cpu.next_uint64(shape).view(np.int64)
                    s, off = g_dev.next_offset(n)
                    dev_val = np.asarray(_prg_raw(s, off, shape, prg=prg_tag))
                    np.testing.assert_array_equal(
                        cpu_val, dev_val, err_msg=prng_mode
                    )
                    kbit_val = np.asarray(
                        _generate_kbit_jit(off, s, shape, 19, prg=prg_tag)
                    )
                    np.testing.assert_array_equal(
                        cpu_val & ((1 << 19) - 1), kbit_val, err_msg=prng_mode
                    )

                g0_cpu, g1_cpu = (
                    PRNGGenerator(seed=seed_a),
                    PRNGGenerator(seed=seed_b),
                )
                g0_dev, g1_dev = (
                    PRNGGenerator(seed=seed_a),
                    PRNGGenerator(seed=seed_b),
                )
                u0_cpu, u1_cpu = (
                    g0_cpu.next_uint64(shape),
                    g1_cpu.next_uint64(shape),
                )
                s0, c0 = g0_dev.next_offset(n)
                s1, c1 = g1_dev.next_offset(n)
                np.testing.assert_array_equal(
                    (u0_cpu - u1_cpu).view(np.int64),
                    np.asarray(
                        _przs_jit(c0, c1, s0, s1, shape, False, prg=prg_tag)
                    ),
                )
                np.testing.assert_array_equal(
                    (u0_cpu ^ u1_cpu).view(np.int64),
                    np.asarray(
                        _przs_jit(c0, c1, s0, s1, shape, True, prg=prg_tag)
                    ),
                )

        # End-to-end 2PC under SipHash-2-4 cryptographic counter-mode PRF
        with prix.cfg.temp_override({"mpc.prng": "siphash24"}):
            res = prix.run(
                _basic_2pc_siphash_check, world_size=2, mode="poly", timeout=120
            )
        np.testing.assert_allclose(res["prod"], res["prod_ref"], atol=1e-2)
        np.testing.assert_allclose(res["gelu"], res["gelu_ref"], atol=2e-2)


def _basic_2pc_siphash_check():
    from scipy.special import erf

    rng = np.random.default_rng(77)
    a_np = rng.uniform(-1.5, 1.5, size=(4, 8)).astype(np.float32)
    b_np = rng.uniform(-1.5, 1.5, size=(8, 4)).astype(np.float32)
    a = prix.array(a_np)
    b = prix.array(b_np)
    prod = np.asarray((a @ b).reconstruct())
    gelu = np.asarray(a.gelu().reconstruct())
    return {
        "prod": prod,
        "prod_ref": a_np @ b_np,
        "gelu": gelu,
        "gelu_ref": 0.5 * a_np * (1.0 + erf(a_np / np.sqrt(2.0))),
    }


def _prg_checks():
    from prix.dealer import get_dealer
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats
    from prix.fss import fss_prg_lanes

    c = prix.comm.get()
    c.set_verbosity(True)
    x_np = np.linspace(-3.5, 3.5, 256, dtype=np.float32)
    x = prix.array(x_np, src=0)
    reset_preproc_stats()
    c.reset_communication_stats()
    y = x.gelu()
    st = get_preproc_stats()
    rounds, nbytes = int(c.comm_rounds), int(c.comm_bytes)
    ltz = prix.array(
        np.array([-3.0, 2.0, -1e-3, 5e3], dtype=np.float32), src=0
    )._ltz()
    return {
        "lanes": fss_prg_lanes(),
        "dealer": type(get_dealer()).__name__,
        "x": x_np,
        "gelu": np.asarray(y.reconstruct()),
        "rounds": rounds,
        "bytes": nbytes,
        "key": (st["bytes"], st["bytes_l128"]),
        "ltz": np.asarray(ltz.reconstruct()),
    }


class TestChaChaPRG(unittest.TestCase):
    """128-bit-seed ChaCha PRG for DPF/DCF trees (`cfg.mpc.fss_prg`)."""

    def test_chacha_round_counts_match_protocols(self):
        from scipy.special import erf

        for mode in (
            "fusefss",
            "wave",
        ):  # DMPF vDCF and Grotto DPF + arithmetic DCF
            # Baseline: ChaCha20 under simulated dealer.
            base = _run_preset(
                _prg_checks,
                mode,
                {
                    "mpc.dealer": "simulated",
                    "mpc.fss_prg": "chacha20",
                },
                timeout=900,
            )
            self.assertEqual(base["lanes"], 2)
            for dlr in ("simulated", "online"):
                # ChaCha kernels compile slowly: shared GitHub runners need
                # > 300 s (~100 s on a workstation).
                res = _run_preset(
                    _prg_checks,
                    mode,
                    {"mpc.dealer": dlr, "mpc.fss_prg": "chacha"},
                    timeout=900,
                )
                tag = f"{mode}/{dlr}"
                self.assertEqual(res["lanes"], 2, tag)
                self.assertEqual(
                    res["dealer"],
                    {
                        "simulated": "SimulatedDealer",
                        "online": "OnlineDealer",
                    }[dlr],
                    tag,
                )
                x64 = res["x"].astype(np.float64)
                # fusefss: 16-interval DMPF gate; wave: 16-knot GeLU.
                ref_tol = {"fusefss": 2e-3, "wave": 2e-2}[mode]
                np.testing.assert_allclose(
                    res["gelu"],
                    0.5 * x64 * (1 + erf(x64 / np.sqrt(2))),
                    atol=ref_tol,
                    err_msg=tag,
                )
                np.testing.assert_allclose(
                    res["gelu"],
                    base["gelu"],
                    atol={"fusefss": 2 * ref_tol, "wave": 3e-4}[mode],
                    err_msg=tag,
                )
                np.testing.assert_array_equal(
                    res["ltz"], [1.0, 0.0, 1.0, 0.0], err_msg=tag
                )
                # Same online protocol: identical rounds and bytes.
                self.assertEqual(
                    (res["rounds"], res["bytes"]),
                    (base["rounds"], base["bytes"]),
                    tag,
                )
                if dlr == "simulated":
                    # With 128-bit seeds the produced key IS the lambda=128 key.
                    self.assertEqual(res["key"][0], res["key"][1], tag)
                    self.assertEqual(res["key"][1], base["key"][1], tag)


# ------------------------------------------------------------------------------
# Default preset (SIGMA Truncate-Reduce indexing, range-robust softmax /
# LayerNorm, per-window LUTs, preprocessing accounting, comparison bit-width).
# ------------------------------------------------------------------------------


def _fss_lut_overrides():
    """Wave-indexed biorthogonal FSS LUT config (`wave` + 32-knot GeLU)."""
    return {
        "functions.gelu.method": "bior",
        "functions.gelu.bior_size_bits": 5,
        "functions.exp.bior_size_bits": 6,
        "functions.exp.lut_max_bits": 4,
        "functions.reciprocal.method": "bior",
        "functions.reciprocal.lut_max_bits": 10,
        "functions.reciprocal.bior_size_bits": 11,
        "mpc.fss_bits": 48,
    }


def _run_preset(fn, mode, overrides, timeout=300, **run_kwargs):
    """Runs `fn` on 2 parties with preset `mode` plus `overrides`.

    `prix.run(..., mode=...)` reloads preset and discards `cfg.temp_override`
    settings, so the preset is loaded first and the overrides applied on top.
    """
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in overrides.items():
            setattr(prix.cfg, k, v)
        if str(prix.cfg.mpc.dealer).lower() == "simulated":
            prix.cfg.mpc.simulated_dealer = (
                True  # the simulated dealer is an explicit opt-in
            )
        return prix.run(fn, world_size=2, timeout=timeout, **run_kwargs)


def _fss_lut_checks():
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    c = prix.comm.get()
    c.set_verbosity(True)
    out = {}

    # (a) Tail-safe GeLU (ReLU - LUT(|x|), SIGMA-TR): 6 rounds, 72.25 B/elem.
    x_np = np.linspace(-3.5, 3.5, 256, dtype=np.float32)
    x = prix.array(x_np, src=0)
    c.reset_communication_stats()
    reset_preproc_stats()
    y = x.gelu()
    out["gelu"] = (
        int(c.comm_rounds),
        int(c.comm_bytes),
        np.asarray(y.reconstruct()),
        get_preproc_stats()["bytes_l128"],
    )
    out["x_np"] = x_np
    # Tails outside [-8, 8): real ViT FFN inputs reach |x| ~ 46.
    out["gelu_tails"] = np.asarray(
        prix.array(np.array([-50.0, -9.0, 9.0, 46.0], dtype=np.float32), src=0)
        .gelu()
        .reconstruct()
    )

    # (b) Softmax with a 128-long row (denominator above 64).
    rng = np.random.RandomState(0)
    s_np = (rng.randn(4, 128) * 0.05).astype(np.float32)
    out["softmax_in"] = s_np
    out["softmax"] = np.asarray(
        prix.array(s_np, src=0).softmax(dim=-1).reconstruct()
    )

    # (c) Range-extended inv_sqrt across 7 decades of variance.
    v_np = np.array(
        [0.005, 0.05, 1.0, 100.0, 10000.0, 60000.0], dtype=np.float32
    )
    c.reset_communication_stats()
    inv = prix.array(v_np, src=0).inv_sqrt()
    out["inv_sqrt"] = (int(c.comm_rounds), np.asarray(inv.reconstruct()))
    out["inv_sqrt_in"] = v_np

    # (d) Per-window table stack == separate calls (up to last-ULP rounding).
    from prix import fss
    from prix.approximations.luts import LookupTables

    luts = LookupTables(None)
    j = int(
        prix.cfg.functions.gelu.lut_max_bits
        + prix.cfg.encoder.precision_bits
        - prix.cfg.functions.gelu.bior_size_bits
    )
    table = luts.get_lut("gelu_bior_lut_only", None)
    a = prix.array(np.linspace(-2.0, 2.0, 64, dtype=np.float32), src=0)
    b = prix.array(np.linspace(-1.0, 3.0, 64, dtype=np.float32), src=0)
    import jax.numpy as jnp

    stacked = fss.wave_bior_lut(
        prix.stack([a, b]), jnp.stack([table, table]), truncation=j
    )
    sep_a = fss.wave_bior_lut(a, table, truncation=j)
    sep_b = fss.wave_bior_lut(b, table, truncation=j)
    out["per_window"] = (
        np.asarray(stacked.reconstruct()),
        np.stack(
            [np.asarray(sep_a.reconstruct()), np.asarray(sep_b.reconstruct())]
        ),
    )

    # (e) fss_bits=48 comparisons: exact below 2^30, documented to fail above.
    big_ok = prix.array(
        np.array([-(2.0**29), 2.0**29, -1.0, 1.0], dtype=np.float32), src=0
    )
    out["ltz_ok"] = np.asarray((big_ok < 0).reconstruct())
    return out


def _sigma_key_size_check():
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats

    x = prix.array(np.linspace(-3.5, 3.5, 1000, dtype=np.float32), src=0)
    _ = x.gelu()
    reset_preproc_stats()
    _ = x.gelu()
    return get_preproc_stats()["bytes_l128"] / 1000.0


class TestTableVariant(unittest.TestCase):
    def test_fss_lut_simulated_and_online(self):
        from scipy.special import erf

        ref_sim = None
        for dlr in ("simulated", "online"):
            res = _run_preset(
                _fss_lut_checks,
                "wave",
                dict(_fss_lut_overrides(), **{"mpc.dealer": dlr}),
            )

            # (a) Tail-safe Wave-indexed bior GeLU: 3 rounds, 56.25 B/elem,
            #     32-knot accuracy (deferred >> s folded into check * lut).
            rounds, nbytes, gelu, key_bytes = res["gelu"]
            x64 = res["x_np"].astype(np.float64)
            gelu_ref = 0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0)))
            self.assertEqual(rounds, 3, dlr)
            self.assertEqual(nbytes, 14400, dlr)  # 256 x 56.25 B
            np.testing.assert_allclose(
                res["gelu_tails"],
                [0.0, 0.0, 9.0, 46.0],
                atol=2e-3,
                err_msg=dlr,
            )
            np.testing.assert_allclose(gelu, gelu_ref, atol=5e-3, err_msg=dlr)
            if dlr == "simulated":
                self.assertGreater(
                    key_bytes, 0
                )  # accounting active under the simulated dealer
                ref_sim = gelu
            else:
                # Online dealer must run the same protocol as simulated.
                np.testing.assert_allclose(
                    gelu, ref_sim, atol=2e-4, err_msg="online vs simulated"
                )

            # (b) Softmax rows sum to 1 even when the denominator is ~128.
            s = res["softmax_in"].astype(np.float64)
            e = np.exp(s - s.max(-1, keepdims=True))
            np.testing.assert_allclose(
                res["softmax"],
                e / e.sum(-1, keepdims=True),
                atol=1e-3,
                err_msg=dlr,
            )
            np.testing.assert_allclose(
                res["softmax"].sum(-1), 1.0, atol=5e-3, err_msg=dlr
            )

            # (c) inv_sqrt over [0.005, 60000] within 3e-3 rel err, 3 rounds.
            inv_rounds, inv = res["inv_sqrt"]
            v = res["inv_sqrt_in"].astype(np.float64)
            self.assertEqual(inv_rounds, 3, dlr)
            np.testing.assert_allclose(
                inv, v**-0.5, rtol=3e-3, atol=2.0**-15, err_msg=dlr
            )  # + 2 ULP output quantisation

            # (d) Per-window tables are bit-exact with separate evaluations.
            stacked, separate = res["per_window"]
            np.testing.assert_allclose(
                stacked, separate, atol=4e-5, err_msg=dlr
            )  # masks differ -> last-ULP rounding

            # (e) 48-bit comparisons are exact for |x| < 2^30.
            np.testing.assert_array_equal(
                res["ltz_ok"], np.array([1.0, 0.0, 1.0, 0.0]), err_msg=dlr
            )

    def test_sigma_key_size_matches_paper(self):
        # SIGMA (PoPETs 2024) Table 2 reports a 1.43 KB GeLU key at lambda=128.
        # Key accounting runs under simulated (a real dealer sends the same
        # keys).
        key_per_elem = _run_preset(
            _sigma_key_size_check,
            "sigma",
            {"mpc.dealer": "simulated"},
            timeout=180,
        )
        self.assertAlmostEqual(key_per_elem / 1430.0, 1.0, delta=0.05)


def _net_emulation_timing():
    import time

    c = prix.comm.get()
    rank = c.get_rank()
    small = np.zeros(8, dtype=np.int64)
    big = np.zeros(250_000, dtype=np.int64)  # 2 MB
    c.all_reduce(small)

    # Half the minimum ping-pong round trip, timed on rank 0 alone: delivery is
    # timed from the sender's departure, so a round trip is never shorter than
    # two one-way delays however the parties are scheduled, and load (parallel
    # test files) only adds to a sample.
    def _one_way(x, reps):
        best = float("inf")
        for _ in range(reps):
            c.barrier()
            if rank == 0:
                t = time.perf_counter()
                c.send(x, 1)
                c.recv(src=1)
                best = min(best, (time.perf_counter() - t) / 2)
            else:
                c.send(c.recv(src=0), 0)
        return best

    return _one_way(small, 10), _one_way(big, 3)


class TestNetworkEmulation(unittest.TestCase):
    def test_latency_and_bandwidth(self):
        import os

        old = {
            k: os.environ.get(k)
            for k in ("PRIX_NET_LATENCY_MS", "PRIX_NET_BANDWIDTH_MBPS")
        }
        try:
            os.environ["PRIX_NET_LATENCY_MS"] = "20"
            os.environ["PRIX_NET_BANDWIDTH_MBPS"] = "100"
            t_small, t_big = prix.run(
                _net_emulation_timing, world_size=2, timeout=120
            )
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertGreater(t_small, 0.020)
        self.assertLess(t_small, 0.035)
        expected_big = (
            0.020 + 2e6 * 8 / 100e6
        )  # latency + 2 MB at 100 Mbps = 0.18 s
        self.assertGreater(t_big, expected_big)
        self.assertLess(t_big, expected_big + 0.08)


def _fraction_and_exp_range_checks():
    out = {}
    b = (
        prix.array(np.array([0.0, 1.0, 1.0], dtype=np.float32), src=0) < 0.5
    )  # precision-0 bits {1, 0, 0}
    out["bit_times_frac"] = np.asarray((b * 0.25).reconstruct())
    out["bit_plus_frac"] = np.asarray((b + 0.75).reconstruct())
    x = np.array([-0.5, -3.0, -17.0, -40.0, -1000.0], dtype=np.float32)
    out["exp"] = np.asarray(prix.array(x, src=0).exp().reconstruct())
    out["x"] = x
    return out


def _modern_block_checks():
    import os

    sys.path.insert(
        0,
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "benchmarks",
        ),
    )
    from model_registry import MODERN_BLOCKS

    out = {}
    for name in ("qwen3_06b", "gemma3_270m", "vit_b16"):
        factory, d, _, _, _ = MODERN_BLOCKS[name]
        np.random.seed(0)
        blk = factory(1)
        x = (
            np.random.default_rng(1)
            .normal(0, 0.5, (1, 8, d))
            .astype(np.float32)
        )
        ref = np.asarray(blk(x), dtype=np.float64)
        blk.make_private()
        out[name] = float(
            np.abs(
                np.asarray(blk(prix.array(x, src=0)).reconstruct()) - ref
            ).mean()
        )
    return out


def _near_one_hot_softmax():
    x = np.linspace(-2.0, 2.0, 64).reshape(4, 16)
    s = (x @ x.T).astype(np.float32)
    a = prix.array(s, src=0)
    return (
        s,
        np.asarray(a.softmax(dim=-1).reconstruct()),
        np.asarray(a.log_softmax(dim=-1).reconstruct()),
    )


class TestSoftmaxDenominator(unittest.TestCase):
    def test_denominator_just_below_one_keeps_probabilities_exact(self):
        # Nearly one-hot rows: the approximate exp makes the denominator
        # 0.9999..., which must not select a reciprocal or log bin below 1.
        for mode in ("fusefss", "sigma"):
            s, p, lp = _run_preset(
                _near_one_hot_softmax, mode, {"mpc.dealer": "simulated"}
            )
            e = np.exp(s - s.max(-1, keepdims=True))
            ref = e / e.sum(-1, keepdims=True)
            self.assertLessEqual(float(p.max()), 1.0 + 2e-3, mode)
            np.testing.assert_allclose(p, ref, atol=5e-3, err_msg=mode)
            keep = np.log(ref) > -8
            np.testing.assert_allclose(
                lp[keep], np.log(ref)[keep], atol=5e-3, err_msg=mode
            )


class TestPrecisionAndModels(unittest.TestCase):
    def test_precision0_times_fraction_and_sigma_exp_range(self):
        # A precision-0 (bit) array times a public fraction must not round the
        # fraction (0.99998 -> 1), or split exp returns exp(0) = 1 for x < -16.
        for mode in ("sigma", "wave"):
            res = _run_preset(_fraction_and_exp_range_checks, mode, {})
            np.testing.assert_allclose(
                res["bit_times_frac"], [0.25, 0.0, 0.0], atol=1e-4, err_msg=mode
            )
            np.testing.assert_allclose(
                res["bit_plus_frac"],
                [1.75, 0.75, 0.75],
                atol=1e-4,
                err_msg=mode,
            )
            np.testing.assert_allclose(
                res["exp"],
                np.exp(res["x"].astype(np.float64)),
                atol=2e-2,
                err_msg=mode,
            )

    def test_modern_blocks_match_plaintext(self):
        res = _run_preset(_modern_block_checks, "wave", {}, timeout=900)
        self.assertLess(res["qwen3_06b"], 1e-2)
        self.assertLess(res["vit_b16"], 1e-2)
        self.assertLess(
            res["gemma3_270m"], 3e-2
        )  # sandwich norms amplify fixed-point error ~9x


def _prescale_checks():
    import prix.nn as nn

    rng = np.random.default_rng(0)
    x = (
        rng.normal(0, 1, (4, 64)) * np.array([[0.01], [1.0], [300.0], [3000.0]])
    ).astype(np.float32)
    x[3, 0] = (
        40000.0  # massive activation: (x * 2^16)^2 exceeds 2^61 TruncPr bound
    )
    out = {"x": x}
    for name, mod in (
        ("layernorm", nn.LayerNorm(64)),
        ("rmsnorm", nn.RMSNorm(64, 1e-6)),
    ):
        ref = np.asarray(mod(x), dtype=np.float64)
        report = nn.calibrate_norm_prescale(mod, x)
        mod.make_private()
        out[name] = (
            np.asarray(mod(prix.array(x, src=0)).reconstruct()),
            ref,
            list(report.values())[0][1],
        )
    return out


class TestNormPrescale(unittest.TestCase):
    def test_calibrated_prescale_handles_massive_activations(self):
        res = _run_preset(_prescale_checks, "wave", {})
        for name in ("layernorm", "rmsnorm"):
            got, ref, bits = res[name]
            self.assertGreaterEqual(
                bits, 3, name
            )  # >= ceil(log2(40000)) - 13; the row variance may need more
            rows = slice(
                1, 4
            )  # row 0 (std 0.01) is below the inv_sqrt range by design
            # One module-wide s trades precision on small rows for range:
            # std-1 row keeps ~11 fractional bits, i.e. a few percent error.
            np.testing.assert_allclose(
                got[rows], ref[rows], atol=6e-2, err_msg=name
            )
            self.assertLess(
                float(np.abs(got[3] - ref[3]).max()), 6e-2, name
            )  # the 40000 row is right

    def test_prescale_targets_the_presets_inv_sqrt_domain(self):
        # curl's bior inv_sqrt covers [0, 2), one bior_scaled window [0, 16),
        # and crypten's NR inv_sqrt covers about [0.15, 150]: a 2^15 variance
        # target leaves the 40000 row outside all three (curl returns large
        # errors for out-of-domain inputs).
        cases = (
            ("curl", {}, 0),
            ("crypten", {}, 7),
            (
                "wave",
                {
                    "functions.inv_sqrt.method": "bior_scaled",
                    "functions.inv_sqrt.range_scales": [12],
                },
                3,
            ),
            (
                "wave",
                {
                    "functions.inv_sqrt.method": "bior",
                    "functions.inv_sqrt.lut_max_bits": 4,
                },
                3,
            ),
        )
        for mode, overrides, var_bits in cases:
            res = _run_preset(_prescale_checks, mode, overrides)
            x = res["x"].astype(np.float64)
            for name in ("layernorm", "rmsnorm"):
                got, ref, bits = res[name]
                c = x - x.mean(-1, keepdims=True) if name == "layernorm" else x
                ms = float((c**2).mean(-1).max())
                tag = (mode, overrides, name)
                self.assertLess(ms / 4.0**bits, 2.0**var_bits, tag)
                self.assertLess(float(np.abs(got[3] - ref[3]).max()), 6e-2, tag)


def _sigma_ars_values():
    rng = np.random.default_rng(3)
    a_i = rng.integers(-(2**20), 2**20, 4096).astype(np.int64)
    b_i = rng.integers(-(2**20), 2**20, 4096).astype(np.int64)
    z = prix.array(a_i / 2.0**16, src=0) * prix.array(b_i / 2.0**16, src=1)
    enc = z.reconstruct()  # float values
    return a_i, b_i, np.asarray(enc, dtype=np.float64)


class TestSigmaARS(unittest.TestCase):
    """`sigma` preset: products use SIGMA's faithful ARS, not TruncPr."""

    def test_sigma_products_are_round_half_up(self):
        for dlr in ("simulated", "online"):
            a_i, b_i, got = _run_preset(
                _sigma_ars_values, "sigma", {"mpc.dealer": dlr}
            )
            exact = (
                np.floor((a_i * b_i + 2.0**15) / 2.0**16) / 2.0**16
            )  # floor((a*b*2^16 + 2^15) / 2^16) / 2^16 at f = 16
            np.testing.assert_array_equal(got, exact, err_msg=dlr)

    def test_sigma_ars_floor_is_exact_floor(self):
        for dlr in ("simulated", "online"):
            a_i, b_i, got = _run_preset(
                _sigma_ars_values,
                "sigma",
                {"mpc.dealer": dlr, "encoder.truncation": "sigma_ars_floor"},
            )
            exact = (
                np.floor((a_i * b_i) / 2.0**16) / 2.0**16
            )  # floor(a*b*2^16) at f = 16
            np.testing.assert_array_equal(got, exact, err_msg=dlr)


def _chacha_party():
    # Run JAX in a party process: initializing JAX here breaks fork tests.
    import jax.numpy as jnp

    from prix.fss import _chacha_core

    const = [
        0x61707865,
        0x3320646E,
        0x79622D32,
        0x6B206574,
    ]  # "expand 32-byte k"
    key = [
        int.from_bytes(bytes(range(4 * i, 4 * i + 4)), "little")
        for i in range(8)
    ]
    init = [
        jnp.uint32(w)
        for w in const + key + [1, 0x09000000, 0x4A000000, 0x00000000]
    ]
    return [int(w) for w in _chacha_core(init, 20)]


class TestChaChaVector(unittest.TestCase):
    def test_rfc8439_block_function(self):
        """RFC 8439 Sec. 2.3.2: the ChaCha20 block function test vector."""
        out = prix.run(_chacha_party, world_size=1, timeout=300)
        expected = [
            0xE4E7F110,
            0x15593BD1,
            0x1FDD0F50,
            0xC47120A3,
            0xC7F4D1C7,
            0x0368C033,
            0x9AAA2204,
            0x4E6CD4C3,
            0x466482D2,
            0x09AA9F07,
            0x05D7C214,
            0xA2028BD9,
            0xD19C12B5,
            0xB94E16DE,
            0xE883D0CB,
            0x4E3C50A2,
        ]
        self.assertEqual(out, expected)


def _three_party_small_divisors():
    x = prix.array(np.array([1.5, -3.25, 7.0], dtype=np.float32), src=0)
    return {d: np.asarray((x / d).reconstruct()) for d in (1, 2, 3, 4)}


class TestThreePartyTruncation(unittest.TestCase):
    def test_divide_by_small_public_ints(self):
        """3-party truncation by y <= 2 overflowed 2^64 / y (OverflowError)."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            r = prix.run(_three_party_small_divisors, world_size=3, timeout=300)
        for d, y in r.items():
            np.testing.assert_allclose(
                y, np.array([1.5, -3.25, 7.0]) / d, atol=1e-3, err_msg=f"/{d}"
            )


def _causal_softmax_crypten():
    import jax.numpy as jnp

    from prix.nn.attention import causal_mask_value

    s = np.random.default_rng(0).normal(0, 2, size=(6, 6)).astype(np.float32)
    mask = jnp.where(jnp.tril(jnp.ones((6, 6), bool)), 0.0, causal_mask_value())
    return np.asarray(
        (prix.array(s, src=0) + mask).softmax(dim=-1).reconstruct()
    ), s


class TestCausalMask(unittest.TestCase):
    def test_masked_softmax_in_crypten_mode(self):
        """Causal mask -1024 made CrypTen's limit exp blow up (~1e9)."""
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            y, s = prix.run(_causal_softmax_crypten, world_size=2, timeout=300)
        s = np.where(np.tril(np.ones((6, 6), bool)), s, -np.inf)
        e = np.exp(s - s.max(-1, keepdims=True))
        np.testing.assert_allclose(y, e / e.sum(-1, keepdims=True), atol=0.02)


# ------------------------------------------------------------------------------
# Semantic checks (constants / ranges that were wrong in some modes)
# ------------------------------------------------------------------------------


def _ranges_party():
    import math

    import jax.numpy as jnp

    from prix.nn.moe import _reciprocal_upto
    from prix.optim import _inv_sqrt_small

    out = {}
    z = prix.array(np.zeros((1, 512), np.float32), src=0)
    out["softmax512"] = float(
        np.abs(np.asarray(z.softmax(dim=-1).reconstruct()) - 1 / 512).max()
    )
    t = jnp.eye(128, dtype=jnp.float32)[:2]
    ce = prix.array(np.zeros((2, 128), np.float32), src=0).cross_entropy(t)
    out["xent128"] = abs(float(ce.reconstruct()) - math.log(128))
    out["inv_sqrt_small"] = (
        abs(
            float(
                _inv_sqrt_small(
                    prix.array(np.array([1e-4], np.float32), src=0)
                ).reconstruct()[0]
            )
            - 100
        )
        / 100
    )
    out["recip_small"] = (
        abs(
            float(
                _reciprocal_upto(
                    prix.array(np.array([0.1], np.float32), src=0), 6.0
                ).reconstruct()[0]
            )
            - 10
        )
        / 10
    )
    return out


class TestRangeFixes(unittest.TestCase):
    def test_long_softmax_large_xent_small_inv_sqrt(self):
        for mode in ("fusefss", "crypten", "sigma", "wave", "curl"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                r = prix.run(_ranges_party, world_size=2, timeout=600)
            self.assertLess(
                r["softmax512"], 2e-4, f"{mode}: softmax over 512 tokens"
            )
            xent_tol = 0.10 if mode == "curl" else 0.05
            self.assertLess(
                r["xent128"],
                xent_tol,
                f"{mode}: cross-entropy over 128 classes",
            )
            self.assertLess(
                r["inv_sqrt_small"], 0.05, f"{mode}: Adam's inv_sqrt(1e-4)"
            )
            # sigma: point-sampled (left-edge) 0th-order tables, SIGMA-faithful
            recip_tol = {"curl": 0.20, "sigma": 0.08}.get(mode, 0.05)
            self.assertLess(
                r["recip_small"], recip_tol, f"{mode}: MoE gate reciprocal(0.1)"
            )


def _masked_softmax_party():
    s = np.random.default_rng(1).normal(0, 1, size=(5, 5)).astype(np.float32)
    keep = np.tril(np.ones((5, 5), bool))
    return (
        np.asarray(
            prix.array(s, src=0).softmax(dim=-1, mask=keep).reconstruct()
        ),
        s,
        keep,
    )


class TestSoftmaxMask(unittest.TestCase):
    def test_mask_in_every_softmax_method(self):
        for mode in (
            "shaft",
            "crypten",
            "fusefss",
        ):  # ode / limit exp / DMPF gate
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                y, s, keep = prix.run(
                    _masked_softmax_party, world_size=2, timeout=300
                )
            e = np.where(keep, np.exp(s - s.max(-1, keepdims=True)), 0.0)
            ref = e / e.sum(-1, keepdims=True)
            self.assertLess(
                np.abs(y[~keep]).max(), 1e-3, f"{mode}: masked entries not zero"
            )
            tol = (
                0.08 if mode == "shaft" else 0.02
            )  # SHAFT's ODE softmax is coarser
            np.testing.assert_allclose(y, ref, atol=tol, err_msg=mode)


def _from_jax_mask_party():
    import jax
    import jax.numpy as jnp

    def attn(p, x):
        s = x @ p
        t = s.shape[-1]
        s = jnp.where(
            jnp.tril(jnp.ones((t, t), bool)), s, jnp.finfo(jnp.float32).min
        )
        return jax.nn.softmax(s, axis=-1)

    x = np.random.default_rng(2).uniform(-1, 1, size=(6, 6)).astype(np.float32)
    w = np.random.default_rng(3).uniform(-1, 1, size=(6, 6)).astype(np.float32)
    ref = np.asarray(attn(w, jnp.asarray(x)))
    y = prix.nn.from_jax(attn, w, x).make_private(src=0)(prix.array(x, src=1))

    def flat(p, v):
        return jax.nn.softmax(v)

    z = np.zeros((1, 128), np.float32)
    y2 = prix.nn.from_jax(flat, np.zeros(1, np.float32), z).make_private(src=0)(
        prix.array(z, src=1)
    )
    return np.asarray(y.reconstruct()), ref, np.asarray(y2.reconstruct())


class TestImporterMasks(unittest.TestCase):
    def test_from_jax_finfo_min_mask_and_long_softmax(self):
        for mode in ("fusefss", "crypten"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                y, ref, y2 = prix.run(
                    _from_jax_mask_party, world_size=2, timeout=300
                )
            np.testing.assert_allclose(
                y, ref, atol=0.02, err_msg=f"{mode}: finfo.min mask"
            )
            np.testing.assert_allclose(
                y2,
                1 / 128,
                atol=2e-4,
                err_msg=f"{mode}: softmax pattern over 128",
            )


def _randn_party():
    return float(np.asarray(prix.randn(20000).reconstruct()).std())


def _grad_tails_party():
    x = prix.array(
        np.array([30.0, -30.0, 0.5], np.float32), src=0, requires_grad=True
    )
    x.gelu().sum().backward()
    return np.asarray(x.grad.reconstruct())


def _lut_override_party():
    x = prix.array(np.array([0.5, 4.0, 300.0], np.float32), src=0)
    a = np.asarray(x.inv_sqrt().reconstruct())
    with prix.cfg.temp_override({"functions.inv_sqrt.bior_size_bits": 9}):
        b = np.asarray(x.inv_sqrt().reconstruct())
    return a, b


def _public_rmatmul_low_precision_party():
    x = prix.array(np.asarray([[0.0, 1.0], [1.0, 1.0]]), precision=8, src=0)
    z = np.asarray([2, 3])
    return np.asarray((z @ x).reconstruct()), np.asarray((x @ z).reconstruct())


class TestPublicRmatmulDeferredShift(unittest.TestCase):
    def test_public_left_matmul_of_low_precision_array(self):
        # With matmul_defer_shift (fusefss), public @ private at precision p < f
        # encoded the public operand at p but labelled the product p + f,
        # dividing the result by 2^(f - p).
        for mode in ("fusefss", "crypten"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                zx, xz = prix.run(
                    _public_rmatmul_low_precision_party,
                    world_size=2,
                    timeout=300,
                )
            np.testing.assert_allclose(zx, [3.0, 5.0], err_msg=mode)
            np.testing.assert_allclose(xz, [3.0, 5.0], err_msg=mode)


class TestMiscFixes(unittest.TestCase):
    def test_randn_is_standard_normal_in_lut_mode(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("sigma")
            std = prix.run(_randn_party, world_size=2, timeout=300)
        self.assertAlmostEqual(std, 1.0, delta=0.05)

    def test_gelu_gradient_tails_fss(self):
        # fusefss's GeLU has exact tails, and its gradient must too (CrypTen's
        # diverges beyond |x| ~ 2, in the forward pass as well, as documented)
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fusefss")
            g = prix.run(_grad_tails_party, world_size=2, timeout=300)
        np.testing.assert_allclose(g, [1.0, 0.0, 0.8675], atol=0.02)

    def test_windowed_inv_sqrt_tables_follow_overrides(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("wave")
            a, b = prix.run(_lut_override_party, world_size=2, timeout=300)
        ref = 1 / np.sqrt(np.array([0.5, 4.0, 300.0]))
        np.testing.assert_allclose(a, ref, rtol=2e-3)
        np.testing.assert_allclose(b, ref, rtol=7e-3)


_EXT_LN = {
    "functions.inv_sqrt.method": "bior_scaled",
    "functions.inv_sqrt.lut_max_bits": 16,
    "functions.inv_sqrt.bior_size_bits": 12,
    "functions.inv_sqrt.range_scales": [24, 16, 8, 0],
    "encoder.lut_indexing": "prob",
}


def _ext_ln_party():
    x = prix.array(
        np.random.default_rng(0).normal(0, 30, size=(4, 64)).astype(np.float32),
        src=0,
    )
    with prix.cfg.temp_override(_EXT_LN):
        y = np.asarray(x.layernorm().reconstruct())
    xn = np.asarray(x.reconstruct())
    return float(
        np.abs(
            y
            - (xn - xn.mean(-1, keepdims=True))
            / np.sqrt(xn.var(-1, keepdims=True) + 1e-5)
        ).max()
    )


class TestRangeExtendedLayerNormOneHot(unittest.TestCase):
    def test_bior_scaled_inv_sqrt_with_one_hot_luts(self):
        """Range-extended inv_sqrt in non-FSS modes passed a (K, 2, size) table
        stack to the one-hot LUT, which takes one table (TypeError)."""
        for mode in ("crypten", "curl"):
            self.assertLess(
                prix.run(_ext_ln_party, world_size=2, mode=mode, timeout=300),
                2e-3,
                mode,
            )


def _aes128_fss_party():
    rng = np.random.default_rng(7)
    x_np = rng.uniform(-3.0, 3.0, size=(4, 16)).astype(np.float32)
    x = prix.array(x_np, src=0)
    with prix.cfg.temp_override(
        {"mpc.fss_prg": "aes128", "mpc.prng": "aes128"}
    ):
        g = np.asarray(x.gelu().reconstruct())
        sm = np.asarray(x.softmax(axis=-1).reconstruct())
        ln = np.asarray(x.layernorm().reconstruct())
    return g, sm, ln, x_np


def _coalesced_cached_decoder_party():
    import copy

    from prix.nn.experimental.lora import inject_lora
    from prix.nn.generation import CachedDecoderBlock
    from prix.nn.generation import KVCache

    blk_plain = CachedDecoderBlock(dim=16, n_heads=2, ffn_dim=32)
    blk_lora = copy.deepcopy(blk_plain)
    inject_lora(blk_lora, rank=4, alpha=8.0)
    blk_plain.make_private()
    blk_lora.make_private()
    x = prix.array(np.ones((1, 4, 16), dtype=np.float32) * 0.1, src=0)
    y_plain = np.asarray(blk_plain(x, kv_cache=KVCache(1)).reconstruct())
    y_lora = np.asarray(blk_lora(x, kv_cache=KVCache(1)).reconstruct())
    return y_plain, y_lora


class TestOptimizations(unittest.TestCase):
    def test_aes128_fss_prg_fss_and_sigma(self):
        from scipy.special import erf

        for mode in ("fusefss", "sigma"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                g, sm, ln, x_np = prix.run(
                    _aes128_fss_party, world_size=2, timeout=300
                )
            ref_g = 0.5 * x_np * (1.0 + erf(x_np / np.sqrt(2.0)))
            e = np.exp(x_np - x_np.max(axis=-1, keepdims=True))
            ref_sm = e / e.sum(axis=-1, keepdims=True)
            ref_ln = (x_np - x_np.mean(-1, keepdims=True)) / np.sqrt(
                x_np.var(-1, keepdims=True) + 1e-5
            )
            np.testing.assert_allclose(g, ref_g, atol=2e-2)
            np.testing.assert_allclose(sm, ref_sm, atol=2e-2)
            np.testing.assert_allclose(ln, ref_ln, atol=3e-2)

    def test_coalesced_cached_decoder_and_lora_fallback(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("sigma")
            y_plain, y_lora = prix.run(
                _coalesced_cached_decoder_party, world_size=2, timeout=300
            )
        np.testing.assert_allclose(y_plain, y_lora, atol=1e-3)

    def test_auto_int8_matmul_gpu_selection(self):
        import unittest.mock as mock

        import prix.ring as ring_mod

        def fake(kind, cc):
            return type(
                "FakeDev",
                (),
                {
                    "platform": "gpu",
                    "device_kind": kind,
                    "compute_capability": cc,
                },
            )()

        cases = [
            # Throttled FP64, int8 GEMMs lower: int8 limbs.
            (fake("NVIDIA L4", "8.9"), False, True),
            (fake("NVIDIA GeForce RTX 5070 Ti", "12.0"), False, True),
            # Turing: cuBLASLt has no batched int8 GEMM, so float64 limbs.
            (fake("Tesla T4", "7.5"), False, False),
            # Fast FP64 (NVIDIA & AMD CDNA Instinct): float64 limbs.
            (fake("NVIDIA A100-SXM4-40GB", "8.0"), True, False),
            (fake("AMD Instinct MI100", "gfx908"), True, False),
            (fake("AMD Instinct MI250X", "gfx90a"), True, False),
            (
                fake("AMD Instinct MI300X", "gfx942:sramecc+:xnack-"),
                True,
                False,
            ),
            (fake("AMD GPU", "gfx942"), True, False),
            (fake("AMD GPU", "gfx940"), True, False),
            (fake("AMD GPU", "gfx941"), True, False),
            # AMD RDNA (throttled FP64): safe float64 default under auto.
            (fake("AMD Radeon RX 7900 XTX", "gfx1100"), False, False),
            (fake("AMD Radeon RX 9070 XT", "gfx1201"), False, False),
        ]
        with mock.patch("jax.default_backend", return_value="gpu"):
            for dev, fast_fp64, want_int8 in cases:
                with mock.patch("jax.devices", return_value=[dev]):
                    self.assertEqual(
                        ring_mod._gpu_has_fast_fp64(),
                        fast_fp64,
                        dev.device_kind,
                    )
                    self.assertEqual(
                        ring_mod._use_int8_matmul(),
                        want_int8,
                        dev.device_kind,
                    )

        # Verify GPU FP64 limb paths (`_int64_matmul_exact` for both K<=512
        # and K>512 presplit16) handle 1D operands and batched weight folding.
        import jax.numpy as jnp

        rng = np.random.default_rng(12345)
        shapes = [
            ((7, 19), (19,)),  # 2D @ 1D (K <= 512)
            ((19,), (19, 11)),  # 1D @ 2D
            ((19,), (19,)),  # 1D @ 1D
            ((3, 5, 19), (19,)),  # 3D @ 1D
            ((19,), (3, 19, 11)),  # 1D @ 3D
            ((3, 5, 19), (19, 11)),  # 3D @ 2D (batch-folded)
            ((3, 5, 19), (1, 19, 11)),  # 3D @ broadcast-3D (batch-folded)
            ((5, 600), (600,)),  # 2D @ 1D (K > 512 -> presplit16)
            ((3, 4, 600), (600, 9)),  # 3D @ 2D (K > 512 -> presplit16)
        ]
        with mock.patch("jax.default_backend", return_value="gpu"):
            for sa, sb in shapes:
                a_np = rng.integers(
                    -(1 << 62), 1 << 62, size=sa, dtype=np.int64
                )
                b_np = rng.integers(
                    -(1 << 62), 1 << 62, size=sb, dtype=np.int64
                )
                ref = np.matmul(a_np, b_np)
                got = np.asarray(
                    ring_mod._int64_matmul_exact(
                        jnp.asarray(a_np), jnp.asarray(b_np)
                    )
                )
                self.assertEqual(got.shape, ref.shape, (sa, sb))
                np.testing.assert_array_equal(got, ref, err_msg=f"{sa}@{sb}")


def _deferred_dmpf_none_params_worker():
    a_np = np.array([[0.5, -0.25, 0.75, 0.1]], dtype=np.float32)
    b_np = np.array([[0.5], [1.0], [-0.5], [0.25]], dtype=np.float32)
    z = prix.array(a_np, src=0) @ prix.array(b_np, src=1)
    assert z.precision == 32
    cases = [
        (16, {}),
        (16, {"functions.gelu.dmpf_poly_bits": None}),
    ]
    outs = []
    for expected_prec, ov in cases:
        with prix.cfg.temp_override(ov):
            y = z.gelu()
            outs.append(
                (expected_prec, y.precision, np.asarray(y.reconstruct()))
            )
    return a_np @ b_np, outs


def _deferred_nonpow2_div_and_mean_worker():
    rng = np.random.default_rng(17)
    x_np = rng.normal(0, 0.5, (2, 4)).astype(np.float32)
    w_np = rng.normal(0, 0.4, (4, 6)).astype(np.float32)
    z = prix.array(x_np, src=0) @ prix.array(w_np, src=1)
    assert z.precision == 32
    m = z.mean(-1)
    d3 = z / 3
    return (
        x_np @ w_np,
        m.precision,
        np.asarray(m.reconstruct()),
        d3.precision,
        np.asarray(d3.reconstruct()),
    )


def _deferred_rmsnorm_worker():
    from prix.approximations import norm_prescale

    rng = np.random.default_rng(23)
    x_np = rng.normal(0, 0.5, (2, 16)).astype(np.float32)
    a_np = rng.normal(0, 0.4, (2, 8)).astype(np.float32)
    b_np = rng.normal(0, 0.3, (8, 16)).astype(np.float32)

    res_plain = x_np + a_np @ b_np
    prod = prix.array(a_np, src=0) @ prix.array(b_np, src=1)
    assert prod.precision == 32
    res = prix.array(x_np, src=0) + prod
    assert res.precision == 32

    c = prix.comm.get()
    c.set_verbosity(True)
    c.reset_communication_stats()
    xs2 = norm_prescale(res, 2)
    prescale_rounds = int(c.comm_rounds)
    prescale_prec = xs2.precision

    rm0 = nn.RMSNorm(16)
    rm2 = nn.RMSNorm(16)
    rm2.prescale_bits = 2
    ref0 = np.asarray(rm0(res_plain), dtype=np.float64)
    ref2 = np.asarray(rm2(res_plain), dtype=np.float64)
    rm0.make_private(src=0)
    rm2.make_private(src=0)
    got0 = np.asarray(rm0(res).reconstruct())
    got2 = np.asarray(rm2(res).reconstruct())
    return prescale_rounds, prescale_prec, got0, ref0, got2, ref2


class TestSecurityMergeFixes(unittest.TestCase):
    def test_dmpf_gate_none_bits_with_deferred_2f_input(self):
        from scipy.special import erf

        ref_in, outs = _run_preset(
            _deferred_dmpf_none_params_worker,
            "fusefss",
            {"encoder.truncation": "prob", "encoder.matmul_defer_shift": True},
        )
        ref = 0.5 * ref_in * (1.0 + erf(ref_in / np.sqrt(2.0)))
        for expected_prec, got_prec, got in outs:
            self.assertEqual(got_prec, expected_prec)
            np.testing.assert_allclose(got, ref, atol=5e-3)

    def test_non_power_of_two_mean_and_div_on_deferred_2f_input(self):
        plain, m_prec, m_got, d3_prec, d3_got = _run_preset(
            _deferred_nonpow2_div_and_mean_worker,
            "fusefss",
            {"encoder.truncation": "prob", "encoder.matmul_defer_shift": True},
        )
        self.assertEqual(m_prec, 16)
        self.assertEqual(d3_prec, 16)
        np.testing.assert_allclose(m_got, plain.mean(-1), atol=5e-3)
        np.testing.assert_allclose(d3_got, plain / 3.0, atol=5e-3)

    def test_rmsnorm_on_deferred_2f_residual_single_round_prescale(self):
        rounds, prescale_prec, got0, ref0, got2, ref2 = _run_preset(
            _deferred_rmsnorm_worker,
            "fusefss",
            {"encoder.truncation": "prob", "encoder.matmul_defer_shift": True},
        )
        self.assertEqual(rounds, 1)
        self.assertEqual(prescale_prec, 16)
        np.testing.assert_allclose(got0, ref0, atol=1e-2)
        np.testing.assert_allclose(got2, ref2, atol=1e-2)


def _embed_protocol_worker():
    from prix.dealer import get_preproc_stats
    from prix.dealer import reset_preproc_stats
    from prix.step.embedding import f2_embed_online_bytes
    from prix.step.embedding import f2_embed_preproc_bits

    c = prix.comm.get()
    c.set_verbosity(True)
    rng = np.random.default_rng(1234)
    w_np = rng.normal(0.0, 0.5, size=(137, 12)).astype(np.float32)
    idx_np = np.array([[0, 1, 42, 99, 136], [136, 7, 42, 0, 73]], np.int64)
    ref = w_np[idx_np]

    idx_p0 = prix.array(idx_np, precision=0, src=1)
    idx_fp = prix.array(idx_np.astype(np.float32), src=1)

    # 1. Public table under active mode ("fss" for sigma, "f2" otherwise).
    emb_pub = nn.Embedding(137, 12)
    emb_pub.weight = w_np.copy()
    reset_preproc_stats()
    c.reset_communication_stats()
    y_pub = emb_pub(idx_p0)
    pub_rounds = int(c.comm_rounds)
    pub_bytes = int(c.comm_bytes)
    pub_pre = get_preproc_stats()["bytes_l128"]
    got_pub = np.asarray(y_pub.reconstruct())

    # 2. Explicit method overrides ("fss", "f2", "arithmetic") on public table.
    reset_preproc_stats()
    c.reset_communication_stats()
    y_force_fss = idx_p0.evaluate_embed(w_np, method="fss")
    force_fss_rounds = int(c.comm_rounds)
    force_fss_pre = get_preproc_stats()["bytes_l128"]
    got_force_fss = np.asarray(y_force_fss.reconstruct())

    reset_preproc_stats()
    c.reset_communication_stats()
    y_force_f2 = idx_p0.evaluate_embed(w_np, method="f2")
    force_f2_rounds = int(c.comm_rounds)
    force_f2_bytes = int(c.comm_bytes)
    force_f2_pre = get_preproc_stats()["bytes_l128"]
    got_force_f2 = np.asarray(y_force_f2.reconstruct())

    reset_preproc_stats()
    c.reset_communication_stats()
    y_force_arith = idx_p0.evaluate_embed(w_np, method="arithmetic")
    force_arith_rounds = int(c.comm_rounds)
    force_arith_bytes = int(c.comm_bytes)
    force_arith_pre = get_preproc_stats()["bytes_l128"]
    got_force_arith = np.asarray(y_force_arith.reconstruct())

    # 3. Private tables owned by rank 0 and rank 1.
    emb_priv0 = nn.Embedding(137, 12)
    emb_priv0.weight = w_np.copy()
    emb_priv0.make_private(src=0)
    # Warm up one-time masked-weight mask opening before online measurement.
    _ = emb_priv0(idx_p0)
    c.reset_communication_stats()
    y_priv0 = emb_priv0(idx_p0)
    priv0_rounds = int(c.comm_rounds)
    priv0_bytes = int(c.comm_bytes)
    got_priv0 = np.asarray(y_priv0.reconstruct())

    emb_priv1 = nn.Embedding(137, 12)
    emb_priv1.weight = w_np.copy()
    emb_priv1.make_private(src=1)
    got_priv1 = np.asarray(emb_priv1(idx_p0).reconstruct())

    # 3b. Dynamic (non-_wview) private table cleanly falls back to arithmetic.
    w_dyn = prix.array(w_np.copy(), src=0)
    got_dyn_priv = np.asarray(
        idx_p0.evaluate_embed(w_dyn, method="f2").reconstruct()
    )

    # 4. Fixed-point indices (precision > 0), scalar (), V=1, V=29 (<64), empty.
    got_fp = np.asarray(emb_pub(idx_fp).reconstruct())
    sc_idx = prix.array(np.array(73, dtype=np.int64), precision=0, src=1)
    got_scalar = np.asarray(emb_priv0(sc_idx).reconstruct())

    w1_np = np.array([[0.25, -0.75, 1.5]], dtype=np.float32)
    idx1 = prix.array(np.zeros((3,), dtype=np.int64), precision=0, src=0)
    got_v1 = np.asarray(idx1.evaluate_embed(w1_np).reconstruct())

    w29_np = rng.normal(0.0, 0.5, size=(29, 7)).astype(np.float32)
    idx29_np = np.array([0, 28, 17, 2], dtype=np.int64)
    idx29 = prix.array(idx29_np, precision=0, src=1)
    got_v29 = np.asarray(
        idx29.evaluate_embed(w29_np, method="f2").reconstruct()
    )

    empty_idx = prix.array(np.zeros((0, 4), dtype=np.int64), precision=0, src=0)
    c.reset_communication_stats()
    got_empty = np.asarray(emb_priv0(empty_idx).reconstruct())
    empty_rounds = int(c.comm_rounds)

    # 5. Large V=33000 + public jax.Array cache + N=1 decode fast path.
    w_big = rng.normal(0.0, 0.25, size=(33000, 4)).astype(np.float32)
    idx_big_np = rng.integers(0, 33000, size=(135,), dtype=np.int64)
    idx_big = prix.array(idx_big_np, precision=0, src=1)
    c.reset_communication_stats()
    y_big = idx_big.evaluate_embed(w_big)
    big_rounds = int(c.comm_rounds)
    big_bytes = int(c.comm_bytes)
    got_big = np.asarray(y_big.reconstruct())

    import jax.numpy as _jnp

    emb_cached = nn.Embedding(600, 8)
    w_c1 = rng.normal(0.0, 0.5, size=(600, 8)).astype(np.float32)
    w_c2 = rng.normal(0.0, 0.5, size=(600, 8)).astype(np.float32)
    emb_cached.weight = _jnp.asarray(w_c1)
    idx_1_np = np.array([[419]], dtype=np.int64)
    idx_1 = prix.array(idx_1_np, precision=0, src=1)
    got_c1_a = np.asarray(emb_cached(idx_1).reconstruct())
    got_c1_b = np.asarray(emb_cached(idx_1).reconstruct())
    emb_cached.weight = _jnp.asarray(w_c2)
    got_c2 = np.asarray(emb_cached(idx_1).reconstruct())

    bad_method_err = False
    try:
        idx_p0.evaluate_embed(w_np, method="unknown_mode")
    except ValueError:
        bad_method_err = True

    return {
        "ref": ref,
        "pub": (pub_rounds, pub_bytes, pub_pre, got_pub),
        "force_fss": (force_fss_rounds, force_fss_pre, got_force_fss),
        "force_f2": (
            force_f2_rounds,
            force_f2_bytes,
            force_f2_pre,
            got_force_f2,
        ),
        "force_arith": (
            force_arith_rounds,
            force_arith_bytes,
            force_arith_pre,
            got_force_arith,
        ),
        "priv0": (priv0_rounds, priv0_bytes, got_priv0),
        "priv1": got_priv1,
        "dyn_priv": got_dyn_priv,
        "fp": got_fp,
        "scalar": (got_scalar, w_np[73]),
        "v1": (got_v1, np.repeat(w1_np, 3, axis=0)),
        "v29": (got_v29, w29_np[idx29_np]),
        "empty": (empty_rounds, got_empty.shape),
        "big": (big_rounds, big_bytes, got_big, w_big[idx_big_np]),
        "cache": (got_c1_a, got_c1_b, got_c2, w_c1[idx_1_np], w_c2[idx_1_np]),
        "bad_method_err": bad_method_err,
        "f2_exp_pub_big": f2_embed_online_bytes(135, 33000, 4, 20, False, True),
        "f2_exp_pub": (
            f2_embed_online_bytes(10, 137, 12, 20, False, True),
            f2_embed_preproc_bits(10, 137, 12, 20, False, True) / 8.0,
        ),
        "f2_exp_priv": f2_embed_online_bytes(10, 137, 12, 20, True, True),
    }


def _embed_f2_variants_worker():
    """Verify F2 edge modes: direct, k=64, out-of-range error, JAX parity."""
    rng = np.random.default_rng(77)
    w_np = rng.normal(0.0, 0.5, size=(137, 10)).astype(np.float32)
    idx_np = np.array([[0, 5, 64, 136], [13, 136, 1, 99]], np.int64)
    ref = w_np[idx_np]
    idx = prix.array(idx_np, precision=0, src=1)

    emb_priv = nn.Embedding(137, 10, method="f2")
    emb_priv.weight = w_np.copy()
    emb_priv.make_private(src=0)

    c = prix.comm.get()
    c.set_verbosity(True)

    # Direct B2A (2R public, 3R private).
    with prix.cfg.temp_override({"mpc.embed_b2a": "direct"}):
        _ = emb_priv(idx)
        c.reset_communication_stats()
        y_dir_pub = idx.evaluate_embed(w_np, method="f2")
        dir_pub_r = int(c.comm_rounds)
        dir_pub_b = int(c.comm_bytes)
        got_dir_pub = np.asarray(y_dir_pub.reconstruct())

        c.reset_communication_stats()
        y_dir_priv = emb_priv(idx)
        dir_priv_r = int(c.comm_rounds)
        dir_priv_b = int(c.comm_bytes)
        got_dir_priv = np.asarray(y_dir_priv.reconstruct())

    # 64-bit embed_int_bits=None (2R public, 3R private).
    w_huge = np.full((8, 4), 25.0, dtype=np.float32)
    idx_small = prix.array(
        np.array([0, 3, 7], dtype=np.int64), precision=0, src=1
    )
    with prix.cfg.temp_override({"mpc.embed_int_bits": None}):
        got_k64 = np.asarray(
            idx_small.evaluate_embed(w_huge, method="f2").reconstruct()
        )

    # Out-of-range ValueError under bounded embed_int_bits=4 (|E| < 8).
    oob_raised = False
    try:
        idx_small.evaluate_embed(w_huge, method="f2")
    except ValueError:
        oob_raised = True

    # Pure-JAX fallback bit-parity with CPU C FFI.
    old_c = os.environ.get("PRIX_DISABLE_STEP_C")
    os.environ["PRIX_DISABLE_STEP_C"] = "1"
    try:
        got_jax_pub = np.asarray(
            idx.evaluate_embed(w_np, method="f2").reconstruct()
        )
        got_jax_priv = np.asarray(emb_priv(idx).reconstruct())
    finally:
        if old_c is None:
            os.environ.pop("PRIX_DISABLE_STEP_C", None)
        else:
            os.environ["PRIX_DISABLE_STEP_C"] = old_c

    return {
        "ref": ref,
        "dir_pub": (dir_pub_r, dir_pub_b, got_dir_pub),
        "dir_priv": (dir_priv_r, dir_priv_b, got_dir_priv),
        "k64": (got_k64, np.full((3, 4), 25.0, dtype=np.float32)),
        "oob_raised": oob_raised,
        "jax_parity": (got_jax_pub, got_jax_priv),
    }


def _embed_dealer_parity_trace():
    rng = np.random.default_rng(99)
    w_pub = rng.normal(0.0, 0.5, size=(50, 8)).astype(np.float32)
    emb_priv = nn.Embedding(50, 8)
    emb_priv.weight = rng.normal(0.0, 0.5, size=(50, 8)).astype(np.float32)
    emb_priv.make_private(src=0)
    idx = prix.array(np.zeros((2, 3), dtype=np.int64), precision=0, src=1)
    return (idx.evaluate_embed(w_pub) + emb_priv(idx)).reconstruct()


def _embed_dealer_parity_worker(dealer_mode, bundle_dir=None):
    import prix.dealer as dealer

    rng = np.random.default_rng(99)
    w_pub = rng.normal(0.0, 0.5, size=(50, 8)).astype(np.float32)
    w_priv = rng.normal(0.0, 0.5, size=(50, 8)).astype(np.float32)
    idx_np = np.array([[0, 17, 49], [49, 3, 25]], dtype=np.int64)
    ref = w_pub[idx_np] + w_priv[idx_np]

    emb_priv = nn.Embedding(50, 8)
    emb_priv.weight = w_priv.copy()
    emb_priv.make_private(src=0)

    r = prix.comm.get().get_rank()
    if dealer_mode == "offline":
        dealer.bind_setup(dealer.receive_setup())
        pre = dealer.prepare(dealer.receive())
    elif dealer_mode == "files":
        dealer.bind_setup(
            dealer.load(os.path.join(bundle_dir, f"setup_party{r}.prixpre"))
        )
        pre = dealer.prepare(
            dealer.load(os.path.join(bundle_dir, f"party{r}_00000.prixpre"))
        )
    else:
        pre = None

    idx = prix.array(idx_np, precision=0, src=1)
    if dealer_mode == "online":
        # Trigger one-time static-weight mask opening before online measurement,
        # using a second fresh inference call for online round/byte parity.
        _ = emb_priv(prix.array(idx_np, precision=0, src=1))

    c = prix.comm.get()
    c.set_verbosity(True)
    c.reset_communication_stats()
    if pre is not None:
        with dealer.replay(pre):
            y = idx.evaluate_embed(w_pub) + emb_priv(idx)
    else:
        y = idx.evaluate_embed(w_pub) + emb_priv(idx)
    online_rounds = int(c.comm_rounds)
    online_bytes = int(c.comm_bytes)
    got = np.asarray(y.reconstruct())
    return online_rounds, online_bytes, got, ref


def _embed_three_party_worker():
    rng = np.random.default_rng(31)
    w_np = rng.normal(0.0, 0.5, size=(29, 8)).astype(np.float32)
    idx_np = np.array([0, 14, 28, 3], dtype=np.int64)
    idx = prix.array(idx_np, precision=0, src=2)

    got_pub = np.asarray(idx.evaluate_embed(w_np).reconstruct())
    emb = nn.Embedding(29, 8)
    emb.weight = w_np.copy()
    emb.make_private(src=0)
    got_priv = np.asarray(emb(idx).reconstruct())

    got_arith_pub = np.asarray(
        idx.evaluate_embed(w_np, method="arithmetic").reconstruct()
    )
    emb_ar = nn.Embedding(29, 8, method="arithmetic")
    emb_ar.weight = w_np.copy()
    emb_ar.make_private(src=1)
    got_arith_priv = np.asarray(emb_ar(idx).reconstruct())

    fss_rejected = False
    try:
        idx.evaluate_embed(w_np, method="fss")
    except ValueError:
        fss_rejected = True
    return (
        got_pub,
        got_priv,
        got_arith_pub,
        got_arith_priv,
        w_np[idx_np],
        fss_rejected,
    )


class TestEmbeddingProtocols(unittest.TestCase):
    def test_fss_and_arithmetic_embedding_public_and_private_tables(self):
        # J = ceil(log2(137)) = 8 -> FSS key = 8*16 + 16 = 144 B/elem (1440 B).
        # Arithmetic pads V=137 -> V_pad = 256 (B=8 bits): 8*(256+1) B/tok.
        fss_expected_pre = 10 * (8 * 16 + 16)
        arith_expected_pre = 10 * (256 + 1) * 8

        configs = [
            ("sigma", {"mpc.dealer": "online"}, True),
            ("sigma", {"mpc.dealer": "simulated"}, True),
            (
                "sigma",
                {"mpc.dealer": "online", "mpc.fss_prg": "chacha12"},
                True,
            ),
            ("step", {"mpc.dealer": "online"}, False),
            ("step", {"mpc.dealer": "simulated"}, False),
            ("crypten", {"mpc.dealer": "online"}, False),
        ]
        for mode, overrides, auto_is_fss in configs:
            res = _run_preset(
                _embed_protocol_worker, mode, overrides, timeout=240
            )
            ref = res["ref"]
            f2_pub_info, f2_pub_pre = res["f2_exp_pub"]
            f2_priv_info = res["f2_exp_priv"]
            pub_rounds, pub_bytes, pub_pre, got_pub = res["pub"]
            if auto_is_fss:
                self.assertEqual(pub_rounds, 1, (mode, overrides))
                self.assertEqual(pub_bytes, 10 * 8, (mode, overrides))
                self.assertEqual(pub_pre, fss_expected_pre, (mode, overrides))
            else:
                self.assertEqual(pub_rounds, f2_pub_info[0], (mode, overrides))
                self.assertEqual(pub_bytes, f2_pub_info[1], (mode, overrides))
                self.assertEqual(pub_pre, f2_pub_pre, (mode, overrides))
            np.testing.assert_allclose(got_pub, ref, atol=1e-3)

            f_fss_rounds, f_fss_pre, got_f_fss = res["force_fss"]
            self.assertEqual(f_fss_rounds, 1)
            self.assertEqual(f_fss_pre, fss_expected_pre)
            np.testing.assert_allclose(got_f_fss, ref, atol=1e-3)

            f_f2_r, f_f2_b, f_f2_pre, got_f_f2 = res["force_f2"]
            self.assertEqual(f_f2_r, f2_pub_info[0])
            self.assertEqual(f_f2_b, f2_pub_info[1])
            self.assertEqual(f_f2_pre, f2_pub_pre)
            np.testing.assert_allclose(got_f_f2, ref, atol=1e-3)

            f_ar_rounds, f_ar_bytes, f_ar_pre, got_f_ar = res["force_arith"]
            self.assertEqual(f_ar_rounds, 1)
            self.assertEqual(f_ar_bytes, 16)  # 10 * 8 bits -> 2 u64 words
            self.assertEqual(f_ar_pre, arith_expected_pre)
            np.testing.assert_allclose(got_f_ar, ref, atol=1e-3)

            priv0_rounds, priv0_bytes, got_priv0 = res["priv0"]
            if auto_is_fss:
                self.assertEqual(priv0_rounds, 2)
                self.assertEqual(priv0_bytes, 10 * 8 + 10 * 137 * 8)
            else:
                self.assertEqual(priv0_rounds, f2_priv_info[0])
                self.assertEqual(priv0_bytes, f2_priv_info[1])
            np.testing.assert_allclose(got_priv0, ref, atol=1e-3)
            np.testing.assert_allclose(res["priv1"], ref, atol=1e-3)
            np.testing.assert_allclose(res["dyn_priv"], ref, atol=1e-3)
            np.testing.assert_allclose(res["fp"], ref, atol=1e-3)

            got_sc, ref_sc = res["scalar"]
            np.testing.assert_allclose(got_sc, ref_sc, atol=1e-3)
            got_v1, ref_v1 = res["v1"]
            np.testing.assert_allclose(got_v1, ref_v1, atol=1e-3)
            got_v29, ref_v29 = res["v29"]
            np.testing.assert_allclose(got_v29, ref_v29, atol=1e-3)

            empty_rounds, empty_shape = res["empty"]
            self.assertEqual(empty_rounds, 0)
            self.assertEqual(empty_shape, (0, 4, 12))

            big_rounds, big_bytes, got_big, ref_big = res["big"]
            if auto_is_fss:
                self.assertEqual(big_rounds, 1)
                self.assertEqual(big_bytes, 135 * 8)
            else:
                self.assertEqual(big_rounds, res["f2_exp_pub_big"][0])
                self.assertEqual(big_bytes, res["f2_exp_pub_big"][1])
            np.testing.assert_allclose(got_big, ref_big, atol=1e-3)
            got_c1_a, got_c1_b, got_c2, ref_c1, ref_c2 = res["cache"]
            np.testing.assert_allclose(got_c1_a, ref_c1, atol=1e-3)
            np.testing.assert_array_equal(got_c1_a, got_c1_b)
            np.testing.assert_allclose(got_c2, ref_c2, atol=1e-3)
            self.assertTrue(res["bad_method_err"])

        # F2 direct B2A, k=64 unbounded, out-of-range error, and JAX parity.
        from prix.step.embedding import f2_embed_online_bytes

        vres = _run_preset(
            _embed_f2_variants_worker,
            "step",
            {"mpc.dealer": "online"},
            timeout=240,
        )
        ref_v = vres["ref"]
        dr_p, db_p, got_dp = vres["dir_pub"]
        dr_pr, db_pr, got_dpr = vres["dir_priv"]
        self.assertEqual(
            (dr_p, db_p), f2_embed_online_bytes(8, 137, 10, 20, False, False)
        )
        self.assertEqual(
            (dr_pr, db_pr), f2_embed_online_bytes(8, 137, 10, 20, True, False)
        )
        np.testing.assert_allclose(got_dp, ref_v, atol=1e-3)
        np.testing.assert_allclose(got_dpr, ref_v, atol=1e-3)
        np.testing.assert_allclose(vres["k64"][0], vres["k64"][1], atol=1e-3)
        self.assertTrue(vres["oob_raised"])
        np.testing.assert_allclose(vres["jax_parity"][0], ref_v, atol=1e-3)
        np.testing.assert_allclose(vres["jax_parity"][1], ref_v, atol=1e-3)

    def test_embedding_four_dealer_parity(self):
        import functools
        import tempfile

        import prix.dealer as dealer
        from prix.step.embedding import f2_embed_online_bytes

        f2_pub_r, f2_pub_b = f2_embed_online_bytes(6, 50, 8, 20, False, True)
        f2_priv_r, f2_priv_b = f2_embed_online_bytes(6, 50, 8, 20, True, True)
        mode_expectations = [
            ("sigma", 3, 6 * 8 + (6 * 8 + 6 * 50 * 8)),
            ("step", f2_pub_r + f2_priv_r, f2_pub_b + f2_priv_b),
        ]
        for mode, expected_rounds, expected_bytes in mode_expectations:
            tr = dealer.trace(
                _embed_dealer_parity_trace, world_size=2, mode=mode
            )
            results = {}
            results["online"] = _run_preset(
                functools.partial(_embed_dealer_parity_worker, "online"),
                mode,
                {"mpc.dealer": "online"},
                timeout=240,
            )
            results["simulated"] = _run_preset(
                functools.partial(_embed_dealer_parity_worker, "simulated"),
                mode,
                {"mpc.dealer": "simulated"},
                timeout=240,
            )
            results["offline"] = _run_preset(
                functools.partial(_embed_dealer_parity_worker, "offline"),
                mode,
                {"mpc.dealer": "offline"},
                timeout=240,
                dealer=dealer.Job(tr, n=1),
            )
            with tempfile.TemporaryDirectory() as bdir:
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config(mode)
                    setup, bundles = dealer.generate(tr, n=1)
                    dealer.write_bundles(setup, bundles, bdir)
                results["files"] = _run_preset(
                    functools.partial(
                        _embed_dealer_parity_worker, "files", bdir
                    ),
                    mode,
                    {"mpc.dealer": "files"},
                    timeout=240,
                )

            for dlr, (rounds, nbytes, got, ref) in results.items():
                self.assertEqual(rounds, expected_rounds, (mode, dlr))
                self.assertEqual(nbytes, expected_bytes, (mode, dlr))
                np.testing.assert_allclose(
                    got, ref, atol=1e-3, err_msg=f"{mode}/{dlr}"
                )

    def test_embedding_three_parties(self):
        for dealer_ov in (
            {"mpc.dealer": "online"},
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": True},
        ):
            with prix.cfg.temp_override(dealer_ov):
                prix.cfg.load_config("step")
                (
                    got_pub,
                    got_priv,
                    got_arith_pub,
                    got_arith_priv,
                    ref,
                    fss_rejected,
                ) = prix.run(
                    _embed_three_party_worker, world_size=3, timeout=240
                )
            np.testing.assert_allclose(got_pub, ref, atol=1e-3)
            np.testing.assert_allclose(got_priv, ref, atol=1e-3)
            np.testing.assert_allclose(got_arith_pub, ref, atol=1e-3)
            np.testing.assert_allclose(got_arith_priv, ref, atol=1e-3)
            self.assertTrue(fss_rejected)

    def test_embedding_non_pow2_no_wrap_around(self):
        import jax.numpy as _jnp

        from prix.protocols import _shift_one_hot_rows
        from prix.step.embedding import embed_pad_bits
        from prix.step.embedding import shift_f2_one_hot_jit

        vocab_size = 137
        _, v_pad = embed_pad_bits(vocab_size)
        r = np.full((vocab_size,), np.int64(-1 << 63), dtype=np.int64)
        xs = np.arange(vocab_size, dtype=np.int64)
        c = ((xs - r) & np.int64(v_pad - 1)).astype(np.uint64)

        oh_arith = np.zeros((vocab_size, v_pad), dtype=np.int64)
        oh_arith[xs, (r.astype(np.uint64) & np.uint64(v_pad - 1))] = 1
        got_arith = np.asarray(
            _shift_one_hot_rows(
                _jnp.asarray(oh_arith), _jnp.asarray(c), vocab_size
            )
        )
        np.testing.assert_array_equal(
            got_arith, np.eye(vocab_size, dtype=np.int64)
        )

        w_v = v_pad >> 6
        oh_f2 = np.zeros((vocab_size, w_v), dtype=np.uint64)
        rb = r.astype(np.uint64) & np.uint64(v_pad - 1)
        oh_f2[xs, (rb >> np.uint64(6)).astype(np.intp)] = np.uint64(1) << (
            rb & np.uint64(63)
        )
        got_f2 = np.asarray(
            shift_f2_one_hot_jit(
                _jnp.asarray(oh_f2.view(np.int64)),
                _jnp.asarray(c.astype(np.uint32)),
                v_pad,
                vocab_size,
            )
        ).view(np.uint64)
        for u in range(vocab_size):
            w_idx = u >> 6
            bit = (int(got_f2[u, w_idx]) >> (u & 63)) & 1
            self.assertEqual(bit, 1, f"u={u}")
            tot = sum(
                int(got_f2[u, j]).bit_count() for j in range(got_f2.shape[1])
            )
            self.assertEqual(tot, 1, f"u={u}")


def _window_parities_worker():
    """Verify grotto_window_parities_jit across J, j_depth, and PRGs."""
    import jax.numpy as jnp

    from prix.fss.comparisons import dpf_gen_jit
    from prix.fss.primitives import seed_from_raw
    from prix.fss.wave_full import grotto_window_parities_jit
    from prix.runtime.csrc_loader import aes_available

    prgs = ["chacha12"] + (["aes128-ni"] if aes_available() else [])
    cases = [
        (16, 0, 4),
        (16, 4, 0),
        (24, 4, 8),
        (64, 7, 12),
        (64, 8, 13),
    ]
    rng = np.random.default_rng(101)
    for prg in prgs:
        with prix.cfg.temp_override({"mpc.fss_prg": prg}):
            for nbits, J, j_depth in cases:
                n = 64
                mask = (1 << nbits) - 1
                two_J = 1 << J
                step = 1 << j_depth
                e_vals = [
                    int(v) & mask
                    for v in rng.integers(
                        -(2**63), 2**63, size=n, dtype=np.int64, endpoint=False
                    ).view(np.uint64)
                ]
                # Cover off=0, off=2^J-1, and e_lo extremes explicitly.
                e_vals[0] = (e_vals[0] & ~((two_J << j_depth) - 1)) & mask
                e_vals[1] = (
                    e_vals[1] | ((two_J - 1) << j_depth) | (step - 1)
                ) & mask
                e_vals[2] = (
                    (e_vals[2] & ~((two_J << j_depth) - 1)) | (step - 1)
                ) & mask
                e_vals[3] = (e_vals[3] & ~(step - 1)) & mask
                alphas = [
                    int(v) & mask
                    for v in rng.integers(
                        -(2**63), 2**63, size=n, dtype=np.int64, endpoint=False
                    ).view(np.uint64)
                ]
                # Place most alphas inside the window across edge and mid bins.
                for idx in range(0, 48):
                    seg_i = idx % two_J
                    lo_off = (
                        0
                        if idx % 3 == 0
                        else (step - 1 if idx % 3 == 1 else step // 2)
                    )
                    alphas[idx] = (e_vals[idx] + seg_i * step + lo_off) & mask
                # Boundary just past the window: must produce all zeros.
                alphas[48] = (e_vals[48] + two_J * step) & mask

                e_arr = np.array(e_vals, dtype=np.uint64)
                a_arr = np.array(alphas, dtype=np.uint64)
                k0 = seed_from_raw(
                    jnp.asarray(rng.integers(0, 2**63, n, dtype=np.int64)),
                    jnp.asarray(rng.integers(0, 2**63, n, dtype=np.int64)),
                )
                k1 = seed_from_raw(
                    jnp.asarray(rng.integers(0, 2**63, n, dtype=np.int64)),
                    jnp.asarray(rng.integers(0, 2**63, n, dtype=np.int64)),
                )
                cw = dpf_gen_jit(jnp.asarray(a_arr), k0, k1, nbits)
                e_j = jnp.asarray(e_arr).view(jnp.int64)
                p0 = grotto_window_parities_jit(
                    e_j, k0, cw, 0, nbits, J, j_depth
                )
                p1 = grotto_window_parities_jit(
                    e_j, k1, cw, 1, nbits, J, j_depth
                )
                want_dtype = jnp.bool_ if J > 5 else jnp.uint64
                assert p0.dtype == want_dtype, (prg, J, p0.dtype)
                assert p1.dtype == want_dtype, (prg, J, p1.dtype)
                got = np.asarray(p0, dtype=np.uint8) ^ np.asarray(
                    p1, dtype=np.uint8
                )
                exp = np.zeros((two_J, n), dtype=np.uint8)
                for idx in range(n):
                    delta = (alphas[idx] - e_vals[idx]) & mask
                    seg_i = delta >> j_depth
                    if seg_i < two_J:
                        exp[seg_i, idx] = 1
                np.testing.assert_array_equal(
                    got,
                    exp,
                    err_msg=f"prg={prg} nbits={nbits} J={J} j={j_depth}",
                )
    return prgs


def _wave_full_activations_worker():
    """Evaluate all five tight-window bior-wave activations with far tails."""
    c = prix.comm.get()
    c.set_verbosity(True)
    xs = np.concatenate(
        [
            np.linspace(-18.0, 18.0, 129),
            np.array([-500.0, -50.0, 50.0, 500.0]),
        ]
    ).astype(np.float32)
    x = prix.array(xs, src=0)
    out = {"xs": xs}
    for name in ("gelu", "silu", "sigmoid", "tanh", "erf"):
        c.reset_communication_stats()
        y = getattr(x, name)()
        out[name] = (
            int(c.comm_rounds),
            int(c.comm_bytes),
            np.asarray(y.reconstruct(), dtype=np.float64),
        )
    return out


class TestWaveFullWindowParities(unittest.TestCase):
    def test_window_parities_exact_aes_and_chacha(self):
        prgs = prix.run(_window_parities_worker, world_size=1, timeout=300)
        self.assertIn("chacha12", prgs)

    def test_wave_tight_window_activations_accuracy_and_cost(self):
        from scipy.special import erf

        for dlr in ("online", "simulated"):
            res = _run_preset(
                _wave_full_activations_worker,
                "wave",
                {"mpc.dealer": dlr},
                timeout=300,
            )
            x64 = res["xs"].astype(np.float64)
            n = x64.size
            refs = {
                "gelu": (
                    0.5 * x64 * (1.0 + erf(x64 / np.sqrt(2.0))),
                    48 * n,
                    1e-3,
                ),
                "silu": (
                    x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0))),
                    48 * n,
                    2e-3,
                ),
                "sigmoid": (
                    1.0 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0))),
                    40 * n,
                    1.5e-3,
                ),
                "tanh": (np.tanh(x64), 40 * n, 2e-3),
                "erf": (erf(x64), 40 * n, 1e-3),
            }
            for name, (ref, exp_bytes, tol) in refs.items():
                rounds, nbytes, got = res[name]
                self.assertEqual(rounds, 2, f"{dlr}:{name}:rounds")
                self.assertEqual(nbytes, exp_bytes, f"{dlr}:{name}:bytes")
                err = float(np.abs(got - ref).max())
                self.assertLess(err, tol, f"{dlr}:{name}:max_err={err:.3e}")


def _ring_simd_2pc_worker(impl):
    os.environ["PRIX_MATMUL_IMPL"] = impl
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((16, 64)).astype(np.float32) * 0.5
    w_np = rng.standard_normal((64, 96)).astype(np.float32) * 0.5
    x = prix.array(x_np, src=0)
    w = prix.array(w_np, src=1)
    y = x @ w
    return np.asarray(y.reconstruct(), dtype=np.float64), (x_np @ w_np).astype(
        np.float64
    )


class TestCpuSimdAndBalancedRingMatmul(unittest.TestCase):
    def test_balanced_22b_f64_bit_exact_extremes_and_large_k(self):
        import jax
        import jax.numpy as jnp

        from prix.ring import _int64_matmul
        from prix.ring import _split_s22_f64

        extremes = np.array(
            [
                0,
                1,
                -1,
                (1 << 63) - 1,
                -(1 << 63),
                -(1 << 21),
                -(1 << 21) - 1,
                (1 << 21) - 1,
                (1 << 21),
                (1 << 44) - 1,
                -(1 << 44),
            ],
            dtype=np.int64,
        )
        d0, d1, d2 = _split_s22_f64(jnp.asarray(extremes))
        recon = (
            d0.astype(jnp.int64).astype(jnp.uint64)
            + (d1.astype(jnp.int64).astype(jnp.uint64) << jnp.uint64(22))
            + (d2.astype(jnp.int64).astype(jnp.uint64) << jnp.uint64(44))
        ).view(jnp.int64)
        np.testing.assert_array_equal(np.asarray(recon), extremes)

        rng = np.random.default_rng(42)
        info = np.iinfo(np.int64)
        old = os.environ.get("PRIX_MATMUL_IMPL")
        os.environ["PRIX_MATMUL_IMPL"] = "f64"
        try:
            shapes = [
                ((7, 768), (768, 13)),
                ((5, 2048), (2048, 9)),
                ((4, 3072), (3072, 7)),
                ((3, 5, 768), (1, 768, 11)),
                ((2, 3, 19, 64), (2, 3, 64, 17)),
                ((1, 768), (768, 19)),
            ]
            j_mm = jax.jit(_int64_matmul)
            for sa, sb in shapes:
                a_np = rng.integers(
                    info.min, info.max, size=sa, dtype=np.int64, endpoint=True
                )
                b_np = rng.integers(
                    info.min, info.max, size=sb, dtype=np.int64, endpoint=True
                )
                a_np.flat[: len(extremes)] = extremes[: a_np.size]
                b_np.flat[: len(extremes)] = extremes[: b_np.size]
                ref = np.matmul(a_np, b_np)
                got_e = np.asarray(
                    _int64_matmul(jnp.asarray(a_np), jnp.asarray(b_np)),
                    dtype=np.int64,
                )
                got_j = np.asarray(
                    j_mm(jnp.asarray(a_np), jnp.asarray(b_np)),
                    dtype=np.int64,
                )
                np.testing.assert_array_equal(got_e, ref)
                np.testing.assert_array_equal(got_j, ref)
        finally:
            if old is None:
                os.environ.pop("PRIX_MATMUL_IMPL", None)
            else:
                os.environ["PRIX_MATMUL_IMPL"] = old

    def test_cpu_simd_int64_matmul_bit_exact_all_isas(self):
        import jax
        import jax.numpy as jnp

        from prix.ring import _int64_matmul
        from prix.runtime.csrc_loader import cpu_matmul_isa

        isa = cpu_matmul_isa()
        if isa == 0:
            self.skipTest("x86-64 AVX2/AVX-512DQ CPU SIMD not available")

        rng = np.random.default_rng(123)
        info = np.iinfo(np.int64)
        impls = ["simd", "avx2"] + (["avx512"] if isa >= 2 else [])
        shapes = [
            ((1, 768), (768, 37)),
            ((1, 17), (17, 19)),
            ((19, 273), (273, 35)),
            ((64, 512), (512, 64)),
            ((3, 17, 65), (1, 65, 33)),
            ((1, 13, 41), (3, 41, 19)),
            ((2, 3, 19, 64), (2, 3, 64, 21)),
            ((768,), (768, 25)),
            ((13, 64), (64,)),
            ((64,), (64,)),
            ((0, 16), (16, 8)),
            ((8, 0), (0, 8)),
        ]
        old = os.environ.get("PRIX_MATMUL_IMPL")
        try:
            for impl in impls:
                os.environ["PRIX_MATMUL_IMPL"] = impl
                j_mm = jax.jit(_int64_matmul)
                for sa, sb in shapes:
                    a_np = rng.integers(
                        info.min,
                        info.max,
                        size=sa,
                        dtype=np.int64,
                        endpoint=True,
                    )
                    b_np = rng.integers(
                        info.min,
                        info.max,
                        size=sb,
                        dtype=np.int64,
                        endpoint=True,
                    )
                    ref = np.matmul(a_np, b_np)
                    got_e = np.asarray(
                        _int64_matmul(jnp.asarray(a_np), jnp.asarray(b_np)),
                        dtype=np.int64,
                    )
                    got_j = np.asarray(
                        j_mm(jnp.asarray(a_np), jnp.asarray(b_np)),
                        dtype=np.int64,
                    )
                    np.testing.assert_array_equal(
                        got_e, ref, f"{impl} eager {sa}@{sb}"
                    )
                    np.testing.assert_array_equal(
                        got_j, ref, f"{impl} jit {sa}@{sb}"
                    )
            os.environ["PRIX_MATMUL_IMPL"] = "simd"
            # Transposed RHS under jit and int32/uint64 inputs.
            a_t = rng.integers(
                info.min, info.max, size=(32, 64), dtype=np.int64, endpoint=True
            )
            w_t = rng.integers(
                info.min, info.max, size=(48, 64), dtype=np.int64, endpoint=True
            )
            got_t = np.asarray(
                jax.jit(lambda x, w: _int64_matmul(x, w.T))(
                    jnp.asarray(a_t), jnp.asarray(w_t)
                ),
                dtype=np.int64,
            )
            np.testing.assert_array_equal(got_t, np.matmul(a_t, w_t.T))
            got_u = np.asarray(
                _int64_matmul(
                    jnp.asarray(a_t.view(np.uint64)),
                    jnp.asarray(w_t.T.copy().view(np.uint64)),
                ),
                dtype=np.int64,
            )
            np.testing.assert_array_equal(got_u, np.matmul(a_t, w_t.T))
            a32 = np.ones((32, 64), dtype=np.int32)
            b32 = np.full((64, 32), 3, dtype=np.int32)
            got32 = np.asarray(
                _int64_matmul(jnp.asarray(a32), jnp.asarray(b32)),
                dtype=np.int64,
            )
            np.testing.assert_array_equal(
                got32, np.full((32, 32), 192, dtype=np.int64)
            )
        finally:
            if old is None:
                os.environ.pop("PRIX_MATMUL_IMPL", None)
            else:
                os.environ["PRIX_MATMUL_IMPL"] = old

    def test_cpu_simd_and_f64_2pc_online_dealer_parity(self):
        for impl in ("auto", "f64"):
            got, ref = prix.run(
                _ring_simd_2pc_worker,
                impl,
                world_size=2,
                mode="spline",
                timeout=180,
            )
            err = float(np.abs(got - ref).max())
            self.assertLess(err, 1e-2, f"impl={impl}: max_err={err:.3e}")

    def test_tpu_gpu_audit_regressions(self):
        """Pin TPU/GPU audit fixes: restaging lock, VMEM chunking, Int8Linear,
        bf16/fp16 encode, device table caching, and HE NTT accel chunking."""
        from collections import deque
        from types import SimpleNamespace
        from unittest import mock

        import jax.numpy as jnp

        from prix import encoder
        from prix.dealer import kernels as d_kernels
        from prix.dealer import staging
        from prix.fss import embedding as fss_emb
        from prix.fss import primitives as fss_prim
        from prix.he.ntt import RNSNTT
        from prix.nn.experimental import quantized

        # 1) `_restage_to_device` on GPU uses a local file lock and never calls
        #    `comm.barrier()` (preventing deadlocks in heterogeneous GPU+CPU).
        fake_pre = SimpleNamespace(
            items=deque(
                [(("op",), "fp", ("val", staging._StagedArray(np.ones(4))))]
            )
        )
        fake_comm = mock.MagicMock()
        with (
            mock.patch("jax.default_backend", return_value="gpu"),
            mock.patch("prix.communicator.is_initialized", return_value=True),
            mock.patch("prix.communicator.get", return_value=fake_comm),
        ):
            staging._restage_to_device(fake_pre)
        fake_comm.barrier.assert_not_called()

        # 2) `_prg_raw_chunked` is bit-identical to `_prg_raw` under TPU scan.
        seed = jnp.asarray([0x123456789ABCDEF0, 0x0FEDCBA987654321], jnp.uint64)
        ref_prg = np.asarray(d_kernels._prg_raw(seed, jnp.uint64(13), (75,)))
        with (
            mock.patch("jax.default_backend", return_value="tpu"),
            mock.patch.object(d_kernels, "_PRZS_CHUNK_U64_TPU", 16),
        ):
            got_prg = np.asarray(
                d_kernels._prg_raw_chunked(seed, jnp.uint64(13), 75)
            )
        np.testing.assert_array_equal(got_prg, ref_prg)

        # 3) `_embed_dpf_chunk` respects TPU VMEM lane budget.
        with (
            mock.patch.object(fss_emb, "_use_aes_fss", return_value=False),
            mock.patch("jax.default_backend", return_value="tpu"),
        ):
            for j in (12, 15, 17):
                c = fss_emb._embed_dpf_chunk(j)
                self.assertGreaterEqual(c, 1)
                self.assertLessEqual(c * (1 << j), fss_prim._EVAL_LANES_TPU)

        # 4) `Int8Linear` K-chunking & T4 fallback match exact int64 matmul.
        rng = np.random.default_rng(99)
        x_i64 = rng.integers(-(1 << 60), 1 << 60, size=(3, 50), dtype=np.int64)
        w_i8 = rng.integers(-127, 128, size=(50, 7), dtype=np.int8)
        ref_q = np.matmul(x_i64, w_i8.astype(np.int64))
        with mock.patch.object(quantized, "_INT8_X_I64_MAX_K", 16):
            got_q = np.asarray(
                quantized._int8_x_int64_matmul_int8_jit(
                    jnp.asarray(x_i64), jnp.asarray(w_i8)
                )
            )
        np.testing.assert_array_equal(got_q, ref_q)
        with (
            mock.patch("jax.default_backend", return_value="gpu"),
            mock.patch(
                "prix.ring._gpu_int8_gemm_supported", return_value=False
            ),
        ):
            got_fb = np.asarray(
                quantized._int8_x_int64_matmul_jit(
                    jnp.asarray(x_i64), jnp.asarray(w_i8)
                )
            )
        np.testing.assert_array_equal(got_fb, ref_q)

        # 5) `encode()` handles float16/bfloat16 via exact float32 scaling, and
        #    `cached_device_tree` reuses cached buffers.
        vals = np.array([-3.25, -0.5, 0.0, 1.75, 12.5], dtype=np.float32)
        for dt in (jnp.float16, jnp.bfloat16):
            x_low = jnp.asarray(vals, dtype=dt)
            got_enc = np.asarray(encoder.encode(x_low, precision=16))
            ref_enc = np.round(
                np.asarray(x_low, dtype=np.float64) * (1 << 16)
            ).astype(np.int64)
            np.testing.assert_array_equal(got_enc, ref_enc)
        t1 = encoder.cached_device_tree("test_ns", "k1", (np.arange(4),))
        t2 = encoder.cached_device_tree("test_ns", "k1", (np.arange(4),))
        self.assertIs(t1[0], t2[0])

        # 6) `RNSNTT` accel chunk path matches CPU path.
        ntt = RNSNTT(64, [12289, 40961])
        poly = rng.integers(0, 12289, size=(20, 2, 64), dtype=np.int64)
        ref_f = ntt.forward(poly)
        with mock.patch("jax.default_backend", return_value="gpu"):
            got_f = ntt.forward(poly)
            got_i = ntt.inverse(got_f)
        np.testing.assert_array_equal(got_f, ref_f)
        np.testing.assert_array_equal(got_i, poly)

        # 7) `grotto_eval` passes host NumPy `starts` into `grotto_select_jit`
        #    so prefix-plan caching does not trigger a GPU/TPU D2H sync.
        from prix.fss import grotto

        seen_starts = []

        def _fake_select(x_hat, s_init, cw_all, starts, *rest):
            seen_starts.append(starts)
            n_el = int(x_hat.shape[0])
            p_dim = int(rest[3].shape[-1])
            return (
                jnp.zeros((n_el,), dtype=jnp.int64),
                jnp.zeros((n_el, p_dim), dtype=jnp.int64),
            )

        fake_dealer = mock.MagicMock()
        fake_dealer.generate_grotto_key.return_value = (
            jnp.zeros((4,), dtype=jnp.int64),
            jnp.zeros((2, 4), dtype=jnp.uint64),
            jnp.zeros((8, 2, 4), dtype=jnp.uint64),
            jnp.zeros((13, 4), dtype=jnp.int64),
        )
        fake_comm2 = mock.MagicMock()
        fake_comm2.get_rank.return_value = 0
        fake_comm2.all_reduce.side_effect = lambda arr, **kw: arr
        with (
            mock.patch("prix.dealer.get_dealer", return_value=fake_dealer),
            mock.patch("prix.communicator.get", return_value=fake_comm2),
            mock.patch.object(
                grotto, "grotto_select_jit", side_effect=_fake_select
            ),
        ):
            grotto.grotto_eval(
                jnp.zeros((4,), dtype=jnp.int64),
                (4,),
                (8, 3),
                np.array([0, 64, 128], dtype=np.uint64),
                np.ones((3, 3, 3), dtype=np.int64),
                np.zeros((3, 3, 3), dtype=np.int64),
                np.zeros((3, 3, 3), dtype=np.int64),
                np.ones((3, 3), dtype=np.int64),
                8,
                0,
                0,
                8,
                None,
            )
        self.assertEqual(len(seen_starts), 1)
        self.assertIsInstance(seen_starts[0], np.ndarray)


if __name__ == "__main__":
    unittest.main()

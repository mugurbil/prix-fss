#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Grotto piece selection for spline gates (`encoder.spline_selector`)."""

import os
import unittest

import jax.numpy as jnp
import numpy as np
from scipy.special import erf

import prix
from prix.fss import grotto
from prix.fss import spline
from prix.fss.primitives import seed_from_raw
from prix.random import aes_available

_N = 256


def _gate_cases(f):
    fns = prix.cfg.functions
    return [
        (
            "gelu",
            spline.params_from_cfg(fns.gelu),
            f + 14,
            np.linspace(-6.0, 6.0, 997),
        ),
        (
            "exp",
            spline.params_from_cfg(fns.exp),
            f + 14,
            np.linspace(-14.0, 0.0, 997),
        ),
        (
            "inv_sqrt",
            spline.power_params("inv_sqrt", fns.inv_sqrt, f),
            0,
            np.geomspace(2.0**-15, 2.0**15, 997),
        ),
    ]


def _local_outputs(name, params, target_scale, xs, seed):
    """Both parties' gate outputs summed, for one shared mask `r`."""
    f = int(prix.cfg.encoder.precision_bits)
    rng = np.random.default_rng(seed)

    def rnd(*shape):
        return jnp.asarray(
            rng.integers(-(2**63), 2**63, shape, dtype=np.int64, endpoint=False)
        )

    s_args = spline.spec_args(name, params, f, target_scale)
    starts, _, coeffs, nbits, _ = spline.spline_spec(
        name, params, f, target_scale
    )
    W, W_lo, W_hi, a_last = (
        jnp.asarray(t) for t in spline._tables_cached(*s_args)
    )
    starts = jnp.asarray(starts)
    shift, ps, pn = spline.poly_params_from_args(*s_args)
    p = int(coeffs.shape[1])
    n = xs.size
    x = jnp.asarray(np.round(xs * 2.0**f).astype(np.int64))
    r = rnd(n)
    seeds = (seed_from_raw(rnd(n), rnd(n)), seed_from_raw(rnd(n), rnd(n)))
    x_hat = x + r

    rho, cw, vcw, gcw = spline.spline_gen_jit(
        r, seeds[0], seeds[1], nbits, p, shift, ps, pn
    )
    rho_0 = rnd(n, p)
    rho_sh = (rho_0, rho - rho_0)
    y_vdcf = sum(
        spline.spline_eval_jit(
            x_hat,
            rho_sh[b],
            seeds[b],
            cw,
            vcw,
            gcw,
            starts,
            W,
            a_last,
            b,
            nbits,
            shift,
            W_lo,
            W_hi,
            ps,
            pn,
        )
        for b in (0, 1)
    )

    v_mask, w_mask = rnd(n), rnd(p, n)
    cw_g, t_plain = grotto.grotto_gen_jit(
        r, seeds[0], seeds[1], v_mask, w_mask, nbits, p, shift, ps, pn
    )
    t_0 = rnd(*t_plain.shape)
    t_sh = (t_0, t_plain - t_0)
    vw = [
        grotto.grotto_select_jit(
            x_hat,
            seeds[b],
            cw_g,
            starts,
            W,
            W_lo,
            W_hi,
            a_last,
            b,
            nbits,
            shift,
            ps,
            pn,
        )
        for b in (0, 1)
    ]
    v_hat = vw[0][0] + vw[1][0] + v_mask
    w_hat = vw[0][1] + vw[1][1] + w_mask.T
    y_grotto = sum(
        grotto._combine_jit(v_hat, w_hat, t_sh[b], b == 0) for b in (0, 1)
    )
    return np.asarray(y_vdcf), np.asarray(y_grotto), len(starts), p


class TestGrottoSelectionExact(unittest.TestCase):
    """Grotto selection reproduces the vector-DCF gate exactly (mod 2^64)."""

    def _check(self, prg):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            prix.cfg.mpc.fss_prg = prg
            f = int(prix.cfg.encoder.precision_bits)
            for i, (name, params, ts, xs) in enumerate(_gate_cases(f)):
                y_v, y_g, m, _ = _local_outputs(name, params, ts, xs, 11 + i)
                self.assertGreater(m, 1, name)
                np.testing.assert_array_equal(y_g, y_v, err_msg=f"{prg}/{name}")

    def test_chacha(self):
        self._check("chacha12")

    @unittest.skipUnless(aes_available(), "AES-NI not available")
    def test_aes(self):
        self._check("aes128-ni")


def _grotto_party():
    """Worker: GeLU, exp and inv_sqrt with their rounds and online bytes."""
    c = prix.comm.get()
    xs = np.linspace(-3.5, 3.5, _N, dtype=np.float32)
    xn = -np.linspace(0.0, 10.0, _N, dtype=np.float32)
    xp = np.geomspace(2.0**-8, 2.0**12, _N).astype(np.float32)
    res = {}
    for name, x_np, op in (
        ("gelu", xs, lambda a: a.gelu()),
        ("exp", xn, lambda a: a.exp()),
        ("inv_sqrt", xp, lambda a: a.inv_sqrt()),
    ):
        x = prix.array(x_np, src=0)
        c.set_verbosity(True)
        c.reset_communication_stats()
        y = op(x)
        res[name] = (int(c.comm_rounds), int(c.comm_bytes))
        c.set_verbosity(False)
        res[name] += (np.asarray(y.reconstruct()),)
    return res


def _offline_grotto_client():
    """Replays one dealer bundle for `_grotto_party`."""
    import prix.dealer as dealer

    dealer.bind_setup(dealer.receive_setup())
    pre = dealer.prepare(dealer.receive())
    with dealer.replay(pre):
        return [_grotto_party()]


def _refs():
    xs = np.linspace(-3.5, 3.5, _N, dtype=np.float32).astype(np.float64)
    xn = -np.linspace(0.0, 10.0, _N, dtype=np.float32).astype(np.float64)
    xp = np.geomspace(2.0**-8, 2.0**12, _N).astype(np.float32)
    return {
        "gelu": 0.5 * xs * (1.0 + erf(xs / np.sqrt(2.0))),
        "exp": np.exp(xn),
        "inv_sqrt": xp.astype(np.float64) ** -0.5,
    }


class TestGrottoSelectionProtocol(unittest.TestCase):
    """One extra round and 8 (1 + p) B/elem, under every dealer mode."""

    def _run(self, selector, dealer_mode="online"):
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            prix.cfg.encoder.spline_selector = selector
            if dealer_mode == "offline":
                tr = dealer.trace(_grotto_party, world_size=2)
                (res,) = prix.run(
                    _offline_grotto_client,
                    world_size=2,
                    dealer=dealer.Job(tr, n=1),
                    timeout=600,
                )
                return res
            if dealer_mode == "simulated":
                prix.cfg.mpc.dealer = "simulated"
                prix.cfg.mpc.simulated_dealer = True
                prev = os.environ.get("PRIX_SIMULATED_DEALER")
                os.environ["PRIX_SIMULATED_DEALER"] = "1"
                try:
                    return prix.run(_grotto_party, world_size=2, timeout=600)
                finally:
                    if prev is None:
                        os.environ.pop("PRIX_SIMULATED_DEALER", None)
                    else:
                        os.environ["PRIX_SIMULATED_DEALER"] = prev
            return prix.run(_grotto_party, world_size=2, timeout=600)

    def test_costs_and_accuracy(self):
        base = self._run("vdcf")
        runs = {d: self._run("grotto", d) for d in ("online", "simulated")}
        runs["offline"] = self._run("grotto", "offline")
        refs = _refs()
        p = 3
        for label, res in runs.items():
            for name, ref in refs.items():
                rounds, nbytes, got = res[name]
                b_rounds, b_bytes, b_got = base[name]
                self.assertEqual(rounds, b_rounds + 1, f"{label}/{name}")
                self.assertEqual(
                    nbytes, b_bytes + 8 * (1 + p) * _N, f"{label}/{name}"
                )
                tol = 5e-3 if name != "inv_sqrt" else 2e-3
                np.testing.assert_allclose(
                    got,
                    ref,
                    atol=tol,
                    rtol=tol,
                    err_msg=f"{label}/{name}",
                )
                np.testing.assert_allclose(
                    got, b_got, atol=tol, rtol=tol, err_msg=f"{label}/{name}"
                )

    def test_rejects_unknown_selector(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("spline")
            prix.cfg.encoder.spline_selector = "dcfs"
            with self.assertRaisesRegex(Exception, "spline_selector"):
                prix.run(_grotto_party, world_size=2, timeout=300)


if __name__ == "__main__":
    unittest.main()


def _window_case(rng, nbits, J, j_depth, n=64):
    """Random masks and window starts, with plaintext segment indicators."""
    from prix.fss.comparisons import dpf_gen_jit

    mask = (1 << nbits) - 1
    alpha = rng.integers(0, 2**63, n, dtype=np.uint64) & np.uint64(mask)
    e = rng.integers(0, 2**63, n, dtype=np.uint64) & np.uint64(mask)
    # Half the windows start just below alpha so the one-hot is non-trivial.
    near = rng.integers(0, 1 << (J + j_depth), n, dtype=np.uint64)
    e[: n // 2] = (alpha[: n // 2] - near[: n // 2]) & np.uint64(mask)

    def raw():
        return jnp.asarray(rng.integers(-(2**62), 2**62, n, dtype=np.int64))

    k0 = seed_from_raw(raw(), raw())
    k1 = seed_from_raw(raw(), raw())
    cw = dpf_gen_jit(jnp.asarray(alpha), k0, k1, nbits)
    rel = (alpha.astype(object) - e.astype(object)) % (1 << nbits)
    want = np.zeros((1 << J, n), dtype=np.uint64)
    for c in range(n):
        seg = rel[c] >> j_depth
        if seg < (1 << J):
            want[seg, c] = 1
    return jnp.asarray(e.view(np.int64)), (k0, k1), cw, want


class TestGrottoWindowParities(unittest.TestCase):
    """Full-domain window parities equal the plaintext one-hot."""

    def _check(self, prg):
        from prix.fss import wave

        rng = np.random.default_rng(5)
        with prix.cfg.temp_override({"mpc.fss_prg": prg}):
            for nbits, J, j_depth in (
                (64, 4, 7),
                (30, 5, 0),
                (20, 3, 17),
                (12, 4, 8),
            ):
                e, seeds, cw, want = _window_case(rng, nbits, J, j_depth)
                got = [
                    np.asarray(
                        wave.grotto_window_parities_jit(
                            e, seeds[b], cw, b, nbits, J, j_depth
                        )
                    )
                    for b in (0, 1)
                ]
                np.testing.assert_array_equal(
                    got[0] ^ got[1], want, err_msg=f"{prg} {nbits} {J}"
                )

    def test_chacha(self):
        self._check("chacha12")

    @unittest.skipUnless(aes_available(), "AES-NI not available")
    def test_aes(self):
        self._check("aes128-ni")


_WAVE_X = np.concatenate(
    [
        np.linspace(-10.0, 10.0, 241),
        [-(2.0**30), -3000.0, -16.5, -8.0, 7.999, 8.0, 64.5, 3000.0, 2.0**30],
    ]
).astype(np.float32)
_WAVE_FNS = ("gelu", "silu", "sigmoid", "tanh", "erf")


def _wave_full_party():
    """Worker: `wave` preset activations with rounds and online bytes."""
    c = prix.comm.get()
    x = prix.array(_WAVE_X, src=0)
    res = {}
    for name in _WAVE_FNS:
        c.set_verbosity(True)
        c.reset_communication_stats()
        y = getattr(x, name)()
        res[name] = (int(c.comm_rounds), int(c.comm_bytes))
        c.set_verbosity(False)
        res[name] += (np.asarray(y.reconstruct()),)
    return res


def _offline_wave_full_client():
    """Replays one dealer bundle for `_wave_full_party`."""
    import prix.dealer as dealer

    dealer.bind_setup(dealer.receive_setup())
    pre = dealer.prepare(dealer.receive())
    with dealer.replay(pre):
        return [_wave_full_party()]


class TestWaveFullDomain(unittest.TestCase):
    """Wave Section 6.2: exact tails, 2 rounds, 40 (48) B/elem, all dealers."""

    def _run(self, dealer_mode):
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("wave")
            if dealer_mode == "offline":
                tr = dealer.trace(_wave_full_party, world_size=2)
                (res,) = prix.run(
                    _offline_wave_full_client,
                    world_size=2,
                    dealer=dealer.Job(tr, n=1),
                    timeout=900,
                )
                return res
            if dealer_mode == "simulated":
                prix.cfg.mpc.dealer = "simulated"
                prix.cfg.mpc.simulated_dealer = True
                prev = os.environ.get("PRIX_SIMULATED_DEALER")
                os.environ["PRIX_SIMULATED_DEALER"] = "1"
                try:
                    return prix.run(_wave_full_party, world_size=2, timeout=900)
                finally:
                    if prev is None:
                        os.environ.pop("PRIX_SIMULATED_DEALER", None)
                    else:
                        os.environ["PRIX_SIMULATED_DEALER"] = prev
            return prix.run(_wave_full_party, world_size=2, timeout=900)

    def test_tails_costs_and_dealers(self):
        x = _WAVE_X.astype(np.float64)
        refs = {
            "gelu": 0.5 * x * (1.0 + erf(x / np.sqrt(2.0))),
            "silu": x * 0.5 * (1.0 + np.tanh(x / 2.0)),
            "sigmoid": 0.5 * (1.0 + np.tanh(x / 2.0)),
            "tanh": np.tanh(x),
            "erf": erf(x),
        }
        n = _WAVE_X.size
        runs = {d: self._run(d) for d in ("online", "simulated", "offline")}
        for label, res in runs.items():
            for name in _WAVE_FNS:
                rounds, nbytes, got = res[name]
                self.assertEqual(rounds, 2, f"{label}/{name}")
                per = 48 if name in ("gelu", "silu") else 40
                self.assertEqual(nbytes, per * n, f"{label}/{name}")
                # Linear tails are exact up to the input's own rounding.
                # Tables match the spline preset (worst case <= 3e-3).
                tol = 3e-3 + 1e-6 * np.abs(refs[name])
                np.testing.assert_array_less(
                    np.abs(got - refs[name]), tol, err_msg=f"{label}/{name}"
                )


def _wave_ars_party():
    """Worker: one activation followed by a product (one truncation)."""
    rng = np.random.default_rng(0)
    x = prix.array(rng.normal(0, 2, (4, 32)).astype(np.float32), src=0)
    w = prix.array(rng.normal(0, 0.1, (32, 8)).astype(np.float32), src=1)
    (x.gelu() @ w).reconstruct()


class TestWaveArsVariant(unittest.TestCase):
    """`wave_ars` swaps TruncPr for SIGMA's ARS and nothing else."""

    def test_truncation_keys(self):
        import sys

        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "benchmarks")
        )
        from variants_ablation import ABLATION_VARIANTS

        import prix.dealer as dealer

        mode, overrides, _ = ABLATION_VARIANTS["wave_ars"]
        self.assertEqual(mode, "wave")
        self.assertEqual(overrides, {"encoder.trunc_pr": "sigma_ars"})
        methods = {}
        for label, ov in (("wave", {}), ("wave_ars", overrides)):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                for k, v in ov.items():
                    setattr(prix.cfg, k, v)
                tr = dealer.trace(_wave_ars_party, world_size=2)
            methods[label] = {it[0] for it in tr.items}
        self.assertIn("egk_trunc_pr_rng", methods["wave"])
        self.assertNotIn("generate_sigma_tr_key", methods["wave"])
        self.assertIn("generate_sigma_tr_key", methods["wave_ars"])
        self.assertNotIn("egk_trunc_pr_rng", methods["wave_ars"])

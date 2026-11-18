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

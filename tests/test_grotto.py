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
from prix.runtime.csrc_loader import aes_available

_N = 256


def _gate_cases(f):
    fns = prix.cfg.functions
    return [
        (
            "gelu",
            spline.params_from_cfg(fns.gelu),
            0,
            np.linspace(-6.0, 6.0, 997),
        ),
        (
            "exp",
            spline.params_from_cfg(fns.exp),
            0,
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
        p_by_fn = {"gelu": 2, "exp": 2, "inv_sqrt": 3}
        for label, res in runs.items():
            for name, ref in refs.items():
                p = p_by_fn[name]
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


_EXACT_X = np.linspace(-7.0, 7.0, 509).astype(np.float32)
_EXACT_A = np.random.default_rng(3).normal(0, 1, (8, 48)).astype(np.float32)
_EXACT_W = np.random.default_rng(4).normal(0, 0.3, (48, 16)).astype(np.float32)


def _exact_gate_party():
    """Worker: GeLU, SiLU and exp, and GeLU of a matmul, reconstructed."""
    x = prix.array(_EXACT_X, src=0)
    h = prix.array(_EXACT_A, src=0) @ prix.array(_EXACT_W, src=1)
    return [
        np.asarray(x.gelu().reconstruct()),
        np.asarray(x.silu().reconstruct()),
        np.asarray((-x.abs()).exp().reconstruct()),
        np.asarray(h.gelu().reconstruct()),
    ]


def _gate_runs(mode, overrides=None, n=3):
    runs = []
    for _ in range(n):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config(mode)
            for k, v in (overrides or {}).items():
                setattr(prix.cfg, k, v)
            runs.append(prix.run(_exact_gate_party, world_size=2))
    return runs


class TestGatesDeterministic(unittest.TestCase):
    """FSS presets shift no opened value locally: outputs ignore masks."""

    def test_spline_and_fusefss_outputs_do_not_depend_on_the_masks(self):
        for mode in ("spline", "fusefss"):
            runs = _gate_runs(mode)
            for got in runs[1:]:
                for a, b in zip(runs[0], got, strict=True):
                    np.testing.assert_array_equal(a, b, err_msg=mode)

    def test_prob_variants_depend_on_the_masks(self):
        import sys

        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "benchmarks")
        )
        from variants_ablation import ABLATION_VARIANTS

        for name in ("spline_prob", "fusefss_prob"):
            mode, overrides, _ = ABLATION_VARIANTS[name]
            runs = _gate_runs(mode, overrides, n=2)
            self.assertFalse(
                all(
                    np.array_equal(a, b)
                    for a, b in zip(runs[0], runs[1], strict=True)
                ),
                name,
            )


class TestSharedPrefixDpfEval(unittest.TestCase):
    """The memoized multi-point DPF kernel equals per-point evaluation."""

    @unittest.skipUnless(aes_available(), "AES-NI library unavailable")
    def test_bit_exact_against_per_point(self):
        from prix.fss.comparisons import dpf_eval_lt_jit
        from prix.fss.comparisons import dpf_gen_jit

        rng = np.random.default_rng(7)
        n, m = 96, 41
        with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
            for nbits in (19, 46, 64):
                mask = np.uint64((1 << nbits) - 1 if nbits < 64 else 2**64 - 1)
                alpha = rng.integers(0, 2**64 - 1, n, dtype=np.uint64) & mask

                def raw():
                    return jnp.asarray(
                        rng.integers(-(2**62), 2**62, n, dtype=np.int64)
                    )

                k0 = seed_from_raw(raw(), raw())
                k1 = seed_from_raw(raw(), raw())
                cw = dpf_gen_jit(jnp.asarray(alpha), k0, k1, nbits)
                # Clustered points around alpha (long shared prefixes),
                # duplicates, and a few uniform ones.
                off = rng.integers(-64, 64, (m, n)).astype(np.int64)
                z = (alpha[None, :].astype(np.int64) + off).view(np.uint64)
                z[-5:] = rng.integers(0, 2**64 - 1, (5, n), dtype=np.uint64)
                z[3] = z[2]
                z &= mask
                zj = jnp.asarray(z)
                for pid, key in ((0, k0), (1, k1)):
                    got = np.asarray(
                        dpf_eval_lt_jit(
                            zj,
                            key[:, None, :],
                            cw[:, :, None, :],
                            pid,
                            nbits,
                            shared_prefix=True,
                        )
                    )
                    want = np.stack(
                        [
                            np.asarray(
                                dpf_eval_lt_jit(zj[q], key, cw, pid, nbits)
                            )
                            for q in range(m)
                        ]
                    )
                    np.testing.assert_array_equal(got, want, f"{nbits}/{pid}")
                    if pid == 0:
                        s0 = got
                np.testing.assert_array_equal(
                    s0 ^ got, (z < alpha[None, :]).astype(np.uint64), nbits
                )


class TestGrottoWindowParities(unittest.TestCase):
    """Full-domain window parities equal the plaintext one-hot."""

    def _check(self, prg):
        from prix.fss import wave_full

        rng = np.random.default_rng(5)
        with prix.cfg.temp_override({"mpc.fss_prg": prg}):
            for nbits, J, j_depth in (
                (64, 4, 7),
                (64, 0, 64),
                (30, 5, 0),
                (20, 3, 17),
                (12, 4, 8),
            ):
                e, seeds, cw, want = _window_case(rng, nbits, J, j_depth)
                got = [
                    np.asarray(
                        wave_full.grotto_window_parities_jit(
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


def _wave_prob_party():
    """Worker: one activation followed by a product (one truncation)."""
    rng = np.random.default_rng(0)
    x = prix.array(rng.normal(0, 2, (4, 32)).astype(np.float32), src=0)
    w = prix.array(rng.normal(0, 0.1, (32, 8)).astype(np.float32), src=1)
    (x.gelu() @ w).reconstruct()


class TestWaveProbVariant(unittest.TestCase):
    """`wave` truncates with ARS; `wave_prob` swaps in TruncPr, nothing else."""

    def test_truncation_keys(self):
        import sys

        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "benchmarks")
        )
        from variants_ablation import ABLATION_VARIANTS

        import prix.dealer as dealer

        mode, overrides, _ = ABLATION_VARIANTS["wave_prob"]
        self.assertEqual(mode, "wave")
        self.assertEqual(overrides, {"encoder.truncation": "prob"})
        methods = {}
        for label, ov in (("wave", {}), ("wave_prob", overrides)):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                for k, v in ov.items():
                    setattr(prix.cfg, k, v)
                tr = dealer.trace(_wave_prob_party, world_size=2)
            methods[label] = {it[0] for it in tr.items}
        self.assertIn("generate_sigma_tr_key", methods["wave"])
        self.assertNotIn("prob_trunc_rng", methods["wave"])
        self.assertIn("prob_trunc_rng", methods["wave_prob"])
        self.assertNotIn("generate_sigma_tr_key", methods["wave_prob"])

    def test_every_fss_preset_has_a_prob_variant(self):
        import sys

        sys.path.insert(
            0, os.path.join(os.path.dirname(__file__), "..", "benchmarks")
        )
        from variants_ablation import ABLATION_VARIANTS

        for preset in ("spline", "sigma", "wave", "fusefss", "grotto"):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(preset)
                self.assertEqual(
                    prix.cfg.encoder.truncation, "sigma_ars", preset
                )
            mode, ov, _ = ABLATION_VARIANTS[f"{preset}_prob"]
            self.assertEqual(mode, preset)
            self.assertEqual(ov["encoder.truncation"], "prob")


_GROTTO_X = np.concatenate(
    [
        np.linspace(-6.0, 6.0, 121),
        np.array([-6e4, -3e4, -5e3, -300.0, 300.0, 5e3, 3e4, 6e4]),
    ]
).astype(np.float32)
_GROTTO_P = np.geomspace(2.0**-10, 2.0**15, 64).astype(np.float32)


def _grotto_preset_party():
    """Worker: `grotto` preset GeLU and inv_sqrt with rounds and bytes."""
    c = prix.comm.get()
    res = {}
    for name, x_np, op in (
        ("gelu", _GROTTO_X, lambda a: a.gelu()),
        ("inv_sqrt", _GROTTO_P, lambda a: a.inv_sqrt()),
    ):
        x = prix.array(x_np, src=0)
        c.set_verbosity(True)
        c.reset_communication_stats()
        y = op(x)
        res[name] = (int(c.comm_rounds), int(c.comm_bytes))
        c.set_verbosity(False)
        res[name] += (np.asarray(y.reconstruct()),)
    return res


class TestGrottoPreset(unittest.TestCase):
    """`grotto`: Grotto's selection over 64-bit inputs, 3 rounds per gate."""

    def _run(self, dealer_mode):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("grotto")
            if dealer_mode == "simulated":
                prix.cfg.mpc.dealer = "simulated"
                prix.cfg.mpc.simulated_dealer = True
                prev = os.environ.get("PRIX_SIMULATED_DEALER")
                os.environ["PRIX_SIMULATED_DEALER"] = "1"
                try:
                    return prix.run(
                        _grotto_preset_party, world_size=2, timeout=900
                    )
                finally:
                    if prev is None:
                        os.environ.pop("PRIX_SIMULATED_DEALER", None)
                    else:
                        os.environ["PRIX_SIMULATED_DEALER"] = prev
            return prix.run(_grotto_preset_party, world_size=2, timeout=900)

    def test_wide_inputs_rounds_and_dealers(self):
        x = _GROTTO_X.astype(np.float64)
        p = _GROTTO_P.astype(np.float64)
        refs = {
            "gelu": 0.5 * x * (1.0 + erf(x / np.sqrt(2.0))),
            "inv_sqrt": p**-0.5,
        }
        runs = {d: self._run(d) for d in ("online", "simulated")}
        for label, res in runs.items():
            for name, ref in refs.items():
                rounds, _, got = res[name]
                self.assertEqual(rounds, 3, f"{label}/{name}")
                # Exact tails beyond spline's 2^12 (GeLU's linear one to 2^16).
                tol = 3e-3 + 1e-6 * np.abs(ref)
                if name == "inv_sqrt":
                    tol = 2e-3 * np.abs(ref) + 1e-4
                np.testing.assert_array_less(
                    np.abs(got - ref), tol, err_msg=f"{label}/{name}"
                )
        for name in refs:
            self.assertEqual(
                runs["online"][name][:2], runs["simulated"][name][:2], name
            )


def _wave_int8_chacha_party():
    """Worker: `wave` GeLU (`wave_full`) and `inv_sqrt` (`bior_scaled`)."""
    x_g = prix.array(_GROTTO_X[:32], src=0)
    y_g = x_g.gelu().reconstruct()
    x_p = prix.array(_GROTTO_P[:32], src=0)
    y_p = x_p.inv_sqrt().reconstruct()
    return np.asarray(y_g), np.asarray(y_p)


class TestWaveTpuPaths(unittest.TestCase):
    """TPU paths: int8 `_i64_binary_matmul` and packed ChaCha wave_full."""

    def test_i64_binary_matmul_int8_exact(self):
        import jax
        import jax.numpy as jnp

        from prix.fss.wave import _i64_binary_matmul

        rng = np.random.default_rng(12345)
        cases = [
            ((4, 130), (130, 32)),  # wave_full GeLU (J=7 + 2 tails)
            ((3, 4096), (4096, 16)),  # wave inv_sqrt (J=12)
            ((4, 3, 256), (4, 256, 24)),  # batched multi-window (K=4, J=8)
        ]
        prev = os.environ.get("PRIX_MATMUL_IMPL")
        try:
            for w_shape, p_shape in cases:
                w_np = rng.integers(
                    -(1 << 63), (1 << 63) - 1, size=w_shape, dtype=np.int64
                )
                # Inject extreme signed int64 boundaries into every case.
                w_np.reshape(-1)[:6] = np.array(
                    [0, 1, -1, (1 << 63) - 1, -(1 << 63), -(1 << 62)],
                    dtype=np.int64,
                )
                p_np = rng.integers(0, 2, size=p_shape, dtype=np.int8).astype(
                    np.bool_
                )
                ref = np.matmul(w_np, p_np.astype(np.int64))

                w_j = jnp.asarray(w_np, dtype=jnp.int64)
                p_j = jnp.asarray(p_np, dtype=jnp.bool_)
                for pid in (0, 1):
                    expected = -ref if pid == 1 else ref
                    for impl in ("int8", "f64"):
                        os.environ["PRIX_MATMUL_IMPL"] = impl
                        fn = jax.jit(
                            lambda w, p, pid_=pid: _i64_binary_matmul(
                                w, p, jnp.asarray(pid_, dtype=jnp.int32)
                            )
                        )
                        got = np.asarray(fn(w_j, p_j))
                        np.testing.assert_array_equal(
                            got,
                            expected,
                            err_msg=f"impl={impl} pid={pid} shape={w_shape}",
                        )
        finally:
            if prev is None:
                os.environ.pop("PRIX_MATMUL_IMPL", None)
            else:
                os.environ["PRIX_MATMUL_IMPL"] = prev

    def test_grotto_window_parities_xla_packed_chacha(self):
        import jax.numpy as jnp

        from prix.fss.comparisons import dpf_gen_jit
        from prix.fss.wave_full import _grotto_window_parities_xla_jit

        rng = np.random.default_rng(2026)
        n = 64
        configs = [
            (64, 7, 11),  # up > 0, J > 5 (bool out), j_depth > 0
            (20, 4, 8),  # up > 0, J <= 5 (uint64 out), j_depth > 0
            (12, 4, 8),  # up == 0, j_depth > 0
            (16, 6, 0),  # up > 0, j_depth == 0
        ]
        with prix.cfg.temp_override({"mpc.fss_prg": "chacha"}):
            for nbits, j_bits, j_depth in configs:
                mask = (1 << nbits) - 1 if nbits < 64 else (1 << 64) - 1
                alpha = rng.integers(
                    0, 1 << 63, size=(n,), dtype=np.uint64
                ) & np.uint64(mask)
                # Ensure some inputs fall inside the window [E, E + 2^(J+j)).
                offset = rng.integers(
                    0, 1 << (j_bits + j_depth), size=(n,), dtype=np.uint64
                )
                e_u = (alpha - offset) & np.uint64(mask)
                # Mix half outside the window too.
                e_u[n // 2 :] = rng.integers(
                    0, 1 << 63, size=(n - n // 2,), dtype=np.uint64
                ) & np.uint64(mask)
                k0 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)
                k1 = rng.integers(0, 1 << 63, size=(2, n), dtype=np.uint64)

                cw = dpf_gen_jit(
                    jnp.asarray(alpha),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                )
                e_i64 = jnp.asarray(e_u.view(np.int64))
                p0 = np.asarray(
                    _grotto_window_parities_xla_jit(
                        e_i64, jnp.asarray(k0), cw, 0, nbits, j_bits, j_depth
                    )
                )
                p1 = np.asarray(
                    _grotto_window_parities_xla_jit(
                        e_i64, jnp.asarray(k1), cw, 1, nbits, j_bits, j_depth
                    )
                )
                got = (p0.astype(np.uint8) ^ p1.astype(np.uint8)) & 1
                # Exact segment indicator for i in [0, 2^J):
                # (alpha - E) mod 2^nbits in [i*2^j, (i+1)*2^j).
                diff = ((alpha - e_u) & np.uint64(mask)) >> np.uint64(j_depth)
                seg_idx = np.arange(1 << j_bits, dtype=np.uint64)[:, None]
                expected = (diff[None, :] == seg_idx).astype(np.uint8)
                np.testing.assert_array_equal(
                    got,
                    expected,
                    err_msg=f"nbits={nbits} J={j_bits} j_depth={j_depth}",
                )

    def test_wave_preset_int8_chacha_end_to_end(self):
        prev = os.environ.get("PRIX_MATMUL_IMPL")
        os.environ["PRIX_MATMUL_IMPL"] = "int8"
        try:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("wave")
                prix.cfg.mpc.fss_prg = "chacha"
                got_g, got_p = prix.run(
                    _wave_int8_chacha_party, world_size=2, timeout=900
                )
        finally:
            if prev is None:
                os.environ.pop("PRIX_MATMUL_IMPL", None)
            else:
                os.environ["PRIX_MATMUL_IMPL"] = prev

        x = _GROTTO_X[:32].astype(np.float64)
        p = _GROTTO_P[:32].astype(np.float64)
        ref_g = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        ref_p = p**-0.5
        np.testing.assert_array_less(np.abs(got_g - ref_g), 5e-3)
        np.testing.assert_array_less(
            np.abs(got_p - ref_p), 5e-3 * np.abs(ref_p) + 1e-4
        )

    def test_ring_int8_digits_matmul_and_conv_unaligned(self):
        import jax
        import jax.numpy as jnp

        from prix.ring import _int8_digits
        from prix.ring import _int64_matmul_int8
        from prix.ring import _ring_conv

        rng = np.random.default_rng(77)
        # Verify branchless _int8_digits on tricky carry-propagation edge cases.
        edge = np.array(
            [
                0,
                1,
                -1,
                127,
                128,
                255,
                0x7F80,
                0xFF80,
                (1 << 63) - 1,
                -(1 << 63),
                *rng.integers(
                    -(1 << 63), (1 << 63) - 1, size=32, dtype=np.int64
                ),
            ],
            dtype=np.int64,
        )
        digits = [
            np.asarray(d, dtype=np.int64)
            for d in _int8_digits(jnp.asarray(edge))
        ]
        recon = np.zeros_like(edge, dtype=np.uint64)
        for i, d in enumerate(digits):
            self.assertTrue(np.all((d >= -128) & (d <= 127)))
            recon = recon + (d.astype(np.uint64) << np.uint64(8 * i))
        np.testing.assert_array_equal(recon.view(np.int64), edge)

        # Unaligned K & N + batch folding (B=3, S=5, K=13) @ (1, 13, 7) and
        # higher-rank broadcast RHS (3, 5, 13) @ (1, 1, 13, 7).
        a_np = rng.integers(
            -(1 << 62), 1 << 62, size=(3, 5, 13), dtype=np.int64
        )
        b_np = rng.integers(
            -(1 << 62), 1 << 62, size=(1, 13, 7), dtype=np.int64
        )
        ref_mm = np.matmul(a_np, b_np)
        got_mm = np.asarray(
            jax.jit(_int64_matmul_int8)(jnp.asarray(a_np), jnp.asarray(b_np))
        )
        np.testing.assert_array_equal(got_mm, ref_mm)

        b4_np = b_np[None, ...]
        ref_mm4 = np.matmul(a_np, b4_np)
        got_mm4 = np.asarray(
            jax.jit(_int64_matmul_int8)(jnp.asarray(a_np), jnp.asarray(b4_np))
        )
        self.assertEqual(got_mm4.shape, ref_mm4.shape)
        np.testing.assert_array_equal(got_mm4, ref_mm4)

        # Unaligned RGB C_in=3, C_out=5 int8 NHWC conv + grouped + lhs_dilation.
        prev = os.environ.get("PRIX_MATMUL_IMPL")
        try:
            x_np = rng.integers(
                -(1 << 60), 1 << 60, size=(2, 3, 6, 6), dtype=np.int64
            )
            w_np = rng.integers(
                -(1 << 60), 1 << 60, size=(5, 3, 3, 3), dtype=np.int64
            )
            kw = dict(
                window_strides=(1, 1),
                padding=[(1, 1), (1, 1)],
                rhs_dilation=(1, 1),
                feature_group_count=1,
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            os.environ["PRIX_MATMUL_IMPL"] = "f64"
            ref_conv = np.asarray(
                _ring_conv(jnp.asarray(x_np), jnp.asarray(w_np), **kw)
            )
            os.environ["PRIX_MATMUL_IMPL"] = "int8"
            got_conv = np.asarray(
                _ring_conv(jnp.asarray(x_np), jnp.asarray(w_np), **kw)
            )
            np.testing.assert_array_equal(got_conv, ref_conv)

            kw_dil = dict(kw, lhs_dilation=(2, 2))
            os.environ["PRIX_MATMUL_IMPL"] = "f64"
            ref_dil = np.asarray(
                _ring_conv(jnp.asarray(x_np), jnp.asarray(w_np), **kw_dil)
            )
            os.environ["PRIX_MATMUL_IMPL"] = "int8"
            got_dil = np.asarray(
                _ring_conv(jnp.asarray(x_np), jnp.asarray(w_np), **kw_dil)
            )
            np.testing.assert_array_equal(got_dil, ref_dil)

            xg_np = rng.integers(
                -(1 << 60), 1 << 60, size=(2, 6, 5, 5), dtype=np.int64
            )
            wg_np = rng.integers(
                -(1 << 60), 1 << 60, size=(4, 3, 3, 3), dtype=np.int64
            )
            kw_grp = dict(kw, feature_group_count=2)
            os.environ["PRIX_MATMUL_IMPL"] = "f64"
            ref_grp = np.asarray(
                _ring_conv(jnp.asarray(xg_np), jnp.asarray(wg_np), **kw_grp)
            )
            os.environ["PRIX_MATMUL_IMPL"] = "int8"
            got_grp = np.asarray(
                _ring_conv(jnp.asarray(xg_np), jnp.asarray(wg_np), **kw_grp)
            )
            np.testing.assert_array_equal(got_grp, ref_grp)
        finally:
            if prev is None:
                os.environ.pop("PRIX_MATMUL_IMPL", None)
            else:
                os.environ["PRIX_MATMUL_IMPL"] = prev

        from prix.fss.wave import _shift_round_i64

        vals = jnp.asarray([-100, -5, -4, -3, 0, 3, 4, 5, 100], dtype=jnp.int64)
        np.testing.assert_array_equal(
            np.asarray(_shift_round_i64(vals, np.int64(0))), np.asarray(vals)
        )
        np.testing.assert_array_equal(
            np.asarray(_shift_round_i64(vals, np.int64(-3))),
            np.asarray(vals) << 3,
        )
        np.testing.assert_array_equal(
            np.asarray(_shift_round_i64(vals, np.int64(2))),
            (np.asarray(vals) + 2) >> 2,
        )

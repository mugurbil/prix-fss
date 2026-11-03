#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Integration tests across weight owners, dealers, HE, sessions, int_div."""

import functools
import unittest

import numpy as np

import prix

SIM = {"mpc.provider": "TFP", "mpc.simulated_dealer": True}
SECURE_PRG = {"mpc.prng": "auto", "mpc.fss_prg": "auto"}


def _run(
    fn,
    *args,
    mode="default",
    overrides=None,
    world_size=2,
    timeout=600,
    **kwargs,
):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            prix.cfg[k] = v
        return prix.run(
            fn, *args, world_size=world_size, timeout=timeout, **kwargs
        )


# ------------------------------------------------------------------------------
# Static-weight matmul with weights owned by either party (encrypt(src=0|1))
# ------------------------------------------------------------------------------


def _model():
    import prix.nn as nn

    return nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))


def _xa():
    return (
        np.random.default_rng(3).uniform(-1, 1, size=(3, 16)).astype(np.float32)
    )


def _plain(xa, ws):
    w1, b1, w2, b2 = ws
    return np.maximum(xa @ w1.T + b1, 0) @ w2.T + b2


def _weights_party(src):
    model = _model()
    ws = [np.asarray(p) for _, p in model.named_parameters()]
    model.encrypt(src=src)
    model.eval()
    x = prix.array(_xa(), src=1 - src)
    out = np.asarray(model(x).reconstruct())
    # The pipelined executor (micro-batches) uses the same static triples.
    lin = model[0]
    outs = lin([x[0:2], x[2:3]])
    pipe = np.concatenate([np.asarray(o.reconstruct()) for o in outs], axis=0)
    w1, b1 = ws[0], ws[1]
    return dict(
        out=out,
        ref=_plain(_xa(), ws),
        pipe=pipe,
        pipe_ref=_xa() @ w1.T + b1,
        ws=prix.comm.get().get_world_size(),
        profile=prix.security_profile(),
    )


def _trace_step(src):
    model = _model()
    model.encrypt(src=src)
    model.eval()
    return model(
        prix.array(np.zeros((3, 16), dtype=np.float32), src=1 - src)
    ).reconstruct()


def _dealer_party(src, n):
    import prix.dealer as dealer
    import prix.preprocessing as pp

    model = _model()
    ws = [np.asarray(p) for _, p in model.named_parameters()]
    model.encrypt(src=src)
    model.eval()
    dealer.bind_setup(dealer.receive_setup())
    outs = []
    for _ in range(n):
        pre = dealer.receive()
        dealer.prepare(pre)
        x = prix.array(_xa(), src=1 - src)
        with pp.replay(pre):
            outs.append(np.asarray(model(x).reconstruct()))
    return dict(outs=outs, ref=_plain(_xa(), ws))


class TestWeightOwner(unittest.TestCase):
    """`.encrypt(src=1)` (server owns model) matches `.encrypt(src=0)`."""

    TOL = 3e-2

    def _check_online(self, mode, overrides, tag):
        for src in (0, 1):
            r = _run(_weights_party, src, mode=mode, overrides=overrides)
            self.assertEqual(r["ws"], 2, tag)
            np.testing.assert_allclose(
                r["out"], r["ref"], atol=self.TOL, err_msg=f"{tag} src={src}"
            )
            np.testing.assert_allclose(
                r["pipe"],
                r["pipe_ref"],
                atol=self.TOL,
                err_msg=f"{tag} src={src} pipeline",
            )

    def test_simulated_dealer(self):
        for mode in ("default", "sigma", "crypten"):
            self._check_online(mode, SIM, f"{mode}/TFP")

    def test_ttp(self):
        for mode in ("default", "crypten"):
            self._check_online(mode, {"mpc.provider": "TTP"}, f"{mode}/TTP")

    def test_offline_dealer(self):
        import prix.dealer as dealer

        for mode in ("default", "sigma"):
            for src in (0, 1):
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config(mode)
                    for k, v in SECURE_PRG.items():
                        prix.cfg[k] = v
                    tr = dealer.trace(functools.partial(_trace_step, src))
                    r = prix.run(
                        _dealer_party,
                        src,
                        2,
                        world_size=2,
                        dealer=dealer.Job(tr, n=2),
                        timeout=900,
                    )
                for out in r["outs"]:
                    np.testing.assert_allclose(
                        out,
                        r["ref"],
                        atol=self.TOL,
                        err_msg=f"{mode}/dealer src={src}",
                    )


def _he_model():
    import prix.nn as nn

    return nn.Linear(16, 4)


def _he_x():
    return (
        np.random.default_rng(3).uniform(-1, 1, size=(2, 16)).astype(np.float32)
    )


def _he_trace_step():
    m = _he_model()
    m.encrypt(src=1)
    m.eval()
    return m(
        prix.array(np.zeros((2, 16), dtype=np.float32), src=0)
    ).reconstruct()


def _he_dealer_party(n):
    import prix.dealer as dealer
    import prix.preprocessing as pp

    m = _he_model()
    w, b = np.asarray(m.weight), np.asarray(m.bias)
    m.encrypt(src=1)
    m.eval()
    dealer.bind_setup(dealer.receive_setup())
    outs = []
    for _ in range(n):
        pre = dealer.receive()
        dealer.prepare(pre)
        x = prix.array(_he_x(), src=0)
        with pp.replay(pre):
            outs.append(np.asarray(m(x).reconstruct()))
    return outs, _he_x() @ w.T + b


class TestHEWithDealer(unittest.TestCase):
    def test_he_linear_with_offline_dealer(self):
        """hybrid_he: the HE layer's lift runs from dealer bundles."""
        import prix.dealer as dealer

        with prix.cfg.temp_override({}):
            prix.cfg.load_config("hybrid_he")
            tr = dealer.trace(_he_trace_step)
            outs, ref = prix.run(
                _he_dealer_party,
                1,
                world_size=2,
                dealer=dealer.Job(tr, n=1),
                timeout=900,
            )
        np.testing.assert_allclose(outs[0], ref, atol=1e-3)


# ------------------------------------------------------------------------------
# Launcher: a parent session must never leak into `prix.run` children
# ------------------------------------------------------------------------------


def _world_size_party():
    x = prix.array(np.arange(3, dtype=np.float32), src=0)
    return prix.comm.get().get_world_size(), np.asarray((x * x).reconstruct())


class TestLauncherSession(unittest.TestCase):
    def test_run_after_init(self):
        prix.init()
        try:
            ws, out = prix.run(_world_size_party, world_size=2, timeout=300)
            self.assertEqual(ws, 2)
            np.testing.assert_allclose(out, [0.0, 1.0, 4.0], atol=1e-3)
            with self.assertRaises(RuntimeError):
                prix.init(rank=1, world_size=2)
        finally:
            prix.uninit()

    def test_forget_inherited_session(self):
        from prix.launcher import _forget_inherited_session

        prix.init()
        try:
            self.assertTrue(prix.comm.is_initialized())
            _forget_inherited_session()
            self.assertFalse(prix.comm.is_initialized())
        finally:
            prix.uninit()

    def test_no_ttp_process_with_dealer_files(self):
        from prix.launcher import MultiProcessLauncher

        with prix.cfg.temp_override(
            {"mpc.provider": "TTP", "mpc.dealer": "files"}
        ):
            launcher = MultiProcessLauncher(
                world_size=2, run_process_fn=_world_size_party
            )
            self.assertIsNone(launcher.ttp_process)
        with prix.cfg.temp_override(
            {"mpc.provider": "TTP", "mpc.dealer": False}
        ):
            launcher = MultiProcessLauncher(
                world_size=2, run_process_fn=_world_size_party
            )
            self.assertIsNotNone(launcher.ttp_process)

    def test_security_profile_has_runtime_env(self):
        prof = _run(lambda: prix.security_profile(), overrides={})
        self.assertIn("runtime", prof)
        self.assertIn("n_cpus", prof["runtime"])
        self.assertEqual(prof["seed_bits"], 128)


# ------------------------------------------------------------------------------
# Division by public integers (encoder.int_div) and truncation probes
# ------------------------------------------------------------------------------


def _int_div_party(int_div):
    import importlib

    from prix import ringprobe

    pa = importlib.import_module(
        "prix.array"
    )  # the attribute `prix.array` is the constructor

    if int_div is not None:
        prix.cfg.encoder.int_div = int_div
        if int_div == "local":
            prix.cfg.mpc.allow_insecure_truncation = True
    calls = []
    orig = pa._egk_trunc_pr_impl

    def counting(x, bits, m):
        calls.append(int(m))
        return orig(x, bits, m)

    pa._egk_trunc_pr_impl = counting
    rng = np.random.default_rng(5)
    xa = rng.normal(scale=40, size=(4, 96))
    x = prix.array(xa, src=0)
    d = np.arange(1, 97, dtype=np.int64)
    res = {
        "mode": pa.int_div_mode(),
        "mean": np.abs(
            np.asarray(x.mean(dim=-1).get_plain_text()) - xa.mean(-1)
        ).max(),
        "div8": np.abs(np.asarray(x.div(8).get_plain_text()) - xa / 8).max(),
        "div96": np.abs(np.asarray(x.div(96).get_plain_text()) - xa / 96).max(),
        "div_neg": np.abs(
            np.asarray(x.div(-5).get_plain_text()) - xa / -5
        ).max(),
        "div_arr": np.abs(np.asarray(x.div(d).get_plain_text()) - xa / d).max(),
    }
    res["truncs"] = len(calls)
    pa._egk_trunc_pr_impl = orig
    # Built-in truncation-outcome hooks (no monkeypatching by the study driver).
    ringprobe.enable(True)
    ringprobe.reset()
    prix.cfg.encoder.int_div = "local"
    prix.cfg.mpc.allow_insecure_truncation = True
    x.div(16)
    x.egk_trunc_pr(62, 4)
    ringprobe.enable(False)
    res["sites"] = sorted(ringprobe.trunc_outcomes())
    return res


class TestIntDiv(unittest.TestCase):
    ULP = 2.0**-16

    def _check(self, r, tag):
        self.assertLess(r["mean"], 2 * self.ULP, tag)
        self.assertLess(r["div8"], 2 * self.ULP, tag)
        self.assertLess(r["div96"], 2 * self.ULP, tag)
        self.assertLess(r["div_neg"], 2 * self.ULP, tag)
        self.assertLess(r["div_arr"], 2 * self.ULP, tag)
        self.assertIn("trunc_local", r["sites"], tag)
        self.assertTrue({"trunc_egk", "trunc_sigma"} & set(r["sites"]), tag)

    def test_modes(self):
        for mode, knob, expect, secure in (
            ("default", None, "secure", True),
            ("sigma", None, "secure", True),
            ("crypten", None, "secure", True),
            ("crypten_paper", None, "local", False),
            ("default", "local", "local", False),
            ("crypten_paper", "secure", "secure", True),
        ):
            ov = dict(SIM)
            if mode == "crypten_paper" or knob == "local":
                ov["mpc.allow_insecure_truncation"] = True
            r = _run(_int_div_party, knob, mode=mode, overrides=ov)
            tag = f"{mode}/{knob}"
            self.assertEqual(r["mode"], expect, tag)
            self._check(r, tag)
            if secure:
                self.assertGreaterEqual(
                    r["truncs"],
                    5,
                    f"{tag}: every public-integer division is a TruncPr",
                )
            elif mode != "default":
                self.assertEqual(
                    r["truncs"],
                    0,
                    f"{tag}: local division must not open anything",
                )


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Integration regressions found after merging the audit-2027 work packages."""

import functools
import unittest

import numpy as np

import prix

SIM = {"mpc.provider": "TFP", "mpc.simulated_dealer": True}
SECURE_PRG = {"mpc.prng": "auto", "mpc.fss_prg": "auto"}


def _run(fn, *args, mode="default", overrides=None, world_size=2, timeout=600, **kwargs):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            prix.cfg[k] = v
        return prix.run(fn, *args, world_size=world_size, timeout=timeout, **kwargs)


# ------------------------------------------------------------------------------------------
# Static-weight matmul with weights owned by either party (encrypt(src=0|1))
# ------------------------------------------------------------------------------------------


def _model():
    import prix.nn as nn

    return nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))


def _xa():
    return np.random.default_rng(3).uniform(-1, 1, size=(3, 16)).astype(np.float32)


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
    # The pipelined executor (a list of micro-batches) uses the same static-weight triples.
    lin = model[0]
    outs = lin([x[0:2], x[2:3]])
    pipe = np.concatenate([np.asarray(o.reconstruct()) for o in outs], axis=0)
    w1, b1 = ws[0], ws[1]
    return dict(out=out, ref=_plain(_xa(), ws), pipe=pipe, pipe_ref=_xa() @ w1.T + b1,
                ws=prix.comm.get().get_world_size(), profile=prix.security_profile())


def _trace_step(src):
    model = _model()
    model.encrypt(src=src)
    model.eval()
    return model(prix.array(np.zeros((3, 16), dtype=np.float32), src=1 - src)).reconstruct()


def _dealer_party(src, n):
    import prix.dealer as D
    import prix.preprocessing as pp

    model = _model()
    ws = [np.asarray(p) for _, p in model.named_parameters()]
    model.encrypt(src=src)
    model.eval()
    D.bind_setup(D.receive_setup())
    outs = []
    for _ in range(n):
        pre = D.receive()
        D.prepare(pre)
        x = prix.array(_xa(), src=1 - src)
        with pp.replay(pre):
            outs.append(np.asarray(model(x).reconstruct()))
    return dict(outs=outs, ref=_plain(_xa(), ws))


class TestWeightOwner(unittest.TestCase):
    """`.encrypt(src=1)` (the server owns the model) must give the same results as src=0."""

    TOL = 3e-2

    def _check_online(self, mode, overrides, tag):
        for src in (0, 1):
            r = _run(_weights_party, src, mode=mode, overrides=overrides)
            self.assertEqual(r["ws"], 2, tag)
            np.testing.assert_allclose(r["out"], r["ref"], atol=self.TOL, err_msg=f"{tag} src={src}")
            np.testing.assert_allclose(r["pipe"], r["pipe_ref"], atol=self.TOL, err_msg=f"{tag} src={src} pipeline")

    def test_simulated_dealer(self):
        for mode in ("default", "sigma", "crypten"):
            self._check_online(mode, SIM, f"{mode}/TFP")

    def test_ttp(self):
        for mode in ("default", "crypten"):
            self._check_online(mode, {"mpc.provider": "TTP"}, f"{mode}/TTP")

    def test_offline_dealer(self):
        import prix.dealer as D

        for mode in ("default", "sigma"):
            for src in (0, 1):
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config(mode)
                    for k, v in SECURE_PRG.items():
                        prix.cfg[k] = v
                    tr = D.trace(functools.partial(_trace_step, src))
                    r = prix.run(_dealer_party, src, 2, world_size=2, dealer=D.Job(tr, n=2), timeout=900)
                for out in r["outs"]:
                    np.testing.assert_allclose(out, r["ref"], atol=self.TOL, err_msg=f"{mode}/dealer src={src}")


# ------------------------------------------------------------------------------------------
# Launcher: a parent session must never leak into `prix.run` children
# ------------------------------------------------------------------------------------------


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

        with prix.cfg.temp_override({"mpc.provider": "TTP", "mpc.dealer": "files"}):
            launcher = MultiProcessLauncher(world_size=2, run_process_fn=_world_size_party)
            self.assertIsNone(launcher.ttp_process)
        with prix.cfg.temp_override({"mpc.provider": "TTP", "mpc.dealer": False}):
            launcher = MultiProcessLauncher(world_size=2, run_process_fn=_world_size_party)
            self.assertIsNotNone(launcher.ttp_process)

    def test_security_profile_has_runtime_env(self):
        prof = _run(lambda: prix.security_profile(), overrides={})
        self.assertIn("runtime", prof)
        self.assertIn("n_cpus", prof["runtime"])
        self.assertEqual(prof["seed_bits"], 128)


if __name__ == "__main__":
    unittest.main()

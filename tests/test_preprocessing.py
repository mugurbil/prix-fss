#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.preprocessing: record & replay of correlated randomness."""

import functools
import os
import unittest

import numpy as np
from scipy.special import erf

import prix


def _inputs():
    rng = np.random.default_rng(0)
    xa = rng.uniform(-2, 2, size=(4, 16)).astype(np.float32)
    xb = rng.uniform(-1, 1, size=(16, 8)).astype(np.float32)
    return xa, xb, prix.array(xa, src=0), prix.array(xb, src=1)


def _ops(x, w):
    return {
        "mul": (x * x).reconstruct(),
        "matmul": (x @ w).reconstruct(),
        "square": x.square().reconstruct(),
        "relu": x.relu().reconstruct(),
        "gt": (x > 0.25).reconstruct(),
        "gelu": x.gelu().reconstruct(),
        "softmax": x.softmax(dim=-1).reconstruct(),
        "exp": (x * 0.5 - 1.5)
        .exp()
        .reconstruct(),  # LUT presets tabulate exp on x <= 0 (softmax)
    }


def _refs(xa, xb):
    e = np.exp(xa - xa.max(axis=-1, keepdims=True))
    return {
        "mul": xa * xa,
        "matmul": xa @ xb,
        "square": xa * xa,
        "relu": np.maximum(xa, 0),
        "gt": (xa > 0.25).astype(np.float32),
        "gelu": 0.5 * xa * (1 + erf(xa / np.sqrt(2))),
        "softmax": e / e.sum(axis=-1, keepdims=True),
        "exp": np.exp(0.5 * xa - 1.5),
    }


_TOL = {
    "mul": 2e-3,
    "matmul": 1e-2,
    "square": 2e-3,
    "relu": 1e-3,
    "gt": 0,
    "gelu": 2e-2,
    "softmax": 2e-2,
    "exp": 3e-2,
}


def _replay_party(fused):
    from prix import provider as prov
    import prix.preprocessing as pp

    if fused == "mixed":  # party 0 fused on-device kernels, party 1 host path
        fused = "1" if prix.comm.get().get_rank() == 0 else "0"
    if fused is not None:
        os.environ["PRIX_FUSED_KERNELS"] = fused
    xa, xb, x, w = _inputs()

    # Spy on every source of correlated randomness.
    calls = {"offsets": 0, "ttp": 0, "fused_replay": 0}
    orig_offsets, orig_fr = prov._get_prng_offsets, pp._fused_replay

    def offsets(*a, **k):
        calls["offsets"] += 1
        return orig_offsets(*a, **k)

    def fused_replay(*a, **k):
        calls["fused_replay"] += 1
        return orig_fr(*a, **k)

    prov._get_prng_offsets, pp._fused_replay = offsets, fused_replay
    # prev/next also mask public constants (input sharing) and the local
    # generator serves the online protocol's own randomness (argmax
    # tie-breaking), both online by design; dealer material comes from
    # _get_prng_offsets, the global generator (FSS keys) and the TTP.
    gens = [prix.generators.get("global")]
    gen_calls = []
    for g in gens:
        if g is not None and hasattr(g, "next_offset"):
            orig = g.next_offset
            g.next_offset = (
                lambda o: lambda *a, **k: (gen_calls.append(1), o(*a, **k))[1]
            )(orig)
    ttp = None
    if type(prov.get_default_provider()).__name__ == "TrustedThirdParty":
        ttp = prov.TTPClient.get()
        orig_req = ttp.ttp_request
        ttp.ttp_request = lambda *a, **k: (
            calls.__setitem__("ttp", calls["ttp"] + 1),
            orig_req(*a, **k),
        )[1]
    try:
        pre = pp.record(_ops, x, w)
        n_rec, nbytes = pre.n_requests, pre.nbytes
        calls["offsets"] = calls["ttp"] = 0
        del gen_calls[:]
        executed = []

        class _Innermost:
            # Sees only requests that the replayer passes on to the provider.
            def call(self, provider, name, call, *a, **k):
                executed.append(name)
                return call(*a, **k)

        with pp.replay(pre):
            inner = _Innermost()
            prov.push_interceptor(inner)
            try:
                out = _ops(x, w)
            finally:
                prov.pop_interceptor(inner)
        online_gen = (
            calls["offsets"] + calls["ttp"] + len(gen_calls) + len(executed)
        )
    finally:
        prov._get_prng_offsets, pp._fused_replay = orig_offsets, orig_fr
        os.environ.pop("PRIX_FUSED_KERNELS", None)
        if ttp is not None:
            ttp.ttp_request = orig_req
    return dict(
        out={k: np.asarray(v) for k, v in out.items()},
        rec={k: np.asarray(v) for k, v in pre.result.items()},
        ref=_refs(xa, xb),
        n_rec=n_rec,
        nbytes=nbytes,
        online_gen=online_gen,
        fused_replay=calls["fused_replay"],
        left=len(pre),
    )


# The simulated dealer (TFP), an explicit opt-in: the fused randomness kernels
# and plaintext-weight linear triples are TFP features (the default provider
# is the TTP).
SIM = {"mpc.provider": "TFP", "mpc.simulated_dealer": True}


def _run(mode, overrides=None, fused=None, world_size=2):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            setattr(prix.cfg, k, v)
        return prix.run(
            functools.partial(_replay_party, fused),
            world_size=world_size,
            timeout=600,
        )


class TestPreprocessingReplay(unittest.TestCase):
    def _check(self, r, tag):
        self.assertGreater(r["n_rec"], 0, tag)
        self.assertGreater(r["nbytes"], 0, tag)
        self.assertEqual(r["left"], 0, tag)
        self.assertEqual(
            r["online_gen"], 0, f"{tag}: randomness was generated online"
        )
        for k, ref in r["ref"].items():
            np.testing.assert_allclose(
                r["out"][k],
                ref,
                atol=_TOL[k],
                rtol=_TOL[k],
                err_msg=f"{tag}/{k}",
            )
            np.testing.assert_allclose(
                r["out"][k],
                r["rec"][k],
                atol=2 * _TOL[k] + 1e-4,
                err_msg=f"{tag}/{k} vs record",
            )

    def test_modes(self):
        for mode in ("default", "sigma_ext", "crypten", "wave"):
            self._check(_run(mode), mode)

    def test_fused_kernels(self):
        r = _run("crypten", SIM, fused="1")
        self._check(r, "crypten/fused")
        self.assertGreater(
            r["fused_replay"],
            0,
            "fused pre-steps were not recomputed in replay",
        )
        self._check(
            _run("default", SIM, fused="mixed"), "default/mixed fused+host"
        )

    def test_simulated_dealer(self):
        for mode in ("default", "crypten"):
            self._check(_run(mode, SIM), f"{mode}/TFP")

    def test_ttp(self):
        self._check(_run("crypten", {"mpc.provider": "TTP"}), "crypten/TTP")
        self._check(_run("default", {"mpc.provider": "TTP"}), "default/TTP")


def _strict_party():
    import prix.preprocessing as pp

    x = prix.array(np.ones((4, 8), dtype=np.float32), src=0)
    errs = {}
    # Different shape at the same position.
    pre = pp.record(lambda: (x * x).reconstruct())
    y = prix.array(np.ones((2, 8), dtype=np.float32), src=0)
    try:
        with pp.replay(pre):
            (y * y).reconstruct()
    except pp.PreprocessingMismatch as e:
        errs["shape"] = str(e)
    # Shorter program: leftover material.
    pre = pp.record(lambda: (x * x * x).reconstruct())
    try:
        with pp.replay(pre):
            (x * x).reconstruct()
    except pp.PreprocessingMismatch as e:
        errs["leftover"] = str(e)
    # Single use.
    pre = pp.record(lambda: (x * x).reconstruct())
    with pp.replay(pre):
        (x * x).reconstruct()
    try:
        with pp.replay(pre):
            pass
    except pp.PreprocessingMismatch as e:
        errs["twice"] = str(e)
    # Static-weight fingerprint (provider level, no communication involved).
    import jax.numpy as jnp

    from prix.provider import get_default_provider

    prov = get_default_provider()
    w0 = jnp.arange(32, dtype=jnp.int64).reshape(8, 4)

    def req(w):
        return prov.generate_linear_triple((2, 8), (8, 4), "matmul", _w_plain=w)

    pre = pp.record(req, w0)
    with pp.replay(pre):
        req(w0)
    pre = pp.record(req, w0)
    try:
        with pp.replay(pre):
            req(w0.at[3, 1].add(1))
    except pp.PreprocessingMismatch as e:
        errs["weights"] = str(e)
    # Cannot nest sessions or mix with the tuple cache.
    try:
        with pp.replay(pp.record(lambda: None)):
            pp.record(lambda: None)
    except RuntimeError as e:
        errs["nested"] = str(e)
    return errs


class TestPreprocessingStrict(unittest.TestCase):
    def test_strict(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            for (
                k,
                v,
            ) in (
                SIM.items()
            ):  # the weight-fingerprint check uses TFP plaintext-weight triples
                setattr(prix.cfg, k, v)
            errs = prix.run(_strict_party, world_size=2, timeout=300)
        self.assertIn("call #1", errs.get("shape", ""))
        self.assertIn("not consumed", errs.get("leftover", ""))
        self.assertIn("already replayed", errs.get("twice", ""))
        self.assertIn("weights differ", errs.get("weights", ""))
        self.assertIn("already active", errs.get("nested", ""))


def _square_generic_party():
    # Fused kernels off: `_square` mutates the provider's returned Arrays.
    import prix.preprocessing as pp

    os.environ["PRIX_FUSED_KERNELS"] = "0"
    try:
        xa = np.linspace(-3, 3, 32, dtype=np.float32)
        x = prix.array(xa, src=0)
        pre = pp.record(lambda: x.square().reconstruct())
        with pp.replay(pre):
            y = x.square().reconstruct()
    finally:
        os.environ.pop("PRIX_FUSED_KERNELS", None)
    return np.asarray(y), xa * xa


class TestPreprocessingSnapshot(unittest.TestCase):
    def test_square_generic(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            y, ref = prix.run(_square_generic_party, world_size=2, timeout=300)
        np.testing.assert_allclose(y, ref, atol=2e-3)


def _offline_online_party():
    import prix.profiling

    _, _, x, w = _inputs()
    r = prix.profiling.offline_online(
        lambda: (x @ w).relu().gelu().reconstruct()
    )
    return dict(
        off=[
            (p.preproc_ms, p.rounds, p.mbytes, p.preproc_mbytes)
            for p in r["offline"]
        ],
        on=[
            (p.preproc_ms, p.rounds, p.mbytes, p.preproc_mbytes)
            for p in r["online"]
        ],
        nbytes=r["nbytes"],
        shape=np.asarray(r["result"]).shape,
    )


class TestOfflineOnline(unittest.TestCase):
    def test_offline_online(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("default")
            r = prix.run(_offline_online_party, world_size=2, timeout=600)
        self.assertEqual(r["shape"], (4, 8))
        for off, on in zip(r["off"], r["on"], strict=True):
            self.assertEqual(off[1], on[1])  # same online protocol: same rounds
            self.assertAlmostEqual(off[2], on[2], places=6)  # and bytes
            self.assertLess(
                on[0], off[0]
            )  # serving randomness is cheaper than generating it
            self.assertGreater(on[3], 0)
        self.assertEqual(len(r["nbytes"]), 2)
        self.assertTrue(all(b > 0 for b in r["nbytes"]))


if __name__ == "__main__":
    unittest.main()

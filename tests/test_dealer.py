#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Real dealers: masked static weights (the dealer never sees the model)."""

import os
import unittest
from unittest import mock

import numpy as np

import prix

# Fission reveals permuted plaintext to its evaluator; tests opt in per case.
fission_opt_in = mock.patch.dict(os.environ, {"PRIX_ALLOW_FISSION_REVEAL": "1"})


def _linear_party():
    import prix.dealer as dealer
    import prix.nn as nn

    rng = np.random.default_rng(1)
    xa = rng.uniform(-1, 1, size=(3, 16)).astype(np.float32)
    model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))
    ws = [np.asarray(p) for _, p in model.named_parameters()]
    model.make_private(src=0)
    model.eval()

    sent = []  # every online-dealer request party 0 makes, with array args
    client = None
    if prix.cfg.mpc.dealer == "online" and prix.comm.get().get_rank() == 0:
        client = dealer.OnlineDealerClient.get()
        orig = client.request

        def spy(func_name, device, *args, **kwargs):
            sent.append(
                (
                    func_name,
                    [np.asarray(a) for a in args if hasattr(a, "shape")],
                )
            )
            return orig(func_name, device, *args, **kwargs)

        client.request = spy
    x = prix.array(xa, src=1)
    outs = [
        np.asarray(model(x).reconstruct()) for _ in range(2)
    ]  # second run reuses the masks
    if client is not None:
        client.request = orig
    return dict(xa=xa, ws=ws, outs=outs, sent=sent)


def _plain(xa, ws):
    w1, b1, w2, b2 = ws
    h = np.maximum(xa @ w1.T + b1, 0)
    return h @ w2.T + b2


def _run(mode, dealer_mode):
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        prix.cfg.mpc.dealer = dealer_mode
        prix.cfg.mpc.simulated_dealer = (
            dealer_mode == "simulated"
        )  # explicit opt-in
        return prix.run(_linear_party, world_size=2, timeout=600)


class TestMaskedWeights(unittest.TestCase):
    def test_online_dealer_never_sees_weights(self):
        for mode in ("default", "sigma"):
            r = _run(mode, "online")
            ref = _plain(r["xa"], r["ws"])
            for out in r["outs"]:
                np.testing.assert_allclose(out, ref, atol=2e-2, err_msg=mode)
            names = [n for n, _ in r["sent"]]
            self.assertNotIn("linear_triple", names, mode)
            self.assertEqual(
                names.count("weight_mask"),
                2,
                f"{mode}: one mask per weight matrix, opened once",
            )
            self.assertGreaterEqual(names.count("masked_linear"), 4, mode)
            wshapes = {w.shape for w in r["ws"]}
            for name, arrays in r["sent"]:
                for a in arrays:
                    self.assertNotIn(
                        a.shape,
                        wshapes,
                        f"{mode}: {name} sent an array shaped like a weight",
                    )

    def test_simulated_and_online_dealers_agree(self):
        a, b = _run("default", "simulated"), _run("default", "online")
        np.testing.assert_allclose(a["outs"][0], b["outs"][0], atol=2e-2)


def _spline_party():
    from prix.dealer import SimulatedDealer
    from prix.dealer import get_dealer
    from prix.dealer import kernels

    xa = np.linspace(-6.0, 0.0, 96, dtype=np.float32).reshape(8, 12)
    x = prix.array(xa)
    return dict(
        xa=xa,
        dealer=prix.cfg.mpc.dealer,
        simulated=isinstance(get_dealer(), SimulatedDealer),
        exp=np.asarray(x.exp().reconstruct()),
        gelu=np.asarray(x.gelu().reconstruct()),
        fused=len(kernels._sim_spline_key_jit._prng_jit_cache) > 0,
    )


class TestSimulatedSplineKey(unittest.TestCase):
    """Simulated FuseFSS spline keys come from one fused kernel."""

    def _run(self, dealer_mode):
        with prix.cfg.temp_override(
            {
                "mpc.dealer": dealer_mode,
                "mpc.simulated_dealer": dealer_mode == "simulated",
            }
        ):
            return prix.run(
                _spline_party, world_size=2, mode="fss", timeout=600
            )

    def test_preset_keeps_simulated_opt_in_and_matches_online(self):
        """`run(mode=...)` keeps the parent's simulated-dealer opt-in, its
        spline keys use the fused kernel, and outputs match the online
        dealer's within fixed-point tolerance."""
        sim, onl = self._run("simulated"), self._run("online")
        self.assertEqual(sim["dealer"], "simulated")
        self.assertTrue(sim["simulated"] and sim["fused"])
        self.assertEqual(onl["dealer"], "online")
        self.assertFalse(onl["simulated"])
        np.testing.assert_allclose(sim["exp"], np.exp(sim["xa"]), atol=3e-2)
        for k in ("exp", "gelu"):
            np.testing.assert_allclose(sim[k], onl[k], atol=3e-2)


class TestChunkedPrzs(unittest.TestCase):
    """Chunked PRZS streams equal one `_prg_raw` call over the range."""

    def test_matches_whole_range_for_every_prg(self):
        import jax

        from prix.dealer import kernels
        from prix.random import _prg_raw

        s0 = np.array([123, 456], np.uint64)
        s1 = np.array([789, 1011], np.uint64)
        cases = [(5, 13, 3, 3507), (0, 1 << 40, 0, 2000), (7, 2, 11, 999)]
        with mock.patch.object(kernels, "_PRZS_CHUNK_U64", 1000):
            for prg in ("chacha12", "siphash24", "aes128-ni"):

                def raw(s, c, sh, prg=prg):
                    return _prg_raw(s, c, sh, prg=prg)

                with mock.patch.object(kernels, "_prg_raw", raw):
                    for c0, c1, start, n in cases:
                        c0, c1 = np.uint64(c0), np.uint64(c1)
                        got = jax.jit(
                            lambda c0=c0, c1=c1, start=start, n=n: (
                                kernels._przs_diff_chunked(
                                    s0, c0, s1, c1, start, n
                                )
                            )
                        )()
                        whole = raw(s0, c0, (start + n,)) - raw(
                            s1, c1, (start + n,)
                        )
                        np.testing.assert_array_equal(
                            np.asarray(got), np.asarray(whole)[start:], prg
                        )


def _one_hot_party():
    from prix.dealer import get_dealer
    from prix.dealer import kernels

    kernels._PRZS_CHUNK_U64 = 1000  # several chunks plus a remainder
    r, oh = get_dealer().generate_one_hot((5, 10), 64)
    return np.asarray(r.reveal()), np.asarray(oh.reveal())  # ring words


class TestSimulatedOneHot(unittest.TestCase):
    """The chunked simulated one-hot kernel is a one-hot of `r mod L`."""

    def test_one_hot_of_mask(self):
        with prix.cfg.temp_override(
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
        ):
            r, oh = prix.run(_one_hot_party, world_size=2, timeout=600)
        expect = np.zeros((50, 64), np.int64)
        expect[np.arange(50), r.reshape(-1) % 64] = 1
        np.testing.assert_array_equal(oh, expect)


class TestChunkedOnehotCmp(unittest.TestCase):
    """Row-chunked simulated one-hot comparison material equals the material
    generated in one block, for every mode and both ranks."""

    def test_chunked_matches_single_block(self):
        import jax

        from prix import onehot_cmp
        from prix.dealer import kernels

        lay = onehot_cmp.resolve_v2_layout("ltz", 48, 0)
        seeds = [np.array([i, i + 1], np.uint64) for i in (1, 3, 5)]
        offs = (np.uint64(11), np.uint64(1 << 33), np.uint64(7))
        fn = kernels._sim_onehot_cmp_jit.__wrapped__
        modes = ("cmp", "relu", "ltz_abs_lt", "ltz_abs_lt_neg", "multi_2")
        for mode in modes:
            for rank0 in (True, False):
                n = 1001  # several row chunks plus a remainder

                def gen(mode=mode, rank0=rank0, n=n):
                    return jax.jit(
                        lambda: fn(*offs, *seeds, n, lay, mode, rank0)
                    )()

                whole = gen()
                with mock.patch.object(kernels, "_PRZS_CHUNK_U64", 500):
                    chunked = gen()
                for a, b in zip(whole, chunked, strict=True):
                    self.assertEqual(a.shape, b.shape)
                    np.testing.assert_array_equal(
                        np.asarray(a), np.asarray(b), f"{mode} {rank0}"
                    )


# ------------------------------------------------------------------------------
# Offline dealer (prix.dealer)
# ------------------------------------------------------------------------------

SECURE = {"mpc.prng": "siphash24", "mpc.fss_prg": "chacha"}


def _model():
    import prix.nn as nn

    return nn.Sequential(nn.Linear(16, 8), nn.GELU(), nn.Linear(8, 4))


def _xa():
    return (
        np.random.default_rng(2).uniform(-1, 1, size=(3, 16)).astype(np.float32)
    )


def _ops(x):
    return {
        "mul": (x * x).reconstruct(),
        "relu": x.relu().reconstruct(),
        "gelu": x.gelu().reconstruct(),
        "softmax": x.softmax(dim=-1).reconstruct(),
        "exp": (x * 0.5 - 1.5).exp().reconstruct(),
    }


def _refs(xa, ws):
    from scipy.special import erf

    w1, b1, w2, b2 = ws
    h = xa @ w1.T + b1
    h = 0.5 * h * (1 + erf(h / np.sqrt(2)))
    e = np.exp(xa - xa.max(axis=-1, keepdims=True))
    return {
        "model": h @ w2.T + b2,
        "mul": xa * xa,
        "relu": np.maximum(xa, 0),
        "gelu": 0.5 * xa * (1 + erf(xa / np.sqrt(2))),
        "softmax": e / e.sum(-1, keepdims=True),
        "exp": np.exp(0.5 * xa - 1.5),
    }


# Errors of the modes themselves, measured without a dealer on these inputs
# (curl: GELU LUT 0.12-0.18 max abs, two-layer model 0.09, LUT exp up to ~0.05).
# A broken dealer gives garbage.
_MODE_TOL = {
    "curl": {
        k: 0.2 for k in ("model", "mul", "relu", "gelu", "softmax", "exp")
    },
    "shaft": {"model": 0.1},
}
_DTOL = {
    "model": 3e-2,
    "mul": 2e-3,
    "relu": 1e-3,
    "gelu": 2e-2,
    "softmax": 2e-2,
    "exp": 3e-2,
}


def _step(model_and_x):
    model, x = model_and_x
    out = _ops(x)
    out["model"] = model(x).reconstruct()
    return out


def _trace_step():
    model = _model()
    model.make_private(src=0)
    model.eval()
    return _step(
        (model, prix.array(np.zeros((3, 16), dtype=np.float32), src=1))
    )


def _online_party(n, source="network", files=None):
    import prix.dealer as dealer

    model = _model()
    ws = [np.asarray(p) for _, p in model.named_parameters()]
    model.make_private(src=0)
    model.eval()
    rank = prix.comm.get().get_rank()
    if source == "network":
        setup = dealer.receive_setup()
        bundles = [dealer.receive() for _ in range(n)]
    else:
        setup = dealer.load(f"{files}/setup_party{rank}.prixpre")
        bundles = [
            dealer.load(f"{files}/party{rank}_{i:05d}.prixpre")
            for i in range(n)
        ]
    dealer.bind_setup(setup)
    executed, outs = [], []

    class _Innermost:
        # Sees only requests that the replayer passes on to the dealer.
        def call(self, dealer_obj, name, call, *a, **k):
            executed.append(name)
            return call(*a, **k)

    xa = _xa()
    for pre in bundles:
        dealer.prepare(pre)
        x = prix.array(xa, src=1)
        with dealer.replay(pre):
            inner = _Innermost()
            dealer.push_interceptor(inner)
            try:
                outs.append(
                    {
                        k: np.asarray(v)
                        for k, v in _step((_model_like(model), x)).items()
                    }
                )
            finally:
                dealer.pop_interceptor(inner)
    return dict(
        outs=outs, ref=_refs(xa, ws), executed=executed, meta=bundles[0].meta
    )


def _model_like(model):
    return model


def _gen_files_party(trace_json, out_dir, n):
    import prix.dealer as dealer

    setup, bundles = dealer.generate(trace_json, n=n)
    dealer.write_bundles(setup, bundles, out_dir)
    return sum(pre.nbytes for pre in bundles[0])


def _gen_dir_party(trace_json, out_dir, n):
    import prix.dealer as dealer

    return dealer.generate_to_dir(trace_json, out_dir, n=n, compress=True)


def _coalesced_trace_step():
    import prix.nn as nn

    l1 = nn.Linear(8, 4)
    l2 = nn.Linear(8, 6)
    l1.make_private(src=0)
    l2.make_private(src=0)
    x = prix.array(np.zeros((2, 8), dtype=np.float32), src=1)
    y1, y2 = nn.coalesced_linear(x, (l1, l2))
    return (y1.reconstruct(), y2.reconstruct())


def _coalesced_files_party(out_dir, n):
    import prix.dealer as dealer
    import prix.nn as nn
    import prix.nn.module as mod

    mod._PARAM_KEY = None
    l1 = nn.Linear(8, 4)
    l2 = nn.Linear(8, 6)
    w1, b1 = np.asarray(l1.weight), np.asarray(l1.bias)
    w2, b2 = np.asarray(l2.weight), np.asarray(l2.bias)
    l1.make_private(src=0)
    l2.make_private(src=0)
    xa = np.random.default_rng(7).uniform(-1, 1, size=(2, 8)).astype(np.float32)
    ref1 = xa @ w1.T + b1
    ref2 = xa @ w2.T + b2
    executed = []

    class _Innermost:
        def call(self, dealer_obj, name, call, *a, **k):
            executed.append(name)
            return call(*a, **k)

    outs = []
    for pre in dealer.iter_bundles(out_dir, n=n, prefetch=True):
        x = prix.array(xa, src=1)
        with dealer.replay(pre):
            inner = _Innermost()
            dealer.push_interceptor(inner)
            try:
                y1, y2 = nn.coalesced_linear(x, (l1, l2))
                outs.append(
                    (np.asarray(y1.reconstruct()), np.asarray(y2.reconstruct()))
                )
            finally:
                dealer.pop_interceptor(inner)
    return dict(outs=outs, ref=(ref1, ref2), executed=executed)


def _refuse_party(trace_json):
    import prix.dealer as dealer
    import prix.random as rand

    try:
        prix.cfg.mpc.prng = "auto"
        # Bypass set_agreed_tag's own check: generate must refuse on its own.
        rand._AGREED["prng"] = "insecure-test-prg"
        tr = dealer.Trace.from_json(trace_json)
        tr.config_hash = dealer.config_hash()
        dealer.generate(tr, n=1)
    except ValueError as e:
        return str(e)
    finally:
        rand.clear_agreed_tags()
    return ""


def _session(mode, overrides):
    ctx = prix.cfg.temp_override({})
    ctx.__enter__()
    prix.cfg.load_config(mode)
    for k, v in overrides.items():
        setattr(prix.cfg, k, v)
    return ctx


class TestOfflineDealer(unittest.TestCase):
    def _check(self, r, tag, n):
        self.assertEqual(
            r["executed"], [], f"{tag}: randomness was generated online"
        )
        self.assertEqual(len(r["outs"]), n)
        mode = tag.split("/")[0]
        for out in r["outs"]:
            for k, ref in r["ref"].items():
                tol = _MODE_TOL.get(mode, {}).get(k, _DTOL[k])
                np.testing.assert_allclose(
                    out[k], ref, atol=tol, rtol=tol, err_msg=f"{tag}/{k}"
                )

    def _network(self, mode, world_size=2, n=2, extra=None):
        import prix.dealer as dealer

        ctx = _session(mode, dict(SECURE, **(extra or {})))
        try:
            tr = dealer.trace(_trace_step, world_size=world_size)
            r = prix.run(
                _online_party,
                n,
                world_size=world_size,
                dealer=dealer.Job(tr, n=n),
                timeout=900,
            )
        finally:
            ctx.__exit__(None, None, None)
        self._check(r, f"{mode}/{world_size}p", n)
        return r

    def test_network_modes(self):
        for mode in (
            "default",
            "sigma",
            "crypten",
            "curl",
            "shaft",
            "wave",
            "fusefss",
        ):
            self._network(mode)

    @fission_opt_in
    def test_fission(self):
        self._network("fission", n=1)

    def test_three_parties(self):
        self._network("crypten", world_size=3, n=1)

    def test_files_and_secure_prng_required(self):
        import tempfile

        import prix.dealer as dealer

        ctx = _session("default", SECURE)
        try:
            tr = dealer.trace(_trace_step)
            with tempfile.TemporaryDirectory() as d:
                nbytes = prix.run(
                    _gen_files_party, tr.to_json(), d, 2, world_size=1
                )
                self.assertGreater(nbytes, 0)
                # Bundles from files: no dealer process; parties replay bundles.
                with prix.cfg.temp_override({"mpc.dealer": "files"}):
                    r = prix.run(
                        _online_party, 2, "files", d, world_size=2, timeout=900
                    )
            self._check(r, "default/files", 2)
            self.assertEqual(r["meta"]["kind"], "inference")
        finally:
            ctx.__exit__(None, None, None)
        # The default preset is secure now (prng/fss_prg auto); the dealer
        # must refuse an explicitly selected non-cryptographic PRG.
        ctx = _session("default", SECURE)
        try:
            tr = dealer.trace(_trace_step)
            msg = prix.run(_refuse_party, tr.to_json(), world_size=1)
        finally:
            ctx.__exit__(None, None, None)
        self.assertIn("non-cryptographic PRG", msg)

    def test_generate_to_dir_and_coalesced_iter_bundles(self):
        import tempfile

        import prix.dealer as dealer
        import prix.nn.module as mod

        ctx = _session("default", SECURE)
        try:
            mod._PARAM_KEY = None
            tr = dealer.trace(_coalesced_trace_step)
            # Only 1 generate_linear_triple request for the coalesced pair!
            lin_items = [
                it for it in tr.items if it[0] == "generate_linear_triple"
            ]
            self.assertEqual(len(lin_items), 1)
            with tempfile.TemporaryDirectory() as d:
                summary = prix.run(
                    _gen_dir_party, tr.to_json(), d, 2, world_size=1
                )
                self.assertEqual(summary["n"], 2)
                self.assertEqual(len(summary["bundle_ids"]), 2)
                with prix.cfg.temp_override({"mpc.dealer": "files"}):
                    r = prix.run(
                        _coalesced_files_party,
                        d,
                        2,
                        world_size=2,
                        timeout=900,
                    )
            self.assertEqual(r["executed"], [])
            self.assertEqual(len(r["outs"]), 2)
            for y1, y2 in r["outs"]:
                np.testing.assert_allclose(y1, r["ref"][0], atol=1e-2)
                np.testing.assert_allclose(y2, r["ref"][1], atol=1e-2)
        finally:
            ctx.__exit__(None, None, None)

    def test_offline_dealer_requires_job(self):
        with self.assertRaisesRegex(ValueError, "dealer=prix.dealer.Job"):
            with prix.cfg.temp_override({"mpc.dealer": "offline"}):
                prix.run(_trace_step, world_size=2, timeout=60)

        with self.assertRaisesRegex(ValueError, "dealer=prix.dealer.Job"):
            with prix.cfg.temp_override({"mpc.dealer": "offline"}):
                prix.serve(
                    rank=2,
                    world_size=2,
                    transport="tcp",
                    peers=[
                        "127.0.0.1:29500",
                        "127.0.0.1:29501",
                        "127.0.0.1:29502",
                    ],
                )


def _online_onehot_party():
    from prix.dealer import get_dealer

    xa = np.linspace(-3.0, 3.0, 48, dtype=np.float32).reshape(6, 8)
    x = prix.array(xa, src=0)
    r, oh = get_dealer().generate_one_hot((5, 7), 16)
    return dict(
        xa=xa,
        r=np.asarray(r.reveal()),
        oh=np.asarray(oh.reveal()),
        relu=np.asarray(x.relu().reconstruct()),
        gelu=np.asarray(x.gelu().reconstruct()),
    )


class TestOnlineOnehotAndOnehotCmp(unittest.TestCase):
    """Chunked OnlineDealerServer one_hot and onehot_cmp match whole block."""

    def test_online_dealer_one_hot_end_to_end(self):
        from scipy.special import erf

        with prix.cfg.temp_override({"mpc.dealer": "online"}):
            prix.cfg.load_config("default")
            r = prix.run(_online_onehot_party, world_size=2, timeout=600)
        expect = np.zeros((35, 16), dtype=np.int64)
        expect[np.arange(35), r["r"].reshape(-1) % 16] = 1
        np.testing.assert_array_equal(r["oh"], expect)
        np.testing.assert_allclose(
            r["relu"], np.maximum(r["xa"], 0.0), atol=2e-3
        )
        gelu_ref = 0.5 * r["xa"] * (1.0 + erf(r["xa"] / np.sqrt(2.0)))
        np.testing.assert_allclose(r["gelu"], gelu_ref, atol=2e-2)

    def test_online_server_one_hot_and_chunked_onehot_cmp(self):
        from prix.dealer import online as online_mod
        from prix.random import PRNGGenerator
        from prix.random import generate_random_ring_element

        srv = object.__new__(online_mod.OnlineDealerServer)
        seeds = (
            np.array([17, 29], dtype=np.uint64),
            np.array([43, 61], dtype=np.uint64),
        )
        srv.generators = [PRNGGenerator(seed=s) for s in seeds]
        srv._local_gen = PRNGGenerator(seed=(7, 9))

        # Verify one_hot output + rank-1 share reconstruct to exact e_{r % L}.
        r_g0 = PRNGGenerator(seed=seeds[0])
        r_g1 = PRNGGenerator(seed=seeds[1])
        r_full = r_g0.next_uint64((5, 7)).view(np.int64) + r_g1.next_uint64(
            (5, 7)
        ).view(np.int64)
        p1_oh = r_g1.next_uint64((35, 13)).view(np.int64)
        p0_oh = np.asarray(srv.one_hot((5, 7), 13))
        expect = np.zeros((35, 13), dtype=np.int64)
        expect[np.arange(35), r_full.reshape(-1) % 13] = 1
        np.testing.assert_array_equal(p0_oh + p1_oh, expect)

        # Verify chunked OnlineDealerServer.onehot_cmp matches unchunked output.
        for mode in ("cmp", "relu", "ltz_abs_lt_neg", "multi_2"):
            for g, s in zip(srv.generators, seeds, strict=True):
                g.manual_seed(s)
            whole = np.asarray(
                srv.onehot_cmp((53,), "ltz", 48, chunk_bits=0, mode=mode)
            )
            for g, s in zip(srv.generators, seeds, strict=True):
                g.manual_seed(s)
            with mock.patch.object(online_mod, "_ONLINE_CHUNK_U64", 16):
                chunked = np.asarray(
                    srv.onehot_cmp((53,), "ltz", 48, chunk_bits=0, mode=mode)
                )
            np.testing.assert_array_equal(chunked, whole, err_msg=mode)
            p1_r = PRNGGenerator(seed=seeds[1])
            p1_r.next_uint64((53,))
            m_sh = (
                (53,)
                if mode in ("cmp", "relu")
                else (53, 3 if mode == "ltz_abs_lt_neg" else 2)
            )
            p1_r.next_uint64(m_sh)
            p1_blk = np.asarray(
                generate_random_ring_element(whole.shape, generator=p1_r)
            )
            self.assertEqual(chunked.shape, p1_blk.shape)


if __name__ == "__main__":
    unittest.main()

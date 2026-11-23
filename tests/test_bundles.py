#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""prix.dealer: record & replay of correlated-randomness bundles."""

import functools
import os
import tempfile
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
    import prix.dealer as dealer
    import prix.dealer.base as dealer_base
    import prix.dealer.bundle_replay as dealer_bundles
    import prix.dealer.simulated as dealer_sim

    if fused == "mixed":  # party 0 fused on-device kernels, party 1 host path
        fused = "1" if prix.comm.get().get_rank() == 0 else "0"
    if fused is not None:
        os.environ["PRIX_FUSED_KERNELS"] = fused
    xa, xb, x, w = _inputs()

    # Spy on every source of correlated randomness.
    calls = {"offsets": 0, "online": 0, "fused_replay": 0}
    orig_offsets = dealer_base._get_prng_offsets
    orig_fr = dealer_bundles._fused_replay

    def offsets(*a, **k):
        calls["offsets"] += 1
        return orig_offsets(*a, **k)

    def fused_replay(*a, **k):
        calls["fused_replay"] += 1
        return orig_fr(*a, **k)

    dealer._get_prng_offsets = dealer_base._get_prng_offsets = (
        dealer_sim._get_prng_offsets
    ) = offsets
    dealer._fused_replay = dealer_bundles._fused_replay = fused_replay
    # prev/next also mask public constants (input sharing) and the local
    # generator serves the online protocol's own randomness (argmax
    # tie-breaking), both online by design; dealer material comes from
    # _get_prng_offsets, the global generator (FSS keys) and OnlineDealerClient.
    gens = [prix.generators.get("global")]
    gen_calls = []
    for g in gens:
        if g is not None and hasattr(g, "next_offset"):
            orig = g.next_offset
            g.next_offset = (
                lambda o: lambda *a, **k: (gen_calls.append(1), o(*a, **k))[1]
            )(orig)
    client = None
    if type(dealer.get_dealer()).__name__ == "OnlineDealer":
        client = dealer.OnlineDealerClient.get()
        orig_req = client.request
        client.request = lambda *a, **k: (
            calls.__setitem__("online", calls["online"] + 1),
            orig_req(*a, **k),
        )[1]
    try:
        pre = dealer.record(_ops, x, w)
        n_rec, nbytes = pre.n_requests, pre.nbytes
        calls["offsets"] = calls["online"] = 0
        del gen_calls[:]
        executed = []

        class _Innermost:
            # Sees only requests that the replayer passes on to the dealer.
            def call(self, dealer_obj, name, call, *a, **k):
                executed.append(name)
                return call(*a, **k)

        with dealer.replay(pre):
            inner = _Innermost()
            dealer.push_interceptor(inner)
            try:
                out = _ops(x, w)
            finally:
                dealer.pop_interceptor(inner)
        online_gen = (
            calls["offsets"] + calls["online"] + len(gen_calls) + len(executed)
        )
    finally:
        dealer._get_prng_offsets = dealer_base._get_prng_offsets = (
            dealer_sim._get_prng_offsets
        ) = orig_offsets
        dealer._fused_replay = dealer_bundles._fused_replay = orig_fr
        os.environ.pop("PRIX_FUSED_KERNELS", None)
        if client is not None:
            client.request = orig_req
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


# The simulated dealer ("simulated"), an explicit opt-in: fused randomness
# kernels and plaintext-weight linear triples are simulated-dealer features
# (the default dealer is "online").
SIM = {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}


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


class TestBundlesReplay(unittest.TestCase):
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
        for mode in ("spline", "fusefss", "sigma", "crypten", "wave"):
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
            _run("fusefss", SIM, fused="mixed"), "fusefss/mixed fused+host"
        )
        self._check(
            _run("spline", SIM, fused="mixed"), "spline/mixed fused+host"
        )

    def test_simulated_dealer(self):
        for mode in ("spline", "fusefss", "crypten"):
            self._check(_run(mode, SIM), f"{mode}/simulated")

    def test_online_dealer(self):
        self._check(_run("crypten", {"mpc.dealer": "online"}), "crypten/online")
        self._check(_run("fusefss", {"mpc.dealer": "online"}), "fusefss/online")
        self._check(_run("spline", {"mpc.dealer": "online"}), "spline/online")


def _strict_party():
    import jax.numpy as jnp

    import prix.dealer as dealer

    x = prix.array(np.ones((4, 8), dtype=np.float32), src=0)
    errs = {}
    # Different shape at the same position.
    pre = dealer.record(lambda: (x * x).reconstruct())
    y = prix.array(np.ones((2, 8), dtype=np.float32), src=0)
    try:
        with dealer.replay(pre):
            (y * y).reconstruct()
    except dealer.BundleMismatch as e:
        errs["shape"] = str(e)
    # Shorter program: leftover material.
    pre = dealer.record(lambda: (x * x * x).reconstruct())
    try:
        with dealer.replay(pre):
            (x * x).reconstruct()
    except dealer.BundleMismatch as e:
        errs["leftover"] = str(e)
    # Single use.
    pre = dealer.record(lambda: (x * x).reconstruct())
    with dealer.replay(pre):
        (x * x).reconstruct()
    try:
        with dealer.replay(pre):
            pass
    except dealer.BundleMismatch as e:
        errs["twice"] = str(e)
    # Static-weight fingerprint (dealer level, no communication involved).
    dlr = dealer.get_dealer()
    w0 = jnp.arange(32, dtype=jnp.int64).reshape(8, 4)

    def req(w):
        return dlr.generate_linear_triple((2, 8), (8, 4), "matmul", _w_plain=w)

    pre = dealer.record(req, w0)
    with dealer.replay(pre):
        req(w0)
    pre = dealer.record(req, w0)
    try:
        with dealer.replay(pre):
            req(w0.at[3, 1].add(1))
    except dealer.BundleMismatch as e:
        errs["weights"] = str(e)
    # Cannot nest sessions.
    try:
        with dealer.replay(dealer.record(lambda: None)):
            dealer.record(lambda: None)
    except RuntimeError as e:
        errs["nested"] = str(e)
    return errs


class TestBundlesStrict(unittest.TestCase):
    def test_strict(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            for k, v in SIM.items():
                setattr(prix.cfg, k, v)
            errs = prix.run(_strict_party, world_size=2, timeout=300)
        self.assertIn("call #1", errs.get("shape", ""))
        self.assertIn("not consumed", errs.get("leftover", ""))
        self.assertIn("already replayed", errs.get("twice", ""))
        self.assertIn("weights differ", errs.get("weights", ""))
        self.assertIn("already active", errs.get("nested", ""))


def _square_generic_party():
    # Fused kernels off: `_square` mutates the dealer's returned Arrays.
    import prix.dealer as dealer

    os.environ["PRIX_FUSED_KERNELS"] = "0"
    try:
        xa = np.linspace(-3, 3, 32, dtype=np.float32)
        x = prix.array(xa, src=0)
        pre = dealer.record(lambda: x.square().reconstruct())
        with dealer.replay(pre):
            y = x.square().reconstruct()
    finally:
        os.environ.pop("PRIX_FUSED_KERNELS", None)
    return np.asarray(y), xa * xa


class TestBundlesSnapshot(unittest.TestCase):
    def test_square_generic(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            y, ref = prix.run(_square_generic_party, world_size=2, timeout=300)
        np.testing.assert_allclose(y, ref, atol=2e-3)


def _offline_online_party():
    import prix.diagnostics.profiling

    _, _, x, w = _inputs()
    r = prix.diagnostics.profiling.offline_online(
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


def _record_time_party():
    import time

    import prix.dealer as dealer

    x = prix.array(np.ones((4, 8), dtype=np.float32), src=0)
    sleep_s = 0.5

    def step():  # online-only work the offline time must not include
        time.sleep(sleep_s)
        return (x * x).gelu().reconstruct()

    step()  # compile
    prix.comm.get().barrier()
    t0 = time.perf_counter()
    pre = dealer.record(step)
    wall_ms = 1e3 * (time.perf_counter() - t0)
    with dealer.replay(pre):
        y = np.asarray(step())
    return dict(
        offline_ms=pre.offline_ms,
        wall_ms=wall_ms,
        sleep_ms=1e3 * sleep_s,
        n_requests=pre.n_requests,
        y=y,
    )


class TestRecordOfflineTime(unittest.TestCase):
    """`Bundle.offline_ms` from `record` times only the stored material."""

    def test_recorder_excludes_the_live_dealer_call(self):
        import time

        import jax.numpy as jnp

        from prix.dealer import bundle_replay as bundles

        def gen(shape):
            time.sleep(0.2)
            return jnp.zeros(shape, jnp.int64)

        pre = bundles.Bundle()
        rec = bundles._Recorder(pre)
        rec.call(None, "generate_additive_triple", gen, (4,))
        # The live call (consumed by the record run) and the fresh call each
        # take 0.2 s; only the fresh, stored one is offline work.
        self.assertGreaterEqual(pre.offline_ms, 200.0)
        self.assertLess(pre.offline_ms, 390.0)

        trace = bundles.Bundle()
        bundles._Recorder(trace, store=False).call(
            None, "generate_additive_triple", gen, (4,)
        )
        self.assertEqual(trace.offline_ms, 0.0)

    def test_record_excludes_the_live_pass(self):
        for dealer_mode in ("online", "simulated"):
            with self.subTest(dealer=dealer_mode):
                ov = {"mpc.dealer": dealer_mode}
                if dealer_mode == "simulated":
                    ov["mpc.simulated_dealer"] = True
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config("spline")
                    for k, v in ov.items():
                        setattr(prix.cfg, k, v)
                    r = prix.run(_record_time_party, world_size=2, timeout=600)
                self.assertGreater(r["n_requests"], 0)
                self.assertGreater(r["offline_ms"], 0.0)
                # The record run sleeps in its live pass; the offline time
                # (generation and staging of the stored keys) does not.
                self.assertGreaterEqual(r["wall_ms"], r["sleep_ms"])
                self.assertLess(r["offline_ms"], r["sleep_ms"])
                ref = 0.5 * (1 + erf(1 / np.sqrt(2)))
                np.testing.assert_allclose(r["y"], ref, atol=2e-2)


class TestOfflineOnline(unittest.TestCase):
    def test_offline_online(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("sigma")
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


def _replay_guard_party():
    import prix.dealer as dealer

    dlr = dealer.get_dealer()
    try:
        dlr.generate_additive_triple((2, 2), (2, 2), "mul")
    except RuntimeError as e:
        return type(dlr).__name__, str(e)
    return type(dlr).__name__, ""


class TestReplayDealerGuard(unittest.TestCase):
    def test_files_mode_refuses_calls_outside_replay(self):
        with prix.cfg.temp_override({"mpc.dealer": "files"}):
            cls_name, msg = prix.run(
                _replay_guard_party, world_size=2, timeout=120
            )
        self.assertEqual(cls_name, "ReplayDealer")
        self.assertIn("prix.dealer.replay", msg)


def _leaf_types(v, jax_types=None):
    """Collect payload array leaf types (`staged` vs `jax`)."""
    import jax

    from prix.array import Array
    from prix.dealer.staging import _StagedArray

    if jax_types is None:
        jax_types = []
    if isinstance(v, _StagedArray):
        jax_types.append("staged")
    elif isinstance(v, Array):
        _leaf_types(v.share, jax_types)
    elif isinstance(v, jax.Array):
        jax_types.append("jax")
    elif isinstance(v, (list, tuple)):
        for e in v:
            _leaf_types(e, jax_types)
    elif isinstance(v, dict):
        for e in v.values():
            _leaf_types(e, jax_types)
    return jax_types


def _host_staging_party():
    import prix.dealer as dealer
    import prix.dealer.bundle_replay as bundles

    xa, xb, x, w = _inputs()
    mid_types = []

    def _step():
        y0 = (x @ w).reconstruct()
        sess = dealer.active()
        if isinstance(sess, bundles._Recorder) and not mid_types:
            for _, _, (_, payload) in sess.pre.items:
                _leaf_types(payload, mid_types)
        y1 = (x * x).relu().reconstruct()
        return {"mm": y0, "relu_sq": y1}

    old_env = os.environ.get("PRIX_BUNDLE_HOST")
    os.environ["PRIX_BUNDLE_HOST"] = "1"
    try:
        pre = dealer.record(_step)
        host_types = []
        for _, _, (_, payload) in pre.items:
            _leaf_types(payload, host_types)
        nbytes = pre.nbytes
        with dealer.replay(pre):
            replayed = _step()
        pre_ser = dealer.record(_step)
        blob = dealer.dumps(pre_ser)
        loaded = dealer.loads(blob)
        loaded_types = []
        for _, _, (_, payload) in loaded.items:
            _leaf_types(payload, loaded_types)
        with dealer.replay(loaded):
            loaded_replayed = _step()

        # Simulate VRAM pressure during restaging: promote element 0, fail next,
        # and verify _restage_to_device rolls all items back to _StagedArray.
        import prix.dealer.staging as dealer_staging

        os.environ["PRIX_BUNDLE_HOST"] = "0"
        orig_unstage = dealer_staging._unstage_device
        calls = 0

        def _failing_unstage(v):
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("CUDA out of memory")
            return orig_unstage(v)

        dealer_staging._unstage_device = _failing_unstage
        try:
            pre_oom = dealer.record(_step)
        finally:
            dealer_staging._unstage_device = orig_unstage
        oom_types = []
        for _, _, (_, payload) in pre_oom.items:
            _leaf_types(payload, oom_types)
        with dealer.replay(pre_oom):
            oom_replayed = _step()
    finally:
        if old_env is None:
            os.environ.pop("PRIX_BUNDLE_HOST", None)
        else:
            os.environ["PRIX_BUNDLE_HOST"] = old_env

    return dict(
        mid_types=mid_types,
        host_types=host_types,
        loaded_types=loaded_types,
        oom_types=oom_types,
        nbytes=nbytes,
        replayed={k: np.asarray(v) for k, v in replayed.items()},
        loaded_replayed={k: np.asarray(v) for k, v in loaded_replayed.items()},
        oom_replayed={k: np.asarray(v) for k, v in oom_replayed.items()},
        ref={"mm": xa @ xb, "relu_sq": np.maximum(xa * xa, 0.0)},
    )


class TestHostStagingAndOomFallback(unittest.TestCase):
    def test_mid_record_host_flag_roundtrip_and_oom_rollback(self):
        with prix.cfg.temp_override({"mpc.dealer": "online"}):
            prix.cfg.load_config("crypten")
            r = prix.run(_host_staging_party, world_size=2, timeout=300)
        self.assertTrue(r["mid_types"])
        self.assertNotIn("jax", r["mid_types"])
        self.assertIn("staged", r["mid_types"])

        self.assertTrue(r["host_types"])
        self.assertNotIn("jax", r["host_types"])
        self.assertIn("staged", r["host_types"])
        self.assertGreater(r["nbytes"], 0)

        self.assertTrue(r["loaded_types"])
        self.assertNotIn("jax", r["loaded_types"])
        self.assertIn("staged", r["loaded_types"])

        self.assertTrue(r["oom_types"])
        self.assertNotIn("jax", r["oom_types"])
        self.assertIn("staged", r["oom_types"])

        for out_key in ("replayed", "loaded_replayed", "oom_replayed"):
            np.testing.assert_allclose(
                r[out_key]["mm"], r["ref"]["mm"], atol=1e-2, err_msg=out_key
            )
            np.testing.assert_allclose(
                r[out_key]["relu_sq"],
                r["ref"]["relu_sq"],
                atol=2e-3,
                err_msg=out_key,
            )

    def test_disk_spill_and_single_count_key_stats(self):
        with prix.cfg.temp_override({"mpc.dealer": "online"}):
            prix.cfg.load_config("sigma")
            r = prix.run(
                _disk_spill_and_key_stats_party, world_size=2, timeout=300
            )
        self.assertGreater(r["direct_stats"]["bytes"], 0)
        self.assertEqual(r["rec_stats"]["bytes"], r["direct_stats"]["bytes"])
        self.assertEqual(
            r["rec_stats"]["bytes_l128"], r["direct_stats"]["bytes_l128"]
        )
        self.assertEqual(r["rec_stats"]["calls"], r["direct_stats"]["calls"])

        for tag in ("rec_spilled", "loaded_spilled", "oom_spilled"):
            big = [item for item in r[tag] if item[0] >= 4096]
            self.assertTrue(big, f"{tag}: expected >= 4096B staged items")
            for nbytes, no_ram_buf, has_file in big:
                self.assertTrue(
                    no_ram_buf and has_file,
                    f"{tag}: {nbytes}B item was not spilled to disk",
                )

        for out_key in ("replayed", "loaded_replayed", "oom_replayed"):
            np.testing.assert_allclose(
                r[out_key]["mm"], r["ref"]["mm"], atol=2e-2, err_msg=out_key
            )
            np.testing.assert_allclose(
                r[out_key]["relu"],
                r["ref"]["relu"],
                atol=2e-3,
                err_msg=out_key,
            )


def _collect_staged_info(v, out):
    from prix.array import Array
    from prix.dealer.staging import _StagedArray

    if isinstance(v, _StagedArray):
        out.append((v.nbytes, v._data is None, v._file is not None))
    elif isinstance(v, Array):
        _collect_staged_info(v.share, out)
    elif isinstance(v, (list, tuple)):
        for e in v:
            _collect_staged_info(e, out)
    elif isinstance(v, dict):
        for e in v.values():
            _collect_staged_info(e, out)


def _disk_spill_and_key_stats_party():
    import prix.dealer as dealer

    rng = np.random.default_rng(7)
    xa = rng.uniform(-1.5, 1.5, size=(16, 64)).astype(np.float32)
    xb = rng.uniform(-1.0, 1.0, size=(64, 32)).astype(np.float32)
    x = prix.array(xa, src=0)
    w = prix.array(xb, src=1)

    def _step():
        return {
            "mm": (x @ w).reconstruct(),
            "relu": x.relu().reconstruct(),
        }

    dealer.reset_preproc_stats()
    _step()
    direct_stats = dealer.get_preproc_stats()

    dealer.reset_preproc_stats()
    _unused_pre = dealer.record(_step)
    rec_stats = dealer.get_preproc_stats()
    del _unused_pre

    old_env = {
        k: os.environ.get(k)
        for k in ("PRIX_BUNDLE_HOST", "PRIX_BUNDLE_RAM_MB", "PRIX_SPILL_DIR")
    }
    with tempfile.TemporaryDirectory() as spill_dir:
        os.environ["PRIX_BUNDLE_HOST"] = "1"
        os.environ["PRIX_BUNDLE_RAM_MB"] = "0"
        os.environ["PRIX_SPILL_DIR"] = spill_dir
        try:
            pre = dealer.record(_step)
            rec_spilled = []
            for _, _, (_, p) in pre.items:
                _collect_staged_info(p, rec_spilled)
            with dealer.replay(pre):
                replayed = _step()

            pre_ser = dealer.record(_step)
            blob = dealer.dumps(pre_ser)
            loaded = dealer.loads(blob)
            loaded_spilled = []
            for _, _, (_, p) in loaded.items:
                _collect_staged_info(p, loaded_spilled)
            with dealer.replay(loaded):
                loaded_replayed = _step()

            import prix.dealer.staging as dealer_staging

            os.environ["PRIX_BUNDLE_HOST"] = "0"
            orig_unstage = dealer_staging._unstage_device
            calls = 0

            def _failing_unstage(v):
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise RuntimeError("CUDA out of memory")
                return orig_unstage(v)

            dealer_staging._unstage_device = _failing_unstage
            try:
                pre_oom = dealer.record(_step)
            finally:
                dealer_staging._unstage_device = orig_unstage
            oom_spilled = []
            for _, _, (_, p) in pre_oom.items:
                _collect_staged_info(p, oom_spilled)
            with dealer.replay(pre_oom):
                oom_replayed = _step()
        finally:
            for k, val in old_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val

    return dict(
        direct_stats=direct_stats,
        rec_stats=rec_stats,
        rec_spilled=rec_spilled,
        loaded_spilled=loaded_spilled,
        oom_spilled=oom_spilled,
        replayed={k: np.asarray(v) for k, v in replayed.items()},
        loaded_replayed={k: np.asarray(v) for k, v in loaded_replayed.items()},
        oom_replayed={k: np.asarray(v) for k, v in oom_replayed.items()},
        ref={"mm": xa @ xb, "relu": np.maximum(xa, 0.0)},
    )


if __name__ == "__main__":
    unittest.main()

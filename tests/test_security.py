#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Regression tests for core security: PRG selection,
128-bit seeds, the simulated dealer opt-in, record/replay single use,
Fission evaluator masks, and the AES-NI library.
"""

import ctypes
import math
import os
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import prix
from prix import random as rand

# Fission reveals permuted plaintext to its evaluator; tests opt in per case.
fission_opt_in = mock.patch.dict(os.environ, {"PRIX_ALLOW_FISSION_REVEAL": "1"})


# Presets checked for the dealer's view (fission's evaluator sees masked data
# by design; it has its own tests).
DEALER_VIEW_MODES = (
    (
        "default",
        "fss",
        "sigma",
        "curl",
        "wave",
        "fusefss",
        "poly",
        "shaft",
        "crypten",
    )
    if os.environ.get("PRIX_SLOW_TESTS", "1") != "0"
    else ("default", "fss")
)
# Presets checked for what a party receives (fission's evaluator opens masked
# activations by design).
VIEW_MODES = DEALER_VIEW_MODES
COST_EQUALITY_MODES = (
    DEALER_VIEW_MODES
    if os.environ.get("PRIX_SLOW_TESTS", "1") != "0"
    else ("default", "sigma", "fss")
)
SIM = {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
# Bundle-file mode: parties replay pre-generated bundles with no dealer process.
FILES = {"mpc.dealer": "files"}


def _run(
    fn,
    *args,
    mode="default",
    overrides=None,
    world_size=2,
    timeout=600,
    **kwargs,
):
    """prix.run with `mode` loaded and `overrides` applied in the parent."""
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            prix.cfg[k] = v
        return prix.run(
            fn, *args, world_size=world_size, timeout=timeout, **kwargs
        )


# ------------------------------------------------------------------------------
# Party functions
# ------------------------------------------------------------------------------


def _profile_party():
    g = prix.generators
    keys = {k: g[k].key.tolist() for k in ("prev", "next", "local", "global")}
    return prix.security_profile(), keys


def _workload(x):
    """Data-oblivious mix of FSS comparisons, LUTs, products, and softmax."""
    y = (x * x).relu() + x.gelu()
    z = (
        (x @ x.transpose(0, 1)).softmax(dim=-1)
        if hasattr(x, "transpose")
        else x.softmax(dim=-1)
    )
    return y.reconstruct(), z.reconstruct()


def _online_cost_party(kind, bundle=None):
    """Rounds, bytes, preproc stats, and output across all 4 dealer modes."""
    import prix.dealer as dealer

    c = prix.comm.get()
    xa = np.linspace(-2.0, 2.0, 4 * 16, dtype=np.float32).reshape(4, 16)
    x = prix.array(xa, src=0)
    c.set_verbosity(True)
    dealer.reset_preproc_stats()
    if kind == "files":
        setup = dealer.load(
            bundle.format(rank=c.get_rank()).replace(
                f"party{c.get_rank()}_00000.prixpre",
                f"setup_party{c.get_rank()}.prixpre",
            )
        )
        dealer.bind_setup(setup)
        pre = dealer.load(bundle.format(rank=c.get_rank()))
        dealer.prepare(pre)
        with dealer.replay(pre):
            c.reset_communication_stats()
            out = _workload(x)
            stats = (c.comm_rounds, c.comm_bytes)
    elif kind == "offline":
        setup = dealer.receive_setup()
        dealer.bind_setup(setup)
        pre = dealer.receive()
        dealer.prepare(pre)
        with dealer.replay(pre):
            c.reset_communication_stats()
            out = _workload(x)
            stats = (c.comm_rounds, c.comm_bytes)
    else:
        c.reset_communication_stats()
        out = _workload(x)
        stats = (c.comm_rounds, c.comm_bytes)
    pstats = dealer.get_preproc_stats()
    c.set_verbosity(False)
    return stats, pstats, [np.asarray(o) for o in out]


def _trace_workload():
    xa = np.zeros((4, 16), dtype=np.float32)
    return _workload(prix.array(xa, src=0))


def _record_party():
    """The record run must not consume the stored randomness."""
    import prix.dealer as dealer

    def step():
        a, b, c = dealer.get_dealer().generate_additive_triple(
            (8,), (8,), "mul"
        )
        return np.asarray(a.share)

    pre = dealer.record(step)
    ((_, _, (kind, payload)),) = list(pre.items)
    stored_a = np.asarray(payload[0].share)
    return pre.result, stored_a, pre.meta


def _replay_mismatch_party(files):
    """Party 0 replays bundle 0, party 1 bundle 1: must be refused."""
    import prix.dealer as dealer

    r = prix.comm.get().get_rank()
    pre = dealer.load(f"{files}/party{r}_{r:05d}.prixpre")
    try:
        with dealer.replay(pre):
            pass
    except dealer.BundleMismatch as e:
        return str(e)
    return ""


def _replay_twice_party(files):
    """A bundle file may be consumed once (persistent ledger)."""
    import prix.dealer as dealer

    r = prix.comm.get().get_rank()
    results = []
    for _ in range(2):
        pre = dealer.load(f"{files}/party{r}_00000.prixpre")
        try:
            with dealer.replay(pre):
                _trace_workload()
            results.append("ok")
        except dealer.BundleMismatch as e:
            results.append(str(e))
    return results


def _gen_party(trace_json, out_dir, n):
    import prix.dealer as dealer

    setup, bundles = dealer.generate(trace_json, n=n)
    dealer.write_bundles(setup, bundles, out_dir)
    return [b[0].meta["bundle_id"] for b in bundles], [
        b[1].meta["bundle_id"] for b in bundles
    ]


def _dealer_mode_guard_party():
    """Files-mode parties must not generate simulated randomness off-replay."""
    x = prix.array(np.ones(4, dtype=np.float32), src=0)
    try:
        (x * x).reconstruct()
    except RuntimeError as e:
        return str(e)
    return ""


def _fission_party():
    x = prix.array(np.linspace(-2, 2, 16, dtype=np.float32), src=0)
    return np.asarray(x.exp().reconstruct())


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


class TestPRGs(unittest.TestCase):
    def test_host_and_device_streams_agree_for_every_prg(self):
        """Host (NumPy) and in-jit streams are bit-identical for every tag."""
        key = np.array(
            [0xFEDCBA9876543210, 0x0123456789ABCDEF], dtype=np.uint64
        )
        tags = ["chacha12", "siphash24"] + (
            ["aes128-ni"] if rand.aes_available() else []
        )
        for tag in tags:
            dev = jax.jit(
                lambda k, o, tag=tag: rand._prg_raw(k, o, (5, 7), prg=tag)
            )
            for off in (0, 1, 7, 8, 13, 2**40 + 3):
                host = rand.stream_np(tag, key, off, (5, 7)).view(np.int64)
                np.testing.assert_array_equal(
                    host,
                    np.asarray(
                        rand._prg_raw(key, np.uint64(off), (5, 7), prg=tag)
                    ),
                    tag,
                )
                np.testing.assert_array_equal(
                    host, np.asarray(dev(key, np.uint64(off))), tag
                )
            full = rand.stream_np(tag, key, 0, (40,))
            np.testing.assert_array_equal(
                full[13:30], rand.stream_np(tag, key, 13, (17,)), tag
            )
            g = rand.PRNGGenerator(seed=key)
            with prix.cfg.temp_override({"mpc.prng": tag}):
                np.testing.assert_array_equal(g.next_uint64((40,)), full, tag)

    def test_full_128_bit_keys(self):
        """The high key word changes AES / ChaCha / SipHash streams."""
        tags = ["chacha12", "siphash24"] + (
            ["aes128-ni"] if rand.aes_available() else []
        )
        for tag in tags:
            a = rand.stream_np(tag, (5, 1), 0, (16,))
            b = rand.stream_np(tag, (5, 2), 0, (16,))
            self.assertFalse(np.array_equal(a, b), tag)
        k = rand.seed_to_key(bytes(range(16)))
        self.assertEqual(k.dtype, np.uint64)
        self.assertEqual(
            int(k[1]), int.from_bytes(bytes(range(8, 16)), "little")
        )
        self.assertEqual(rand.seed_to_key(2**64 + 3).tolist(), [3, 1])
        k1, k2 = (
            rand.PRNGGenerator().key,
            rand.PRNGGenerator().key,
        )  # fresh OS entropy by default
        self.assertNotEqual(k1.tolist(), k2.tolist())
        self.assertEqual(rand.SEED_BITS, 128)

    def test_auto_resolution_and_no_silent_aes_fallback(self):
        """'auto' is AES-NI on CPU (else ChaCha12); AES never falls back."""
        from prix.fss import fss_prg_tag
        from prix.fss import resolve_fss_prg_tag

        with prix.cfg.temp_override(
            {"mpc.prng": "auto", "mpc.fss_prg": "auto"}
        ):
            if rand.aes_available() and jax.default_backend() == "cpu":
                self.assertEqual(rand.prng_tag(), "aes128-ni")
                self.assertEqual(fss_prg_tag(), "aes128-ni")
            else:
                self.assertEqual(rand.prng_tag(), "chacha12")
        self.assertEqual(resolve_fss_prg_tag("chacha"), "chacha12")
        self.assertEqual(resolve_fss_prg_tag("chacha20"), "chacha20")
        saved = rand._AES_LIB, rand._AES_ERROR
        try:
            rand._AES_LIB, rand._AES_ERROR = False, "simulated: no AES-NI"
            with self.assertRaises(RuntimeError):
                rand.resolve_prng_tag("aes128")
            with self.assertRaises(RuntimeError):
                resolve_fss_prg_tag("aes")
            with self.assertRaises(RuntimeError):
                rand.aes128_ctr_np((1, 2), 0, (4,))
            self.assertEqual(
                rand.resolve_prng_tag("auto", agreed=False), "chacha12"
            )
            self.assertEqual(
                resolve_fss_prg_tag("auto", agreed=False), "chacha12"
            )
        finally:
            rand._AES_LIB, rand._AES_ERROR = saved

    def test_auto_resolution_follows_session_device(self):
        """'auto' follows the `prix.init(device=...)` platform, not JAX's
        default backend: a CPU session on a GPU host keeps AES-NI and a GPU
        session uses ChaCha12."""
        from prix.fss import resolve_fss_prg_tag

        try:
            with mock.patch.object(rand, "_device_platform", lambda d: "gpu"):
                rand.set_session_device("cuda")
            self.assertFalse(rand._backend_is_cpu())
            self.assertEqual(
                rand.resolve_prng_tag("auto", agreed=False), "chacha12"
            )
            self.assertEqual(
                resolve_fss_prg_tag("auto", agreed=False), "chacha12"
            )
            rand.set_session_device("cpu")
            self.assertTrue(rand._backend_is_cpu())
            if rand.aes_available():
                self.assertEqual(
                    resolve_fss_prg_tag("auto", agreed=False), "aes128-ni"
                )
        finally:
            rand.set_session_device(None)
        self.assertEqual(rand._backend_is_cpu(), jax.default_backend() == "cpu")

    def test_prgs_outside_allowlist_are_rejected(self):
        """Only allowlisted PRG tags pass, locally or agreed with peers."""
        from prix.dealer import check_prg_security
        from prix.fss import resolve_fss_prg_tag

        bad = "insecure-test-prg"
        with self.assertRaises(ValueError):
            rand.resolve_prng_tag(bad)
        for name in (bad, "chacha8"):
            with self.assertRaises(ValueError):
                resolve_fss_prg_tag(name)
        with prix.cfg.temp_override({"mpc.fss_prg_rounds": 8}):
            with self.assertRaises(ValueError):
                resolve_fss_prg_tag("chacha")
        for ov in ({"mpc.prng": bad}, {"mpc.fss_prg": bad}):
            with prix.cfg.temp_override(ov):
                with self.assertRaises(ValueError):
                    check_prg_security()
        for kind in ("prng", "fss_prg"):
            with self.assertRaises(ValueError):
                rand.set_agreed_tag(kind, bad)
        with self.assertRaises(ValueError):
            rand.set_agreed_tag("prng", "chacha20")  # FSS-only tag
        try:
            rand._AGREED["fss_prg"] = bad
            with self.assertRaises(ValueError):
                check_prg_security()
        finally:
            rand.clear_agreed_tags()
        with prix.cfg.temp_override(
            {"mpc.prng": "auto", "mpc.fss_prg": "auto"}
        ):
            check_prg_security()

    def test_no_insecure_prg_opt_out(self):
        """The dealer and PRG check accept no insecure-PRG opt-out."""
        import inspect

        import prix.dealer as dealer
        from prix.dealer import check_prg_security

        for fn in (
            dealer.Job.__init__,
            dealer.generate,
            dealer.generate_to_dir,
            check_prg_security,
        ):
            params = inspect.signature(fn).parameters
            self.assertFalse(
                [p for p in params if "insecure" in p], fn.__qualname__
            )

    def test_aes_source_is_package_data(self):
        """The wheel ships csrc/aes_prng.c, so installs can build AES-NI."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
            text = f.read()
        section = text.split("[tool.setuptools.package-data]", 1)[1]
        section = section.split("\n[", 1)[0]
        self.assertIn('"prix" = ["csrc/*.c"]', section)

    def test_config_hash_uses_resolved_tags(self):
        """Different resolved PRGs produce different config hashes."""
        from prix.dealer import config_hash

        with prix.cfg.temp_override(
            {"mpc.prng": "chacha12", "mpc.fss_prg": "chacha12"}
        ):
            h_chacha = config_hash()
        with prix.cfg.temp_override(
            {"mpc.prng": "siphash24", "mpc.fss_prg": "chacha12"}
        ):
            self.assertNotEqual(config_hash(), h_chacha)
        with prix.cfg.temp_override(
            {
                "mpc.prng": "chacha",
                "mpc.fss_prg": "chacha",
                "mpc.fss_prg_rounds": 12,
            }
        ):
            self.assertEqual(config_hash(), h_chacha)
        if rand.aes_available() and jax.default_backend() == "cpu":
            with prix.cfg.temp_override(
                {"mpc.prng": "auto", "mpc.fss_prg": "auto"}
            ):
                h_auto = config_hash()
            with prix.cfg.temp_override(
                {"mpc.prng": "aes128", "mpc.fss_prg": "aes"}
            ):
                self.assertEqual(config_hash(), h_auto)

    def test_default_presets_are_cryptographic_and_secure(self):
        """No preset defaults to an insecure PRG or the simulated dealer."""
        from prix.config.config import PrixConfig

        for mode in sorted(PrixConfig._PRESET_FILES):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(mode)
                self.assertEqual(
                    str(prix.cfg.mpc.dealer).lower(), "online", mode
                )
                self.assertFalse(
                    bool(getattr(prix.cfg.mpc, "simulated_dealer", False)), mode
                )
                self.assertEqual(str(prix.cfg.mpc.prng), "auto", mode)
                self.assertEqual(str(prix.cfg.mpc.fss_prg), "auto", mode)
                self.assertIn(
                    prix.cfg.encoder.truncation, ("egk", "fission"), mode
                )
                self.assertNotEqual(
                    prix.cfg.encoder.lut_indexing, "crypten", mode
                )
                self.assertEqual(prix.cfg.encoder.lut_shift, "exact", mode)

    def test_insecure_truncation_is_rejected(self):
        """Insecure truncation / LUT methods are unconditionally rejected."""
        for ov in (
            {"encoder.truncation": "crypten"},
            {"encoder.lut_indexing": "crypten"},
            {"encoder.lut_indexing": "wave_prob"},
            {"encoder.lut_shift": "local"},
        ):
            with self.assertRaises(ValueError):
                prix.set_mode("default", overrides=ov)


class TestAESLibrary(unittest.TestCase):
    def setUp(self):
        if not rand.aes_available():
            self.skipTest("AES-NI library unavailable on this machine")

    def test_cpuid_and_build_info(self):
        lib = rand._get_aes_lib()
        self.assertEqual(lib.prix_aes_supported(), 1)
        info = rand.aes_info()
        self.assertIn(
            "libprix_aes-", os.path.basename(info["path"])
        )  # source-hash-named build
        self.assertGreaterEqual(info["threads"], 1)

    def test_invalid_arguments_are_rejected(self):
        """Bounds checks instead of out-of-bounds writes."""
        lib = rand._get_aes_lib()
        P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))  # noqa: E731
        n = 4
        a = np.zeros(n, np.uint64)
        k = np.zeros((2, n), np.uint64)
        cw = np.zeros((65, 2, n), np.uint64)
        self.assertLess(
            lib.prix_aes128_dpf_gen(P(a), P(k), P(k), P(cw), n, 65), 0
        )
        self.assertLess(
            lib.prix_aes128_dpf_gen(P(a), P(k), P(k), P(cw), n, 0), 0
        )
        out = np.zeros((1 << 5, n), np.uint64)
        self.assertLess(
            lib.prix_aes128_grotto_parities(
                P(a), P(a), P(k), P(cw), out.ctypes.data, n, 0, 31, 40, 0
            ),
            0,
        )
        self.assertLess(
            lib.prix_aes128_grotto_parities(
                P(a), P(a), P(k), P(cw), out.ctypes.data, n, 0, 30, 40, 0
            ),
            0,
        )
        with self.assertRaises(RuntimeError):
            rand.check_aes_rc(-1, "x")

    def test_interleaved_kernels_are_correct(self):
        """4-way interleaved / OpenMP DPF and DCF kernels evaluate properly."""
        from prix import fss

        rng = np.random.default_rng(3)
        for n, nbits in ((1, 5), (7, 13), (4099, 47)):
            alpha = rng.integers(0, 1 << nbits, n, dtype=np.uint64)
            k0 = rng.integers(0, 2**63, (2, n), dtype=np.uint64)
            k1 = rng.integers(0, 2**63, (2, n), dtype=np.uint64)
            x = rng.integers(0, 1 << nbits, n, dtype=np.uint64)
            x[: n // 3] = alpha[: n // 3]
            cw = np.asarray(fss._aes128_dpf_gen_jax(alpha, k0, k1, nbits))
            e0 = np.asarray(fss._aes128_dpf_eval_lt_jax(x, k0, cw, 0, nbits))
            e1 = np.asarray(fss._aes128_dpf_eval_lt_jax(x, k1, cw, 1, nbits))
            np.testing.assert_array_equal(
                e0 ^ e1, (x < alpha).astype(np.uint64)
            )
            cwd, vcw, gcw = [
                np.asarray(v)
                for v in fss._aes128_dcf_gen_arith_jax(alpha, k0, k1, nbits)
            ]
            d0 = np.asarray(
                fss._aes128_dcf_eval_arith_jax(x, k0, cwd, vcw, gcw, 0, nbits)
            )
            d1 = np.asarray(
                fss._aes128_dcf_eval_arith_jax(x, k1, cwd, vcw, gcw, 1, nbits)
            )
            np.testing.assert_array_equal(d0 + d1, (x < alpha).astype(np.int64))

    def test_simulated_keygen_runs_jitted_with_aes(self):
        """AES key generation inside the dealer kernels is traced, not eager."""
        from prix import fss
        from prix.dealer import SimulatedDealer

        seen = []
        orig = fss._aes128_dpf_gen_jax

        def spy(alpha, *a, **k):
            seen.append(isinstance(alpha, jax.core.Tracer))
            return orig(alpha, *a, **k)

        fss._aes128_dpf_gen_jax = spy
        try:
            with prix.cfg.temp_override(
                {
                    "mpc.dealer": "simulated",
                    "mpc.simulated_dealer": True,
                    "mpc.fss_prg": "aes128",
                    "mpc.prng": "aes128",
                }
            ):
                prix.init(world_size=1)
                try:
                    SimulatedDealer().generate_dcf_key(
                        (37,), nbits=23, mode="relu"
                    )
                finally:
                    prix.uninit()
        finally:
            fss._aes128_dpf_gen_jax = orig
        self.assertTrue(seen and all(seen), seen)


def _three_party_set_mode():
    try:
        prix.set_mode("sigma")
    except ValueError as e:
        return str(e), prix.cfg.mpc.protocol
    return None, prix.cfg.mpc.protocol


def _noop():
    return 1


def _three_party_uncaught_override():
    x = prix.array(np.array([1.0, 2.0], dtype=np.float32), src=0)
    with prix.cfg.temp_override({"mpc.protocol": "fss"}):
        return x.relu().reconstruct()


def _fission_without_evaluator_session():
    msg_set_mode = None
    try:
        prix.set_mode("fission")
    except ValueError as e:
        msg_set_mode = str(e)
    trunc_after = prix.cfg.encoder.truncation

    msg_override = None
    x = prix.array(np.array([-1.0, 0.5, 1.5], dtype=np.float32), src=0)
    with prix.cfg.temp_override({"functions.gelu.method": "fission"}):
        try:
            x.gelu()
        except ValueError as e:
            msg_override = str(e)
    return (
        msg_set_mode,
        trunc_after,
        msg_override,
        np.asarray(x.relu().reconstruct()),
    )


def _fission_single_fn_override():
    x = prix.array(np.array([-1.0, 0.0, 1.0], dtype=np.float32), src=0)
    return (
        prix.comm.get().get_evaluators_size(),
        np.asarray(x.gelu().reconstruct()),
    )


def _three_party_mid_session_overrides():
    """Curl has no FSS; selecting FSS mid-session raises on use."""
    x = prix.array(np.array([-1.0, 0.5, 1.5], dtype=np.float32), src=0)
    ops = {
        "mpc.protocol": ("fss", lambda: x * x),
        "encoder.lut_indexing": ("sigma", lambda: x.gelu()),
        "encoder.trunc_pr": ("sigma_ars", lambda: x.egk_trunc_pr(62, 4)),
        "functions.inv_sqrt.method": (
            "fusefss",
            lambda: (x * x + 1.0).inv_sqrt(),
        ),
    }
    raised = {}
    for key, (value, op) in ops.items():
        parts = key.split(".")
        for how in ("temp_override", "assignment"):
            try:
                if how == "temp_override":
                    with prix.cfg.temp_override({key: value}):
                        op()
                else:
                    node = prix.cfg
                    for part in parts[:-1]:
                        node = getattr(node, part)
                    name = parts[-1]
                    before = getattr(node, name)
                    setattr(node, name, value)
                    try:
                        op()
                    finally:
                        setattr(node, name, before)
                raised[key, how] = None
            except ValueError as e:
                raised[key, how] = str(e)
    return (
        raised,
        np.asarray(x.relu().reconstruct()),
        np.asarray(x.gelu().reconstruct()),
    )


class TestFSSWorldSize(unittest.TestCase):
    """FSS protocols are 2-party only; more parties must raise."""

    FSS_MODES = (
        "fss",
        "wave",
        "sigma",
        "fusefss",
    )
    OTHER_MODES = (
        "default",
        "crypten",
        "curl",
        "poly",
        "shaft",
        "fission",
    )

    def test_check_covers_every_preset(self):
        from prix.config.config import PrixConfig

        self.assertEqual(
            sorted(self.FSS_MODES + self.OTHER_MODES),
            sorted(PrixConfig._PRESET_FILES),
        )
        with prix.cfg.temp_override({}):
            for mode in self.FSS_MODES:
                prix.cfg.load_config(mode)
                prix._check_fss_world_size(2)
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    prix._check_fss_world_size(3)
            for mode in self.OTHER_MODES:
                prix.cfg.load_config(mode)
                prix._check_fss_world_size(3)

    def test_each_fss_setting_is_detected(self):
        for key, value in (
            ("encoder.lut_indexing", "wave"),
            ("encoder.lut_indexing", "sigma"),
            ("encoder.trunc_pr", "sigma_ars"),
            ("functions.inv_sqrt.method", "fusefss"),
            ("functions.gelu.method", "fusefss"),
        ):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("crypten")
                with prix.cfg.temp_override({key: value}):
                    with self.assertRaisesRegex(ValueError, "2-party only"):
                        prix._check_fss_world_size(3)

    def test_single_party_spline_gate_raises(self):
        with prix.cfg.temp_override({}):
            prix.init(mode="fss")
            try:
                x = prix.array(np.array([1.0, 4.0], dtype=np.float32))
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.inv_sqrt()
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.gelu()
            finally:
                prix.uninit()

    def test_run_raises_for_fss_modes(self):
        for kwargs in ({"mode": "sigma"}, {"mode": "wave"}, {"mode": "fss"}):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("crypten")
                before = prix.cfg.mpc.protocol
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    prix.run(_noop, world_size=3, timeout=120, **kwargs)
                self.assertEqual(
                    prix.cfg.mpc.protocol, before
                )  # the caller's config is restored

    def test_run_allows_other_modes(self):
        self.assertEqual(
            prix.run(_noop, world_size=3, mode="crypten", timeout=120), 1
        )

    def test_mid_session_overrides_raise_at_the_operation(self):
        raised, relu, gelu = prix.run(
            _three_party_mid_session_overrides,
            world_size=3,
            mode="curl",
            timeout=300,
        )
        self.assertEqual(len(raised), 8)
        for case, message in raised.items():
            self.assertIn("2-party only", message or "", case)
        # The session still works once the override is gone.
        np.testing.assert_allclose(relu, [0.0, 0.5, 1.5], atol=1e-2)
        np.testing.assert_allclose(gelu, [-0.1587, 0.3457, 1.3998], atol=5e-2)

    def test_uncaught_override_reaches_the_caller_with_its_message(self):
        with self.assertRaisesRegex(ValueError, "2-party only"):
            prix.run(
                _three_party_uncaught_override,
                world_size=3,
                mode="crypten",
                timeout=120,
            )

    def test_set_mode_raises_inside_a_session(self):
        message, protocol = prix.run(
            _three_party_set_mode, world_size=3, mode="crypten", timeout=120
        )
        self.assertIn("2-party only", message)
        self.assertEqual(protocol, "beaver")  # the session keeps its mode

    @fission_opt_in
    def test_fission_without_evaluator_raises_and_restores_mode(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("fission")
            prix._check_fission_evaluators(1)
            with self.assertRaisesRegex(ValueError, "evaluator_size >= 1"):
                prix._check_fission_evaluators(0)
        msg_mode, trunc_after, msg_ov, relu_out = prix.run(
            _fission_without_evaluator_session,
            world_size=2,
            mode="crypten",
            timeout=180,
        )
        self.assertIn("evaluator_size >= 1", msg_mode or "")
        self.assertEqual(trunc_after, "egk")
        self.assertIn("evaluator_size >= 1", msg_ov or "")
        np.testing.assert_allclose(relu_out, [0.0, 0.5, 1.5], atol=1e-2)

    @fission_opt_in
    def test_fission_override_at_launch_spawns_evaluator(self):
        with prix.cfg.temp_override({}):
            prix.cfg.load_config("crypten")
            prix.cfg.functions.gelu.method = "fission"
            eval_size, gelu_out = prix.run(
                _fission_single_fn_override,
                world_size=2,
                timeout=180,
            )
        self.assertEqual(eval_size, 1)
        np.testing.assert_allclose(
            gelu_out, [-0.158655, 0.0, 0.841345], atol=1e-2
        )


# ------------------------------------------------------------------------------
# Dealer view: what the parties send to the dealer rank
# ------------------------------------------------------------------------------
# Distinctive plaintext values: their fixed-point encodings must never reach
# the dealer.
CANARY_X = 13.375
CANARY_W = 0.828125


def _dealer_view_party(seed):
    """Run a model step and return every message sent to the dealer rank.

    Inputs (rank 0) and static weights (rank 1) depend on `seed`, with one
    canary entry each. The dealer must see the same bytes for every seed.
    """
    import jax.numpy as jnp

    from prix import nn
    from prix.communicator import wire

    c = prix.comm.get()
    dealer = c.get_dealer_rank() if c.dealer_initialized else None
    log = []

    def _blob(obj):
        return b"".join(bytes(b) for b in wire.encode(obj))

    def _wrap(name):
        orig = getattr(c, name)

        def f(obj, dst, *a, **k):
            if dst == dealer:
                log.append((name, _blob(obj)))
            return orig(obj, dst, *a, **k)

        setattr(c, name, f)

    for name in ("send_obj", "send"):
        _wrap(name)
    rng = np.random.default_rng(seed)
    xa = rng.normal(0.0, 1.0, (4, 16)).astype(np.float32)
    xa[0, 0] = CANARY_X
    wa = rng.normal(0.0, 0.3, (16, 16)).astype(np.float32)
    wa[0, 0] = CANARY_W
    lin = nn.Linear(16, 16, bias=False)
    lin.weight = jnp.asarray(wa)
    lin.make_private(src=1)
    x = prix.array(
        xa if c.get_rank() == 0 else None, src=0, broadcast_size=True
    )
    y = lin(x)
    outs = (
        y.gelu(),
        y.softmax(dim=-1),
        y.layernorm(),
        (y * y).relu(),
        y.div(3),
    )
    for o in outs:
        o.reconstruct()
    return [(n, b.hex()) for n, b in log]


def _fixed_point_bytes(v, f=16):
    return int(round(v * (1 << f))).to_bytes(8, "little", signed=True)


# ------------------------------------------------------------------------------
# Party view: openings must not depend on the other party's input
# ------------------------------------------------------------------------------
VIEW_OPS = {
    "mul": lambda x: x * x,
    "relu": lambda x: x.relu(),
    "gelu": lambda x: x.gelu(),
    "exp": lambda x: (x - 16.0).exp(),
    "reciprocal": lambda x: (x * x + 1.0).reciprocal(),
    "inv_sqrt": lambda x: (x * x + 1.0).inv_sqrt(),
    "div_int": lambda x: x.div(3),
    "softmax": lambda x: x.softmax(dim=-1),
    "layernorm": lambda x: x.layernorm(),
}


VIEW_SAMPLES = 8192


def _record_views(c):
    """Wrap `c` so every value it receives (openings, peer messages) is kept."""
    seen = []

    def keep(v):
        # At most VIEW_SAMPLES evenly spaced values per message: enough for
        # the per-bit test, and dealer key material can be millions of words.
        for a in v if isinstance(v, (list, tuple)) else (v,):
            flat = np.asarray(a).astype(np.int64).view(np.uint64).ravel()
            step = max(1, flat.size // VIEW_SAMPLES)
            seen.append(flat[::step][:VIEW_SAMPLES].copy())
        return v

    orig_ar, orig_recv = c.all_reduce, c.recv

    def all_reduce(array, op="sum", batched=False, async_op=False):
        res = orig_ar(array, op=op, batched=batched, async_op=async_op)
        if async_op and isinstance(res, prix.comm.AsyncCommHandle):
            wait = res._wait_fn
            res._wait_fn = lambda: keep(wait())
            return res
        return keep(res)

    c.all_reduce = all_reduce
    c.recv = lambda *a, **k: keep(orig_recv(*a, **k))
    return seen, (orig_ar, orig_recv)


def _view_party(values, ops, n=2048):
    """Rank 0's view of each op on rank 1's input `values[i]` (all entries).

    Returns {op: [per value: list of uint64 arrays rank 0 received]}.
    """
    c = prix.comm.get()
    out = {}
    for name in ops:
        out[name] = []
        for v in values:
            xa = np.full((n // 16, 16), v, dtype=np.float32)
            x = prix.array(
                xa if c.get_rank() == 1 else None, src=1, broadcast_size=True
            )
            seen, orig = _record_views(c)
            try:
                VIEW_OPS[name](x).share.block_until_ready()
            finally:
                c.all_reduce, c.recv = orig
            out[name].append(seen)
    return out


def _bit_z(a, b):
    """Max two-proportion z score over the 64 bit positions of a and b."""
    bits = np.arange(64, dtype=np.uint64)
    pa = ((a[:, None] >> bits) & np.uint64(1)).mean(0)
    pb = ((b[:, None] >> bits) & np.uint64(1)).mean(0)
    p = (pa + pb) / 2
    se = np.sqrt(np.maximum(p * (1 - p), 1e-12) * (1 / len(a) + 1 / len(b)))
    z = np.abs(pa - pb) / se
    return float(z.max()), int(z.argmax())


class TestDealerSecurity(unittest.TestCase):
    def test_removed_config_keys_and_booleans_raise(self):
        """Removed cfg.mpc.provider and boolean cfg.mpc.dealer raise."""
        with self.assertRaisesRegex(ValueError, "provider"):
            prix.cfg.mpc.provider = "TTP"
        with self.assertRaisesRegex(ValueError, "provider"):
            prix.cfg["mpc.provider"] = "TFP"
        with self.assertRaisesRegex(ValueError, "provider"):
            with prix.cfg.temp_override({"mpc.provider": "TTP"}):
                pass
        with self.assertRaisesRegex(ValueError, "provider"):
            prix.cfg.validate_overrides({"mpc.provider": "TTP"}, strict=True)
        for flag in (True, False):
            with self.assertRaisesRegex(ValueError, "boolean"):
                prix.cfg.mpc.dealer = flag
            with self.assertRaisesRegex(ValueError, "boolean"):
                with prix.cfg.temp_override({"mpc.dealer": flag}):
                    pass

    def test_simulated_requires_explicit_opt_in(self):
        """The simulated dealer is refused for 2+ parties without opt-in."""
        import prix.dealer as dealer

        with prix.cfg.temp_override(
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": False}
        ):
            os.environ.pop("PRIX_SIMULATED_DEALER", None)
            with self.assertRaises(RuntimeError):
                dealer.check_dealer_security(2)
            dealer.check_dealer_security(
                1
            )  # a single party has nobody to hide from
            prix.cfg.mpc.simulated_dealer = True
            dealer.check_dealer_security(2)
            self.assertTrue(dealer.simulated_dealer_active(2))
        with prix.cfg.temp_override(
            {"mpc.dealer": "simulated", "mpc.simulated_dealer": False}
        ):
            os.environ["PRIX_SIMULATED_DEALER"] = "1"
            try:
                dealer.check_dealer_security(2)
            finally:
                os.environ.pop("PRIX_SIMULATED_DEALER", None)

    def test_init_refuses_simulated_and_default_session_is_secure(self):
        """prix.run with the defaults is secure and queryable."""
        prof, keys = _run(_profile_party)
        self.assertEqual(prof["dealer"], "online")
        self.assertFalse(prof["simulated_dealer"])
        self.assertFalse(prof["fission_reveal"])
        self.assertTrue(prof["secure"])
        self.assertEqual(prof["seed_bits"], 128)
        self.assertIn(prof["prng_effective"], ("aes128-ni", "chacha12"))
        self.assertIn(prof["fss_prg_effective"], ("aes128-ni", "chacha12"))
        self.assertTrue(
            any(k[1] != 0 for k in keys.values())
        )  # high key words are in use
        with self.assertRaises(RuntimeError):
            _run(
                _profile_party,
                overrides={"mpc.dealer": "simulated"},
                timeout=120,
            )
        prof, _ = _run(_profile_party, overrides=SIM)
        self.assertTrue(prof["simulated_dealer"])
        self.assertFalse(prof["secure"])

    def test_dealer_view_is_independent_of_inputs_and_weights(self):
        """Every message to the online dealer is byte-identical for different
        inputs and weights, and no canary input or weight encoding appears."""
        canaries = [
            _fixed_point_bytes(v, f)
            for v in (CANARY_X, CANARY_W)
            for f in (12, 16, 20)
        ]
        for mode in DEALER_VIEW_MODES:
            # prix.run returns rank 0's view; only rank 0 sends requests.
            a, b = (_run(_dealer_view_party, s, mode=mode) for s in (1, 2))
            self.assertTrue(a, f"{mode}: no dealer traffic")
            self.assertEqual([n for n, _ in a], [n for n, _ in b], mode)
            for (n, ha), (_, hb) in zip(a, b, strict=True):
                self.assertEqual(ha, hb, f"{mode}: {n} depends on the data")
                raw = bytes.fromhex(ha)
                for cb in canaries:
                    self.assertNotIn(cb, raw, f"{mode}: canary in {n}")

    def test_party_view_is_independent_of_the_other_input(self):
        """Every value rank 0 receives while computing on rank 1's secret
        has the same per-bit distribution for two very different inputs (a
        statistical simulation check; a z score above 7 means a leak)."""
        values = (-3.25, 11.5)
        for mode in VIEW_MODES:
            views = _run(_view_party, values, tuple(VIEW_OPS), mode=mode)
            for op, (va, vb) in views.items():
                self.assertEqual(
                    [a.shape for a in va], [b.shape for b in vb], (mode, op)
                )
                for k, (a, b) in enumerate(zip(va, vb, strict=True)):
                    if a.size < 256:
                        continue
                    z, bit = _bit_z(a, b)
                    self.assertLess(
                        z, 7.0, f"{mode} {op}: opening {k} bit {bit} z={z:.1f}"
                    )

    def test_online_cost_identical_for_all_four_dealer_modes(self):
        """
        Party-to-party rounds and bytes are identical across all four dealer
        modes (simulated, online, offline, and files), preprocessing stats
        match between simulated and online, and outputs agree within noise.
        """
        import prix.dealer as dealer

        for mode in COST_EQUALITY_MODES:
            sim_stats, sim_pstats, sim_out = _run(
                _online_cost_party, "simulated", mode=mode, overrides=SIM
            )
            online_stats, online_pstats, online_out = _run(
                _online_cost_party, "online", mode=mode
            )
            with tempfile.TemporaryDirectory() as d:
                os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(d, "ledger")
                try:
                    tr = dealer.trace(_trace_workload, world_size=2, mode=mode)
                    with prix.cfg.temp_override({}):
                        prix.cfg.load_config(mode)
                        off_stats, _, off_out = prix.run(
                            _online_cost_party,
                            "offline",
                            world_size=2,
                            dealer=dealer.Job(tr, n=1),
                            timeout=600,
                        )
                        setup, bundles = dealer.generate(tr, n=1)
                        dealer.write_bundles(setup, bundles, d)
                    files_stats, _, files_out = _run(
                        _online_cost_party,
                        "files",
                        f"{d}/party{{rank}}_00000.prixpre",
                        mode=mode,
                        overrides=FILES,
                    )
                finally:
                    os.environ.pop("PRIX_BUNDLE_LEDGER", None)
            self.assertGreater(sim_stats[0], 0)
            self.assertEqual(
                sim_stats, online_stats, f"{mode}: simulated vs online"
            )
            self.assertEqual(
                sim_stats, off_stats, f"{mode}: simulated vs offline"
            )
            self.assertEqual(
                sim_stats, files_stats, f"{mode}: simulated vs files"
            )
            self.assertEqual(
                sim_pstats,
                online_pstats,
                f"{mode}: preproc stats simulated vs online",
            )
            # Same outputs up to fixed-point noise; curl's coarse tables turn
            # truncation noise into a randomness-dependent table error.
            tol = 0.3 if mode == "curl" else 5e-2
            for a, b, c, f_o in zip(
                sim_out, online_out, off_out, files_out, strict=True
            ):
                np.testing.assert_allclose(a, b, atol=tol, err_msg=mode)
                np.testing.assert_allclose(a, c, atol=tol, err_msg=mode)
                np.testing.assert_allclose(a, f_o, atol=tol, err_msg=mode)


class TestSplineKeyMasking(unittest.TestCase):
    """FuseFSS spline keys hide the mask.

    The FuseFSS artifact stores `payload[i] - payload[i+1]`, a function of the
    mask `r`, unshared in both keys, so one party recovers `r`
    (`baselines/fusefss/`). PriX's key is one vector DCF for
    `rho 1{z < r mod 2^k}`, `rho = (1, -r, r^2)`, plus additive shares of `r`
    and `rho`: every correction word a party receives is masked by PRG output
    under the OTHER party's root seed, so it changes when only that seed does.
    """

    def test_correction_words_depend_on_other_partys_seed(self):
        import jax.numpy as jnp

        from prix.fss import spline as fss_spline

        f = 16
        params = {
            "degree": 2,
            "intervals": 16,
            "bound": 4.0,
            "input_bits": 7,
            "coeff_bits": 16,
        }
        starts, offsets, coeffs, nbits, scale = fss_spline.fusefss_spec(
            "gelu", params, f
        )
        W, a_last = fss_spline.spline_tables(offsets, coeffs)
        n, p = 64, int(coeffs.shape[1])
        rng = np.random.default_rng(0)

        def seeds():
            return jnp.asarray(
                rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
            ).astype(jnp.uint64)

        r = jnp.asarray(rng.integers(-(2**62), 2**62, size=n, dtype=np.int64))
        k0, k1, k1_alt = seeds(), seeds(), seeds()
        rho, cw, v_cw, g_cw = fss_spline.spline_gen_jit(r, k0, k1, nbits, p)
        rho2, cw2, v_cw2, g_cw2 = fss_spline.spline_gen_jit(
            r, k0, k1_alt, nbits, p
        )
        # One DCF per element, whatever the interval count.
        self.assertEqual(cw.shape, (nbits - 1, 2, n))
        self.assertEqual(v_cw.shape, (nbits - 1, n, p))
        self.assertEqual(g_cw.shape, (n, 2, p))

        # Every 64-bit word of party 0's view other than its own seed changes
        # with party 1's seed (an accidental match has probability 2^-64).
        np.testing.assert_array_equal(np.asarray(rho), np.asarray(rho2))
        for a, b in ((v_cw, v_cw2), (g_cw, g_cw2), (cw[:, 1], cw2[:, 1])):
            self.assertFalse(np.any(np.asarray(a) == np.asarray(b)))

        # The key is still correct: both parties' shares sum to GeLU(x).
        x = rng.uniform(-6, 6, size=n)
        x_hat = jnp.asarray(np.round(x * 2**f).astype(np.int64)) + r
        z = jnp.asarray(rng.integers(-(2**62), 2**62, size=rho.shape))
        tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))
        ys = [
            fss_spline.spline_eval_jit(
                x_hat, rho_sh, k, cw, v_cw, g_cw, *tables, party, nbits
            )
            for party, k, rho_sh in ((0, k0, rho - z), (1, k1, z))
        ]
        y = np.asarray(ys[0] + ys[1]).astype(np.float64) / 2.0**scale
        gelu = 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
        np.testing.assert_allclose(y, gelu, atol=5e-3)

    def test_single_key_selects_exact_piece(self):
        """The one-DCF key returns `P_{i*}(x)` exactly (mod 2^64).

        Covers every interval start, both domain edges and the wrap piece,
        for each spline function and a fresh 64-bit mask per element.
        """
        import jax.numpy as jnp

        from prix.fss import spline as fss_spline

        f = 16
        rng = np.random.default_rng(1)
        for fn, bound, in_bits in (
            ("gelu", 4.0, 7),
            ("silu", 8.0, 7),
            ("tanh", 6.0, 7),
            ("exp", 16.0, 12),
        ):
            params = {
                "degree": 2,
                "intervals": 16,
                "bound": bound,
                "input_bits": in_bits,
                "coeff_bits": 16,
            }
            starts, offsets, coeffs, nbits, _ = fss_spline.fusefss_spec(
                fn, params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            half = 1 << (nbits - 1)
            st = starts.astype(np.int64)
            st = np.where(st >= half, st - (1 << nbits), st)
            xi = np.concatenate(
                [
                    st,
                    st - 1,
                    [-half, half - 1, 0],
                    rng.integers(-half, half, size=256),
                ]
            ).astype(np.int64)
            xi = np.clip(xi, -half, half - 1)
            n = xi.size
            r = jnp.asarray(
                rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            )
            k0, k1 = (
                jnp.asarray(
                    rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                ).astype(jnp.uint64)
                for _ in range(2)
            )
            rho, cw, v_cw, g_cw = fss_spline.spline_gen_jit(
                r, k0, k1, nbits, int(coeffs.shape[1])
            )
            z = jnp.asarray(
                rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
            )
            x_hat = jnp.asarray(xi) + r
            tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))
            y = sum(
                fss_spline.spline_eval_jit(
                    x_hat, rho_sh, k, cw, v_cw, g_cw, *tables, party, nbits
                )
                for party, k, rho_sh in ((0, k0, rho - z), (1, k1, z))
            )
            u = (xi % (1 << nbits)).astype(np.uint64)
            i_star = np.searchsorted(starts, u, side="right") - 1
            expected = []
            for xv, i in zip(xi.tolist(), i_star.tolist(), strict=True):
                d = xv - int(offsets[i])
                v = sum(int(c) * d**k for k, c in enumerate(coeffs[i].tolist()))
                expected.append(fss_spline._wrap64(v))
            np.testing.assert_array_equal(
                np.asarray(y), np.array(expected, dtype=np.int64), err_msg=fn
            )
            # Grouped evaluation (5 starts per pass, last group padded) on a
            # new shape, so the kernel is retraced with the small budget.
            k = n - 1
            with mock.patch.object(fss_spline, "_EVAL_LANES", 5 * k):
                y5 = sum(
                    fss_spline.spline_eval_jit(
                        x_hat[:k],
                        rho_sh[:k],
                        kk[:, :k],
                        cw[:, :, :k],
                        v_cw[:, :k],
                        g_cw[:k],
                        *tables,
                        party,
                        nbits,
                    )
                    for party, kk, rho_sh in ((0, k0, rho - z), (1, k1, z))
                )
            np.testing.assert_array_equal(
                np.asarray(y5),
                np.array(expected[:k], dtype=np.int64),
                err_msg=fn + " grouped",
            )

    def test_coarse_indexing_and_c_xla_parity(self):
        """Coarse indexing, carry boundaries, and C vs XLA parity."""
        import jax.numpy as jnp
        from scipy.special import erf

        from prix.fss import spline as fss_spline

        # 1. Frontier vs single-query VDCF bit-for-bit parity (aes128-ni)
        if rand._get_aes_lib():
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rng = np.random.default_rng(123)
                n = 37
                for p, nbits, mq in (
                    (1, 2, 5),
                    (2, 3, 9),
                    (3, 14, 10),
                    (3, 19, 68),
                ):
                    alpha = jnp.asarray(
                        rng.integers(0, 1 << nbits, size=n, dtype=np.uint64)
                    )
                    beta = jnp.asarray(
                        rng.integers(
                            -(2**63), 2**63 - 1, size=(n, p), dtype=np.int64
                        )
                    )
                    k0 = jnp.asarray(
                        rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                    ).astype(jnp.uint64)
                    k1 = jnp.asarray(
                        rng.integers(0, 2**63, size=(2, n), dtype=np.int64)
                    ).astype(jnp.uint64)
                    z_np = rng.integers(
                        0, 1 << nbits, size=(mq, n), dtype=np.uint64
                    )
                    z_np[1] = z_np[0]
                    z = jnp.asarray(z_np)

                    cw_all, v_cw_all, g_cw = fss_spline.vdcf_gen_jit(
                        alpha, beta, k0, k1, nbits
                    )
                    d0 = fss_spline.vdcf_eval_jit(
                        z, k0, cw_all, v_cw_all, g_cw, 0, nbits
                    )
                    d1 = fss_spline.vdcf_eval_jit(
                        z, k1, cw_all, v_cw_all, g_cw, 1, nbits
                    )
                    # Check against 1D single-query evaluations
                    d0_1d = jnp.stack(
                        [
                            fss_spline.vdcf_eval_jit(
                                z[q], k0, cw_all, v_cw_all, g_cw, 0, nbits
                            )
                            for q in range(mq)
                        ],
                        axis=0,
                    )
                    d1_1d = jnp.stack(
                        [
                            fss_spline.vdcf_eval_jit(
                                z[q], k1, cw_all, v_cw_all, g_cw, 1, nbits
                            )
                            for q in range(mq)
                        ],
                        axis=0,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(d0), np.asarray(d0_1d)
                    )
                    np.testing.assert_array_equal(
                        np.asarray(d1), np.asarray(d1_1d)
                    )
                    # Check sum reconstructs beta * 1{z < alpha} mod 2^64
                    recon = np.asarray(d0 + d1)
                    target = (z_np < np.asarray(alpha)[None, :])[
                        ..., None
                    ] * np.asarray(beta)[None, :, :]
                    np.testing.assert_array_equal(recon, target)

        # 2. Fused C spline_eval_jit vs vdcf_eval_jit + suffix-sum + Horner
        if rand._get_aes_lib():
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rng = np.random.default_rng(456)
                n = 45
                f = 16
                for fn, bound, in_bits, cb, interv in (
                    ("gelu", 4.0, 7, 12, 8),
                    ("exp", 12.0, 12, 18, 12),
                ):
                    params = {
                        "degree": 2,
                        "intervals": interv,
                        "bound": bound,
                        "input_bits": in_bits,
                        "coeff_bits": cb,
                        "frac_bits": 6,
                    }
                    starts, offsets, coeffs, nbits, scale = (
                        fss_spline.fusefss_spec(fn, params, f)
                    )
                    W, a_last = fss_spline.spline_tables(offsets, coeffs)
                    shift = fss_spline.index_shift_from_args(
                        fn, 2, interv, bound, in_bits, cb, 6, f
                    )
                    r = rng.integers(
                        -(2**63), 2**63 - 1, size=n, dtype=np.int64
                    )
                    k0 = rng.integers(
                        0, 2**63, size=(2, n), dtype=np.int64
                    ).astype(np.uint64)
                    k1 = rng.integers(
                        0, 2**63, size=(2, n), dtype=np.int64
                    ).astype(np.uint64)
                    rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                        jnp.asarray(r),
                        jnp.asarray(k0),
                        jnp.asarray(k1),
                        nbits,
                        3,
                        shift,
                    )
                    z = rng.integers(
                        -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                    )
                    rho0 = jnp.asarray(rho) - jnp.asarray(z)
                    rho1 = jnp.asarray(z)
                    x_val = rng.uniform(
                        -bound, 0.0 if fn == "exp" else bound, size=n
                    )
                    xi = np.round(x_val * (1 << f)).astype(np.int64)
                    xh = jnp.asarray(xi) + jnp.asarray(r)

                    mask = (
                        jnp.uint64((1 << nbits) - 1)
                        if nbits < 64
                        else ~jnp.uint64(0)
                    )
                    xh_idx = (xh >> jnp.int64(shift)) if shift > 0 else xh
                    xk = jax.lax.bitcast_convert_type(xh_idx, jnp.uint64) & mask
                    suffix = jnp.cumsum(W[::-1], axis=0)[::-1]
                    b_tab = a_last[None] + jnp.concatenate(
                        [
                            suffix,
                            jnp.zeros((1, *a_last.shape), dtype=np.int64),
                        ],
                        axis=0,
                    )
                    cnt = jnp.sum(xk[:, None] >= starts[None, :], axis=-1)

                    tables = (
                        jnp.asarray(starts),
                        jnp.asarray(W),
                        jnp.asarray(a_last),
                    )
                    for party, s_init, rho_sh in (
                        (0, k0, rho0),
                        (1, k1, rho1),
                    ):
                        y_fused = fss_spline.spline_eval_jit(
                            xh,
                            rho_sh,
                            s_init,
                            cw_all,
                            v_cw_all,
                            g_cw,
                            *tables,
                            party,
                            nbits,
                            shift,
                        )
                        e0 = jnp.einsum("njs,ns->nj", b_tab[cnt], rho_sh)
                        z_q = (xk[None, :] - starts[:, None]) & mask
                        d = fss_spline.vdcf_eval_jit(
                            z_q, s_init, cw_all, v_cw_all, g_cw, party, nbits
                        )
                        e = e0 + jnp.einsum("mns,mjs->nj", d, W)
                        y_ref = e[:, -1]
                        for j in range(e.shape[-1] - 2, -1, -1):
                            y_ref = y_ref * xh + e[:, j]
                        np.testing.assert_array_equal(
                            np.asarray(y_fused),
                            np.asarray(y_ref),
                            err_msg=f"{fn}:party{party}",
                        )

        # 3. Coarse-indexing carry/boundary accuracy across all 6 functions
        funcs = (
            ("gelu", 8, 4.0, 7, 12),
            ("silu", 8, 8.0, 7, 10),
            ("sigmoid", 12, 6.0, 7, 10),
            ("tanh", 12, 6.0, 7, 10),
            ("erf", 12, 4.0, 7, 10),
            ("exp", 12, 12.0, 12, 18),
        )
        f = 16
        for fn, interv, bound, in_bits, cb in funcs:
            params = {
                "degree": 2,
                "intervals": interv,
                "bound": bound,
                "input_bits": in_bits,
                "coeff_bits": cb,
                "frac_bits": 6,
            }
            starts, offsets, coeffs, nbits, scale = fss_spline.fusefss_spec(
                fn, params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            shift = fss_spline.index_shift_from_args(
                fn, 2, interv, bound, in_bits, cb, 6, f
            )
            edges = fss_spline._edges(fn, params, 6)
            ulp_f = 1.0 / (1 << f)
            ulp_c = 1.0 / (1 << 6)
            probe_x = [0.0, -ulp_f, ulp_f, -ulp_c, ulp_c]
            for ed in edges:
                probe_x.extend(
                    [
                        ed - ulp_c,
                        ed - ulp_f,
                        ed,
                        ed + ulp_f,
                        ed + ulp_c,
                    ]
                )
            rng = np.random.default_rng(789)
            probe_x.extend(rng.uniform(-bound, bound, size=128).tolist())
            x_arr = np.array(probe_x, dtype=np.float64)
            if fn == "exp":
                x_arr = np.clip(x_arr, -bound, 0.0)
            else:
                x_arr = np.clip(x_arr, -bound, bound)
            x_arr = np.unique(np.round(x_arr * (1 << f)) / (1 << f))

            n_pts = len(x_arr)
            xi = np.round(x_arr * (1 << f)).astype(np.int64)

            for mask_lo in (0, 1023):
                r_base = rng.integers(
                    -(2**62), 2**62, size=n_pts, dtype=np.int64
                )
                r = (r_base & ~1023) | mask_lo
                k0 = rng.integers(
                    0, 2**63, size=(2, n_pts), dtype=np.int64
                ).astype(np.uint64)
                k1 = rng.integers(
                    0, 2**63, size=(2, n_pts), dtype=np.int64
                ).astype(np.uint64)
                rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    3,
                    shift,
                )
                z = rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
                rho0 = jnp.asarray(rho) - jnp.asarray(z)
                rho1 = jnp.asarray(z)
                xh = jnp.asarray(xi) + jnp.asarray(r)
                tables = (
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                )
                y0 = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    k0,
                    cw_all,
                    v_cw_all,
                    g_cw,
                    *tables,
                    0,
                    nbits,
                    shift,
                )
                y1 = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    k1,
                    cw_all,
                    v_cw_all,
                    g_cw,
                    *tables,
                    1,
                    nbits,
                    shift,
                )
                y = np.asarray(y0) + np.asarray(y1)
                y_float = y / float(2**scale)

                if fn == "gelu":
                    ref = 0.5 * x_arr * (1.0 + erf(x_arr / np.sqrt(2.0)))
                elif fn == "silu":
                    ref = x_arr / (1.0 + np.exp(-x_arr))
                elif fn == "sigmoid":
                    ref = 1.0 / (1.0 + np.exp(-x_arr))
                elif fn == "tanh":
                    ref = np.tanh(x_arr)
                elif fn == "erf":
                    ref = erf(x_arr)
                else:
                    ref = np.exp(x_arr)
                if fn == "exp":
                    tol = 3e-4
                elif fn in ("silu", "sigmoid"):
                    tol = 4e-3
                else:
                    tol = 2e-3
                max_err = np.max(np.abs(y_float - ref))
                self.assertLess(
                    max_err,
                    tol,
                    f"{fn} boundary accuracy failed (mask_lo={mask_lo}): "
                    f"{max_err}",
                )

        # 4. chacha12 single-block PRG + grouped scan parity
        with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
            rng = np.random.default_rng(999)
            n = 29
            f = 16
            params = {
                "degree": 2,
                "intervals": 12,
                "bound": 12.0,
                "input_bits": 12,
                "coeff_bits": 18,
                "frac_bits": 6,
            }
            starts, offsets, coeffs, nbits, scale = fss_spline.fusefss_spec(
                "exp", params, f
            )
            W, a_last = fss_spline.spline_tables(offsets, coeffs)
            shift = fss_spline.index_shift_from_args(
                "exp", 2, 12, 12.0, 12, 18, 6, f
            )
            r = rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                jnp.asarray(r),
                jnp.asarray(k0),
                jnp.asarray(k1),
                nbits,
                3,
                shift,
            )
            z = rng.integers(
                -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
            )
            rho0 = jnp.asarray(rho) - jnp.asarray(z)
            rho1 = jnp.asarray(z)
            x_val = rng.uniform(-12.0, 0.0, size=n)
            xi = np.round(x_val * (1 << f)).astype(np.int64)
            xh = jnp.asarray(xi) + jnp.asarray(r)
            tables = (jnp.asarray(starts), jnp.asarray(W), jnp.asarray(a_last))

            # Ungrouped
            y0_ungrouped = fss_spline.spline_eval_jit(
                xh, rho0, k0, cw_all, v_cw_all, g_cw, *tables, 0, nbits, shift
            )
            y1_ungrouped = fss_spline.spline_eval_jit(
                xh, rho1, k1, cw_all, v_cw_all, g_cw, *tables, 1, nbits, shift
            )
            k_sub = n - 1
            with mock.patch.object(fss_spline, "_EVAL_LANES", 5 * k_sub):
                y0_grouped = fss_spline.spline_eval_jit(
                    xh[:k_sub],
                    rho0[:k_sub],
                    k0[:, :k_sub],
                    cw_all[:, :, :k_sub],
                    v_cw_all[:, :k_sub],
                    g_cw[:k_sub],
                    *tables,
                    0,
                    nbits,
                    shift,
                )
                y1_grouped = fss_spline.spline_eval_jit(
                    xh[:k_sub],
                    rho1[:k_sub],
                    k1[:, :k_sub],
                    cw_all[:, :, :k_sub],
                    v_cw_all[:, :k_sub],
                    g_cw[:k_sub],
                    *tables,
                    1,
                    nbits,
                    shift,
                )
            np.testing.assert_array_equal(
                np.asarray(y0_ungrouped[:k_sub]), np.asarray(y0_grouped)
            )
            np.testing.assert_array_equal(
                np.asarray(y1_ungrouped[:k_sub]), np.asarray(y1_grouped)
            )
            y_recon = (
                np.asarray(y0_ungrouped) + np.asarray(y1_ungrouped)
            ) / float(2**scale)
            max_err = np.max(np.abs(y_recon - np.exp(x_val)))
            self.assertLess(max_err, 3e-4)

    def test_vdcf_nbits_one(self):
        """Boundary test: 1-level vector DCF (0 internal tree levels)."""
        from prix.fss import spline as fss_spline

        n = 16
        p = 2
        rng = np.random.default_rng(1234)
        alpha_np = (rng.integers(0, 2, size=n)).astype(np.uint64)
        beta_np = rng.integers(-(2**30), 2**30, size=(n, p), dtype=np.int64)
        k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
            np.uint64
        )
        k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
            np.uint64
        )

        alpha = jnp.asarray(alpha_np)
        beta = jnp.asarray(beta_np)
        k0_j = jnp.asarray(k0)
        k1_j = jnp.asarray(k1)

        x_1d = (rng.integers(0, 2, size=n)).astype(np.uint64)
        x_2d = (rng.integers(0, 2, size=(4, n))).astype(np.uint64)

        for prg in ("aes128-ni", "chacha12"):
            with prix.cfg.temp_override({"mpc.fss_prg": prg}):
                cw_all, v_cw_all, g_cw = fss_spline.vdcf_gen_jit(
                    alpha, beta, k0_j, k1_j, 1
                )
                self.assertEqual(cw_all.shape, (0, 2, n))
                self.assertEqual(v_cw_all.shape, (0, n, p))
                self.assertEqual(g_cw.shape, (n, 2, p))

                # 1D evaluation
                y0_1d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_1d), k0_j, cw_all, v_cw_all, g_cw, 0, 1
                )
                y1_1d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_1d), k1_j, cw_all, v_cw_all, g_cw, 1, 1
                )
                y_1d = (np.asarray(y0_1d) + np.asarray(y1_1d)).astype(np.int64)
                expected_1d = (
                    (x_1d < alpha_np)[:, None].astype(np.int64) * beta_np
                ).astype(np.int64)
                np.testing.assert_array_equal(y_1d, expected_1d)

                # 2D evaluation
                y0_2d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_2d), k0_j, cw_all, v_cw_all, g_cw, 0, 1
                )
                y1_2d = fss_spline.vdcf_eval_jit(
                    jnp.asarray(x_2d), k1_j, cw_all, v_cw_all, g_cw, 1, 1
                )
                y_2d = (np.asarray(y0_2d) + np.asarray(y1_2d)).astype(np.int64)
                expected_2d = (
                    (x_2d < alpha_np[None, :])[..., None].astype(np.int64)
                    * beta_np[None, ...]
                ).astype(np.int64)
                np.testing.assert_array_equal(y_2d, expected_2d)

    def test_reduced_poly_bits_wrap_and_aes_chacha_parity(self):
        """Horner evaluation with poly_bits < f under wrap-correction tables."""
        from scipy.special import erf

        from prix.fss import spline as fss_spline

        cases = [
            (
                "gelu",
                {
                    "degree": 2,
                    "intervals": 8,
                    "bound": 4.0,
                    "input_bits": 7,
                    "coeff_bits": 12,
                    "frac_bits": 6,
                    "poly_bits": 11,
                },
                0,
                np.linspace(-127.0, 127.0, 64),
                lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
                2e-3,
            ),
            (
                "exp",
                {
                    "degree": 2,
                    "intervals": 12,
                    "bound": 12.0,
                    "input_bits": 12,
                    "coeff_bits": 16,
                    "frac_bits": 6,
                    "poly_bits": 12,
                },
                0,
                np.linspace(-2500.0, 0.0, 64),
                np.exp,
                3e-4,
            ),
            (
                "gelu",
                {
                    "degree": 2,
                    "intervals": 8,
                    "bound": 4.0,
                    "input_bits": 7,
                    "coeff_bits": 12,
                    "frac_bits": 6,
                    "poly_bits": 11,
                },
                30,
                np.linspace(-127.0, 127.0, 64),
                lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
                2e-3,
            ),
        ]

        f = 16
        for fn_name, params, target_scale, x_vals, ref_fn, tol in cases:
            n = len(x_vals)
            p = params["degree"] + 1
            starts, offsets, coeffs, nbits, scale = fss_spline.fusefss_spec(
                fn_name, params, f, target_scale
            )
            shift, poly_shift, poly_nbits = fss_spline.poly_params_from_args(
                fn_name,
                params["degree"],
                params["intervals"],
                params["bound"],
                params["input_bits"],
                params["coeff_bits"],
                params["frac_bits"],
                f,
                params["poly_bits"],
                target_scale,
            )
            W, W_lo, W_hi, a_last = fss_spline.spline_wrap_tables(
                offsets, coeffs, poly_nbits
            )

            rng = np.random.default_rng(2026)
            r = rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            # Inject masks whose poly_nbits window forces wraps zh_p < r_p
            # and non-wraps zh_p >= r_p
            r[:8] = (r[:8] & ~((1 << poly_nbits) - 1)) | (1 << (poly_nbits - 1))
            r[8:16] = (r[8:16] & ~((1 << poly_nbits) - 1)) | (
                (1 << poly_nbits) - 5
            )
            r[16:24] = (r[16:24] & ~((1 << poly_nbits) - 1)) | 3

            k0 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )
            k1 = rng.integers(0, 2**63, size=(2, n), dtype=np.int64).astype(
                np.uint64
            )

            xi = np.round(x_vals * (1 << f)).astype(np.int64)
            xh = jnp.asarray(xi) + jnp.asarray(r)

            # Evaluate under AES-NI
            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                rho, cw_all, v_cw_all, g_cw = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    p,
                    shift,
                    poly_shift,
                    poly_nbits,
                )
                z = rng.integers(
                    -(2**63), 2**63 - 1, size=rho.shape, dtype=np.int64
                )
                rho0 = jnp.asarray(rho) - jnp.asarray(z)
                rho1 = jnp.asarray(z)

                y0_aes = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    jnp.asarray(k0),
                    cw_all,
                    v_cw_all,
                    g_cw,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    0,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )
                y1_aes = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    jnp.asarray(k1),
                    cw_all,
                    v_cw_all,
                    g_cw,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    1,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )

            # Evaluate under ChaCha12
            with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
                rho_c, cw_all_c, v_cw_all_c, g_cw_c = fss_spline.spline_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    nbits,
                    p,
                    shift,
                    poly_shift,
                    poly_nbits,
                )
                y0_cha = fss_spline.spline_eval_jit(
                    xh,
                    rho0,
                    jnp.asarray(k0),
                    cw_all_c,
                    v_cw_all_c,
                    g_cw_c,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    0,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )
                y1_cha = fss_spline.spline_eval_jit(
                    xh,
                    rho1,
                    jnp.asarray(k1),
                    cw_all_c,
                    v_cw_all_c,
                    g_cw_c,
                    jnp.asarray(starts),
                    jnp.asarray(W),
                    jnp.asarray(a_last),
                    1,
                    nbits,
                    shift,
                    jnp.asarray(W_lo),
                    jnp.asarray(W_hi),
                    poly_shift,
                    poly_nbits,
                )

            sum_aes = np.asarray(y0_aes) + np.asarray(y1_aes)
            sum_cha = np.asarray(y0_cha) + np.asarray(y1_cha)
            err_msg = (
                f"{fn_name} (target_scale={target_scale}) "
                "AES vs ChaCha mismatch"
            )
            np.testing.assert_array_equal(sum_aes, sum_cha, err_msg=err_msg)

            y_recon = sum_aes / float(2**scale)
            max_err = np.max(np.abs(y_recon - ref_fn(x_vals)))
            err_tol_msg = (
                f"{fn_name} (target_scale={target_scale}) "
                f"error {max_err} exceeds {tol}"
            )
            self.assertLess(max_err, tol, err_tol_msg)


class TestBundleSingleUse(unittest.TestCase):
    def test_record_stores_fresh_randomness(self):
        """The material stored by record() is not what the record run used."""
        for ov in (SIM, {}):
            live_a, stored_a, meta = _run(_record_party, overrides=ov)
            self.assertFalse(np.array_equal(live_a, stored_a), ov)
            self.assertTrue(meta["bundle_id"])

    def test_bundle_ids_and_ledger(self):
        """Cross-party bundle ids and a persistent consumed-bundle ledger."""
        import prix.dealer as dealer

        with tempfile.TemporaryDirectory() as d:
            os.environ["PRIX_BUNDLE_LEDGER"] = os.path.join(d, "ledger")
            try:
                tr = dealer.trace(_trace_workload, world_size=2, mode="default")
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config("default")
                    setup, bundles = dealer.generate(tr, n=2)
                    dealer.write_bundles(setup, bundles, d)
                ids0 = [b[0].meta["bundle_id"] for b in bundles]
                ids1 = [b[1].meta["bundle_id"] for b in bundles]
                self.assertEqual(ids0, ids1)
                self.assertNotEqual(ids0[0], ids0[1])
                err = _run(_replay_mismatch_party, d, overrides=FILES)
                self.assertIn("different", err)
                res = _run(_replay_twice_party, d, overrides=FILES)
                self.assertEqual(res[0], "ok")
                self.assertIn("already consumed", res[1])
            finally:
                os.environ.pop("PRIX_BUNDLE_LEDGER", None)

    def test_dealer_mode_blocks_local_generation(self):
        """Files-mode parties never fall back to local generation off-replay."""
        err = _run(_dealer_mode_guard_party, overrides=FILES)
        self.assertIn("replay", err)


class TestFissionMasks(unittest.TestCase):
    def test_evaluator_masks_from_os_csprng(self):
        """Fission output masks do not depend on cfg.mpc.prng."""
        from prix import evaluator as ev

        orig = rand.PRNGGenerator.next_uint64

        def boom(self, shape):
            raise AssertionError(
                "evaluator masks must not come from PRNGGenerator"
            )

        rand.PRNGGenerator.next_uint64 = boom
        try:
            with prix.cfg.temp_override({"mpc.prng": "siphash24"}):
                m1 = ev._csprng_ring_elements((1000,))
                m2 = ev._csprng_ring_elements((1000,))
        finally:
            rand.PRNGGenerator.next_uint64 = orig
        self.assertEqual(m1.dtype, np.int64)
        self.assertFalse(np.array_equal(m1, m2))
        bits = np.unpackbits(m1.view(np.uint8))
        self.assertAlmostEqual(bits.mean(), 0.5, delta=0.02)

    def test_fission_requires_explicit_opt_in(self):
        """Fission is refused without an opt-in and recorded as insecure."""
        opt_in = {"mpc.allow_fission_reveal": True}
        with mock.patch.dict(os.environ):
            os.environ.pop(prix.FISSION_OPT_IN_ENV, None)
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("fission")
                with self.assertRaisesRegex(ValueError, "allow_fission"):
                    prix._check_fission_opt_in()
                prix.cfg.mpc.allow_fission_reveal = True
                prix._check_fission_opt_in()
            with self.assertRaisesRegex(ValueError, "allow_fission"):
                _run(_fission_party, mode="fission", timeout=120)
            with self.assertRaisesRegex(ValueError, "allow_fission"):
                _run(
                    _fission_party,
                    mode="crypten",
                    overrides={"functions.exp.method": "fission"},
                    timeout=120,
                )
            prof, _ = _run(
                _profile_party, mode="fission", overrides=opt_in, timeout=300
            )
        self.assertTrue(prof["fission_reveal"])
        self.assertFalse(prof["secure"])

    @fission_opt_in
    def test_fission_end_to_end(self):
        out = _run(_fission_party, mode="fission")
        np.testing.assert_allclose(
            out, np.exp(np.linspace(-2, 2, 16)), rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    unittest.main()

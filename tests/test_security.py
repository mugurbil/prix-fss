#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Regression tests for core security: PRG selection,
128-bit seeds, the simulated dealer opt-in, record/replay single use,
and the AES-NI library.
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
from prix.runtime import csrc_loader

# Presets checked for the dealer's view.
DEALER_VIEW_MODES = (
    "sigma",
    "step",
    "curl",
    "wave",
    "fusefss",
    "poly",
    "shaft",
    "crypten",
)
# Presets checked for what a party receives.
VIEW_MODES = DEALER_VIEW_MODES
COST_EQUALITY_MODES = DEALER_VIEW_MODES
SIM = {"mpc.dealer": "simulated", "mpc.simulated_dealer": True}
# Bundle-file mode: parties replay pre-generated bundles with no dealer process.
FILES = {"mpc.dealer": "files"}


def _run(
    fn,
    *args,
    mode="sigma",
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
            ["aes128-ni"] if csrc_loader.aes_available() else []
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
            ["aes128-ni"] if csrc_loader.aes_available() else []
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
            if csrc_loader.aes_available() and jax.default_backend() == "cpu":
                self.assertEqual(rand.prng_tag(), "aes128-ni")
                self.assertEqual(fss_prg_tag(), "aes128-ni")
            else:
                self.assertEqual(rand.prng_tag(), "chacha12")
        self.assertEqual(resolve_fss_prg_tag("chacha"), "chacha12")
        self.assertEqual(resolve_fss_prg_tag("chacha20"), "chacha20")
        saved = csrc_loader._AES_LIB, csrc_loader._AES_ERROR
        try:
            csrc_loader._AES_LIB, csrc_loader._AES_ERROR = (
                False,
                "simulated: no AES-NI",
            )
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
            csrc_loader._AES_LIB, csrc_loader._AES_ERROR = saved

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
            if csrc_loader.aes_available():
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
        """The wheel ships csrc/ sources so installs can build AES & Metal."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
            text = f.read()
        section = text.split("[tool.setuptools.package-data]", 1)[1]
        section = section.split("\n[", 1)[0]
        prix_line = next(
            (
                line
                for line in section.splitlines()
                if line.strip().startswith('"prix"')
            ),
            "",
        )
        self.assertIn('"csrc/*.c"', prix_line)
        self.assertIn('"csrc/*.mm"', prix_line)
        self.assertIn('"csrc/*.metal"', prix_line)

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
        if csrc_loader.aes_available() and jax.default_backend() == "cpu":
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
                # Every preset uses standard deterministic ARS (SIGMA's with
                # FSS, Step-ARS with exact LUT indexing without); TruncPr is
                # only the <preset>_prob variants.
                fss = prix.cfg.mpc.protocol == "fss"
                expected_trunc = "sigma_ars" if fss else "step_ars_sum"
                self.assertEqual(
                    prix.cfg.encoder.truncation, expected_trunc, mode
                )
                if not fss:
                    self.assertEqual(
                        prix.cfg.encoder.lut_indexing, "exact", mode
                    )
                self.assertNotIn("trunc_pr", prix.cfg.encoder, mode)
                self.assertNotIn("lut_shift", prix.cfg.encoder, mode)
                self.assertNotIn("he_backend", prix.cfg.mpc, mode)
                self.assertNotEqual(
                    prix.cfg.encoder.lut_indexing, "crypten", mode
                )

    def test_insecure_truncation_is_rejected(self):
        """Insecure or removed truncation / LUT settings raise ValueError."""
        for ov in (
            {"encoder.truncation": "crypten"},
            {"encoder.truncation": "local"},
            {"encoder.truncation": "egk"},
            {"encoder.truncation": "unknown"},
            {"encoder.lut_indexing": "crypten"},
            {"encoder.lut_indexing": "local"},
            {"encoder.lut_indexing": "egk"},
            {"encoder.lut_shift": "local"},
            {"encoder.lut_shift": "exact"},
            {"encoder.trunc_pr": "prob"},
            {"mpc.he_backend": "seal"},
        ):
            with self.assertRaises(ValueError):
                prix.set_mode("sigma", overrides=ov)


class TestAESLibrary(unittest.TestCase):
    def setUp(self):
        if not csrc_loader.aes_available():
            self.skipTest("AES-NI library unavailable on this machine")

    def test_cpuid_and_build_info(self):
        lib = csrc_loader._get_aes_lib()
        self.assertEqual(lib.prix_aes_supported(), 1)
        info = csrc_loader.aes_info()
        self.assertIn(
            "libprix_aes-", os.path.basename(info["path"])
        )  # source-hash-named build
        self.assertGreaterEqual(info["threads"], 1)

    def test_invalid_arguments_are_rejected(self):
        """Bounds checks instead of out-of-bounds writes."""
        lib = csrc_loader._get_aes_lib()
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
            csrc_loader.check_aes_rc(-1, "x")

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


def _three_party_mid_session_overrides():
    """Curl has no FSS; selecting FSS mid-session raises on use."""
    x = prix.array(np.array([-1.0, 0.5, 1.5], dtype=np.float32), src=0)
    ops = {
        "mpc.protocol": ("fss", lambda: x * x),
        "encoder.lut_indexing": ("sigma", lambda: x.gelu()),
        "encoder.truncation": ("sigma_ars", lambda: x.trunc_pr(62, 4)),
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
        "spline",
        "wave",
        "sigma",
        "fusefss",
        "grotto",
    )
    OTHER_MODES = (
        "crypten",
        "step",
        "curl",
        "poly",
        "shaft",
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
            ("encoder.truncation", "sigma_ars"),
            ("encoder.truncation", "sigma_ars_floor"),
            ("functions.inv_sqrt.method", "fusefss"),
            ("functions.gelu.method", "fusefss"),
            ("functions.inv_sqrt.method", "spline"),
            ("functions.gelu.method", "spline"),
        ):
            with prix.cfg.temp_override({}):
                prix.cfg.load_config("crypten")
                with prix.cfg.temp_override({key: value}):
                    with self.assertRaisesRegex(ValueError, "2-party only"):
                        prix._check_fss_world_size(3)

    def test_single_party_fusefss_gate_raises(self):
        with prix.cfg.temp_override({}):
            prix.init(mode="fusefss")
            try:
                x = prix.array(np.array([1.0, 4.0], dtype=np.float32))
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.inv_sqrt()
                with self.assertRaisesRegex(ValueError, "2-party only"):
                    x.gelu()
            finally:
                prix.uninit()

    def test_run_raises_for_fss_modes(self):
        for kwargs in (
            {"mode": "sigma"},
            {"mode": "wave"},
            {"mode": "fusefss"},
            {"mode": "spline"},
        ):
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

    def _keep_item(a):
        if a is None:
            return
        if isinstance(a, (list, tuple)):
            for elem in a:
                _keep_item(elem)
            return
        flat = np.asarray(a).astype(np.int64).view(np.uint64).ravel()
        step = max(1, flat.size // VIEW_SAMPLES)
        seen.append(flat[::step][:VIEW_SAMPLES].copy())

    def keep(v):
        # At most VIEW_SAMPLES evenly spaced values per message: enough for
        # the per-bit test, and dealer key material can be millions of words.
        _keep_item(v)
        return v

    orig_ar, orig_ag, orig_recv = c.all_reduce, c.all_gather, c.recv

    def all_reduce(array, op="sum", batched=False, async_op=False):
        res = orig_ar(array, op=op, batched=batched, async_op=async_op)
        if async_op and isinstance(res, prix.comm.AsyncCommHandle):
            wait = res._wait_fn
            res._wait_fn = lambda: keep(wait())
            return res
        return keep(res)

    def all_gather(array, async_op=False):
        res = orig_ag(array, async_op=async_op)
        if async_op and isinstance(res, prix.comm.AsyncCommHandle):
            wait = res._wait_fn
            res._wait_fn = lambda: keep(wait())
            return res
        return keep(res)

    c.all_reduce = all_reduce
    c.all_gather = all_gather
    c.recv = lambda *a, **k: keep(orig_recv(*a, **k))
    return seen, (orig_ar, orig_ag, orig_recv)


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
                c.all_reduce, c.all_gather, c.recv = orig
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
    def test_invalid_dealer_and_provider_override_raise(self):
        """Unknown mpc.provider overrides and boolean cfg.mpc.dealer raise."""
        with self.assertRaisesRegex(ValueError, "provider"):
            with prix.cfg.temp_override({"mpc.provider": "TTP"}):
                pass
        with self.assertRaisesRegex(ValueError, "provider"):
            prix.cfg.validate_overrides({"mpc.provider": "TTP"}, strict=True)
        for flag in (True, False):
            with self.assertRaisesRegex(ValueError, "unknown cfg.mpc.dealer"):
                prix.cfg.mpc.dealer = flag
            with self.assertRaisesRegex(ValueError, "unknown cfg.mpc.dealer"):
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


class TestFusefssKeyMasking(unittest.TestCase):
    """FuseFSS DMPF keys hide the input mask `r` and step payloads.

    Every re-centered piece delta `C_i - C_{i+1}` (a function of `r`) is
    carried inside a Boyle et al. (2021) vector DCF whose correction words are
    masked by PRG output under the OTHER party's root seed, and the top
    interval's coefficient vector `base` is secret-shared additively.
    """

    def test_correction_words_depend_on_other_partys_seed(self):
        from prix.fss import fusefss

        f = 16
        params = {
            "degree": 2,
            "intervals": 16,
            "bound": 4.0,
            "input_bits": 7,
            "coeff_bits": 12,
            "poly_bits": 11,
        }
        starts, origins, coeffs, nbits, scale, poly_shift = (
            fusefss.fusefss_spec("gelu", params, f)
        )
        n = 32
        m_pieces = int(starts.shape[0])
        p = int(coeffs.shape[1])
        rng = np.random.default_rng(0)

        def seeds():
            return jnp.asarray(
                rng.integers(0, 2**63, size=(2, n * m_pieces), dtype=np.int64)
            ).astype(jnp.uint64)

        r = jnp.asarray(rng.integers(-(2**62), 2**62, size=n, dtype=np.int64))
        k0, k1, k1_alt = seeds(), seeds(), seeds()
        base, cw, v_cw, g_cw = fusefss.dmpf_gen_jit(
            r,
            k0,
            k1,
            jnp.asarray(starts),
            jnp.asarray(origins),
            jnp.asarray(coeffs),
            nbits,
            poly_shift,
        )
        base2, cw2, v_cw2, g_cw2 = fusefss.dmpf_gen_jit(
            r,
            k0,
            k1_alt,
            jnp.asarray(starts),
            jnp.asarray(origins),
            jnp.asarray(coeffs),
            nbits,
            poly_shift,
        )
        cw_lvls = fusefss.vdcf_cw_levels(nbits)
        n_leaves = fusefss.vdcf_n_leaves(nbits)
        self.assertEqual(cw.shape, (cw_lvls, 2, n * m_pieces))
        self.assertEqual(v_cw.shape, (cw_lvls, n * m_pieces, p))
        self.assertEqual(g_cw.shape, (n * m_pieces, n_leaves, p))

        # Every 64-bit word of party 0's DCF key changes when party 1's root
        # seed changes (no unshared step payloads in the key).
        np.testing.assert_array_equal(np.asarray(base), np.asarray(base2))
        for a, b in ((v_cw, v_cw2), (g_cw, g_cw2), (cw[:, 1], cw2[:, 1])):
            self.assertFalse(np.any(np.asarray(a) == np.asarray(b)))

        # Shares sum to GeLU(x) at scale 2^scale.
        x = rng.uniform(-6, 6, size=n)
        x_hat = jnp.asarray(np.round(x * 2**f).astype(np.int64)) + r
        z = jnp.asarray(
            rng.integers(-(2**62), 2**62, size=base.shape, dtype=np.int64)
        )
        ys = [
            fusefss.dmpf_eval_jit(
                x_hat,
                b_sh,
                k,
                cw,
                v_cw,
                g_cw,
                party,
                m_pieces,
                nbits,
                poly_shift,
            )
            for party, k, b_sh in ((0, k0, base - z), (1, k1, z))
        ]
        y = np.asarray(ys[0] + ys[1]).astype(np.float64) / 2.0**scale
        gelu = 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
        np.testing.assert_allclose(y, gelu, atol=2e-3)

    def test_dmpf_key_selects_exact_piece_mod_ring(self):
        """DMPF key returns `P_{i*}(u)` bit-exact mod 2^64 across boundaries."""
        from prix.fss import fusefss

        f = 16
        rng = np.random.default_rng(1)
        for fn, bound, in_bits in (
            ("gelu", 4.0, 7),
            ("silu", 8.0, 7),
            ("tanh", 6.0, 7),
            ("exp", 12.0, 12),
        ):
            params = {
                "degree": 2,
                "intervals": 12,
                "bound": bound,
                "input_bits": in_bits,
                "coeff_bits": 12,
                "poly_bits": f,
            }
            starts, origins, coeffs, nbits, _, poly_shift = (
                fusefss.fusefss_spec(fn, params, f)
            )
            self.assertEqual(poly_shift, 0)
            m_pieces = int(starts.shape[0])
            half = 1 << (nbits - 1)
            st_signed = starts.astype(np.int64) - half
            xi = np.concatenate(
                [
                    st_signed,
                    np.maximum(st_signed - 1, -half),
                    [-half, half - 1, 0],
                    rng.integers(-half, half, size=64),
                ]
            ).astype(np.int64)
            xi = np.clip(xi, -half, half - 1)
            n = xi.size
            r = jnp.asarray(
                rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            )
            k0, k1 = (
                jnp.asarray(
                    rng.integers(
                        0, 2**63, size=(2, n * m_pieces), dtype=np.int64
                    )
                ).astype(jnp.uint64)
                for _ in range(2)
            )
            base, cw, v_cw, g_cw = fusefss.dmpf_gen_jit(
                r,
                k0,
                k1,
                jnp.asarray(starts),
                jnp.asarray(origins),
                jnp.asarray(coeffs),
                nbits,
                poly_shift,
            )
            z = jnp.asarray(
                rng.integers(
                    -(2**63), 2**63 - 1, size=base.shape, dtype=np.int64
                )
            )
            x_hat = jnp.asarray(xi) + r
            y = sum(
                fusefss.dmpf_eval_jit(
                    x_hat,
                    b_sh,
                    k,
                    cw,
                    v_cw,
                    g_cw,
                    party,
                    m_pieces,
                    nbits,
                    poly_shift,
                )
                for party, k, b_sh in ((0, k0, base - z), (1, k1, z))
            )
            u_plain = (xi + half).astype(np.uint64)
            i_star = np.searchsorted(starts, u_plain, side="right") - 1
            expected = []
            mask64 = (1 << 64) - 1
            for uv, i in zip(u_plain.tolist(), i_star.tolist(), strict=True):
                d = int(uv) - int(origins[i])
                v = sum(
                    int(c) * (d**k) for k, c in enumerate(coeffs[i].tolist())
                )
                v64 = v & mask64
                expected.append(v64 - (1 << 64) if v64 >= (1 << 63) else v64)
            np.testing.assert_array_equal(
                np.asarray(y), np.array(expected, dtype=np.int64), err_msg=fn
            )

    def test_vdcf_nbits_one(self):
        """Boundary test: 1-level vector DCF (0 internal tree levels)."""
        from prix.fss import fusefss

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

        for prg in ("aes128-ni", "chacha12"):
            with prix.cfg.temp_override({"mpc.fss_prg": prg}):
                cw_all, v_cw_all, g_cw = fusefss.vdcf_gen_jit(
                    alpha, beta, k0_j, k1_j, 1
                )
                self.assertEqual(cw_all.shape, (0, 2, n))
                self.assertEqual(v_cw_all.shape, (0, n, p))
                self.assertEqual(g_cw.shape, (n, 2, p))

                y0_1d = fusefss.vdcf_eval_jit(
                    jnp.asarray(x_1d), k0_j, cw_all, v_cw_all, g_cw, 0, 1
                )
                y1_1d = fusefss.vdcf_eval_jit(
                    jnp.asarray(x_1d), k1_j, cw_all, v_cw_all, g_cw, 1, 1
                )
                y_1d = (np.asarray(y0_1d) + np.asarray(y1_1d)).astype(np.int64)
                expected_1d = (
                    (x_1d < alpha_np)[:, None].astype(np.int64) * beta_np
                ).astype(np.int64)
                np.testing.assert_array_equal(y_1d, expected_1d)

    def test_reduced_poly_bits_wrap_and_aes_chacha_parity(self):
        """Horner evaluation with poly_bits < f across AES-NI and ChaCha12."""
        from scipy.special import erf

        from prix.fss import fusefss

        cases = [
            (
                "gelu",
                {
                    "degree": 2,
                    "intervals": 16,
                    "bound": 4.0,
                    "input_bits": 7,
                    "coeff_bits": 12,
                    "poly_bits": 11,
                },
                np.linspace(-127.0, 127.0, 64),
                lambda v: 0.5 * v * (1.0 + erf(v / np.sqrt(2.0))),
                2e-3,
            ),
            (
                "exp",
                {
                    "degree": 2,
                    "intervals": 16,
                    "bound": 12.0,
                    "input_bits": 12,
                    "coeff_bits": 16,
                    "poly_bits": 12,
                },
                np.linspace(-2500.0, 0.0, 64),
                np.exp,
                3e-3,
            ),
        ]

        f = 16
        for fn_name, params, x_vals, ref_fn, tol in cases:
            n = len(x_vals)
            starts, origins, coeffs, nbits, scale, poly_shift = (
                fusefss.fusefss_spec(fn_name, params, f)
            )
            m_pieces = int(starts.shape[0])
            rng = np.random.default_rng(2026)
            r = rng.integers(-(2**63), 2**63 - 1, size=n, dtype=np.int64)
            # Force wrap and non-wrap cases in the shifted nbits window.
            win = 1 << (poly_shift + nbits)
            r[:8] = (r[:8] & ~(win - 1)) | (1 << (poly_shift + nbits - 1))
            r[8:16] = (r[8:16] & ~(win - 1)) | (win - (5 << poly_shift))
            r[16:24] = (r[16:24] & ~(win - 1)) | (3 << poly_shift)

            k0 = rng.integers(
                0, 2**63, size=(2, n * m_pieces), dtype=np.int64
            ).astype(np.uint64)
            k1 = rng.integers(
                0, 2**63, size=(2, n * m_pieces), dtype=np.int64
            ).astype(np.uint64)
            xi = np.round(x_vals * (1 << f)).astype(np.int64)
            xh = jnp.asarray(xi) + jnp.asarray(r)

            with prix.cfg.temp_override({"mpc.fss_prg": "aes128-ni"}):
                base_a, cw_a, v_cw_a, g_cw_a = fusefss.dmpf_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    jnp.asarray(starts),
                    jnp.asarray(origins),
                    jnp.asarray(coeffs),
                    nbits,
                    poly_shift,
                )
                z = rng.integers(
                    -(2**63), 2**63 - 1, size=base_a.shape, dtype=np.int64
                )
                b0 = base_a - jnp.asarray(z)
                b1 = jnp.asarray(z)
                y0_aes = fusefss.dmpf_eval_jit(
                    xh,
                    b0,
                    jnp.asarray(k0),
                    cw_a,
                    v_cw_a,
                    g_cw_a,
                    0,
                    m_pieces,
                    nbits,
                    poly_shift,
                )
                y1_aes = fusefss.dmpf_eval_jit(
                    xh,
                    b1,
                    jnp.asarray(k1),
                    cw_a,
                    v_cw_a,
                    g_cw_a,
                    1,
                    m_pieces,
                    nbits,
                    poly_shift,
                )

            with prix.cfg.temp_override({"mpc.fss_prg": "chacha12"}):
                base_c, cw_c, v_cw_c, g_cw_c = fusefss.dmpf_gen_jit(
                    jnp.asarray(r),
                    jnp.asarray(k0),
                    jnp.asarray(k1),
                    jnp.asarray(starts),
                    jnp.asarray(origins),
                    jnp.asarray(coeffs),
                    nbits,
                    poly_shift,
                )
                b0_c = base_c - jnp.asarray(z)
                y0_cha = fusefss.dmpf_eval_jit(
                    xh,
                    b0_c,
                    jnp.asarray(k0),
                    cw_c,
                    v_cw_c,
                    g_cw_c,
                    0,
                    m_pieces,
                    nbits,
                    poly_shift,
                )
                y1_cha = fusefss.dmpf_eval_jit(
                    xh,
                    b1,
                    jnp.asarray(k1),
                    cw_c,
                    v_cw_c,
                    g_cw_c,
                    1,
                    m_pieces,
                    nbits,
                    poly_shift,
                )

            sum_aes = np.asarray(y0_aes) + np.asarray(y1_aes)
            sum_cha = np.asarray(y0_cha) + np.asarray(y1_cha)
            np.testing.assert_array_equal(
                sum_aes, sum_cha, err_msg=f"{fn_name} AES vs ChaCha mismatch"
            )
            y_recon = sum_aes / float(2**scale)
            max_err = np.max(np.abs(y_recon - ref_fn(x_vals)))
            self.assertLess(max_err, tol, f"{fn_name} error {max_err} > {tol}")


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
                tr = dealer.trace(_trace_workload, world_size=2, mode="sigma")
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config("sigma")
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


def _post_init_invariants_party():
    errs = {}
    # 1. set_dealer('simulated') / get_dealer after init must enforce opt-in
    try:
        prix.set_dealer("simulated")
    except Exception as e:
        errs["set_dealer"] = type(e).__name__

    # 2. Arithmetic rshift must raise (no local share truncation)
    x = prix.array(np.array([1.5, -2.5], dtype=np.float32), src=0)
    try:
        _ = x >> 1
    except TypeError as e:
        errs["rshift"] = str(e)

    # 3. Array.gather with secret index must raise
    idx = prix.array(np.array([0, 1], dtype=np.int64), src=0, precision=0)
    try:
        _ = x.gather(0, idx)
    except TypeError as e:
        errs["gather"] = str(e)

    # 4. Experimental LoRA & Int8Linear refuse private Linear layers
    lin = prix.nn.Linear(4, 3).make_private()
    try:
        prix.nn.experimental.LoRALinear.from_linear(lin, rank=2)
    except TypeError as e:
        errs["lora"] = str(e)
    try:
        prix.nn.experimental.Int8Linear.from_linear(lin)
    except TypeError as e:
        errs["int8"] = str(e)

    return errs


class TestHardenedInvariants(unittest.TestCase):
    def test_config_node_rejects_insecure_encoder_mutations(self):
        with prix.cfg.temp_override({}):
            for bad in ("crypten", "local", "invalid"):
                with self.assertRaises(ValueError):
                    prix.cfg.encoder.truncation = bad
            for bad in ("crypten", "local"):
                with self.assertRaises(ValueError):
                    prix.cfg.encoder.lut_indexing = bad

    def test_security_profile_reflects_debug_and_he_toy(self):
        with prix.cfg.temp_override({"debug.debug_mode": True}):
            prof = prix.security_profile()
            self.assertTrue(prof["debug_mode"])
            self.assertFalse(prof["secure"])
        with prix.cfg.temp_override(
            {"mpc.he_linear": True, "mpc.he_allow_insecure_toy": True}
        ):
            prof = prix.security_profile()
            self.assertTrue(prof["he_insecure_toy"])
            self.assertFalse(prof["secure"])

    def test_post_init_invariants_in_session(self):
        errs = _run(_post_init_invariants_party)
        self.assertIn("set_dealer", errs)
        self.assertIn("binary", errs.get("rshift", ""))
        self.assertIn("secret", errs.get("gather", ""))
        self.assertIn("public", errs.get("lora", ""))
        self.assertIn("public", errs.get("int8", ""))

    def test_dealer_shm_channel_is_pickle_free(self):
        import multiprocessing as mp
        import threading

        from prix.communicator.process_communicator import _DealerShmChannel

        class _NoPickleConn:
            def __init__(self, raw):
                self._raw = raw

            def poll(self, timeout=0):
                return self._raw.poll(timeout)

            def send_bytes(self, data):
                return self._raw.send_bytes(data)

            def recv_bytes(self):
                return self._raw.recv_bytes()

            def send(self, obj):
                raise AssertionError("pickle transport forbidden")

            def recv(self):
                raise AssertionError("pickle transport forbidden")

        c0, c1 = mp.Pipe(duplex=True)
        try:
            shm_buf = bytearray(2 * 64)
            sender = _DealerShmChannel(
                _NoPickleConn(c1), shm_buf, 64, timeout=5.0
            )
            receiver = _DealerShmChannel(
                _NoPickleConn(c0), shm_buf, 64, timeout=5.0
            )
            small = np.arange(4, dtype=np.int64)
            big = (
                np.arange(15, dtype=np.int64).reshape(3, 5),
                np.array([10, -20, 30], dtype=np.int64),
            )
            fallback = {"k": 1, "s": "ok"}

            errs = []

            def _send_all():
                try:
                    sender.send(small)
                    sender.send(big)
                    sender.send(fallback)
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=_send_all, daemon=True)
            t.start()
            got_small = receiver.recv()
            got_big = receiver.recv()
            got_fallback = receiver.recv()
            t.join(timeout=5.0)
            self.assertFalse(errs, f"sender raised: {errs!r}")
            np.testing.assert_array_equal(got_small, small)
            self.assertIsInstance(got_big, tuple)
            np.testing.assert_array_equal(got_big[0], big[0])
            np.testing.assert_array_equal(got_big[1], big[1])
            self.assertEqual(got_fallback, fallback)
        finally:
            c0.close()
            c1.close()


if __name__ == "__main__":
    unittest.main()

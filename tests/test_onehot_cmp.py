"""Tests the 2-round one-hot comparison (`mpc.cmp: onehot`).

Covers prix/onehot_cmp.py: exact sign and zero tests on its domain under the
TTP and the simulated dealer, its online cost, uniform openings, and every
Beaver preset with it switched on.
"""

import unittest

import numpy as np

import prix
from prix import onehot_cmp as oc

SIM = {"mpc.provider": "TFP", "mpc.simulated_dealer": True}


def _run(fn, *args, mode="default", overrides=None, timeout=900, world_size=2):
    """Run prix.run with `mode` and `overrides` applied in the parent.

    The children get a snapshot of the parent's config.
    """
    with prix.cfg.temp_override({}):
        prix.cfg.load_config(mode)
        for k, v in (overrides or {}).items():
            prix.cfg[k] = v
        return prix.run(fn, *args, world_size=world_size, timeout=timeout)


def _edge_values(nbits):
    lim = 2 ** (nbits - 1)
    rng = np.random.default_rng(5)
    v = [0, 1, -1, 255, 256, -256, -255, 2**16, -(2**16), lim - 1, -(lim - 1)]
    for b in range(8, nbits - 1, 8):  # chunk boundaries
        v += [(1 << b) + d for d in (-1, 0, 1)] + [
            -((1 << b) + d) for d in (-1, 0, 1)
        ]
    v += list(rng.integers(-lim + 1, lim, 500))
    return np.asarray(v, dtype=np.int64)


def _party_exact(nbits):
    """Return raw-ring ltz / eqz on edge values and each one's online cost."""
    from prix.array import Array

    c = prix.comm.get()
    v = _edge_values(nbits)
    x = Array.from_shares(
        v if c.get_rank() == 0 else np.zeros_like(v), precision=0
    )
    c.set_verbosity(True)
    c.reset_communication_stats()
    lt = x._ltz()
    cost_lt = (c.comm_rounds, c.comm_bytes)
    c.reset_communication_stats()
    eq = x._eqz_2pc()
    cost_eq = (c.comm_rounds, c.comm_bytes)
    c.set_verbosity(False)
    return (
        v,
        np.asarray(lt.reconstruct()),
        np.asarray(eq.reconstruct()),
        cost_lt,
        cost_eq,
    )


def _party_openings(n_runs):
    """Return what repeated ltz of one input opens: x + r and the bits e."""
    from prix import fss
    from prix.array import Array

    c = prix.comm.get()
    opened = {"c": [], "e": []}
    orig_ar, orig_rp = c.all_reduce, fss.reveal_packed_bits

    def ar(t, *a, **k):
        out = orig_ar(t, *a, **k)
        opened["c"].append(np.asarray(out).ravel())
        return out

    def rp(t):
        out = orig_rp(t)
        opened["e"].append(np.asarray(out).ravel())
        return out

    c.all_reduce, fss.reveal_packed_bits = ar, rp
    try:
        share = np.full(64, 12345 if c.get_rank() == 0 else 0, dtype=np.int64)
        x = Array.from_shares(share, precision=0)
        for _ in range(n_runs):
            x._ltz()
    finally:
        c.all_reduce, fss.reveal_packed_bits = orig_ar, orig_rp
    return np.concatenate(opened["c"]), np.concatenate(opened["e"])


def _party_ops():
    x = np.linspace(-6, 6, 49).astype(np.float32)
    a = prix.array(x)
    return (
        np.asarray(a.relu().reconstruct(), np.float64),
        np.asarray((a > 0.5).reconstruct(), np.float64),
        np.asarray(a.eq(a).reconstruct(), np.float64),
        np.asarray(a.reshape(7, 7).max(dim=-1)[0].reconstruct(), np.float64),
    )


def _party_activations():
    x = np.linspace(-20, 20, 2001).astype(np.float32)
    a = prix.array(x)
    return (
        np.asarray(a.gelu().reconstruct(), np.float64),
        np.asarray(a.silu().reconstruct(), np.float64),
    )


class TestOneHotComparison(unittest.TestCase):
    def test_exact_indexing_matches_default(self):
        """Exact indexing gives one-hot lookups SIGMA's accuracy.

        `lut_indexing: exact` (TruncPr + one comparison) gives one-hot
        first-order lookups the accuracy of SIGMA's truncate-reduce indexing;
        plain TruncPr ("egk") does not.
        """
        got = {
            name: _run(_party_activations, mode=mode, overrides=ov)
            for name, (mode, ov) in {
                "default": ("default", {}),
                "fss": ("fss", {}),
                "egk": ("default", {"encoder.lut_indexing": "egk"}),
            }.items()
        }
        for i in (0, 1):  # gelu, silu
            ref = np.abs(got["default"][i])
            d_fss = np.abs(got["fss"][i] - got["default"][i]).max()
            d_egk = np.abs(got["egk"][i] - got["default"][i]).max()
            self.assertLess(d_fss, 2e-4, i)
            self.assertGreater(d_egk, 5e-3, i)
            self.assertTrue(np.isfinite(ref).all())

    def test_layout(self):
        lay = oc.layout("ltz", 48, 8)
        self.assertEqual(len(lay.chunks), 6)  # the low 47 bits
        self.assertEqual(lay.nvars, 11)  # lt_0..lt_5, eq_1..eq_5
        self.assertEqual(len(lay.monos), 2**5 + 2**6 - 1)
        self.assertEqual(oc.material_width(lay), 6 * 4 + (2**5 + 2**6 - 1))
        self.assertEqual(oc.layout("eqz", 48, 8).nvars, 6)
        with self.assertRaises(ValueError):
            oc.layout("ltz", 65, 8)

    def test_exact_on_domain_under_both_dealers(self):
        for nbits, chunk in ((48, 8), (32, 8), (20, 6)):
            ov = {"mpc.cmp_bits": nbits, "mpc.cmp_chunk_bits": chunk}
            costs = []
            for dealer in ({}, SIM):
                v, lt, eq, cost_lt, cost_eq = _run(
                    _party_exact, nbits, overrides={**ov, **dealer}
                )
                np.testing.assert_array_equal(
                    lt, (v < 0).astype(np.int64), str(ov)
                )
                np.testing.assert_array_equal(
                    eq, (v == 0).astype(np.int64), str(ov)
                )
                n, lay = v.size, oc.layout("ltz", nbits, chunk)
                self.assertEqual((cost_lt[0], cost_eq[0]), (2, 2), str(ov))
                packed = 8 * -(-n * lay.nvars // 64)  # masked bits, 64 per word
                self.assertEqual(cost_lt[1], 8 * n + packed, str(ov))
                costs.append((cost_lt, cost_eq))
            self.assertEqual(
                costs[0], costs[1], f"{ov}: TTP vs simulated dealer"
            )

    def test_openings_are_uniform(self):
        """For a fixed input, x + r is uniform and the masked bits are fair."""
        cs, es = _run(_party_openings, 40)
        bits = cs.view(np.uint64)
        for b in (0, 17, 31, 47, 63):
            frac = np.mean((bits >> np.uint64(b)) & np.uint64(1))
            self.assertLess(abs(frac - 0.5), 0.06, b)
        self.assertLess(abs(np.mean(es) - 0.5), 0.03)
        self.assertGreater(len(np.unique(cs)), 0.99 * cs.size)

    def test_every_beaver_preset(self):
        x = np.linspace(-6, 6, 49)
        for mode in ("curl", "shaft", "puma", "crypten", "poly"):
            relu, gt, eq, mx = _run(
                _party_ops,
                mode=mode,
                overrides={"mpc.cmp": "onehot", "mpc.cmp_bits": 48},
            )
            np.testing.assert_allclose(
                relu, np.maximum(x, 0), atol=2e-3, err_msg=mode
            )
            np.testing.assert_array_equal(gt, (x > 0.5).astype(float), mode)
            np.testing.assert_array_equal(eq, np.ones_like(x), mode)
            np.testing.assert_allclose(
                mx, x.reshape(7, 7).max(-1), atol=2e-3, err_msg=mode
            )

    def test_world_size_and_truncmod_width(self):
        # 1-party execution works with mode="default"
        relu, gt, eq, mx = _run(_party_ops, mode="default", world_size=1)
        x = np.linspace(-6, 6, 49)
        np.testing.assert_allclose(relu, np.maximum(x, 0), atol=2e-3)
        np.testing.assert_array_equal(gt, (x > 0.5).astype(float))
        np.testing.assert_array_equal(eq, np.ones_like(x))
        np.testing.assert_allclose(mx, x.reshape(7, 7).max(-1), atol=2e-3)

        # >2 parties works with onehot comparison
        for sim in ({}, SIM):
            with self.subTest(provider="TFP" if sim else "TTP"):
                r_ops = _run(
                    _party_ops, mode="default", overrides=sim, world_size=3
                )
                np.testing.assert_allclose(
                    r_ops[0], np.maximum(x, 0), atol=2e-3
                )
                np.testing.assert_array_equal(r_ops[1], (x > 0.5).astype(float))
                np.testing.assert_array_equal(r_ops[2], np.ones_like(x))
                np.testing.assert_allclose(
                    r_ops[3], x.reshape(7, 7).max(-1), atol=2e-3
                )

        # dispatch float normalization range recognizes onehot comparison bits
        self.assertEqual(
            prix.approximations.dispatch._fss_cmp_max_real_bits(), 48 - 1 - 16
        )


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for the 2027 benchmark-validity audit (benchmarks/ work package)."""

import os
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BENCH = os.path.join(ROOT, "benchmarks")
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)


# ------------------------------------------------------------------------------------------
# provenance (findings #4, #5, #6, #9, #16)
# ------------------------------------------------------------------------------------------
def test_provenance_records_effective_prg_and_cfg_hash():
    import provenance as p
    from prix.config import cfg

    old = (cfg.mpc.prng, cfg.mpc.fss_prg)
    try:
        cfg.mpc.prng, cfg.mpc.fss_prg = "splitmix64", "splitmix64"
        e1 = p.variant_env()
        assert e1["prg"]["fss_prg_effective"] == "splitmix64"
        assert e1["prg"]["secure"] is False
        assert e1["simulated_dealer"] is True
        assert e1["git"]["commit"] and e1["cpu"] and e1["timestamp"]
        assert e1["cfg"]["mpc"]["fss_prg"] == "splitmix64"
        cfg.mpc.fss_prg = "chacha"
        e2 = p.variant_env()
        assert e2["cfg_hash"] != e1["cfg_hash"]
        assert e2["cfg_hash_noprg"] == e1["cfg_hash_noprg"]
        assert e2["prg"]["fss_prg_effective"].startswith("chacha_")
    finally:
        cfg.mpc.prng, cfg.mpc.fss_prg = old


def test_assert_consistent_refuses_mixed_code_cfg_and_insecure_prg():
    import provenance as p

    sec = {"prg": {"secure": True, "fss_prg_effective": "aes128"}}
    a = {"git": {"commit": "abc", "diff_sha256": None}, "cfg_hash": "h1", **sec}
    b = {"git": {"commit": "abc", "diff_sha256": None}, "cfg_hash": "h1", **sec}
    p.assert_consistent([("default", a), ("default", b)], "t")
    with pytest.raises(p.ProvenanceError, match="mixed code"):
        p.assert_consistent([("default", a), ("default", {**b, "git": {"commit": "def"}})], "t")
    with pytest.raises(p.ProvenanceError, match="config hashes"):
        p.assert_consistent([("default", a), ("default", {**b, "cfg_hash": "h2"})], "t")
    insecure = {**a, "prg": {"secure": False, "fss_prg_effective": "splitmix64"}}
    with pytest.raises(p.ProvenanceError, match="insecure"):
        p.assert_consistent([("default", insecure)], "t")
    p.assert_consistent([("default", insecure)], "t", allow_insecure_prg=True)
    legacy = {"git_commit": "800d345", "fss_prg": "splitmix64"}
    assert p.env_prg_secure(legacy)[0] is False


def test_check_load_aborts_above_threshold():
    import provenance as p

    with pytest.raises(SystemExit):
        p.check_load(max_load=-1.0)
    assert p.check_load(max_load=-1.0, ignore=True) is not None

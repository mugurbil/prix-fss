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


# ---- fss_modes / real_weights (lead) ----
def test_fss_cli_prg_choices_and_defaults():
    import benchmark_fss_modes as b

    a = b.parse_args(["--fss-prg", "aes128", "--prng", "aes128", "--modes", "default"])
    assert a.fss_prg == "aes128" and a.prng == "aes128" and a.variants == ["default"]
    assert b.parse_args(["--fss-prg", "auto"]).fss_prg == "auto"
    assert b.parse_args([]).repeats >= 10  # accuracy runs need >= 10 MAE samples (finding #2)
    with pytest.raises(SystemExit):
        b.parse_args(["--rank", "0"])  # --rank without --peers
    a = b.parse_args(["--models", "bert_base,bert_base_16,bert_base_full"])
    assert a.models == ["bert_base", "bert_base_16", "bert_base_full"]
    assert b.MODELS["bert_base"][3] == 128 and b.MODELS["bert_base_16"][3] == 16  # finding #3


def test_fss_auto_prg_resolves_to_aes_or_chacha():
    import benchmark_fss_modes as b

    assert b._resolve_fss_prg("auto") in ("aes128", "chacha")
    assert b._resolve_fss_prg("splitmix64") == "splitmix64"


def test_fss_model_input_independent_of_sections():
    import benchmark_fss_modes as b

    # finding #13: the block input depends only on the model, not on --skip-sublayers
    assert b.model_input_seed("bert_base") == b.model_input_seed("bert_base_full")
    assert b.model_input_seed("bert_base") != b.model_input_seed("bert_large")
    assert b.model_input_seed("bert_base") == b.model_input_seed("bert_base")


def _fake_samples(times, maes):
    return {"time_samples": list(times), "rounds_samples": [10] * len(times), "online_bytes_1p_samples": [100] * len(times),
            "key_bytes_1p_samples": [1000] * len(times), "key_bytes_1p_l128_samples": [2000] * len(times),
            "mae_all": list(maes), "max_err_all": [m * 10 for m in maes]}


def test_fss_summary_uses_all_repeats_and_reports_spread():
    import benchmark_fss_modes as b

    st = b.summarize(_fake_samples([1.0, 2.0, 3.0, 4.0, 100.0], [1e-4, 2e-4, 3e-4, 4e-4, 5e-4]))
    assert st["n_samples"] == 5 and st["time_s"] == 3.0
    assert st["time_s_p25"] == 2.0 and st["time_s_p75"] == 4.0 and st["time_s_iqr"] == 2.0
    assert st["mae"] == 3e-4 and st["mae_p10"] < st["mae"] < st["mae_p90"]
    assert st["max_err"] == pytest.approx(5e-3)


def test_fss_totals_named_extrapolated_unless_measured():
    import benchmark_fss_modes as b

    st = b.summarize(_fake_samples([2.0, 2.0, 2.0], [1e-4] * 3))
    ex = b.add_totals(st, 12, None)
    assert "total_time_s" not in ex and ex["total_time_s_extrapolated"] == 24.0 and not ex["measured"]
    assert ex["total_rounds_extrapolated"] == 120
    assert ex["latency_floor_s_extrapolated"]["wan"] == pytest.approx(120 * 0.04)
    assert ex["key_transfer_s_extrapolated"]["lan_1gbps"] == pytest.approx(12 * 2000 * 8 / 1e9)
    me = b.add_totals(st, 12, 12)
    assert me["measured"] and me["total_time_s"] == 2.0 and me["block_time_s"] == pytest.approx(2.0 / 12)
    assert "total_time_s_extrapolated" not in me


def test_fss_merge_sessions_pools_samples():
    import benchmark_fss_modes as b

    def sess(t, m):
        st = b.add_totals(b.summarize(_fake_samples(t, m)), 12, None)
        st["n_layers"] = 12
        return {"default": {"_env": {"cfg_hash": "h"}, "primitives": {}, "sublayers": {}, "models": {"bert_base": st}}}

    out = b.merge_sessions([sess([1.0, 1.0], [1e-4, 1e-4]), sess([3.0, 3.0], [9e-4, 9e-4])])
    st = out["default"]["models"]["bert_base"]
    assert st["n_samples"] == 4 and len(st["mae_all"]) == 4 and st["time_s"] == 2.0
    assert out["default"]["_env"]["sessions"] == 2


def test_fss_variant_registry_and_apply_variant():
    import benchmark_fss_modes as b
    from prix.config import cfg

    keys = b.all_variant_keys()
    assert {"default", "sigma", "sigma_ext", "poly", "crypten"} <= set(keys)
    try:
        b.apply_variant("sigma_ext", fss_prg="chacha", fss_prg_rounds=20, prng="siphash24")
        assert cfg.functions.inv_sqrt.method == "haar_scaled"
        assert cfg.mpc.fss_prg == "chacha" and cfg.mpc.fss_prg_rounds == 20 and cfg.mpc.prng == "siphash24"
    finally:
        cfg.set_mode("default")
        from prix.random import sync_prng_mode

        sync_prng_mode()


def test_real_weights_latency_floor_and_cli():
    import real_weights as rw

    assert rw.latency_floor(100)["wan"] == pytest.approx(4.0)
    assert rw.latency_floor(100)["lan"] == pytest.approx(0.1)


def _resolved(mode, overrides=None):
    import provenance
    from prix.config.config import PrixConfig

    c = PrixConfig()
    c.set_mode(mode)
    for k, v in (overrides or {}).items():
        setattr(c, k, v)
    return provenance.resolved_cfg(c)


def test_attribution_labels_derived_from_live_config():
    import real_weights_attribution as ra

    # finding #19: each sigma/curl/shaft/crypten "range-extended LayerNorm" case changes ONE function
    for mode in ("sigma", "curl", "shaft", "crypten"):
        case = ra.annotate({"_env": {"cfg": _resolved(mode, ra.EXT_LN)}}, _resolved(mode))
        assert case["changed_groups"] == ["functions.inv_sqrt"], (mode, case["changed_groups"])
        assert not case["multi_change"] and "haar_scaled" in case["label_live"]
    # the dropped extra override was a no-op for shaft/crypten (their presets already use it)
    for mode in ("shaft", "crypten"):
        case = ra.annotate({"_env": {"cfg": _resolved(mode, {"encoder.lut_indexing": "crypten"})}}, _resolved(mode))
        assert case["noop"]
    both = ra.annotate({"_env": {"cfg": _resolved("default", {**ra.WIDE_CMP, **ra.WIDE_LN})}}, _resolved("default"))
    assert both["multi_change"]
    # every declared case is a single change against its preset, except the explicit "both" combos
    for (_, variant), tries in {**ra.CASES, **ra.GEMMA_CASES, **ra.SIGMA_GEMMA2_CASES}.items():
        import benchmark_fss_modes as b

        mode, lut, trunc, _ = b.variant_spec(variant)
        base_ov = {**({"encoder.lut_indexing": lut} if lut else {}), **({"encoder.truncation": trunc} if trunc else {}),
                   **b.EXTRA_OVERRIDES.get(variant, {})}
        base = _resolved(mode, base_ov)
        for label, ov in tries.items():
            case = ra.annotate({"_env": {"cfg": _resolved(mode, {**base_ov, **ov})}}, base)
            assert case["multi_change"] == label.startswith("both"), (variant, label, case["changed_groups"])
            assert not case["noop"], (variant, label)


# ---- make_tables provenance guard (lead) ----
def _prg_result(tag, eff, commit="abc", noprg="n1", secure=True):
    env = {"git": {"commit": commit, "diff_sha256": None}, "cfg_hash": f"h-{tag}", "cfg_hash_noprg": noprg,
           "prg": {"fss_prg_effective": eff, "secure": secure}, "cpu": "TestCPU"}
    st = {"block_time_s": 2.0 if tag == "aes128" else 3.0, "time_s_iqr": 0.1, "measured": False, "total_time_s_extrapolated": 24.0}
    return {v: {"_env": env, "models": {"bert_base": dict(st)}} for v in ("default", "sigma", "wave_det")}


def _run_make_tables(tmp_path, results, *extra):
    import json
    import subprocess

    rd, td = tmp_path / "res", tmp_path / "tab"
    rd.mkdir()
    td.mkdir()
    for name, d in results.items():
        (rd / name).write_text(json.dumps(d))
    p = subprocess.run([sys.executable, os.path.join(BENCH, "make_tables.py"), "--results-dir", str(rd), "--tables-dir", str(td),
                        "--no-docs", *extra], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
    return p, td


def test_make_tables_prg_table_has_aes_column_and_checks_effective_tag(tmp_path):
    ok = {"fss_prg_aes128_testcpu.json": _prg_result("aes128", "aes128"),
          "fss_prg_chacha12_testcpu.json": _prg_result("chacha12", "chacha_12"),
          "fss_prg_splitmix64_testcpu.json": _prg_result("splitmix64", "splitmix64", secure=False)}
    p, td = _run_make_tables(tmp_path, ok)
    assert p.returncode == 0, p.stderr
    tex = (td / "prg.tex").read_text()
    assert "AES-128" in tex and "ChaCha12" in tex and "1.50$\\times$" in tex and "[0.10]" in tex
    # a column whose effective PRG differs from its label (e.g. AES silently fell back to ChaCha) is refused
    bad = dict(ok)
    bad["fss_prg_aes128_testcpu.json"] = _prg_result("aes128", "chacha_12")
    (tmp_path / "b").mkdir()
    p, _ = _run_make_tables(tmp_path / "b", bad)
    assert p.returncode == 2 and "effective FSS PRG" in p.stderr
    # mixed code versions are refused
    mixed = dict(ok)
    mixed["fss_prg_chacha12_testcpu.json"] = _prg_result("chacha12", "chacha_12", commit="def")
    (tmp_path / "c").mkdir()
    p, _ = _run_make_tables(tmp_path / "c", mixed)
    assert p.returncode == 2 and "mixed code" in p.stderr


def test_make_tables_refuses_insecure_or_legacy_fss_results(tmp_path):
    legacy = {"default": {"models": {}, "primitives": {}, "sublayers": {}}, "_env": {"git_commit": "800d345", "fss_prg": "splitmix64"}}
    p, td = _run_make_tables(tmp_path, {"fss_modes_cpu.json": legacy})
    assert p.returncode == 2 and "insecure" in p.stderr and not (td / "fss_keysize.tex").exists()

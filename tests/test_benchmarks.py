#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for benchmark validity: provenance, drivers, and tables."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
BENCH = os.path.join(ROOT, "benchmarks")
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)


# ------------------------------------------------------------------------------
# provenance
# ------------------------------------------------------------------------------
def test_provenance_records_effective_prg_and_cfg_hash():
    import provenance as p

    from prix.config import cfg

    old = (
        cfg.mpc.prng,
        cfg.mpc.fss_prg,
        cfg.mpc.dealer,
        cfg.mpc.get("simulated_dealer", False),
    )
    try:
        cfg.mpc.dealer, cfg.mpc.simulated_dealer = (
            "simulated",
            True,
        )  # what use_simulated_dealer() sets
        cfg.mpc.prng, cfg.mpc.fss_prg = "insecure-test-prg", "insecure-test-prg"
        e1 = p.variant_env()
        assert e1["prg"]["fss_prg_effective"] == "insecure-test-prg"
        assert e1["prg"]["secure"] is False
        assert e1["simulated_dealer"] is True
        assert e1["git"]["commit"] and e1["cpu"] and e1["timestamp"]
        assert e1["cfg"]["mpc"]["fss_prg"] == "insecure-test-prg"
        cfg.mpc.fss_prg = "chacha"
        e2 = p.variant_env()
        assert e2["cfg_hash"] != e1["cfg_hash"]
        assert e2["cfg_hash_noprg"] == e1["cfg_hash_noprg"]
        assert e2["prg"]["fss_prg_effective"].startswith("chacha")
        assert "security_profile" in e2 and "runtime_env" in e2
        cfg.mpc.dealer, cfg.mpc.simulated_dealer = "online", False
        assert p.variant_env()["simulated_dealer"] is False
    finally:
        (
            cfg.mpc.prng,
            cfg.mpc.fss_prg,
            cfg.mpc.dealer,
            cfg.mpc.simulated_dealer,
        ) = old


def test_assert_consistent_refuses_mixed_code_cfg_and_insecure_prg():
    import provenance as p

    sec = {"prg": {"secure": True, "fss_prg_effective": "aes128"}}
    a = {"git": {"commit": "abc", "diff_sha256": None}, "cfg_hash": "h1", **sec}
    b = {"git": {"commit": "abc", "diff_sha256": None}, "cfg_hash": "h1", **sec}
    p.assert_consistent([("default", a), ("default", b)], "t")
    with pytest.raises(p.ProvenanceError, match="mixed code"):
        p.assert_consistent(
            [("default", a), ("default", {**b, "git": {"commit": "def"}})], "t"
        )
    with pytest.raises(p.ProvenanceError, match="config hashes"):
        p.assert_consistent(
            [("default", a), ("default", {**b, "cfg_hash": "h2"})], "t"
        )
    insecure = {
        **a,
        "prg": {"secure": False, "fss_prg_effective": "insecure-test-prg"},
    }
    with pytest.raises(p.ProvenanceError, match="insecure"):
        p.assert_consistent([("default", insecure)], "t")
    assert p.env_prg_secure({}) == (False, "unrecorded")


def test_assert_consistent_allows_verified_non_code_diffs():
    import provenance as p

    sec = {"prg": {"secure": True, "fss_prg_effective": "aes128"}}
    c_base = "604e7f96c2cf23d3f2551b582bb1b8200fe01693"
    c_paper = "d8d5999a636c20d3bc3d25af2c985cb993a620c6"
    c_other_code = "d2f61a8a702d8fbd494590bf0d3d644916bd1f5f"

    e_clean = {
        "git": {"commit": c_base, "diff_sha256": None},
        "cfg_hash": "h1",
        **sec,
    }
    e_paper_commit = {
        "git": {"commit": c_paper, "diff_sha256": None},
        "cfg_hash": "h1",
        **sec,
    }
    e_paper_diff = {
        "git": {"commit": c_base, "diff_sha256": "7c9ef92704644631"},
        "cfg_hash": "h1",
        **sec,
    }

    p.assert_consistent([("spline", e_clean), ("step", e_paper_commit)], "t")
    p.assert_consistent([("spline", e_clean), ("step", e_paper_diff)], "t")

    e_bad_diff = {
        "git": {"commit": c_base, "diff_sha256": "0000000000000000"},
        "cfg_hash": "h1",
        **sec,
    }
    with pytest.raises(p.ProvenanceError, match="mixed code"):
        p.assert_consistent([("spline", e_clean), ("step", e_bad_diff)], "t")

    e_other_code = {
        "git": {"commit": c_other_code, "diff_sha256": None},
        "cfg_hash": "h1",
        **sec,
    }
    with pytest.raises(p.ProvenanceError, match="mixed code"):
        p.assert_consistent([("spline", e_clean), ("step", e_other_code)], "t")


def test_check_load_aborts_above_threshold():
    import provenance as p

    with pytest.raises(SystemExit):
        p.check_load(max_load=-1.0)
    assert p.check_load(max_load=-1.0, ignore=True) is not None


def test_check_load_waits_for_lingering_load(monkeypatch):
    import provenance as p

    loads = iter([5.0, 4.0, 1.0])
    monkeypatch.setattr(p.os, "getloadavg", lambda: (next(loads), 0.0, 0.0))
    slept = []
    monkeypatch.setattr(p.time, "sleep", slept.append)
    assert p.check_load(max_load=2.0, wait_s=3600) == 1.0
    assert slept == [15, 15]
    monkeypatch.setattr(p.os, "getloadavg", lambda: (5.0, 0.0, 0.0))
    with pytest.raises(SystemExit):
        p.check_load(max_load=2.0, wait_s=0)


# ---- fss_modes / real_weights (lead) ----
def test_fss_cli_prg_choices_and_defaults():
    import benchmark_fss_modes as b

    a = b.parse_args(
        ["--fss-prg", "aes128", "--prng", "aes128", "--modes", "spline"]
    )
    assert (
        a.fss_prg == "aes128"
        and a.prng == "aes128"
        and a.variants == ["spline"]
    )
    assert b.parse_args(["--fss-prg", "auto"]).fss_prg == "auto"
    assert (
        b.parse_args([]).repeats >= 10
    )  # accuracy runs need >= 10 MAE samples
    with pytest.raises(SystemExit):
        b.parse_args(["--rank", "0"])  # --rank without --peers
    a = b.parse_args(["--models", "bert_base,bert_base_16,bert_base_full"])
    assert a.models == ["bert_base", "bert_base_16", "bert_base_full"]
    assert b.MODELS["bert_base"][3] == 128 and b.MODELS["bert_base_16"][3] == 16


def test_fss_auto_prg_resolves_to_aes_or_chacha():
    import benchmark_fss_modes as b

    assert b._resolve_fss_prg("auto") in ("aes128", "chacha")
    assert b._resolve_fss_prg("chacha") == "chacha"


def test_fss_model_input_independent_of_sections():
    import benchmark_fss_modes as b

    # block input depends only on model, not --skip-sublayers
    assert b.model_input_seed("bert_base") == b.model_input_seed(
        "bert_base_full"
    )
    assert b.model_input_seed("bert_base") != b.model_input_seed("bert_large")
    assert b.model_input_seed("bert_base") == b.model_input_seed("bert_base")


def _fake_samples(times, maes):
    return {
        "time_samples": list(times),
        "rounds_samples": [10] * len(times),
        "online_bytes_1p_samples": [100] * len(times),
        "key_bytes_1p_samples": [1000] * len(times),
        "key_bytes_1p_l128_samples": [2000] * len(times),
        "mae_all": list(maes),
        "max_err_all": [m * 10 for m in maes],
    }


def test_fss_summary_uses_all_repeats_and_reports_spread():
    import benchmark_fss_modes as b

    st = b.summarize(
        _fake_samples(
            [1.0, 2.0, 3.0, 4.0, 100.0], [1e-4, 2e-4, 3e-4, 4e-4, 5e-4]
        )
    )
    assert st["n_samples"] == 5 and st["time_s"] == 3.0
    assert (
        st["time_s_p25"] == 2.0
        and st["time_s_p75"] == 4.0
        and st["time_s_iqr"] == 2.0
    )
    assert st["mae"] == 3e-4 and st["mae_p10"] < st["mae"] < st["mae_p90"]
    assert st["max_err"] == pytest.approx(5e-3)


def test_fss_totals_named_extrapolated_unless_measured():
    import benchmark_fss_modes as b

    st = b.summarize(_fake_samples([2.0, 2.0, 2.0], [1e-4] * 3))
    ex = b.add_totals(st, 12, None)
    assert (
        "total_time_s" not in ex
        and ex["total_time_s_extrapolated"] == 24.0
        and not ex["measured"]
    )
    assert ex["total_rounds_extrapolated"] == 120
    assert ex["latency_floor_s_extrapolated"]["wan"] == pytest.approx(
        120 * 0.04
    )
    assert ex["key_transfer_s_extrapolated"]["lan_1gbps"] == pytest.approx(
        12 * 2000 * 8 / 1e9
    )
    me = b.add_totals(st, 12, 12)
    assert (
        me["measured"]
        and me["total_time_s"] == 2.0
        and me["block_time_s"] == pytest.approx(2.0 / 12)
    )
    assert "total_time_s_extrapolated" not in me


def test_fss_merge_sessions_pools_samples():
    import benchmark_fss_modes as b

    def sess(t, m):
        st = b.add_totals(b.summarize(_fake_samples(t, m)), 12, None)
        st["n_layers"] = 12
        return {
            "default": {
                "_env": {"cfg_hash": "h"},
                "primitives": {},
                "sublayers": {},
                "models": {"bert_base": st},
            }
        }

    out = b.merge_sessions(
        [sess([1.0, 1.0], [1e-4, 1e-4]), sess([3.0, 3.0], [9e-4, 9e-4])]
    )
    st = out["default"]["models"]["bert_base"]
    assert (
        st["n_samples"] == 4 and len(st["mae_all"]) == 4 and st["time_s"] == 2.0
    )
    assert st["session_time_s"] == [1.0, 3.0]
    assert out["default"]["_env"]["sessions"] == 2


def test_fss_session_variant_order_rotates_evenly():
    import benchmark_fss_modes as b

    vs = [f"v{i}" for i in range(9)]
    assert b.session_variant_order(vs, 0, 1) == vs
    orders = [b.session_variant_order(vs, s, 3) for s in range(3)]
    assert orders[0] == vs
    assert orders[1] == vs[3:] + vs[:3]
    assert orders[2] == vs[6:] + vs[:6]
    for v in vs:
        pos = sorted(o.index(v) for o in orders)
        assert pos[1] - pos[0] == 3 and pos[2] - pos[1] == 3


def test_fss_merge_sessions_records_env_and_warns_on_spread(capsys):
    import benchmark_fss_modes as b

    def make_var(t, la, ts):
        st = b.add_totals(
            b.summarize(_fake_samples(t, [1e-4] * len(t))), 12, 12
        )
        st["n_layers"] = 12
        return {
            "_env": {"cfg_hash": "h", "loadavg": la, "timestamp": ts},
            "primitives": {},
            "sublayers": {},
            "models": {"bert_base_full": st},
        }

    s0 = {
        "a": make_var([1.0, 1.0], [1.0, 1.0, 1.0], "2026-01-01T00:00:00+00:00"),
        "b": make_var([2.0, 2.0], [1.2, 1.1, 1.0], "2026-01-01T00:01:00+00:00"),
        "_env": {
            "loadavg_start": 0.5,
            "loadavg": [2.0, 1.5, 1.2],
            "timestamp": "2026-01-01T00:02:00+00:00",
            "variants": ["a", "b"],
        },
    }
    s1 = {
        "b": make_var([3.0, 3.0], [9.0, 7.0, 5.0], "2026-01-01T00:05:00+00:00"),
        "a": make_var([1.0, 1.0], [1.1, 1.1, 1.0], "2026-01-01T00:06:00+00:00"),
        "_env": {
            "loadavg_start": 0.8,
            "loadavg": [3.0, 2.5, 2.0],
            "timestamp": "2026-01-01T00:07:00+00:00",
            "variants": ["b", "a"],
        },
    }
    out = b.merge_sessions([s0, s1])
    assert [k for k in out if not k.startswith("_")] == ["a", "b"]
    assert out["_env"]["sessions"] == 2
    assert out["_env"]["session_loadavg_starts"] == [0.5, 0.8]
    assert out["_env"]["session_variant_orders"] == [["a", "b"], ["b", "a"]]
    assert out["b"]["_env"]["session_loadavgs"] == [
        [1.2, 1.1, 1.0],
        [9.0, 7.0, 5.0],
    ]
    assert out["b"]["_env"]["session_timestamps"] == [
        "2026-01-01T00:01:00+00:00",
        "2026-01-01T00:05:00+00:00",
    ]
    assert out["b"]["models"]["bert_base_full"]["session_time_s"] == [2.0, 3.0]
    captured = capsys.readouterr().out
    assert "WARNING: b/bert_base_full" in captured
    assert "WARNING: a/" not in captured


def test_fss_main_checks_load_and_rotates_each_session(monkeypatch, tmp_path):
    import json

    import benchmark_fss_modes as b

    load_calls = []
    run_orders = []

    def fake_check_load(max_load, ignore, what="", wait_s=None):
        load_calls.append((what, wait_s))
        return 0.5 + 0.1 * len(load_calls)

    def fake_run(fn, args, **kwargs):
        run_orders.append(list(args.variants))
        res = {}
        for k in args.variants:
            st = b.add_totals(
                b.summarize(_fake_samples([1.0, 1.0], [1e-4, 1e-4])), 12, None
            )
            st["n_layers"] = 12
            res[k] = {
                "_env": {
                    "cfg_hash": f"h-{k}",
                    "loadavg": [1.0, 1.0, 1.0],
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                "primitives": {},
                "sublayers": {},
                "models": {"bert_base": st},
            }
        res["_env"] = {
            "loadavg_start": args.loadavg_start,
            "timestamp": "2026-01-01T00:00:00+00:00",
            "variants": list(args.variants),
        }
        return res

    monkeypatch.setattr(b.provenance, "check_load", fake_check_load)
    monkeypatch.setattr(b.provenance, "use_simulated_dealer", lambda: {})
    monkeypatch.setattr(b.prix, "run", fake_run)
    monkeypatch.delenv("PRIX_LOAD_WAIT_S", raising=False)

    out_path = tmp_path / "out.json"
    b.main(
        [
            "--modes",
            "spline,sigma,shaft",
            "--models",
            "bert_base",
            "--skip-primitives",
            "--skip-sublayers",
            "--repeats",
            "2",
            "--sessions",
            "3",
            "--out",
            str(out_path),
        ]
    )
    assert len(load_calls) == 3
    assert load_calls[0][1] == 0.0
    assert load_calls[1][1] >= 180.0 and load_calls[2][1] >= 180.0
    assert run_orders == [
        ["spline", "sigma", "shaft"],
        ["sigma", "shaft", "spline"],
        ["shaft", "spline", "sigma"],
    ]
    saved = json.loads(out_path.read_text())
    assert saved["_env"]["sessions"] == 3
    assert saved["_env"]["session_variant_orders"] == run_orders
    assert saved["_env"]["session_loadavg_starts"] == [0.6, 0.7, 0.8]


def test_fss_variant_registry_and_apply_variant():
    import benchmark_fss_modes as b

    from prix.config import cfg

    keys = b.all_variant_keys()
    assert {
        "spline",
        "sigma",
        "table_lutonly",
        "poly",
        "wave",
        "crypten",
        "curl_gmw",
        "curl_3r",
    } <= set(keys)
    try:
        b.apply_variant(
            "table_haar",
            fss_prg="chacha",
            fss_prg_rounds=20,
            prng="siphash24",
        )
        assert cfg.functions.inv_sqrt.method == "haar_scaled"
        assert (
            cfg.mpc.fss_prg == "chacha"
            and cfg.mpc.fss_prg_rounds == 20
            and cfg.mpc.prng == "siphash24"
        )
    finally:
        cfg.set_mode("spline")
        from prix.runtime.jit import sync_prng_mode

        sync_prng_mode()


def test_real_weights_latency_floor_and_cli():
    import real_weights as rw

    assert rw.latency_floor(100)["wan"] == pytest.approx(4.0)
    assert rw.latency_floor(100)["lan"] == pytest.approx(
        0.02
    )  # LAN = 0.1 ms one-way (0.2 ms RTT)


def test_real_weights_sessions_rotate_and_pool(tmp_path, monkeypatch):
    import json

    import benchmark_fss_modes as bfm
    import provenance
    import real_weights as rw

    import prix

    y = np.full((1, 4, 4), 2.0, dtype=np.float64)
    x = np.ones((1, 4, 4), dtype=np.float64)
    monkeypatch.setattr(
        rw,
        "_load",
        lambda name, layer, seq: ({}, x, y, {"layer": layer}, x, None),
    )
    monkeypatch.setattr(provenance, "use_simulated_dealer", lambda: None)
    load_calls = []

    def _fake_load(max_load, ignore_load=False, what="", wait_s=0.0):
        load_calls.append((what, wait_s))
        return 0.25 + 0.1 * len(load_calls)

    monkeypatch.setattr(provenance, "check_load", _fake_load)
    monkeypatch.setattr(bfm, "_session_load_wait_s", lambda s: 0.0)
    seen = []

    def _fake_run(fn, args, **kw):
        variant = args[1]
        seen.append(variant)
        idx = seen.count(variant)
        base = {"grotto": 4.0, "wave": 5.0, "sigma": 6.0}[variant]
        samples = [base + 0.1 * idx, base + 0.2 * idx]
        maes = [1e-3 * idx, 2e-3 * idx]
        st = bfm.summarize(
            {
                "time_samples": samples,
                "key_bytes_1p_samples": [1024.0, 1024.0],
                "key_bytes_1p_l128_samples": [1024.0, 1024.0],
                "mae_all": maes,
                "max_err_all": [m * 2 for m in maes],
                "rounds": 84,
                "online_bytes_1p": 512.0,
            }
        )
        return {
            **st,
            "nmae": float(st["mae"] / 2.0),
            "mae_rest": float(st["mae"]),
            "max_err_rest": float(st["max_err"]),
            "mae_last": float(maes[-1]),
            "latency_floor_s": rw.latency_floor(84),
            "_env": {
                "cfg_hash": f"h-{variant}",
                "loadavg": [0.5, 0.4, 0.3],
                "timestamp": f"2026-12-06T00:0{idx}:00+00:00",
            },
        }

    monkeypatch.setattr(prix, "run", _fake_run)
    out = tmp_path / "rw_sessions.json"
    rw.main(
        [
            "--models",
            "qwen3_06b",
            "--layers",
            "6",
            "--seq",
            "16",
            "--variants",
            "grotto,wave,sigma",
            "--repeats",
            "2",
            "--sessions",
            "3",
            "--out",
            str(out),
        ]
    )
    doc = json.loads(out.read_text())
    # Variant order cyclically shifts across the 3 sessions.
    assert seen == [
        "grotto",
        "wave",
        "sigma",
        "wave",
        "sigma",
        "grotto",
        "sigma",
        "grotto",
        "wave",
    ]
    assert len(load_calls) == 3
    assert doc["_env"]["sessions"] == 3
    assert doc["_env"]["repeats"] == 2
    g = doc["qwen3_06b"]["6"]["variants"]["grotto"]
    assert g["n_samples"] == 6
    assert g["time_samples"] == [4.1, 4.2, 4.2, 4.4, 4.3, 4.6]
    assert g["time_s"] == pytest.approx(np.median(g["time_samples"]))
    assert g["session_time_s"] == pytest.approx([4.15, 4.3, 4.45])
    assert g["nmae"] == pytest.approx(g["mae"] / 2.0)
    assert g["_env"]["sessions"] == 3
    assert len(g["_env"]["session_cfg_hashes"]) == 3
    assert len(g["_env"]["session_loadavg_starts"]) == 3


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

    # each "range-extended LayerNorm" case changes ONE function
    for mode in ("sigma", "curl", "shaft", "crypten"):
        case = ra.annotate(
            {"_env": {"cfg": _resolved(mode, ra.EXT_LN)}}, _resolved(mode)
        )
        assert case["changed_groups"] == ["functions.inv_sqrt"], (
            mode,
            case["changed_groups"],
        )
        assert not case["multi_change"] and "haar_scaled" in case["label_live"]
    # the dropped extra override was a no-op for shaft/crypten
    for mode in ("shaft", "crypten"):
        case = ra.annotate(
            {
                "_env": {
                    "cfg": _resolved(mode, {"encoder.lut_indexing": "exact"})
                }
            },
            _resolved(mode),
        )
        assert case["noop"]
    scaled = {"functions.inv_sqrt.method": "spline_lut_scaled"}
    both = ra.annotate(
        {
            "_env": {
                "cfg": _resolved(
                    "spline", {**scaled, **ra.WIDE_CMP, **ra.WIDE_LN}
                )
            }
        },
        _resolved("spline", scaled),
    )
    assert both["multi_change"]
    # every declared case is a single change against its preset, except combos
    for (_, variant), tries in {
        **ra.CASES,
        **ra.GEMMA_CASES,
    }.items():
        import benchmark_fss_modes as b

        mode, lut, trunc, _ = b.variant_spec(variant)
        base_ov = {
            **({"encoder.lut_indexing": lut} if lut else {}),
            **({"encoder.truncation": trunc} if trunc else {}),
            **b.EXTRA_OVERRIDES.get(variant, {}),
        }
        base = _resolved(mode, base_ov)
        for label, ov in tries.items():
            case = ra.annotate(
                {"_env": {"cfg": _resolved(mode, {**base_ov, **ov})}}, base
            )
            assert case["multi_change"] == label.startswith("both"), (
                variant,
                label,
                case["changed_groups"],
            )
            assert not case["noop"], (variant, label)


# ---- make_tables provenance guard (lead) ----
def _prg_result(tag, eff, commit="abc", noprg="n1", secure=True):
    env = {
        "git": {"commit": commit, "diff_sha256": None},
        "cfg_hash": f"h-{tag}",
        "cfg_hash_noprg": noprg,
        "prg": {"fss_prg_effective": eff, "secure": secure},
        "cpu": "TestCPU",
    }
    st = {
        "block_time_s": 2.0 if tag == "aes128" else 3.0,
        "time_s_iqr": 0.1,
        "measured": False,
        "total_time_s_extrapolated": 24.0,
    }
    return {
        v: {"_env": env, "models": {"bert_base": dict(st)}}
        for v in ("default", "sigma", "wave")
    }


def _run_make_tables(tmp_path, results, *extra):
    import json
    import subprocess

    rd, td = tmp_path / "res", tmp_path / "tab"
    rd.mkdir()
    td.mkdir()
    for name, d in results.items():
        (rd / name).write_text(json.dumps(d))
    p = subprocess.run(
        [
            sys.executable,
            os.path.join(BENCH, "make_tables.py"),
            "--results-dir",
            str(rd),
            "--tables-dir",
            str(td),
            "--no-docs",
            *extra,
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    return p, td


def test_make_tables_prg_table_has_aes_column_and_checks_effective_tag(
    tmp_path,
):
    ok = {
        "fss_prg_aes128_testcpu.json": _prg_result("aes128", "aes128"),
        "fss_prg_chacha12_testcpu.json": _prg_result("chacha12", "chacha_12"),
    }
    p, td = _run_make_tables(tmp_path, ok)
    assert p.returncode == 0, p.stderr
    tex = (td / "prg.tex").read_text()
    assert (
        "AES-128" in tex
        and "ChaCha12" in tex
        and "1.50$\\times$" in tex
        and "[0.10]" in tex
    )
    # a column whose effective PRG differs from its label is refused
    bad = dict(ok)
    bad["fss_prg_aes128_testcpu.json"] = _prg_result("aes128", "chacha_12")
    (tmp_path / "b").mkdir()
    p, _ = _run_make_tables(tmp_path / "b", bad)
    assert p.returncode == 2 and "effective FSS PRG" in p.stderr
    # mixed code versions are refused
    mixed = dict(ok)
    mixed["fss_prg_chacha12_testcpu.json"] = _prg_result(
        "chacha12", "chacha_12", commit="def"
    )
    (tmp_path / "c").mkdir()
    p, _ = _run_make_tables(tmp_path / "c", mixed)
    assert p.returncode == 2 and "mixed code" in p.stderr


def test_make_tables_check_reports_differences_without_writing(tmp_path):
    results = {
        "fss_prg_aes128_testcpu.json": _prg_result("aes128", "aes128"),
        "fss_prg_chacha12_testcpu.json": _prg_result("chacha12", "chacha_12"),
    }
    p, td = _run_make_tables(tmp_path, results)
    assert p.returncode == 0, p.stderr

    def check():
        return subprocess.run(
            [
                sys.executable,
                os.path.join(BENCH, "make_tables.py"),
                "--results-dir",
                str(tmp_path / "res"),
                "--tables-dir",
                str(td),
                "--no-docs",
                "--check",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": ROOT},
        )

    import subprocess

    p = check()
    assert p.returncode == 0, p.stdout + p.stderr
    # a stale table is reported and left alone; a missing one is not created
    (td / "prg.tex").write_text("stale\n")
    (td / "numbers.tex").unlink()
    p = check()
    assert (
        p.returncode == 1
        and "prg.tex" in p.stdout
        and "numbers.tex" in p.stdout
    )
    assert (td / "prg.tex").read_text() == "stale\n" and not (
        td / "numbers.tex"
    ).exists()


def test_make_tables_check_leaves_docs_alone(tmp_path):
    # --check over empty results reports the missing numbers.tex and writes
    # neither it nor docs/provenance.md
    import subprocess

    rd = tmp_path / "res"
    rd.mkdir()
    path = os.path.join(ROOT, "docs", "provenance.md")
    with open(path) as f:
        before = f.read()
    p = subprocess.run(
        [
            sys.executable,
            os.path.join(BENCH, "make_tables.py"),
            "--results-dir",
            str(rd),
            "--tables-dir",
            str(tmp_path / "tab"),
            "--check",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": ROOT},
    )
    assert p.returncode == 1 and "numbers.tex" in p.stdout, p.stdout + p.stderr
    assert not (tmp_path / "tab" / "numbers.tex").exists()
    with open(path) as f:
        assert f.read() == before
    assert not (tmp_path / "tab").exists()


@pytest.mark.parametrize(
    "script", ["run_studies.sh", "run_network.sh", "run_glue_full.sh"]
)
def test_study_scripts_have_no_machine_specific_paths(script):
    with open(os.path.join(BENCH, script)) as f:
        assert "/usr/local/google/" not in f.read()


@pytest.mark.parametrize(
    "paper", ["prix.tex", "system.tex", "spline.tex", "comparison.tex"]
)
def test_paper_result_macros_are_letters_only(paper):
    """make_tables.macro drops non-letters: such a \\res name never resolves."""
    import re

    with open(os.path.join(ROOT, "paper", paper)) as f:
        names = set(re.findall(r"\\res\{([^}]*)\}", f.read()))
    bad = sorted(n for n in names if not re.fullmatch(r"[A-Za-z]+", n))
    assert not bad, f"{paper}: \\res names with non-letters: {bad}"


def test_make_tables_refuses_results_without_provenance(tmp_path):
    bare = {
        "default": {"models": {}, "primitives": {}, "sublayers": {}},
        "_env": {"fss_prg": "chacha"},
    }
    p, td = _run_make_tables(tmp_path, {"fss_modes_cpu.json": bare})
    assert (
        p.returncode == 2
        and "insecure" in p.stderr
        and not (td / "fss_keysize.tex").exists()
    )


# ---- training ----
# training: derived labels, matched init + batch order, MNIST
def test_training_model_label_matches_model_dims():
    import benchmark_training as bt
    import jax
    import jax.numpy as jnp

    assert bt.model_label("logreg", "mnist") == "784→10"
    assert bt.model_label("mlp", "mnist") == "784→128→128→10"
    assert bt.model_label("lenet", "mnist") == "LeNet 1×28×28→10"
    for m in bt.MODELS:
        lin = [mod for _, kind, mod in bt._layers(m) if kind == "Linear"]
        lab = bt.model_label(m, "synthetic")
        assert lab.endswith(f"→{lin[-1].out_features}")
        if m != "lenet":
            assert lab == "→".join(
                str(d)
                for d in [lin[0].in_features] + [x.out_features for x in lin]
            )
        params = bt.init_params(m, 0)
        x = jax.ShapeDtypeStruct((2,) + bt.input_shape(m), jnp.float32)
        out = jax.eval_shape(
            lambda xx, mm=m, pp=params: bt.plain_apply(mm, pp, xx), x
        )
        assert out.shape == (2, lin[-1].out_features)


def test_training_batch_order_identical_across_systems():
    import argparse

    import benchmark_training as bt
    import numpy as np

    a, b = (
        bt.batch_order(200, 64, 2, seed=3),
        bt.batch_order(200, 64, 2, seed=3),
    )
    assert bt.order_sha(a) == bt.order_sha(b) and bt.order_sha(
        a
    ) != bt.order_sha(bt.batch_order(200, 64, 2, seed=4))
    assert [len(e) for e in a] == [3, 3] and all(
        len(x) == 64 for e in a for x in e
    )  # full batches only
    assert not np.array_equal(
        a[0][0], a[1][0]
    )  # a fresh permutation every epoch
    assert len(set(np.concatenate(a[0]).tolist())) == 192
    # the shared loop feeds every system the same batches and records the hash
    ds = {
        "train": (
            np.arange(200, dtype=np.float32)[:, None],
            np.zeros((200, 10), np.float32),
            None,
        )
    }
    args = argparse.Namespace(batch_size=64, epochs=2, seed=3, eval_every=2)
    seen, res = {}, {}
    for system in ("prix", "plaintext", "crypten"):
        seen[system] = []
        res[system] = bt._train_loop(
            ds,
            args,
            step_fn=lambda x, y, s=system: seen[s].append(x[:, 0].tolist()),
            eval_fn=lambda: 0.5,
            loss_reset=lambda: None,
            loss_read=lambda: 1.0,
            log=lambda s: None,
        )
    assert seen["prix"] == seen["plaintext"] == seen["crypten"]
    assert len({r["order_sha"] for r in res.values()}) == 1
    assert [p["step"] for p in res["prix"]["curve"]] == [
        0,
        2,
        3,
        4,
        6,
    ]  # eval-every 2 + epoch ends
    assert bt.eval_points(3, 2, 0) == [3, 6]


def test_training_init_identical_prix_plaintext_torch():
    import jax
    import numpy as np

    torch = pytest.importorskip("torch")

    import benchmark_training as bt

    import prix.nn.base as pm

    for m in bt.MODELS:
        p0 = bt.init_params(m, 0)
        old = pm._PARAM_KEY
        pm._PARAM_KEY = jax.random.PRNGKey(
            123
        )  # the global init-key state must not matter
        try:
            p1 = bt.init_params(m, 0)
        finally:
            pm._PARAM_KEY = old
        assert bt.params_sha(p0) == bt.params_sha(p1)
        assert bt.params_sha(bt.init_params(m, 1)) != bt.params_sha(p0)
        prix_m = bt._load_into_prix(bt._prix_model(m), p0)
        assert bt.params_sha(
            {k: np.asarray(v) for k, v in prix_m.named_parameters()}
        ) == bt.params_sha(p0)
        tm = bt.torch_model(m, p0)
        assert bt.params_sha(
            {k: v.detach().numpy() for k, v in tm.state_dict().items()}
        ) == bt.params_sha(p0)
        x = (
            np.random.default_rng(0)
            .normal(size=(3,) + bt.input_shape(m))
            .astype(np.float32)
        )
        with torch.no_grad():
            zt = tm(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(
            np.asarray(bt.plain_apply(m, p0, x)), zt, rtol=1e-4, atol=1e-4
        )


def test_training_mnist_loader_shape_and_normalization(tmp_path):
    import gzip

    import benchmark_training as bt
    import numpy as np

    imgs = np.random.default_rng(0).integers(
        0, 256, size=(5, 28, 28), dtype=np.uint8
    )
    raw = (
        b"\x00\x00\x08\x03"
        + b"".join(int(d).to_bytes(4, "big") for d in imgs.shape)
        + imgs.tobytes()
    )
    np.testing.assert_array_equal(bt.parse_idx(gzip.compress(raw)), imgs)
    lab = np.array([0, 1, 2, 9, 4], np.uint8)
    np.savez(
        tmp_path / "mnist.npz",
        source=np.array("test"),
        train_x=imgs,
        train_y=lab,
        test_x=imgs[:2],
        test_y=lab[:2],
    )
    x, y, labels = bt.load_mnist(
        "train", cache_dir=str(tmp_path), download=False
    )
    assert x.shape == (5, 784) and x.dtype == np.float32 and y.shape == (5, 10)
    np.testing.assert_allclose(
        x,
        ((imgs.reshape(5, -1) / 255.0) - 0.1307) / 0.3081,
        rtol=1e-5,
        atol=1e-5,
    )
    assert (
        (y.argmax(1) == lab).all()
        and (y.sum(1) == 1).all()
        and (labels == lab).all()
    )
    assert bt.load_mnist(
        "test", cache_dir=str(tmp_path), download=False, flat=False
    )[0].shape == (2, 1, 28, 28)
    with pytest.raises(FileNotFoundError):
        bt.load_mnist("train", cache_dir=str(tmp_path / "none"), download=False)
    if not os.path.exists(bt.mnist_cache_path()):
        pytest.skip("MNIST not cached (tests do not download)")
    xtr, ytr, _ = bt.load_mnist("train", download=False)
    xte, _, lte = bt.load_mnist("test", download=False)
    assert (
        xtr.shape == (60000, 784)
        and ytr.shape == (60000, 10)
        and xte.shape == (10000, 784)
    )
    assert abs(float(xtr.mean())) < 0.01 and abs(float(xtr.std()) - 1.0) < 0.01
    assert sorted(set(lte.tolist())) == list(range(10))


def _train_env(commit="abc"):
    return {
        "git": {"commit": commit, "diff_sha256": None},
        "cfg_hash": "h1",
        "prg": {"secure": True, "fss_prg_effective": "aes128"},
    }


def test_training_table_header_order_and_values():
    import provenance
    import tables_training as tt

    curve = [
        {"step": 0, "epoch": 0.0, "train_loss": None, "test_acc": 0.1},
        {"step": 10, "epoch": 1.0, "train_loss": 0.5, "test_acc": 0.9},
    ]
    d = {
        "prix": {
            "mlp": {
                "label": "784→128→128→10",
                "test_acc": 0.9,
                "time_s": 0.25,
                "curve": curve,
                "_env": _train_env(),
            }
        },
        "plaintext": {"mlp": {"test_acc": 0.8, "curve": curve}},
        "crypten": {"mlp": {"test_acc": 0.7, "time_s": 1.0, "curve": curve}},
    }
    lines = tt.render(d).splitlines()
    hdr = [h.strip() for h in lines[0].rstrip(" \\").split("&")]
    assert hdr[:4] == [
        "Model",
        "PriX acc (\\%)",
        "Plaintext acc (\\%)",
        "CrypTen acc (\\%)",
    ]
    assert hdr[4:] == [
        "PriX s/step",
        "CrypTen s/step",
        "Speedup (CrypTen / PriX)",
    ]
    row = [c.strip() for c in lines[2].rstrip(" \\").split("&")]
    assert row == [
        "MLP (784$\\to$128$\\to$128$\\to$10)",
        "90.00",
        "80.00",
        "70.00",
        "0.250",
        "1.000",
        "4.00$\\times$",
    ]
    assert len(hdr) == len(tt.COLSPEC)
    assert (
        "| PriX acc (%) | Plaintext acc (%) | CrypTen acc (%) |"
        in tt.render_md(d)
    )
    cv = tt.curves(d)
    assert cv["mlp"]["label"] == "784→128→128→10" and cv["mlp"]["crypten"][
        "test_acc"
    ] == [0.1, 0.9]
    assert (
        tt.macros(d)["TrainMlpSpX"] == "4.00"
        and tt.macros(d)["TrainMlpCryptenAcc"] == "70.00"
    )
    # PriX provenance is checked: mixed code versions / insecure PRG are refused
    d2 = {
        **d,
        "prix": {
            **d["prix"],
            "logreg": {"test_acc": 0.9, "_env": _train_env("def")},
        },
    }
    with pytest.raises(provenance.ProvenanceError, match="mixed code"):
        tt.render(d2)
    d3 = {
        **d,
        "prix": {
            "mlp": {
                **d["prix"]["mlp"],
                "_env": {**_train_env(), "prg": {"secure": False}},
            }
        },
    }
    with pytest.raises(provenance.ProvenanceError, match="insecure"):
        tt.render(d3)
    # a result without its per-result _env is refused
    bare = {
        "prix": {"mlp": {"time_s": 0.25, "test_acc": 0.375}},
        "crypten": {"mlp": {"time_s": 1.7}},
    }
    with pytest.raises(provenance.ProvenanceError, match="_env"):
        tt.render(bare)


def test_finetuning_init_dataset_and_plaintext_parity():
    import benchmark_finetuning as bf
    import jax

    import prix.nn.base as pm

    args = bf.parse_args(
        [
            "--modes",
            "spline,sigma",
            "--regimes",
            "lora,full",
            "--models",
            "tiny_bert",
            "--batch-size",
            "8",
            "--microbatches",
            "1,2,4",
            "--epochs",
            "2",
            "--train-n",
            "16",
            "--test-n",
            "8",
            "--lora-rank",
            "4",
        ]
    )
    assert args.modes == ["spline", "sigma"]
    assert args.regimes == ["lora", "full"]
    assert args.microbatches == [1, 2, 4]

    sp = bf.FINETUNE_MODELS["tiny_bert"]
    ds = bf.build_sequence_dataset("tiny_bert", 16, 8, seed=0)
    x_tr, y_tr, lab_tr = ds["train"]
    assert x_tr.shape == (16, sp["seq_len"], sp["dim"])
    assert y_tr.shape == (16, sp["num_classes"])
    assert (y_tr.argmax(-1) == lab_tr).all()

    st0 = bf.init_finetune_state("tiny_bert", lora_rank=4, seed=0)
    old = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(999)
    try:
        st1 = bf.init_finetune_state("tiny_bert", lora_rank=4, seed=0)
    finally:
        pm._PARAM_KEY = old
    assert bf.state_sha(st0) == bf.state_sha(st1)
    assert bf.state_sha(st0) != bf.state_sha(
        bf.init_finetune_state("tiny_bert", lora_rank=4, seed=1)
    )

    plain = bf.run_plaintext_finetune(args)
    lora_r = plain["tiny_bert"]["lora"]
    full_r = plain["tiny_bert"]["full"]
    assert lora_r["init_sha"] == full_r["init_sha"] == bf.state_sha(st0)
    assert lora_r["order_sha"] == full_r["order_sha"]
    assert lora_r["trainable_params"] < full_r["trainable_params"]
    assert 0.0 <= lora_r["test_acc"] <= 1.0


def test_finetuning_table_and_provenance_guard(tmp_path):
    import provenance
    import tables_training as tt

    env_fss = {**_train_env(), "cfg_hash": "h-fss"}
    env_sig = {**_train_env(), "cfg_hash": "h-sig"}
    d = {
        "plaintext": {
            "tiny_bert": {
                "lora": {"test_acc": 0.85},
                "full": {"test_acc": 0.90},
            }
        },
        "prix": {
            "spline": {
                "_env": env_fss,
                "models": {
                    "tiny_bert": {
                        "lora": {
                            "test_acc": 0.84,
                            "rounds": 980,
                            "online_bytes_1p": 2_500_000.0,
                            "key_bytes_1p_l128": 12_500_000_000.0,
                            "time_s": 0.20,
                            "peak_tokens_per_min": 48_000.0,
                            "pipeline_speedup": 1.45,
                            "_env": env_fss,
                        },
                        "full": {
                            "test_acc": 0.88,
                            "online_bytes_1p": 8_000_000.0,
                            "time_s": 0.50,
                            "peak_tokens_per_min": 21_000.0,
                            "pipeline_speedup": 1.30,
                            "_env": env_fss,
                        },
                    }
                },
            },
            "sigma": {
                "_env": env_sig,
                "models": {
                    "tiny_bert": {
                        "lora": {
                            "test_acc": 0.83,
                            "online_bytes_1p": 4_100_000.0,
                            "key_bytes_1p_l128": 12_500_000_000.0,
                            "time_s": 0.35,
                            "peak_tokens_per_min": 28_000.0,
                            "pipeline_speedup": 1.25,
                            "_env": env_sig,
                        }
                    }
                },
            },
            "step": {
                "_env": env_sig,
                "models": {
                    "tiny_bert": {
                        "lora": {
                            "test_acc": 0.84,
                            "rounds": 1_800,
                            "online_bytes_1p": 5_000_000.0,
                            "key_bytes_1p_l128": 6_250_000_000.0,
                            "time_s": 0.40,
                            "peak_tokens_per_min": 24_000.0,
                            "pipeline_speedup": 1.20,
                            "_env": env_sig,
                        }
                    }
                },
            },
        },
    }
    tex = tt.render_finetune(d)
    assert (
        "SplineX" in tex
        and "SIGMA" in tex
        and "PriX Step" in tex
        and "LoRA" in tex
    )
    assert "48,000" in tex and "980" in tex and "12.5" in tex
    assert "1.45$\\times$" in tex
    md = tt.render_finetune_md(d)
    assert "| `tiny_bert` | LoRA | SplineX |" in md
    assert "| `tiny_bert` | LoRA | PriX Step |" in md
    mac = tt.finetune_macros(d)
    assert mac["FtTinyBertLoraSplineAcc"] == "84.00"
    assert mac["FtTinyBertLoraSplineRounds"] == "980"
    assert mac["FtTinyBertLoraSplineKeyGB"] == "12.5"
    assert mac["FtTinyBertLoraSplineTokMin"] == "48,000"
    assert mac["FtStepLoraAcc"] == "84.00"
    assert mac["FtStepVsSplineOnlineX"] == "2.0"
    assert mac["FtSplineVsStepKeyX"] == "2.0"
    assert mac["FtSigmaVsStepKeyX"] == "2.0"
    assert mac["FtStepVsSigmaOnlineX"] == "1.2"
    assert "FtNet" in mac

    p, td = _run_make_tables(tmp_path, {"training_finetune_cpu_test.json": d})
    assert p.returncode == 0, p.stderr
    assert (td / "training_finetune.tex").exists()
    prix_ft_tex = (td / "prix_training_finetune.tex").read_text()
    assert (
        "SIGMA" in prix_ft_tex
        and "PriX Step" in prix_ft_tex
        and "SplineX" not in prix_ft_tex
    )
    step_ft_tex = (td / "step_training_finetune.tex").read_text()
    assert r"\texttt{tiny\_bert} & LoRA" in step_ft_tex
    assert "Preset" not in step_ft_tex
    assert "SIGMA" not in step_ft_tex
    assert "SplineX" not in step_ft_tex

    bad = {
        **d,
        "prix": {
            **d["prix"],
            "sigma": {
                **d["prix"]["sigma"],
                "_env": {**_train_env("other"), "cfg_hash": "h-sig"},
            },
        },
    }
    with pytest.raises(provenance.ProvenanceError, match="mixed code"):
        tt.render_finetune(bad)
    with pytest.raises(provenance.ProvenanceError, match="_env"):
        tt.render_finetune(
            {"prix": {"spline": {"models": {"tiny_bert": {"lora": {}}}}}}
        )


def test_throughput_grid_scaling_and_cli():
    import benchmark_throughput as btp

    assert btp.valid_grid([1, 4, 8], [1, 2, 4]) == [
        (1, 1),
        (4, 1),
        (4, 2),
        (4, 4),
        (8, 1),
        (8, 2),
        (8, 4),
    ]
    a = btp.parse_args(
        [
            "--modes",
            "spline,curl",
            "--nets",
            "local,wan",
            "--batch-sizes",
            "1,4",
            "--microbatches",
            "1,2",
        ]
    )
    assert a.modes == ["spline", "curl"] and a.nets == ["local", "wan"]
    with pytest.raises(SystemExit):
        btp.parse_args(["--batch-sizes", "2", "--microbatches", "4"])
    with pytest.raises(SystemExit):
        btp.parse_args(["--nets", "unknown_net"])

    grid = {
        "B=1,M=1": {
            "batch_size": 1,
            "microbatches": 1,
            "tokens_per_min": 100.0,
        },
        "B=4,M=1": {
            "batch_size": 4,
            "microbatches": 1,
            "tokens_per_min": 300.0,
        },
        "B=4,M=2": {
            "batch_size": 4,
            "microbatches": 2,
            "tokens_per_min": 450.0,
            "achieved_mbps_1p": 82.0,
            "bandwidth_utilization": 0.82,
        },
    }
    peak = btp._annotate_scaling(grid, "tokens_per_min")
    assert peak["cell"] == "B=4,M=2"
    assert peak["pipeline_speedup"] == pytest.approx(1.5)
    assert peak["batch_scaling"] == pytest.approx(4.5)


def test_throughput_tables_and_provenance_guard(tmp_path):
    import provenance
    import tables_throughput as ttp

    env = {**_train_env(), "cfg_hash": "h-fss"}
    d = {
        "spline": {
            "_env": env,
            "nets": {
                "wan": {
                    "prefill": {
                        "bert_base": {
                            "grid": {
                                "B=1,M=1": {
                                    "batch_size": 1,
                                    "microbatches": 1,
                                    "sec_per_token": 0.05,
                                    "tokens_per_min": 1200.0,
                                    "pipeline_speedup": 1.0,
                                    "achieved_mbps_1p": 45.0,
                                    "bandwidth_utilization": 0.45,
                                    "_env": env,
                                },
                                "B=8,M=4": {
                                    "batch_size": 8,
                                    "microbatches": 4,
                                    "sec_per_token": 0.01,
                                    "tokens_per_min": 6000.0,
                                    "pipeline_speedup": 1.60,
                                    "achieved_mbps_1p": 92.0,
                                    "bandwidth_utilization": 0.92,
                                    "_env": env,
                                },
                            }
                        }
                    },
                    "kv_decode": {
                        "smollm2_block": {
                            "grid": {
                                "B=1,M=1": {
                                    "batch_size": 1,
                                    "microbatches": 1,
                                    "decode_sec_per_token": 0.40,
                                    "decode_tokens_per_min": 150.0,
                                    "prefill_tokens_per_min": 1800.0,
                                    "pipeline_speedup": 1.0,
                                    "_env": env,
                                },
                                "B=8,M=4": {
                                    "batch_size": 8,
                                    "microbatches": 4,
                                    "decode_sec_per_token": 0.06,
                                    "decode_tokens_per_min": 1000.0,
                                    "prefill_tokens_per_min": 7200.0,
                                    "pipeline_speedup": 1.75,
                                    "_env": env,
                                },
                            }
                        }
                    },
                }
            },
        }
    }
    pre_tex = ttp.render_prefill(d)
    dec_tex = ttp.render_decode(d)
    assert (
        "bert\\_base" in pre_tex
        and "6,000" in pre_tex
        and "5.00$\\times$" in pre_tex
        and "1.60$\\times$" in pre_tex
    )
    assert (
        "smollm2\\_block" in dec_tex
        and "1,000.0" in dec_tex
        and "6.67$\\times$" in dec_tex
    )
    assert "92.0 (92%)" in ttp.render_prefill_md(d)
    assert "**1,000.0**" in ttp.render_decode_md(d)
    mac = ttp.macros(d)
    assert mac["TputPreBertBaseSplineWanPeakTokMin"] == "6,000"
    assert mac["TputDecSmollmTwoBlockSplineWanPeakTokMin"] == "1,000.0"
    assert mac["TputDecSmollmTwoBlockSplineWanBatchX"] == "6.7"

    p, td = _run_make_tables(tmp_path, {"throughput_cpu_test.json": d})
    assert p.returncode == 0, p.stderr
    assert not (td / "throughput_prefill.tex").exists()
    assert not (td / "throughput_decode.tex").exists()
    assert not (td / "prix_throughput_prefill.tex").exists()
    assert not (td / "prix_throughput_decode.tex").exists()

    d_both = {**d, "step": d["spline"]}
    with_step = tmp_path / "with_step"
    with_step.mkdir()
    p2, td2 = _run_make_tables(with_step, {"throughput_cpu_test.json": d_both})
    assert p2.returncode == 0, p2.stderr
    assert not (td2 / "throughput_prefill.tex").exists()
    assert not (td2 / "throughput_decode.tex").exists()
    prix_pre = (td2 / "prix_throughput_prefill.tex").read_text()
    prix_dec = (td2 / "prix_throughput_decode.tex").read_text()
    assert "PriX Step" in prix_pre and "SplineX" not in prix_pre
    assert "PriX Step" in prix_dec and "SplineX" not in prix_dec

    with pytest.raises(provenance.ProvenanceError, match="_env"):
        ttp.render_prefill({"spline": {"nets": {}}})
    insec = {
        "spline": {
            **d["spline"],
            "_env": {
                **env,
                "prg": {"secure": False, "fss_prg_effective": "bad"},
            },
        }
    }
    with pytest.raises(provenance.ProvenanceError, match="insecure"):
        ttp.render_decode(insec)


# ---- trunc failure ----
# prix/ringprobe.py (PRIX_RING_BITS, k=64 thresholds, truncation detector) and
# benchmarks/trunc_failure_study.py.


@pytest.fixture
def _trunc_study():
    """Imports driver without leaking PRIX_RING_PROBE / PRIX_RING_BITS."""
    from prix.diagnostics import ringprobe as rp

    saved = {
        k: os.environ.get(k) for k in ("PRIX_RING_PROBE", "PRIX_RING_BITS")
    }
    old_enabled = rp.ENABLED
    try:
        import trunc_failure_study as tfs
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        rp.enable(old_enabled)
    return tfs


def test_trunc_failure_default_presets_cover_every_truncpr_user(_trunc_study):
    """TruncCalls (system.tex) counts TruncPr in every non-FSS family.

    No preset uses TruncPr; the study runs each non-FSS family's TruncPr
    variant (`<preset>_prob`, TruncPr products and LUT indices).
    """
    from variants_ablation import ABLATION_VARIANTS
    import yaml

    from prix.config.config import PrixConfig

    cfg_dir = os.path.join(ROOT, "prix", "config")
    for mode, fname in PrixConfig._PRESET_FILES.items():
        with open(os.path.join(cfg_dir, fname)) as fh:
            enc = (yaml.safe_load(fh) or {}).get("encoder", {})
        assert enc.get("truncation") != "prob", mode
    prob = {
        name
        for name, (_, ov, _) in ABLATION_VARIANTS.items()
        if ov.get("encoder.truncation") == "prob"
        and ov.get("encoder.lut_indexing") == "prob"
        and name.endswith("_prob")
    }
    assert prob == {"curl_prob", "poly_prob", "shaft_prob", "crypten_prob"}
    assert prob <= set(_trunc_study.DEFAULT_PRESETS)


def test_trunc_ring_bits_env_parsing(monkeypatch):
    import importlib

    from prix.diagnostics import ringprobe

    assert ringprobe.parse_ring_bits("32") == (32,)
    assert ringprobe.parse_ring_bits("64, 32,32,16") == (16, 32, 64)
    assert ringprobe.parse_ring_bits("") == (32,)
    with pytest.raises(ValueError):
        ringprobe.parse_ring_bits("65")
    try:
        monkeypatch.setenv("PRIX_RING_BITS", "32,64")
        importlib.reload(ringprobe)
        assert ringprobe.RING_BITS == (32, 64)
        monkeypatch.delenv("PRIX_RING_BITS")
        importlib.reload(ringprobe)
        assert ringprobe.RING_BITS == (32,)  # backward-compatible default
    finally:
        monkeypatch.undo()
        importlib.reload(ringprobe)


def test_trunc_thresholds_k64():
    from prix.diagnostics import ringprobe as rp

    assert rp._threshold("trunc_prob", 64) == 2.0**61  # l = 62, |x| < 2^(l-1)
    assert rp._threshold("trunc_prob", 64, l=rp.PROB_TRUNC_L) == 2.0**61
    assert rp._threshold("trunc_prob", 32) == 2.0**29
    assert (
        rp._threshold("trunc_prob", 32, l=62) == 2.0**29
    )  # same headroom in the k-bit ring
    assert rp._threshold("trunc_prob", 64, l=40) == 2.0**39
    assert rp._threshold("cmp", 64) == 2.0**62
    assert rp._threshold("sigma_tr", 32) == 2.0**31


def test_trunc_detector_rejects_non_secure_sites():
    # PriX only has secure truncation; any other tag is scored against no model.
    import numpy as np

    from prix.diagnostics import ringprobe as rp

    x = np.arange(4, dtype=np.int64)
    for tag in ("trunc_local", "trunc_lut", "prob", "trunc_egk"):
        with pytest.raises(ValueError, match="unknown truncation site"):
            rp.trunc_outcome_core(tag, x, x, 2)
    assert (
        rp.site_kind("trunc_prob_mul") == rp.site_kind("trunc_sigma") == "prob"
    )


def test_trunc_prob_detector_range_condition():
    import numpy as np

    from prix.diagnostics import ringprobe as rp

    m = 16
    x = np.array(
        [5 << 30, -(7 << 40), (1 << 61) - 1, -(1 << 61), 3 << 60, -(3 << 60)],
        dtype=np.int64,
    )
    y = (x >> m) + np.array(
        [0, 1, 1, 0, 0, 0], dtype=np.int64
    )  # correct up to the +1 ulp of TruncPr
    y[4] += np.int64(1) << (63 - m)  # out-of-range elements: off by 2^(63-m)
    y[5] -= np.int64(1) << (63 - m)
    inc = rp.trunc_outcome_core(
        "trunc_prob", x, y, 1 << m, l=62, ring_bits=(32, 64)
    )
    assert inc["kind"] == "prob" and inc["n"] == 6
    assert (
        inc["failures"] == 2
        and inc["range_viol"] == 2
        and inc["pred_fail_bound"] == 2.0
    )
    assert inc["fail_in_range"] == 0 and inc["fail_out_of_range"] == 2
    # |x| = 1.5 * 2^61: fail w.p. (|x| - 2^61) / 2^62 = 1/4 each
    assert inc["pred_fail"] == pytest.approx(0.5)
    assert (
        inc["viol_k64"] == 2 and inc["viol_k32"] == 6
    )  # l_32 = 30: every |x| here is >= 2^29
    assert rp.prob_trunc_fail_prob(
        [2.0**61, 2.0**62, 3 * 2.0**61, 2.0**63], 62
    ).tolist() == [0.0, 0.5, 1.0, 1.0]
    inc = rp.trunc_outcome_core("trunc_sigma", x, x >> m, 1 << m)
    assert (
        inc["l"] == rp.SIGMA_ARS_L
        and inc["failures"] == 0
        and inc["pred_fail"] == 0.0
    )


def test_trunc_detector_accumulates_and_is_noop_when_disabled(monkeypatch):
    import numpy as np

    import prix.communicator as pcomm
    from prix.diagnostics import ringprobe as rp

    class _FakeComm:
        def __init__(self):
            self.calls = 0

        def all_reduce(self, a, op="sum"):
            self.calls += 1
            return np.asarray(a)

        def get_rank(self):
            return 0

    fake = _FakeComm()
    monkeypatch.setattr(pcomm, "get", lambda: fake)
    old = rp.ENABLED
    try:
        rp.enable(False)
        rp.reset()
        rp.record_trunc_outcome("trunc_sigma", np.arange(4), np.arange(4), 2)
        rp.record("trunc_prob", np.arange(4))
        assert (
            fake.calls == 0 and rp.trunc_outcomes() == {} and rp.stats() == {}
        )
        rp.enable(True)
        x = np.array([1 << 20, -(1 << 20), 7], dtype=np.int64)
        rp.record_trunc_outcome("trunc_sigma", x, x // 4, 4)
        rp.record_trunc_outcome("trunc_sigma", x, x >> 2, 2, bits=True)
        rp.record_trunc_outcome(
            "trunc_prob", x, (x >> 2) + 1000, 2, bits=True, l=62
        )
        assert fake.calls == 3  # one opening of (x, y) per call
        out = rp.trunc_outcomes()
        assert out["trunc_sigma"]["n"] == 6 and out["trunc_sigma"]["calls"] == 2
        assert out["trunc_sigma"]["failures"] == 0
        assert (
            out["trunc_prob"]["failures"] == 3
            and out["trunc_prob"]["fail_in_range"] == 3
        )
        rp.record("trunc_prob", x)  # magnitude probe
        s = rp.stats()["trunc_prob"]
        for k in rp.RING_BITS:
            assert f"viol_k{k}" in s
        rp.reset_trunc()
        assert rp.trunc_outcomes() == {} and rp.stats() != {}
    finally:
        rp.enable(old)
        rp.reset()


def test_trunc_clopper_pearson_known_values(_trunc_study):
    cp = _trunc_study.clopper_pearson
    lo, hi = cp(0, 10)
    assert lo == 0.0 and hi == pytest.approx(
        1 - 0.025**0.1, rel=1e-9
    )  # 0.30850
    lo, hi = cp(5, 10)
    assert lo == pytest.approx(0.18709, abs=1e-4) and hi == pytest.approx(
        0.81291, abs=1e-4
    )
    lo, hi = cp(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.025**0.1, rel=1e-9)
    lo, hi = cp(0, 1_000_000)
    assert hi == pytest.approx(
        3.689e-6, rel=1e-3
    )  # ~ rule of three (3/n) at 95% two-sided


def test_trunc_study_report_helpers(_trunc_study):
    tfs = _trunc_study
    sites = {
        "trunc_prob": {
            "kind": "prob",
            "n": 1000,
            "calls": 1,
            "failures": 10,
            "pred_fail": 9.5,
            "pred_var": 9.4,
            "pred_fail_bound": 19.0,
            "max_abs_err": 1e10,
            "max_abs_err_ok": 1.0,
            "max_abs_x": 2.0**60,
            "fail_bitlen_hist": {"61": 10},
            "l_values": [],
        }
    }
    acc = tfs.merge_sites({}, sites)
    tfs.merge_sites(acc, sites)
    s = tfs.site_report(acc["trunc_prob"])
    assert (
        s["n"] == 2000
        and s["failures"] == 20
        and s["fail_bitlen_hist"] == {"61": 20}
    )
    assert (
        s["predicted_in_ci_exact"] is True
        and s["predicted_in_ci_bound"] is False
    )
    assert s["ci95"][0] < 0.01 < s["ci95"][1]


# ---- glue ----
# GLUE: sampling, CIs, McNemar, stale resume key, ViT, shards, checkpoints,
# merge -- benchmark_glue.py, tables_glue.py
def _glue_df(n0=60, n1=30, n2=10):
    pd = pytest.importorskip("pandas")

    labels = [0] * n0 + [1] * n1 + [2] * n2
    return pd.DataFrame(
        {"text": [f"t{i}" for i in range(len(labels))], "label": labels}
    )


def test_glue_sampling_stratified_random_head():
    from model_registry import _stratified_counts
    from model_registry import sample_frame
    from model_registry import sample_tag

    df = _glue_df()
    s = sample_frame(df, 20, "stratified", seed=3)
    assert len(s) == 20 and s.label.value_counts().to_dict() == {
        0: 12,
        1: 6,
        2: 2,
    }
    assert (
        list(s.row) == sorted(s.row)
        and (df.loc[s.row, "text"].values == s.text.values).all()
    )
    assert s.equals(
        sample_frame(df, 20, "stratified", seed=3)
    )  # seed determinism
    assert not s.equals(sample_frame(df, 20, "stratified", seed=4))
    assert (
        sum(_stratified_counts({0: 3, 1: 3, 2: 3}, 7).values()) == 7
    )  # exact n with remainders
    assert _stratified_counts({0: 428, 1: 444}, 128) == {0: 63, 1: 65}
    h = sample_frame(df, 20, "head")
    assert list(h.row) == list(range(20)) and list(h.text) == list(
        df.text[:20]
    )  # head unchanged
    r = sample_frame(df, 20, "random", seed=0)
    assert set(r.row) == set(df.sample(n=20, random_state=0).index)
    assert (
        len(sample_frame(df, 0, "stratified"))
        == len(df)
        == len(sample_frame(df, 10_000, "random"))
    )
    assert (
        sample_tag(100, None) == "full"
        and sample_tag(100, 20, "stratified", 3) == "n20strat3"
    )
    with pytest.raises(ValueError):
        sample_frame(df, 5, "bogus")


def test_glue_shard_slicing_covers_every_example_once():
    from benchmark_glue import shard_bounds

    for n in (0, 1, 7, 408, 872, 9815):
        for k in (1, 2, 3, 4, 7):
            seen = [i for s in range(k) for i in range(*shard_bounds(n, s, k))]
            assert seen == list(range(n))
    with pytest.raises(ValueError):
        shard_bounds(10, 4, 4)


def test_glue_wilson_and_mcnemar_known_values():
    from merge_glue_shards import mcnemar_exact
    from merge_glue_shards import wilson_ci

    lo, hi = wilson_ci(7, 8)
    assert abs(lo - 0.52911) < 1e-4 and abs(hi - 0.97758) < 1e-4
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and abs(hi - 0.27753) < 1e-4
    lo, hi = wilson_ci(50, 100)
    assert abs(lo - 0.40383) < 1e-4 and abs(hi - 0.59617) < 1e-4
    assert mcnemar_exact(1, 6) == pytest.approx(0.125)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(10, 10) == 1.0 and mcnemar_exact(0, 0) == 1.0
    try:
        from scipy.stats import binomtest
    except Exception:  # noqa: BLE001
        return
    for b, c in ((3, 11), (20, 9), (40, 41)):
        assert mcnemar_exact(b, c) == pytest.approx(
            binomtest(b, b + c, 0.5).pvalue, rel=1e-9
        )


class _FakeComm:
    comm_rounds, comm_bytes = 0, 0.0

    def reset_communication_stats(self):
        pass


class _FakeRef:
    """Plaintext 'model': logits = mean of first 2 features; layers = x, 2x."""

    def forward_from_embeddings(
        self, x, attention_mask=None, return_hidden_states=False
    ):
        import numpy as np

        lg = np.asarray(x)[:, :, :2].mean(1)
        return (
            (lg, [np.asarray(x), 2 * np.asarray(x)])
            if return_hidden_states
            else lg
        )


def _fake_job(tmp_path, n=10, bs=4):
    import numpy as np

    rng = np.random.RandomState(0)
    x = rng.normal(size=(n, 3, 4)).astype(np.float32)
    bundle = {
        "kind": "bert",
        "raw_embeddings": x,
        "attention_mask": np.ones((n, 3), np.int64),
        "ref_logits": x[:, :, :2].mean(1).astype(np.float64),
        "labels": np.zeros(n, np.int64),
        "meta": {"num_labels": 2},
        "plain_rel_err": 0.0,
        "rows": list(range(n)),
    }
    return {
        "bundle": bundle,
        "batch_size": bs,
        "per_layer_all": True,
        "variant": "default",
        "shard": {"index": 0, "num_shards": 1},
        "calib": None,
    }


def test_glue_checkpoint_resume_skips_done_batches(tmp_path):
    import benchmark_glue as bg
    import numpy as np

    job = _fake_job(tmp_path)
    ckpt = str(tmp_path / "x.ckpt.jsonl")
    calls = []

    def mpc_forward(
        start, end, need_hs
    ):  # stands in for the MPC forward pass (+ a small error)
        calls.append(start)
        x = job["bundle"]["raw_embeddings"][start:end].astype(np.float64)
        return x[:, :, :2].mean(1) + 1e-3, [x + 1e-3, 2 * x - 1e-3]

    bg._append_jsonl(ckpt, {"_header": {"key": "K1", "prescale": {}}})
    recs = bg.run_batches(
        job, None, _FakeRef(), _FakeComm(), {}, ckpt, True, mpc_forward
    )
    assert calls == [0, 4, 8] and [r["start"] for r in recs] == [0, 4, 8]
    header, prior = bg.read_checkpoint(ckpt)
    assert header["key"] == "K1" and sorted(prior) == [0, 4, 8]
    # crash after the first two batches: drop the last record (torn line)
    lines = open(ckpt).read().splitlines()
    open(ckpt, "w").write("\n".join(lines[:3]) + "\n" + lines[3][:17])
    header, prior = bg.read_checkpoint(ckpt)
    assert sorted(prior) == [0, 4]
    calls.clear()
    recs2 = bg.run_batches(
        job, None, _FakeRef(), _FakeComm(), prior, ckpt, True, mpc_forward
    )
    assert calls == [8] and [r.get("_resumed", False) for r in recs2] == [
        True,
        True,
        False,
    ]
    res, logits = bg.summarize(job, recs2, {}, {"cfg_hash": "h"}, 0.0)
    assert (
        logits.shape == (10, 2)
        and res["resumed_batches"] == 2
        and res["computed_samples"] == 2
    )
    assert res["layer_mae_all"][0] == pytest.approx(1e-3) and res[
        "layer_bias_all"
    ][1] == pytest.approx(-1e-3)
    assert (
        res["logit_mae"] == pytest.approx(1e-3, rel=1e-4)
        and res["agreement_k"] >= 0
    )
    # a newer header (stale key replaced) hides the older records
    bg._append_jsonl(ckpt, {"_header": {"key": "K2"}})
    assert bg.read_checkpoint(ckpt) == ({"key": "K2"}, {})


class _MaskedMeanRef:
    """Plaintext 'model' that respects the mask: logits = masked mean."""

    def forward_from_embeddings(
        self, x, attention_mask=None, return_hidden_states=False
    ):
        import numpy as np

        x = np.asarray(x, np.float64)
        m = np.asarray(attention_mask, np.float64)[:, :, None]
        lg = (x[:, :, :2] * m).sum(1) / m.sum(1)
        return (lg, [x, 2 * x]) if return_hidden_states else lg


def _bucket_job(n=10, seq=8, bs=4, bucket=4):
    import numpy as np

    rng = np.random.RandomState(1)
    lens = np.array([8, 1, 5, 3, 8, 2, 7, 4, 6, 1])[:n]
    am = (np.arange(seq)[None, :] < lens[:, None]).astype(np.int64)
    x = rng.normal(size=(n, seq, 4)).astype(np.float32)
    x[am == 0] = 1e6  # padding: must never reach a real-token output
    ref = _MaskedMeanRef().forward_from_embeddings(x, am)
    bundle = {
        "kind": "bert",
        "raw_embeddings": x,
        "attention_mask": am,
        "ref_logits": ref,
        "labels": np.argmax(ref, -1),
        "meta": {"num_labels": 2},
        "plain_rel_err": 0.0,
        "rows": list(range(n)),
    }
    return {
        "bundle": bundle,
        "batch_size": bs,
        "per_layer_all": True,
        "variant": "default",
        "shard": {"index": 0, "num_shards": 1},
        "calib": None,
        "bucket": bucket,
    }


def test_glue_length_bucket_rows_and_widths():
    import benchmark_glue as bg

    job = _bucket_job()
    b = job["bundle"]
    assert bg.length_order(b, 0) is None
    order = bg.length_order(b, 4)
    lens = b["attention_mask"].sum(1)
    assert list(lens[order]) == sorted(lens)  # stable sort by real length
    widths = []
    for start in range(0, 10, 4):
        idx, w = bg.batch_rows(b, start, min(start + 4, 10), 4, order)
        assert list(idx) == list(order[start : start + 4])
        assert w % 4 == 0 and w <= 8 and w >= lens[idx].max()
        # every dropped position is padding
        assert not b["attention_mask"][idx][:, w:].any()
        widths.append(w)
    assert widths == [4, 8, 8]  # lengths 1,1,2,3 | 4,5,6,7 | 8,8
    idx, w = bg.batch_rows(b, 0, 4, 0, None)
    assert list(idx) == [0, 1, 2, 3] and w == 8


def test_glue_length_bucket_matches_padded_and_restores_row_order(tmp_path):
    import benchmark_glue as bg
    import numpy as np

    out = {}
    for bucket in (0, 4):
        job = _bucket_job(bucket=bucket)
        b = job["bundle"]
        order = bg.length_order(b, bucket)

        def mpc_forward(start, end, need_hs, b=b, order=order, bucket=bucket):
            idx, w = bg.batch_rows(b, start, end, bucket, order)
            x = b["raw_embeddings"][idx][:, :w]
            am = b["attention_mask"][idx][:, :w]
            return _MaskedMeanRef().forward_from_embeddings(x, am, True)

        ckpt = str(tmp_path / f"b{bucket}.ckpt.jsonl")
        recs = bg.run_batches(
            job,
            None,
            _MaskedMeanRef(),
            _FakeComm(),
            {},
            ckpt,
            True,
            mpc_forward,
        )
        # resume from the checkpoint reproduces the same records
        _, prior = bg.read_checkpoint(ckpt)
        recs2 = bg.run_batches(
            job,
            None,
            _MaskedMeanRef(),
            _FakeComm(),
            prior,
            ckpt,
            False,
            mpc_forward,
        )
        assert [r["start"] for r in recs2] == [r["start"] for r in recs]
        res, logits = bg.summarize(job, recs2, {}, {"cfg_hash": "h"}, 0.0)
        out[bucket] = (res, logits, [r["width"] for r in recs])
    # same logits in the bundle's row order, so merge / McNemar pair rows
    np.testing.assert_allclose(out[4][1], out[0][1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        out[4][1], _bucket_job()["bundle"]["ref_logits"], atol=1e-12
    )
    assert out[0][2] == [8, 8, 8] and out[4][2] == [4, 8, 8]
    assert out[4][0]["agreement"] == 1.0 and out[4][0]["length_bucket"] == 4
    # per-layer stats are over real tokens only, so padding never shows
    assert max(out[4][0]["layer_mae_all"]) < 1e-9


def test_glue_length_bucket_trims_only_masked_positions_in_bert():
    """Plaintext PriX BERT: dropping masked right padding keeps the logits."""
    import benchmark_glue as bg
    import numpy as np

    meta = {
        "vocab_size": 64,
        "hidden_size": 16,
        "max_position_embeddings": 32,
        "n_heads": 2,
        "n_layers": 2,
        "num_labels": 3,
        "eps": 1e-12,
    }
    mdl = bg._bert_from_meta(meta)
    rng = np.random.RandomState(0)
    lens = np.array([3, 9, 5, 12])
    am = (np.arange(16)[None, :] < lens[:, None]).astype(np.int64)
    ids = rng.randint(1, 64, size=(4, 16)) * am
    tt = np.zeros_like(ids)
    emb = np.asarray(mdl.compute_raw_embeddings(ids, tt), np.float32)
    full = np.asarray(mdl.forward_from_embeddings(emb, attention_mask=am))
    bundle = {"kind": "bert", "raw_embeddings": emb, "attention_mask": am}
    order = bg.length_order(bundle, 8)
    got = np.empty_like(full)
    for start in (0, 2):
        idx, w = bg.batch_rows(bundle, start, start + 2, 8, order)
        x, m = emb[idx][:, :w], am[idx][:, :w]
        got[idx] = np.asarray(mdl.forward_from_embeddings(x, attention_mask=m))
    np.testing.assert_allclose(got, full, rtol=1e-5, atol=1e-5)


def test_glue_resume_key_changes_with_cfg_hash_and_code():
    import benchmark_glue as bg

    job = {
        "model": "m",
        "variant": "default",
        "seq_len": 64,
        "sample_tag": "full",
        "shard": {"index": 0, "num_shards": 4},
        "batch_size": 16,
        "calib": {"split": "train", "n": 64, "seed": 0},
        "per_layer_all": True,
        "repeat": 0,
        "rows_sha": "abc",
        "bucket": 0,
    }
    env = {"git": {"commit": "c1", "diff_sha256": None}, "cfg_hash": "h1"}
    k = bg.run_key(bg.key_fields(env, job))
    assert k == bg.run_key(bg.key_fields(dict(env), dict(job)))
    assert k != bg.run_key(bg.key_fields({**env, "cfg_hash": "h2"}, job))
    assert k != bg.run_key(
        bg.key_fields({**env, "git": {"commit": "c1", "diff_sha256": "d"}}, job)
    )
    assert k != bg.run_key(bg.key_fields(env, {**job, "batch_size": 8}))
    assert k != bg.run_key(bg.key_fields(env, {**job, "calib": None}))
    assert k != bg.run_key(bg.key_fields(env, {**job, "bucket": 32}))


def test_glue_vit_reports_agreement_not_accuracy():
    from merge_glue_shards import classification_metrics
    import numpy as np

    ref = np.array([[0.0, 1.0, 0.5], [2.0, 0.0, 1.0], [0.0, 0.1, 3.0]])
    mpc = ref + np.array([[0, 0, 0.6], [0, 0, 0], [0, 0, 0]])
    r = classification_metrics(None, ref, mpc, kind="vit")
    assert (
        r["task_acc"] is None
        and r["plaintext_acc"] is None
        and "mcnemar_p" not in r
    )
    assert r["agreement"] == pytest.approx(2 / 3) and r["top5_agreement"] == 1.0
    b = classification_metrics(np.array([1, 0, 1]), ref, mpc, kind="bert")
    assert b["plaintext_acc"] == pytest.approx(2 / 3) and b[
        "task_acc"
    ] == pytest.approx(1 / 3)
    assert (b["mcnemar_b_plain_only"], b["mcnemar_c_mpc_only"]) == (1, 0)


def _shard_doc(i, k, rows, code="c1", cfg="h1", variant="spline"):
    import numpy as np

    env = {
        "git": {"commit": code, "diff_sha256": None},
        "cfg_hash": cfg,
        "prg": {"secure": True, "fss_prg_effective": "aes128"},
    }
    ref = np.array([[1.0, 0.0] if r % 2 else [0.0, 1.0] for r in rows])
    from merge_glue_shards import layer_acc_new

    acc = layer_acc_new(2)
    acc["sum_abs"], acc["sum_absref"], acc["count"] = (
        [1.0, 2.0],
        [10.0, 10.0],
        [4.0, 4.0],
    )
    return {
        "model": "bert_base_mrpc",
        "variant": variant,
        "seq_len": 64,
        "sample_tag": "full",
        "kind": "bert",
        "shard": {"index": i, "num_shards": k},
        "n_total": 6,
        "batch_size": 16,
        "calib": None,
        "per_layer_all": True,
        "num_labels": 2,
        "rows": rows,
        "labels": [0 if r % 2 else 1 for r in rows],
        "ref_logits": ref.tolist(),
        "mpc_logits": (ref + 0.01).tolist(),
        "result": {
            "_env": env,
            "layer_acc": acc,
            "total_time_s": 1.0,
            "computed_samples": len(rows),
        },
    }


def test_glue_merge_shards_and_tables(tmp_path):
    import json

    import merge_glue_shards as mg
    import tables_glue

    paths = []
    for i, rows in enumerate(([0, 1, 2], [3, 4, 5])):
        p = tmp_path / f"s{i}.json"
        p.write_text(json.dumps(_shard_doc(i, 2, rows)))
        paths.append(str(p))
    doc = mg.merge(paths)
    r = doc["runs"]["bert_base_mrpc_full_s64"]["variants"]["spline"]
    assert (
        r["n_samples"] == 6
        and r["task_acc"] == 1.0
        and r["plaintext_acc"] == 1.0
    )
    assert r["mcnemar_b_plain_only"] == 0 and r["agreement"] == 1.0
    assert r["layer_nmae_all"] == [0.1, 0.2] and r["layer_mae_all"] == [
        0.25,
        0.5,
    ]
    body = tables_glue.render(doc)
    assert "MRPC" in body and "SplineX" in body and "\\\\" in body
    assert tables_glue.layer_drift(doc)["bert_base_mrpc_full_s64"]["spline"][
        "layer_nmae_all"
    ] == [0.1, 0.2]
    # mixed code / cfg across shards, missing shards, insecure PRG
    p = tmp_path / "s1.json"
    p.write_text(json.dumps(_shard_doc(1, 2, [3, 4, 5], cfg="h2")))
    with pytest.raises(mg.MergeError, match="config hashes"):
        mg.merge(paths)
    assert mg.merge(paths, allow_mixed=True)["runs"]
    with pytest.raises(mg.MergeError, match="need 0..1"):
        mg.merge(paths[:1])
    d = _shard_doc(0, 1, list(range(6)))
    d["result"]["_env"]["prg"] = {
        "secure": False,
        "fss_prg_effective": "insecure-test-prg",
    }
    p0 = tmp_path / "one.json"
    p0.write_text(json.dumps(d))
    import provenance

    with pytest.raises(provenance.ProvenanceError, match="insecure"):
        tables_glue.render(mg.merge([str(p0)]))


# ---- trunc failure (cont.) ----


def test_trunc_first_failure_attribution():
    import numpy as np

    from prix.diagnostics import ringprobe as rp

    rp.reset_trunc()
    try:
        x = np.array([1 << 30, -(1 << 30)], dtype=np.int64)
        rp.record_trunc_outcome_values("trunc_prob", x, x >> 16, 1 << 16, l=62)
        assert rp.trunc_first_failure() is None
        bad = np.array([1 << 40, 5], dtype=np.int64)
        rp.record_trunc_outcome_values(
            "trunc_sigma", bad, np.array([1 << 47, 0], dtype=np.int64), 1 << 16
        )
        rp.record_trunc_outcome_values("trunc_prob", x, x >> 16, 1 << 16, l=62)
        f = rp.trunc_first_failure()
        assert (
            f["call"] == 2
            and f["tag"] == "trunc_sigma"
            and f["failures"] == 1
            and f["total_calls"] == 3
        )
        assert f["max_abs_x_before"] == float(1 << 30)
    finally:
        rp.reset_trunc()
    assert rp.trunc_first_failure() is None


def test_make_tables_handles_partial_fss_results(tmp_path):
    """Smoke-sized results render without KeyErrors and keep L in the label."""
    import benchmark_fss_modes as b

    env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h",
        "prg": {"fss_prg_effective": "aes128", "secure": True},
    }
    st = b.add_totals(
        b.summarize(_fake_samples([2.0, 2.0], [1e-4, 1e-4])), 12, None
    )
    var = {
        "_env": env,
        "primitives": {},
        "sublayers": {},
        "models": {"bert_base_16": st},
    }
    p, td = _run_make_tables(
        tmp_path,
        {
            "fss_modes_cpu_testcpu.json": {"default": var, "sigma": var},
        },
    )
    assert p.returncode == 0, p.stderr
    assert "L{=}16" in (td / "fss_keysize.tex").read_text()


def test_accuracy_and_ring_sweep_cli_and_prg_args():
    from prix.diagnostics import ringprobe as rp

    saved_probe = os.environ.get("PRIX_RING_PROBE")
    old_enabled = rp.ENABLED
    try:
        import accuracy_sweep as acc
        import ring_sweep as rs
    finally:
        if saved_probe is None:
            os.environ.pop("PRIX_RING_PROBE", None)
        else:
            os.environ["PRIX_RING_PROBE"] = saved_probe
        rp.enable(old_enabled)

    a = acc.parse_args(
        [
            "--modes",
            "default,sigma",
            "--reps",
            "2",
            "--fss-prg",
            "auto",
            "--prng",
            "aes128",
            "--ignore-load",
            "--out",
            "/tmp/acc.json",
        ]
    )
    assert (
        a.modes == "default,sigma"
        and a.reps == 2
        and a.fss_prg == "auto"
        and a.prng == "aes128"
        and a.ignore_load
        and a.out == "/tmp/acc.json"
    )
    r = rs.parse_args(
        [
            "--modes",
            "default,shaft",
            "--precisions",
            "16,12",
            "--seq",
            "16",
            "--fss-prg",
            "auto",
            "--prng",
            "aes128",
            "--ignore-load",
            "--out",
            "/tmp/ring.json",
        ]
    )
    assert (
        r.modes == "default,shaft"
        and r.precisions == "16,12"
        and r.seq == 16
        and r.fss_prg == "auto"
        and r.prng == "aes128"
        and r.ignore_load
        and r.out == "/tmp/ring.json"
    )


def test_make_tables_resolve_prefers_provenance_and_populates_prov_row(
    tmp_path,
):
    import json

    import make_tables as mt

    env = {
        "git": {"commit": "abc1234", "diff_sha256": None},
        "cfg_hash": "h-acc",
        "prg": {"fss_prg_effective": "aes128-ni", "secure": True},
        "cpu": "Test Xeon CPU",
        "timestamp": "2026-11-02T12:00:00",
    }
    stale = {
        "_env": {"git_commit": "old0000", "timestamp": "2026-10-28T00:00:00"}
    }
    fresh = {
        "_env": {
            "git_commit": "abc1234",
            "git": env["git"],
            "cpu": "Test Xeon CPU",
            "timestamp": "2026-11-02T12:00:00",
        },
        "default": {
            "_env": env,
            "gelu": {"median_abs": 1e-4, "worst_run_max_abs": 1e-3},
        },
    }
    (tmp_path / "accuracy_sweep.json").write_text(json.dumps(stale))
    (tmp_path / "accuracy_sweep_xeon.json").write_text(json.dumps(fresh))

    old_res, old_tables, old_prov, old_refused = (
        mt.RES,
        mt.TABLES,
        list(mt.PROVENANCE),
        list(mt.REFUSED),
    )
    try:
        mt.RES = str(tmp_path)
        mt.TABLES = str(tmp_path / "tables")
        mt.PROVENANCE.clear()
        mt.REFUSED.clear()
        resolved = mt.resolve("accuracy_sweep.json")
        assert resolved == str(tmp_path / "accuracy_sweep_xeon.json")
        mt.accuracy_table(mt.load("accuracy_sweep.json"))
        assert not mt.REFUSED and len(mt.PROVENANCE) == 1
        row = mt.PROVENANCE[0]
        assert len(row) == 7
        assert row[3] == "abc1234+clean"
        assert row[5] == "Test Xeon CPU"
        assert row[6] == "aes128-ni"
    finally:
        mt.RES = old_res
        mt.TABLES = old_tables
        mt.PROVENANCE[:] = old_prov
        mt.REFUSED[:] = old_refused


def test_accuracy_sweep_paper_bounds_and_modes():
    """Verify accuracy_sweep includes *_paper modes and checks paper bounds."""
    import accuracy_sweep as acc

    modes = [m.strip() for m in acc.DEFAULT_MODES.split(",")]
    for expected in (
        "spline",
        "fusefss",
        "wave",
        "grotto",
        "sigma",
        "curl",
        "poly",
        "shaft",
        "crypten",
        "puma",
    ):
        assert expected in modes, f"Missing {expected} in DEFAULT_MODES"

    assert len(acc.PAPER_REPORTED_BOUNDS) > 10
    sample_res = {
        "shaft": {
            "gelu": {
                "median_abs": 0.001,
                "max_abs_typical_run": 0.008,
                "reps": 5,
            }
        },
        "curl": {
            "gelu": {
                "median_abs": 0.005,
                "max_abs_typical_run": 0.02,
                "reps": 5,
            }
        },
    }
    comp = acc.compare_against_paper_bounds(sample_res)
    assert "shaft:gelu" in comp
    assert comp["shaft:gelu"]["meets_paper_accuracy"] is True
    assert "curl:gelu" in comp
    assert comp["curl:gelu"]["meets_paper_accuracy"] is True


def test_tables_glue_paper_comparison():
    """Verify tables_glue labels and comparisons against paper numbers."""
    import tables_glue as tg

    for v in (
        "spline",
        "wave",
        "shaft",
        "curl",
        "puma",
    ):
        assert v in tg.VARIANT_LABELS

    sample_glue = {
        "runs": {
            "r1": {
                "model": "bert_base_sst2",
                "variants": {
                    "shaft": {
                        "task_acc": 92.2,
                        "plaintext_acc": 92.5,
                    }
                },
            }
        }
    }
    comp = tg.compare_with_paper_glue(sample_glue)
    assert "bert_base_sst2:shaft" in comp
    assert comp["bert_base_sst2:shaft"]["meets_paper_target"] is True


def test_prix_vs_crypten_micro_refs_and_modes():
    """Verify benchmark_prix_vs_crypten defines modes and exact micro refs."""
    import benchmark_prix_vs_crypten as bpc
    import numpy as np

    mode_keys = [m[0] for m in bpc.MODES]
    for expected in (
        "spline",
        "crypten",
        "poly",
        "shaft",
        "curl",
        "curl_gmw",
    ):
        assert expected in mode_keys, f"Missing mode {expected}"
    # The PriX side of every upstream pair runs TruncPr, as upstream does.
    for key, cfg_name in ((m[0], m[2]) for m in bpc.MODES):
        variant, ov = bpc._prix_variant(key, cfg_name)
        if key == "spline":
            assert (variant, ov) == (None, {})
        else:
            assert variant == bpc.PRIX_VARIANTS[key]
            assert ov["encoder.truncation"] == "prob", key
            assert ov["encoder.lut_indexing"] == "prob", key
    assert bpc._prix_variant("curl_gmw", "curl.yaml")[1]["mpc.cmp"] == "gmw"

    inputs = bpc._micro_inputs()
    refs = bpc._micro_refs(inputs)
    assert len(refs) == 10
    for name in refs:
        val = refs[name]()
        assert isinstance(val, np.ndarray)
        assert np.all(np.isfinite(val))
    # Inside every compared mode's table domain: exp tables assume x <= 0,
    # curl's reciprocal is off for x < 1.6, curl's inv_sqrt table covers
    # [0, 2) (wrapping at the end) and CrypTen's NR inv_sqrt is off below 0.15.
    assert inputs["neg"].max() <= 0.0
    assert inputs["rec"].min() >= 2.0
    assert inputs["isq"].min() >= 0.25 and inputs["isq"].max() <= 1.75
    var = inputs["ln"].var(axis=-1)
    assert var.max() < 1.9


def test_plot_paper_load_json_resolves_slugged_files(tmp_path, monkeypatch):
    """Verify plot_paper.load_json falls back to host-slugged files."""
    import json

    import make_tables as mt
    import plot_paper as pp

    monkeypatch.setattr(pp, "RESULTS", str(tmp_path))
    monkeypatch.setattr(mt, "RES", str(tmp_path))
    payload = {"default": {"ok": 1}, "_env": {"git": {"commit": "abc"}}}
    (tmp_path / "fss_modes_cpu_testcpu.json").write_text(json.dumps(payload))
    loaded = pp.load_json("fss_modes_cpu.json")
    assert loaded == payload


def test_colab_fss_gpu_notebook_modes_and_demo_flags():
    """Verify notebook 06 is a compact 8-preset GPU demo."""
    import json
    import re

    import make_tables as mt

    nb_path = os.path.join(ROOT, "examples", "06_colab_protocols_gpu.ipynb")
    with open(nb_path) as f:
        nb = json.load(f)
    assert nb["nbformat"] >= 4
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    m = re.search(r'MODES\s*=\s*"([^"]+)"', src)
    assert m is not None
    assert set(m.group(1).split(",")) == {k for k, _, _ in mt.FSS_COLS}
    assert "bert_base_16" in src
    assert "--online-only" in src
    assert "--ignore-load" in src
    assert "files.download" not in src
    assert "MyDrive/prix_results" not in src
    assert "fss_modes_gpu_t4_online.json" not in src
    assert "fss_modes_gpu_online.json" not in src


def test_fss_run_variant_streams_progress_incrementally(monkeypatch):
    """Verify run_variant flushes header, primitive, and model lines live."""
    import builtins

    import benchmark_fss_modes as bfm
    import numpy as np
    import provenance

    import prix

    events = []

    def _fake_print(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        events.append(("print", text, kwargs.get("flush", False)))

    def _fake_timed(fn, repeats, c, ref=None):
        events.append(("timed", len(events)))
        return None, {
            "rounds": 3,
            "time_s": 0.25,
            "time_s_iqr": 0.01,
            "online_bytes_1p": 1000.0,
            "key_bytes_1p": 4000.0,
            "key_bytes_1p_l128": 4000.0,
            "mae": 1e-4,
            "mae_p10": 5e-5,
            "mae_p90": 2e-4,
        }

    class _FakeComm:
        def get_rank(self):
            return 0

        def set_verbosity(self, val):
            pass

    class _FakeArr:
        def gelu(self):
            return None

        def inv_sqrt(self):
            return None

    class _FakeBlk:
        def __call__(self, x):
            return np.zeros((1, 4, 8), dtype=np.float32)

        def make_private(self):
            pass

    def _fake_apply(key, *a, **k):
        prix.cfg.load_config(key)
        return key.upper()

    monkeypatch.setattr(builtins, "print", _fake_print)
    monkeypatch.setattr(bfm, "_timed", _fake_timed)
    monkeypatch.setattr(bfm, "apply_variant", _fake_apply)
    monkeypatch.setattr(
        bfm,
        "_load_model_workload",
        lambda m: (
            _FakeBlk(),
            8,
            4,
            12,
            None,
            np.zeros((1, 4, 8), dtype=np.float32),
            None,
            None,
            None,
        ),
    )
    monkeypatch.setattr(prix.comm, "get", lambda: _FakeComm())
    monkeypatch.setattr(prix, "array", lambda *a, **k: _FakeArr())
    monkeypatch.setattr(
        provenance,
        "variant_env",
        lambda **k: {
            "prg": {
                "prng_effective": "chacha12",
                "fss_prg_effective": "chacha12",
            }
        },
    )

    with prix.cfg.temp_override({}):
        bfm.run_variant(
            "spline",
            n_prim=8,
            repeats=1,
            models=["bert_base"],
            skip_primitives=False,
            skip_sublayers=True,
            primitives=["gelu", "inv_sqrt"],
        )

    prints = [ev for ev in events if ev[0] == "print"]
    assert len(prints) == 4
    assert all(flush is True for _, _, flush in prints)
    got_events = [
        (ev[0], ev[1].split(":")[0] if ev[0] == "print" else "")
        for ev in events
    ]
    assert got_events == [
        ("print", "=== SPLINE [prng chacha12, fss_prg chacha12] ==="),
        ("timed", ""),
        ("print", "  gelu      "),
        ("timed", ""),
        ("print", "  inv_sqrt  "),
        ("timed", ""),
        ("print", "  bert_base     "),
    ]

    events.clear()
    with prix.cfg.temp_override({}):
        bfm.run_variant(
            "crypten",
            n_prim=8,
            repeats=1,
            models=[],
            skip_primitives=True,
            skip_sublayers=True,
        )
    assert events == [("print", "=== CRYPTEN [prng chacha12] ===", True)]


def test_ablation_includes_fss_and_fss_lut(tmp_path, monkeypatch):
    """Verify ablation helper, Time column, and equal-accuracy/ARS macros."""
    import subprocess

    import make_tables as mt

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "REFUSED", [])

    def _env_for(k):
        return {
            "git": {"commit": "abc", "diff_sha256": None},
            "cfg_hash": f"h_{k}",
            "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
        }

    costs = {
        "spline": (44, 14e6, 0.35e9, 0.45, 1e-3),
        "spline_prob": (38, 12e6, 0.25e9, 0.40, 1e-3),
        "table": (48, 16e6, 0.50e9, 0.55, 1.5e-3),
        "table_haar": (48, 16e6, 0.50e9, 0.55, 5e-3),
        "sigma": (62, 22e6, 0.90e9, 0.80, 8e-3),
        "sigma_prob": (62, 22e6, 0.80e9, 0.72, 8e-3),
        "sigma_big": (62, 26e6, 2.50e9, 1.20, 1.1e-3),
    }
    sample = {
        k: {
            "_env": _env_for(k),
            "models": {
                "bert_base": {
                    "rounds": rds,
                    "online_bytes_1p": on_b,
                    "key_bytes_1p_l128": k_b,
                    "time_s": t_s,
                    "mae": mae,
                },
                "bert_base_full": {"mae": mae * 2.0},
            },
        }
        for k, (rds, on_b, k_b, t_s, mae) in costs.items()
    }
    mt.fss_ablation_table(sample)
    tex = (tmp_path / "fss_ablation.tex").read_text()
    assert r"\texttt{table}" in tex
    assert r"\texttt{spline}" in tex
    assert r"\textbf{Time (s)}" in tex
    assert mt.MACROS["SigmaBigBlockRounds"] == "62"
    assert mt.MACROS["SigmaBigBlockKeyGB"] == "2.50"
    assert mt.MACROS["SigmaBigBlockTimeS"] == "1.20"
    assert mt.MACROS["SigmaBigOverSplineKeyX"] == "7.1"
    assert mt.MACROS["SplineVsSigmaBigKeyPct"] == "86"
    assert mt.MACROS["SplineVsSigmaBigTimeX"] == "2.7"
    assert mt.MACROS["SplineProbBlockRounds"] == "38"
    assert mt.MACROS["SplineProbVsSigmaRoundsPct"] == "39"
    assert mt.MACROS["SplineProbVsSigmaKeyCmp"] == r"72\% smaller"
    assert mt.MACROS["SplineProbVsSigmaProbKeyPct"] == "69"

    out = subprocess.check_output(
        [
            "bash",
            "-c",
            'eval "$(sed -n "/^ablation_variants()/,/^}/p" '
            'benchmarks/run_studies.sh)"; ablation_variants',
        ],
        cwd=ROOT,
        env={**os.environ, "PY": sys.executable},
        text=True,
    )
    variants = out.strip().splitlines()[-1].split(",")
    assert "table" in variants
    assert "spline" in variants
    assert "grotto" in variants
    assert "grotto_prob" in variants
    assert "wave_prob" in variants
    assert "fusefss_prob" in variants
    assert "sigma_big" in variants
    assert "spline_prob" in variants


def _noop_launcher_fn():
    return None


def _close_launcher_pipes(launcher):
    for pipe in (launcher._result_recv, launcher._result_send):
        pipe.close()
    for r_conn, w_conn in launcher._error_pipes.values():
        r_conn.close()
        w_conn.close()
    for q in launcher._ipc_refs[0]:
        q.close()
    shared = launcher._ipc_refs[2]
    for pipes in (shared[1], shared[3]):
        if pipes is not None:
            for p in pipes:
                p.close()


def test_dealer_tables_reports_recorded_prg_names(tmp_path, monkeypatch):
    """Verify dealer_tables derives PRG names dynamically from provenance."""
    import make_tables as mt

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h1",
        "host": "workstation",
        "n": 3,
        "git_commit": "abc",
        "prg": {
            "secure": True,
            "prng_effective": "aes128-ni",
            "fss_prg_effective": "aes128-ni",
        },
    }
    sample = {
        "_env": env,
        "spline/bert_base": {
            "secure": {
                "_env": env,
                "gen_s": 0.42,
                "bundle_mb_1p": 10.0,
                "key_mb_1p_l128": 1.0,
                "setup_mb_1p": 2.0,
                "recv_s": 0.1,
                "prepare_s": 0.05,
                "online_s": 0.2,
                "rounds": 48,
            }
        },
    }
    monkeypatch.setattr(mt, "MACROS", {})
    md = mt.dealer_tables(sample)
    assert md is not None
    assert "AES-128-NI" in md
    assert "SipHash-2-4" not in md
    assert mt.MACROS["BertBaseSplineBlockOfflineS"] == "0.42"


def test_launcher_forwards_large_timeout_to_tcp_comm():
    """Verify MultiProcessLauncher forwards timeout > 600s to TCP comm."""
    from prix.runtime.launcher import MultiProcessLauncher

    l_big = MultiProcessLauncher(
        2, _noop_launcher_fn, transport="tcp", timeout=7200
    )
    try:
        _, _, _, _, _, comm_kwargs_big, _ = l_big._ipc_refs[2]
        assert comm_kwargs_big["timeout"] == 7200.0
    finally:
        _close_launcher_pipes(l_big)

    l_small = MultiProcessLauncher(
        2, _noop_launcher_fn, transport="tcp", timeout=300
    )
    try:
        _, _, _, _, _, comm_kwargs_small, _ = l_small._ipc_refs[2]
        assert "timeout" not in comm_kwargs_small
    finally:
        _close_launcher_pipes(l_small)


def test_shim_baseline_llama_respects_embed_dim(monkeypatch):
    """Verify _shim_baseline_llama patches hardcoded 2048/32 dimensions."""
    import types

    import benchmark_prix_vs_crypten as bpvc

    llama_mod = types.ModuleType("examples.llms.models.llama")

    class _BaseModule:
        def __init__(self):
            self.inited = True

    class _FakeConfig:
        def __init__(self, *args):
            self.args = args
            self.n_layers = 1
            self.dim = args[0]
            self.vocab_size = args[4]

    class _FakeLlama(_BaseModule):
        def __init__(
            self,
            embed_dim,
            head_dim,
            n_layers,
            n_kv_heads,
            vocab_size,
            multiple_of,
            ffn_dim_multiplier,
            seq_len,
            full=False,
            cache=False,
        ):
            super().__init__()
            self.embed_dim, self.head_dim = 2048, 32

    fake_nn = types.SimpleNamespace(
        ModuleList=lambda items: list(items),
        Embedding=lambda *a: None,
        Linear=lambda *a, **kw: None,
    )
    llama_mod.Llama = _FakeLlama
    llama_mod.LlamaConfig = _FakeConfig
    llama_mod.Transformer = lambda cfg, cache: (cfg, cache)
    llama_mod.nn = fake_nn

    pkg_examples = types.ModuleType("examples")
    pkg_llms = types.ModuleType("examples.llms")
    pkg_models = types.ModuleType("examples.llms.models")
    pkg_models.llama = llama_mod
    pkg_llms.models = pkg_models
    pkg_examples.llms = pkg_llms

    monkeypatch.setitem(sys.modules, "examples", pkg_examples)
    monkeypatch.setitem(sys.modules, "examples.llms", pkg_llms)
    monkeypatch.setitem(sys.modules, "examples.llms.models", pkg_models)
    monkeypatch.setitem(sys.modules, "examples.llms.models.llama", llama_mod)

    bpvc._shim_baseline_llama()
    model = _FakeLlama(
        embed_dim=768,
        head_dim=12,
        n_layers=1,
        n_kv_heads=4,
        vocab_size=32000,
        multiple_of=256,
        ffn_dim_multiplier=1.0,
        seq_len=16,
    )
    assert model.embed_dim == 768
    assert model.head_dim == 12
    assert model.config.dim == 768


def test_colab_crypten_gpu_notebook_modes_and_online():
    """Verify notebook 07 runs all 4 non-FSS modes in online rotate mode."""
    import json
    import re
    import subprocess

    import benchmark_prix_vs_crypten as bpvc

    assert bpvc.CRYPTEN_MODES == ("curl", "shaft", "poly", "crypten")
    nb_path = os.path.join(
        ROOT, "examples", "07_colab_prix_vs_crypten_gpu.ipynb"
    )
    with open(nb_path) as f:
        nb = json.load(f)
    assert nb["nbformat"] >= 4
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    m = re.search(r'MODES\s*=\s*"([^"]+)"', src)
    assert m is not None
    modes = m.group(1).split(",")
    assert modes == ["curl", "shaft", "poly", "crypten"]
    assert modes == list(bpvc.CRYPTEN_MODES)
    assert "spline" not in modes and "default" not in modes
    assert "--framework rotate" in src
    assert "--shaft-root" in src
    assert "--llm-models" in src
    assert "--ignore-load" in src
    assert 'd.get("prix_online")' in src
    assert "files.download" not in src
    assert "MyDrive/prix_results" not in src

    help_out = subprocess.check_output(
        [
            sys.executable,
            os.path.join(BENCH, "benchmark_prix_vs_crypten.py"),
            "--help",
        ],
        text=True,
    )
    normalized_help = " ".join(help_out.split())
    assert f"default: {','.join(bpvc.CRYPTEN_MODES)}" in normalized_help


def test_curl_preset_matches_upstream_paper_config():
    """Verify prix/config/curl.yaml matches jimouris/curl paper settings."""
    import yaml

    cfg_dir = os.path.join(ROOT, "prix", "config")
    with open(os.path.join(cfg_dir, "default.yaml")) as f:
        default_cfg = yaml.safe_load(f)
    with open(os.path.join(cfg_dir, "curl.yaml")) as f:
        curl_raw = yaml.safe_load(f)

    def _merge(a, b):
        out = dict(a)
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = _merge(out[k], v)
            else:
                out[k] = v
        return out

    merged = _merge(default_cfg, curl_raw)
    assert merged["functions"]["exp"]["lut_max_bits"] == 6
    assert merged["functions"]["reciprocal"]["bior_size_bits"] == 7
    assert merged["functions"]["inv_sqrt"]["lut_max_bits"] == 1
    assert merged["functions"]["gelu"]["lut_max_bits"] == 2
    assert merged["mpc"]["masked_weights"] is True

    upstream_path = os.path.abspath(
        os.path.join(ROOT, "..", "curl", "configs", "default.yaml")
    )
    if os.path.exists(upstream_path):
        with open(upstream_path) as f:
            upstream = yaml.safe_load(f)
        shared_fields = (
            "method",
            "lut_max_bits",
            "bior_size_bits",
            "haar_size_bits",
            "all_neg",
            "all_pos",
            "sigmoid_lut_max_bits",
            "tanh_lut_max_bits",
        )
        for fn, fcfg in curl_raw["functions"].items():
            if fn in upstream["functions"]:
                ucfg = upstream["functions"][fn]
                for key in shared_fields:
                    if key in fcfg and key in ucfg:
                        expected = (
                            "composite"
                            if fn in ("softmax", "log_softmax")
                            and key == "method"
                            and ucfg[key] == "approximation"
                            else ucfg[key]
                        )
                        assert fcfg[key] == expected, (
                            f"curl.yaml functions.{fn}.{key}={fcfg[key]!r} "
                            f"!= expected {expected!r} (upstream {ucfg[key]!r})"
                        )


def test_prix_vs_crypten_bench_fn_return_last_out():
    """Verify _bench_fn(return_last_out=True) avoids an extra fn() call."""
    import contextlib

    import benchmark_prix_vs_crypten as bpvc

    calls = 0
    prepares = 0

    @contextlib.contextmanager
    def _prep():
        nonlocal prepares
        prepares += 1
        yield

    def _fn():
        nonlocal calls
        calls += 1
        return calls * 10

    med, last = bpvc._bench_fn(
        _fn, warmup=2, repeats=3, prepare=_prep, return_last_out=True
    )
    assert med >= 0.0
    assert calls == 5 and prepares == 5 and last == 50

    calls = 0
    prepares = 0

    class _DummyComm:
        comm_time = 0.002
        comm_rounds = 4
        comm_bytes = 128

        def reset_communication_stats(self):
            pass

    med, stats, samples, last = bpvc._bench_fn(
        _fn,
        warmup=1,
        repeats=2,
        comm_get=_DummyComm,
        return_samples=True,
        prepare=_prep,
        return_last_out=True,
    )
    assert med >= 0.0 and len(samples) == 2
    assert stats == {"comm_ms": 2.0, "rounds": 4.0, "bytes": 128.0}
    assert calls == 3 and prepares == 3 and last == 30


def test_crypten_outputs_accept_prix_online_only(tmp_path, monkeypatch):
    """Verify tables, docs, and paper plots work with prix_online only."""
    import json

    import make_tables as mt
    import plot_paper as pp
    import plot_results as pr

    env = {
        "git": {"commit": "abc1234", "diff_sha256": None},
        "cfg_hash": "h-crypten",
        "prg": {"fss_prg_effective": "aes128-ni", "secure": True},
        "cpu": "Test Xeon CPU",
        "timestamp": "2026-11-09T12:00:00",
    }

    def _dataset(scale):
        payload = {"_env": env, "crypten": {}, "prix_online": {}}
        for idx, m in enumerate(mt.CRYPTEN_MODES):
            factor = 1.0 + 0.1 * idx
            payload["crypten"][m] = {
                "_env": env,
                "micro": {
                    k: 10.0 * scale * factor * (i + 1)
                    for i, (k, _) in enumerate(mt.OP_ROWS)
                },
                "llm": {
                    k: 50.0 * scale * factor * (i + 1)
                    for i, (k, _) in enumerate(mt.LLM_ROWS)
                },
            }
            payload["prix_online"][m] = {
                "_env": env,
                "micro": {
                    k: 2.0 * scale * (i + 1)
                    for i, (k, _) in enumerate(mt.OP_ROWS)
                },
                "llm": {
                    k: 10.0 * scale * (i + 1)
                    for i, (k, _) in enumerate(mt.LLM_ROWS)
                },
            }
        return payload

    cpu = _dataset(1.0)
    gpu = _dataset(0.25)
    gpu["metadata"] = {"gpu_model": "NVIDIA A100-SXM4-80GB"}
    assert "prix" not in cpu

    res_dir = tmp_path / "results"
    tab_dir = tmp_path / "tables"
    fig_dir = tmp_path / "figures"
    res_dir.mkdir()
    tab_dir.mkdir()
    fig_dir.mkdir()

    (res_dir / "cpu_intel_xeon.json").write_text(json.dumps(cpu))
    (res_dir / "gpu_nvidia_a100_sxm4_80gb.json").write_text(json.dumps(gpu))
    fss_cpu = {
        k: {
            "models": {
                "bert_base": {
                    "block_rounds": 60 + 5 * i,
                    "mae": 2e-4 * (i + 1),
                    "key_bytes_1p_l128": 1.0e9,
                }
            }
        }
        for i, k in enumerate(("spline", "sigma"))
    }
    (res_dir / "fss_modes_cpu.json").write_text(json.dumps(fss_cpu))

    old_macros = dict(mt.MACROS)
    old_prov = list(mt.PROVENANCE)
    old_refused = list(mt.REFUSED)
    monkeypatch.setattr(mt, "RES", str(res_dir))
    monkeypatch.setattr(mt, "TABLES", str(tab_dir))
    monkeypatch.setattr(pp, "RESULTS", str(res_dir))
    monkeypatch.setattr(pp, "FIGS", str(fig_dir))
    try:
        mt.MACROS.clear()
        mt.PROVENANCE.clear()
        mt.REFUSED.clear()
        sp_llm, sp_ops = mt.crypten_tables(cpu, "cpu")
        assert sp_llm and sp_ops
        assert not mt.REFUSED and len(mt.PROVENANCE) == 1
        assert (tab_dir / "cpu_llm.tex").exists()
        assert (tab_dir / "cpu_ops.tex").exists()
        assert (
            mt.MACROS["cpuLlmSpeedupGeomean"]
            == (mt.MACROS["cpuLlmOnlineSpeedupGeomean"])
        )

        lat, spd, ops = mt.md_crypten(cpu)
        assert "GPT2 (1-Block, seq=16)" in lat
        assert "**" in spd and "**" in ops
        assert (
            pr._get(cpu, "prix", "curl", "llm", mt.LLM_ROWS[0][0])
            == (cpu["prix_online"]["curl"]["llm"][mt.LLM_ROWS[0][0]])
        )

        assert pp._load_gpu_crypten()[1] == "A100-SXM4-80GB GPU"
        pp.plot_fig3_crypten_speedup()
        assert (fig_dir / "fig3_crypten_speedup.pdf").exists()
    finally:
        mt.MACROS.clear()
        mt.MACROS.update(old_macros)
        mt.PROVENANCE[:] = old_prov
        mt.REFUSED[:] = old_refused


def test_prix_vs_crypten_collect_metadata_avoids_jax_torch_imports(tmp_path):
    """Verify _collect_metadata reads versions without importing jax/torch."""
    import subprocess

    base = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_ALLOCATOR",
        )
    }
    code = (
        f"import os, sys, types; sys.path.insert(0, {BENCH!r}); "
        "import benchmark_prix_vs_crypten as bpvc; "
        "assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'; "
        "assert os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] == 'cuda_async'; "
        "a = types.SimpleNamespace("
        "modes='curl', device='cpu', prix_root='.', crypten_root='.', "
        "warmup=1, repeats=1, llm_warmup=0, llm_repeats=0); "
        "meta = bpvc._collect_metadata(a); "
        "assert 'jax' not in sys.modules and 'torch' not in sys.modules; "
        "assert 'jax_version' in meta"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env=base,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )


def test_prix_vs_crypten_bench_fn_releases_non_final_outputs():
    """Verify _bench_fn drops warmup, non-final outputs, and replay contexts."""
    import contextlib
    import gc
    import weakref

    import benchmark_prix_vs_crypten as bpvc

    class _Box:
        pass

    out_refs = []
    ctx_refs = []

    @contextlib.contextmanager
    def _prep():
        tok = _Box()
        ctx_refs.append(weakref.ref(tok))
        yield tok

    def _fn():
        b = _Box()
        out_refs.append(weakref.ref(b))
        return b

    bpvc._bench_fn(_fn, warmup=1, repeats=3, prepare=_prep)
    gc.collect()
    assert len(out_refs) == 4
    assert all(r() is None for r in out_refs)
    assert all(r() is None for r in ctx_refs)

    out_refs.clear()
    ctx_refs.clear()
    med, last = bpvc._bench_fn(
        _fn, warmup=1, repeats=3, prepare=_prep, return_last_out=True
    )
    gc.collect()
    assert med >= 0.0
    assert len(out_refs) == 4
    assert all(r() is None for r in out_refs[:-1])
    assert out_refs[-1]() is last
    assert all(r() is None for r in ctx_refs)


def test_run_baseline_splits_by_part_and_records_errors(tmp_path, monkeypatch):
    """Verify run_baseline splits worker pairs by part and isolates errors."""
    import benchmark_prix_vs_crypten as bpvc

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (tmp_path / "prix" / "config").mkdir(parents=True)
    seen_parts = []

    monkeypatch.setattr(
        bpvc,
        "_merged_config",
        lambda *a, **k: str(tmp_path / "dummy.yaml"),
    )

    def _fake_launch(world_size, worker_fn, fn_args, root_dir, extra_path=None):
        p = fn_args.part
        seen_parts.append(p)
        if p == 2:
            raise RuntimeError("baseline worker exited -9 (OOM)")
        payload = (
            {"micro": {"op": 1.5}, "llm": {}}
            if p == "micro"
            else {"micro": {}, "llm": {f"model_{p}": 10.0 + p}}
        )
        bpvc._save_part(fn_args.out_path, payload)

    monkeypatch.setattr(bpvc, "_launch_baseline_mp", _fake_launch)
    res = bpvc.run_baseline(
        str(tmp_path),
        "cpu",
        str(tmp_path),
        ["curl"],
        dict(
            warmup=1,
            repeats=1,
            llm_warmup=1,
            llm_repeats=2,
            comm_stats=False,
        ),
        prix_root=ROOT,
    )
    assert seen_parts == ["micro", 0, 1, 2, 3, 4]
    curl_res = res["curl"]
    assert curl_res["micro"] == {"op": 1.5}
    assert curl_res["llm"] == {
        "model_0": 10.0,
        "model_1": 11.0,
        "model_3": 13.0,
        "model_4": 14.0,
    }
    assert curl_res["errors"] == {"2": "baseline worker exited -9 (OOM)"}


def test_colab_notebooks_xla_allocator_and_preflight_guard():
    """Verify notebooks 01-08 are self-contained and 06/07 set GPU guards."""
    import json

    examples_dir = os.path.join(ROOT, "examples")
    assert not os.path.exists(
        os.path.join(examples_dir, "09_fss_baselines_gpu.ipynb")
    )
    for idx in range(1, 9):
        matches = [
            f
            for f in os.listdir(examples_dir)
            if f.startswith(f"{idx:02d}_") and f.endswith(".ipynb")
        ]
        assert len(matches) == 1, f"expected notebook {idx:02d}"
        with open(os.path.join(examples_dir, matches[0])) as f:
            nb = json.load(f)
        assert nb["nbformat"] >= 4, matches[0]
        src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "JAX_COMPILATION_CACHE_DIR" in src, matches[0]
        assert "~/.cache/prix/jax" in src, matches[0]
        assert (
            'setdefault("JAX_COMPILATION_CACHE_DIR", "/content/jax_cache")'
            not in src
        ), matches[0]
        assert 'makedirs("/content/jax_cache"' not in src, matches[0]
        assert "files.download" not in src, matches[0]
        assert "MyDrive/prix_results" not in src, matches[0]
        if idx <= 7:
            assert "XLA_PYTHON_CLIENT_PREALLOCATE" in src, matches[0]
            assert "XLA_PYTHON_CLIENT_ALLOCATOR" in src, matches[0]
            assert "cuda_async" in src, matches[0]
        if idx in (6, 7):
            assert "memory.used" in src and "1024" in src, matches[0]


def test_dockerfile_and_warm_xla_cache_smoke(tmp_path):
    """Verify container layout and smoke-test `warm_xla_cache.py`."""
    import subprocess

    with open(os.path.join(ROOT, "Dockerfile")) as f:
        df_lines = f.read().splitlines()
    df_code = [
        line.strip()
        for line in df_lines
        if line.strip() and not line.strip().startswith("#")
    ]
    df_text = "\n".join(df_code)
    from_lines = [line for line in df_code if line.startswith("FROM ")]
    assert from_lines[-1] == "FROM base AS runtime"
    assert "FROM base AS cached" in from_lines
    assert "USER prix" in df_code
    assert "JAX_COMPILATION_CACHE_DIR=/opt/prix/xla_cache" in df_text
    assert "PRIX_COMPILE_LOCK=1" in df_text
    assert not any("PRIX_BIND_HOST=" in line for line in df_code)

    with open(os.path.join(ROOT, ".dockerignore")) as f:
        di_lines = {line.strip() for line in f.read().splitlines()}
    assert ".venv/" in di_lines
    assert "benchmarks/results/cache/" in di_lines
    assert ".git" not in di_lines and ".git/" not in di_lines

    warm_script = os.path.join(BENCH, "warm_xla_cache.py")
    with open(warm_script) as f:
        assert "/usr/local/google/" not in f.read()

    cache_dir = tmp_path / "xla_cache"
    parent_ledger = tmp_path / "parent_ledger"
    parent_ledger.mkdir()
    env = os.environ.copy()
    env.update(
        {
            "JAX_PLATFORMS": "cpu",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
            "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
            "PRIX_BUNDLE_LEDGER": str(parent_ledger),
        }
    )
    proc = subprocess.run(
        [sys.executable, warm_script, "--smoke", "--cache-dir", str(cache_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    cache_files = [
        os.path.join(r, name)
        for r, _, files in os.walk(cache_dir)
        for name in files
    ]
    assert cache_files
    assert all(os.path.getsize(p) > 0 for p in cache_files)
    assert not list(parent_ledger.iterdir())


# ---- range_study / llm_fidelity / tables_fidelity ----
def test_tables_fidelity_interval_coverage_and_audits():
    import tables_fidelity as tf

    x = np.asarray([-4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0])
    e = np.asarray([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
    # magnitude 4 fails on its negative input, 8 fails outright
    assert tf.accurate_interval(x, e) == (1.0, 2.0)
    assert tf.accurate_interval(x, np.ones_like(x)) is None
    hist = {"log2_edges": [0, 1, 2, 3], "counts": [1, 1, 2]}
    assert tf.coverage(hist, (1.0, 4.0)) == 0.5
    assert tf.coverage(hist, None) == 0.0
    m = tf.audit_macros(
        {
            "trials": 1000,
            "results": [
                {"in_bits": 64, "dcf_path": 1000, "r_recovered": 1000},
                {"in_bits": 16, "dcf_path": 0, "r_recovered": 0},
            ],
        },
        {
            "n_per_function": 1000,
            "functions": {"gelu": {"n": 1000, "tfp_exact_recovered": 1000}},
        },
    )
    assert m["AuditFusefssConfigs"] == "1"
    assert m["AuditFusefssAllRecovered"] == "every"
    assert m["AuditShaftFunctions"] == "1"
    assert tf.texsci(1490) == "1490" and tf.texsci(0) == "0"
    tr = {
        "models": {
            "m": {
                "2": {
                    "spline": {
                        "sites": {"trunc_prob": {"n": 10, "failures": 0}}
                    }
                }
            }
        }
    }
    assert tf.trunc_failure_macros(tr)["TruncFailures"] == "0"


def test_llm_fidelity_metrics():
    import llm_fidelity as lf

    rng = np.random.default_rng(0)
    ref = rng.standard_normal((5, 11))
    ids = np.asarray([0, 3, 4, 1, 2])
    same = lf.token_metrics(ref, ref, ids)
    assert same["top1_agree"] == 1.0 and abs(same["kl_mean"]) < 1e-12
    assert same["nll_mpc"] == same["nll_plain"]
    bad = lf.token_metrics(np.full_like(ref, np.nan), ref, ids)
    assert not bad["finite"] and bad["kl_mean"] == float("inf")
    lm = lf.layer_metrics(ref + 0.1, ref)
    assert abs(lm["bias"] - 0.1) < 1e-12 and abs(lm["mae"] - 0.1) < 1e-12
    # a constant offset is all systematic; zero-mean noise is about 1 / T
    assert abs(lm["bias_share"] - 1.0) < 1e-9
    noise = rng.standard_normal((400, 11))
    assert lf.layer_metrics(ref[:1] + noise, ref[:1])["bias_share"] < 0.05
    w = {"layers": [lm, lm], "tokens": same}
    s = lf.summarize([w, w])
    assert s["n_windows"] == 2 and len(s["layers"]) == 2
    assert s["ppl_mpc"] == s["ppl_plain"]


def test_range_study_grid_and_hist():
    import range_study as rs

    g = rs._grid(-2, 2, 0)
    assert g.min() == -4.0 and g.max() == 4.0 and len(g) == 2 * 17
    assert np.all(rs._grid(0, 1, -1) < 0)
    h = rs._hist([0.25, 1.0, 4.0, 0.0])
    assert h["n"] == 3 and sum(h["counts"]) == 3
    assert h["quantiles"]["max"] == 4.0
    # prescale from calibration maxima only; fractions on the evaluated rows
    assert rs.prescale_bits(1.0, 2.0**15) == 0
    assert rs.prescale_bits(1.0, 2.0**19) == 2
    assert rs.prescale_bits(2.0**15, 1.0) == 2
    ev = {0: (np.asarray([1.0, 2.0**18, 2.0**22]), 1.0)}
    cal = {0: (np.asarray([2.0**19]), 1.0)}
    fd = rs.domain_fractions(ev, cal, np.asarray([1.0, 5000.0]))
    assert fd["prescale_bits_max"] == 2
    assert abs(fd["norm_frac_ge_2p16"] - 2 / 3) < 1e-12
    assert abs(fd["norm_frac_ge_2p16_prescaled"] - 1 / 3) < 1e-12
    assert fd["act_frac_ge_2p12"] == 0.5


def test_hf_weights_dtype_kw_verbose_and_range_vit(monkeypatch, tmp_path):
    import huggingface_hub
    import model_registry as hw
    import pandas as pd
    from PIL import Image
    import range_study as rs
    import torch
    import transformers

    monkeypatch.setattr(transformers, "__version__", "5.20.1")
    assert hw.dtype_kw("fp32") == {"dtype": "fp32"}
    monkeypatch.setattr(transformers, "__version__", "4.45.0")
    assert hw.dtype_kw("fp32") == {"torch_dtype": "fp32"}

    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **kw: str(tmp_path / "x")
    )
    monkeypatch.setattr(
        pd, "read_parquet", lambda _p: pd.DataFrame({"text": ["a", "b"]})
    )
    seen_kwargs = []

    def fake_tok(text, **kw):
        seen_kwargs.append(kw)
        return {"input_ids": torch.arange(12, dtype=torch.long).reshape(1, -1)}

    wins = hw.eval_token_windows(
        fake_tok, seq_len=4, n_seq=2, source="wikitext"
    )
    assert len(wins) == 2 and all(tuple(w.shape) == (1, 4) for w in wins)
    assert seen_kwargs[0].get("verbose") is False

    class DummyViT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(4)
            self.act = torch.nn.GELU()

        def forward(self, pixel_values):
            return self.act(self.ln(pixel_values))

    class DummyProc:
        def __call__(self, images, return_tensors="pt"):
            assert isinstance(images, Image.Image)
            return {
                "pixel_values": torch.tensor(
                    [[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]]
                )
            }

    monkeypatch.setattr(
        transformers.ViTForImageClassification,
        "from_pretrained",
        staticmethod(lambda *a, **kw: DummyViT()),
    )
    monkeypatch.setattr(
        transformers.ViTImageProcessor,
        "from_pretrained",
        staticmethod(lambda *a, **kw: DummyProc()),
    )
    imgs = iter(
        [
            (Image.new("RGB", (224, 224)), "synthetic"),
            (Image.new("RGB", (224, 224)), "synthetic_calib"),
        ]
    )
    monkeypatch.setattr(hw, "load_image", lambda _url: next(imgs))
    out = rs.stats_for("vit_b16")
    assert out["input"] == "synthetic"
    assert out["calibration"] == "synthetic_calib"
    assert out["norm_input"]["n"] == 2
    assert out["act_input"]["n"] == 8


def test_tables_fidelity_growth_and_domain_columns():
    import tables_fidelity as tf

    lin = tf.growth_exponent([0.01 * k for k in range(1, 13)])
    sq = tf.growth_exponent([0.01 * k**0.5 for k in range(1, 13)])
    assert abs(lin - 1.0) < 1e-9 and abs(sq - 0.5) < 1e-9
    assert tf.growth_exponent([1.0, 2.0]) is None
    q = dict.fromkeys(("min", "p0.1", "p1", "p50", "p99", "p99.9"), 1.0)
    hist = {"quantiles": {**q, "max": 100.0}}
    d = {
        "stats": {
            "vit_b16": {
                "norm_input": hist,
                "act_input": hist,
                "fss_domain": {
                    "act_frac_ge_2p12": 0.0,
                    "norm_frac_ge_2p16": 0.25,
                    "norm_frac_ge_2p16_prescaled": 2e-5,
                },
            }
        }
    }
    _, rows, macros = tf.range_tables(d)
    assert rows[0].count("&") == 8
    assert macros["RangeActVitOverPct"] == "0"
    assert macros["RangeNormVitOverPct"] == "25.0"
    layer = {"nmae": 0.1, "bias_share": 0.5}
    run = {
        "top1_agree": 1.0,
        "kl_mean": 0.0,
        "ppl_mpc": 2.0,
        "ppl_plain": 2.0,
        "layers": [dict(layer, nmae=0.1 * k) for k in range(1, 6)],
    }
    rows, macros = tf.llm_tables(
        {"smollm2_135m": {"variants": {"sigma_mid": run}, "n_layers": 5}}
    )
    assert rows[0].count("&") == 7 and "midpoint" in rows[0]
    assert macros["LlmSmolSigmaMidGrowth"] == "1.00"
    assert macros["LlmSmolSigmaMidBiasShare"] == "50"


def test_plot_paper_skips_and_removes_figures_without_results(
    tmp_path, monkeypatch
):
    import make_tables as mt
    import plot_paper as pp

    monkeypatch.setattr(pp, "RESULTS", str(tmp_path))
    monkeypatch.setattr(mt, "RES", str(tmp_path))
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    monkeypatch.setattr(pp, "FIGS", str(fig_dir))
    (fig_dir / "fig_range.pdf").write_text("stale")
    pp.main()
    assert not (fig_dir / "fig_range.pdf").exists()
    assert not list(fig_dir.iterdir())


def test_fss_baseline_tables_and_dcf_audit_macros(tmp_path):
    """Verify baselines_fss table generation and tree_clean refusal."""
    import tables_fidelity as tf

    m3 = tf.audit_macros(
        {
            "trials": 1000,
            "results": [{"in_bits": 64, "dcf_path": 1000, "r_recovered": 1000}],
        },
        {
            "n_per_function": 1000,
            "functions": {"gelu": {"n": 1000, "tfp_exact_recovered": 1000}},
        },
        {
            "trials": 1000,
            "results": [
                {
                    "in_bits": 24,
                    "trials": 1000,
                    "cutpoint_corrupt": 250,
                    "fixed_failures": 0,
                },
                {
                    "in_bits": 32,
                    "trials": 1000,
                    "cutpoint_corrupt": 250,
                    "fixed_failures": 0,
                },
            ],
        },
    )
    assert m3["AuditFusefssLeafTrials"] == "1,000"
    assert m3["AuditFusefssLeafConfigs"] == "2"
    assert m3["AuditFusefssLeafCorruptPct"] == "25"
    assert m3["AuditFusefssLeafFixedFailures"] == "0"

    env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h-base",
        "cfg_hash_noprg": "n-base",
        "prg": {"fss_prg_effective": "aes128", "secure": True},
        "cpu": "TestCPU",
    }
    p_row = {
        "rounds": 1,
        "online_bytes_per_elem": 8.0,
        "key_bytes_per_elem_l128": 680.0,
        "time_ms": 10.0,
        "mae": 1e-4,
    }
    prix_doc = {
        v: {
            "_env": env,
            "primitives": {"gelu": dict(p_row)},
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 540 if v == "spline" else 900,
                    "total_online_gb_1p_extrapolated": 0.4,
                    "total_key_gb_1p_extrapolated": 7.2,
                    "total_time_s_extrapolated": 26.0,
                    "mae": 1e-4,
                }
            },
        }
        for v in ("spline", "fusefss", "sigma")
    }
    sigma_doc = {
        "meta": {"tree_clean": True},
        "variants": {
            "sigma_official_cpu": {
                "primitives": {
                    "gelu": {
                        "rounds": 8,
                        "online_bytes_per_elem": 36.2,
                        "key_bytes_per_elem": 1498.0,
                        "time_ms": 300.0,
                        "mae": 7e-4,
                    }
                },
                "models": {
                    "bert_base": {
                        "measured": False,
                        "total_rounds_extrapolated": 7056,
                        "total_online_gb_1p_extrapolated": 0.825,
                        "total_key_gb_1p_extrapolated": 23.3,
                        "total_time_s_extrapolated": 82.0,
                        "mae": 2e-3,
                    }
                },
            }
        },
    }
    fuse_doc = {
        "meta": {"tree_clean": True},
        "variants": {
            "fusefss_lut16_cpu": {
                "primitives": {
                    "gelu": {
                        "rounds": 1,
                        "online_bytes_per_elem": 2.0,
                        "key_bytes_per_elem": 8.0,
                        "key_bytes_per_elem_unreused": 524328.0,
                        "time_ms": 5.0,
                        "mae": 7e-5,
                    }
                }
            },
            "fusefss_spline_cpu": {
                "primitives": {
                    "gelu": {
                        "rounds": 1,
                        "online_bytes_per_elem": 4.0,
                        "key_bytes_per_elem": 0.24,
                        "key_bytes_per_elem_unreused": 15608.0,
                        "time_ms": 4000.0,
                        "mae": 500.0,
                        "mae_interior": 1.1e-4,
                        "corrupt_elems": 5,
                    }
                }
            },
        },
    }

    p, td = _run_make_tables(
        tmp_path,
        {
            "fss_baselines_prix_cpu.json": prix_doc,
            "sigma_official_cpu.json": sigma_doc,
            "fusefss_official_cpu.json": fuse_doc,
        },
    )
    assert p.returncode == 0, p.stderr
    tex = (td / "baselines_fss.tex").read_text()
    assert "Official SIGMA C++" in tex
    assert "Official FuseFSS" in tex
    assert "PriX" in tex
    nums = (td / "numbers.tex").read_text()
    assert "BaseOfficialSigmaBertRounds" in nums
    assert "BaseSplineVsOfficialSigmaRoundsX" in nums
    assert "BaseSigmaVsOfficialSigmaRoundsX" in nums
    assert r"PriX \texttt{spline}" in tex

    dirty_sigma = {**sigma_doc, "meta": {"tree_clean": False}}
    dirty_dir = tmp_path / "dirty"
    dirty_dir.mkdir()
    p_bad, td_bad = _run_make_tables(
        dirty_dir,
        {
            "fss_baselines_prix_cpu.json": prix_doc,
            "sigma_official_cpu.json": dirty_sigma,
            "fusefss_official_cpu.json": fuse_doc,
        },
    )
    assert p_bad.returncode == 2
    assert "tree_clean" in p_bad.stderr
    assert not (td_bad / "baselines_fss.tex").exists()


def test_decomp_external_table_and_pytorch_baseline_modes(tmp_path):
    """Verify the decomposition table, its factors and its refusal gates."""
    import benchmark_prix_vs_crypten as bpvc
    import compare_fss_baselines as cfb

    assert bpvc.CRYPTEN_MODES == ("curl", "shaft", "poly", "crypten")
    assert bpvc.BASELINE_MODES == ("curl", "shaft", "poly", "crypten")

    env_cpu = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h-base",
        "cfg_hash_noprg": "n-base",
        "prg": {"fss_prg_effective": "aes128", "secure": True},
        "cpu": "TestCPU",
    }
    env_gpu = {
        **env_cpu,
        "prg": {"fss_prg_effective": "chacha12", "secure": True},
    }
    prix_cpu = {
        "spline": {
            "_env": env_cpu,
            "primitives": {
                "gelu": {
                    "rounds": 1,
                    "online_bytes_per_elem": 8.0,
                    "key_bytes_per_elem_l128": 680.0,
                    "time_ms": 20.0,
                    "time_offline_s": 0.05,
                    "mae": 1e-4,
                }
            },
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 540,
                    "total_online_gb_1p_extrapolated": 0.378,
                    "total_key_gb_1p_extrapolated": 7.22,
                    "total_key_gb_1p_l128_extrapolated": 7.22,
                    "total_time_s_extrapolated": 26.0,
                    "total_time_offline_s_extrapolated": 39.0,
                    "mae": 1e-4,
                }
            },
        },
        "fusefss": {
            "_env": env_cpu,
            "primitives": {
                "gelu": {
                    "rounds": 2,
                    "online_bytes_per_elem": 16.0,
                    "key_bytes_per_elem_l128": 1064.0,
                    "time_ms": 40.0,
                    "time_offline_s": 0.1,
                    "mae": 2e-4,
                }
            },
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 648,
                    "total_online_gb_1p_extrapolated": 0.473,
                    "total_key_gb_1p_extrapolated": 20.19,
                    "total_key_gb_1p_l128_extrapolated": 20.19,
                    "total_time_s_extrapolated": 50.0,
                    "mae": 3e-4,
                }
            },
        },
        "sigma": {
            "_env": env_cpu,
            "primitives": {
                "gelu": {
                    "rounds": 6,
                    "online_bytes_per_elem": 56.0,
                    "key_bytes_per_elem_l128": 1392.0,
                    "time_ms": 80.0,
                    "mae": 8e-4,
                }
            },
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 900,
                    "total_online_gb_1p_extrapolated": 0.946,
                    "total_key_gb_1p_extrapolated": 24.79,
                    "total_key_gb_1p_l128_extrapolated": 24.79,
                    "total_time_s_extrapolated": 90.0,
                    "total_time_offline_s_extrapolated": 120.0,
                    "mae": 1.4e-3,
                }
            },
        },
    }
    prix_cpu["sigma_paper"] = {
        "_env": env_cpu,
        "models": {
            "bert_base": {
                "measured": False,
                "total_rounds_extrapolated": 900,
                "total_online_gb_1p_extrapolated": 0.6,
                "total_key_gb_1p_extrapolated": 20.0,
                "total_key_gb_1p_l128_extrapolated": 20.0,
                "total_time_s_extrapolated": 80.0,
                "total_time_offline_s_extrapolated": 100.0,
                "mae": 2.0e-3,
            }
        },
    }
    sigma_cpu = {
        "meta": {"tree_clean": True},
        "variants": {
            "sigma_official_cpu": {
                "models": {
                    "bert_base": {
                        "measured": False,
                        "total_rounds_extrapolated": 7056,
                        "total_online_gb_1p_extrapolated": 0.825,
                        "total_key_gb_1p_extrapolated": 23.3,
                        "total_time_s_extrapolated": 180.0,
                        "total_time_offline_s_extrapolated": 60.0,
                        "mae": 2.18e-3,
                    }
                }
            }
        },
    }
    fuse_cpu = {
        "meta": {"tree_clean": True},
        "variants": {
            "fusefss_lut16_cpu": {
                "primitives": {
                    "gelu": {
                        "rounds": 1,
                        "online_bytes_per_elem": 2.0,
                        "key_bytes_per_elem": 8.0,
                        "key_bytes_per_elem_unreused": 524328.0,
                        "time_ms": 8.0,
                        "time_offline_s": 2.0,
                        "mae": 7e-5,
                    }
                }
            },
            "fusefss_spline_cpu": {
                "primitives": {
                    "gelu": {
                        "rounds": 1,
                        "online_bytes_per_elem": 4.0,
                        "key_bytes_per_elem": 0.24,
                        "key_bytes_per_elem_unreused": 15608.0,
                        "time_ms": 4000.0,
                        "time_offline_s": 1.0,
                        "mae": 500.0,
                        "mae_interior": 1.1e-4,
                        "corrupt_elems": 5,
                    }
                }
            },
        },
    }
    lbl = "BertBase (1-Block, seq=16)"
    pt_cpu = {
        "metadata": {
            "crypten_tree_clean": True,
            "shaft_tree_clean": True,
        },
        "crypten": {
            "curl": {
                "llm": {lbl: 3500.0},
                "comm": {"llm": {lbl: {"rounds": 116.0, "bytes": 65e6}}},
                "accuracy": {"llm": {lbl: {"mae": 1e-2}}},
            },
            "shaft": {
                "llm": {lbl: 3200.0},
                "comm": {"llm": {lbl: {"rounds": 120.0, "bytes": 169e6}}},
                "accuracy": {"llm": {lbl: {"mae": 1.2e-3}}},
            },
        },
        "prix": {
            "curl_gmw": {
                "_env": env_cpu,
                "llm": {lbl: 875.0},
                "comm": {
                    "llm": {
                        lbl: {
                            "rounds": 105.0,
                            "bytes": 63.8e6,
                            "key_bytes_1p_l128": 80.4e6,
                        }
                    }
                },
                "accuracy": {"llm": {lbl: {"mae": 1e-2}}},
            },
            "curl": {
                "_env": env_cpu,
                "llm": {lbl: 700.0},
                "comm": {
                    "llm": {
                        lbl: {
                            "rounds": 84.0,
                            "bytes": 51.0e6,
                            "key_bytes_1p_l128": 60.0e6,
                        }
                    }
                },
                "accuracy": {"llm": {lbl: {"mae": 1e-2}}},
            },
            "shaft": {
                "_env": env_cpu,
                "llm": {lbl: 400.0},
                "comm": {
                    "llm": {
                        lbl: {
                            "rounds": 215.0,
                            "bytes": 8.0e6,
                            "key_bytes_1p_l128": 59.3e6,
                        }
                    }
                },
                "accuracy": {"llm": {lbl: {"mae": 1.1e-3}}},
            },
            "spline": {
                "_env": env_cpu,
                "llm": {lbl: 250.0},
                "comm": {
                    "llm": {
                        lbl: {
                            "rounds": 41.0,
                            "bytes": 3.1e6,
                            "key_bytes_1p_l128": 42.5e6,
                        }
                    }
                },
                "accuracy": {"llm": {lbl: {"mae": 1.0e-4}}},
            },
        },
    }
    pt_cpu["prix_online"] = {
        mode: {"_env": env_cpu, "llm": {lbl: ms}}
        for mode, ms in (
            ("curl_gmw", 500.0),
            ("curl", 400.0),
            ("shaft", 250.0),
            ("spline", 150.0),
        )
    }
    prix_gpu = {
        k: {**v, "_env": env_gpu}
        for k, v in prix_cpu.items()
        if k in ("spline", "fusefss", "sigma")
    }
    prix_gpu["sigma_paper"] = {
        "_env": env_gpu,
        "models": {
            "bert_base": {
                **prix_cpu["sigma_paper"]["models"]["bert_base"],
                "total_time_s_extrapolated": 1.0,
            }
        },
    }
    prix_gpu["spline"] = {
        **prix_gpu["spline"],
        "models": {
            "bert_base": {
                **prix_cpu["spline"]["models"]["bert_base"],
                "total_time_s_extrapolated": 0.6,
                "total_time_offline_s_extrapolated": 1.5,
            }
        },
    }
    prix_gpu["fusefss"] = {
        **prix_gpu["fusefss"],
        "models": {
            "bert_base": {
                **prix_cpu["fusefss"]["models"]["bert_base"],
                "total_time_s_extrapolated": 0.7,
                "total_time_offline_s_extrapolated": 2.1,
            }
        },
    }
    prix_gpu["sigma"] = {
        **prix_gpu["sigma"],
        "models": {
            "bert_base": {
                **prix_cpu["sigma"]["models"]["bert_base"],
                "total_time_s_extrapolated": 1.6,
            }
        },
    }
    sigma_gpu = {
        "meta": {"tree_clean": True},
        "runs": {
            "bert-base_s128": {
                "variants": {
                    "sigma_official": {
                        "online_time_s_median": 0.8,
                        "online_comm_bytes_P0": 1.6e9,
                        "key_size_bytes_P0": 23.3e9,
                    }
                }
            }
        },
    }
    fuse_gpu = {
        "meta": {"tree_clean": True},
        "variants": {
            "fusefss_official_gpu": {
                "models": {
                    "bert_base": {
                        "time_s": 0.9,
                        "time_offline_s": 3.0,
                        "online_bytes_1p": 0.7e9,
                        "key_bytes_1p": 21.0e9,
                    }
                }
            }
        },
    }

    dec = cfb.compute_decomposition(prix_cpu, sigma_cpu, fuse_cpu, pt_cpu)
    assert set(dec) == {
        "sigma:bert_base",
        "fusefss:gelu",
        "curl:bert_base_16",
        "shaft:bert_base_16",
    }
    # The artifact runs SIGMA's published settings, so its implementation
    # factor is against sigma_paper and the ring change is its own factor.
    sig = dec["sigma:bert_base"]
    assert list(sig) == ["impl", "ring", "prot", "tot"]
    assert sig["impl"]["rounds"] == pytest.approx(7056 / 900)
    assert sig["ring"]["online"] == pytest.approx(0.6 / 0.946)
    # Whole runs are offline + online for every system: the artifact's dealer
    # and PriX's generation of its recorded randomness (`time_offline_s`, which
    # excludes the record run's live pass); each phase alone is reported next
    # to it.
    assert sig["impl"]["time"] == pytest.approx((60.0 + 180.0) / (100 + 80))
    assert sig["prot"]["time"] == pytest.approx((120.0 + 90) / (39 + 26))
    assert sig["impl"]["time_online"] == pytest.approx(180.0 / 80.0)
    assert sig["impl"]["time_offline"] == pytest.approx(60.0 / 100.0)
    for block in dec.values():
        for metric, tot in block["tot"].items():
            parts = [f[metric] for k, f in block.items() if k != "tot"]
            if tot is not None and None not in parts:
                assert np.prod(parts) == pytest.approx(tot)
    # FuseFSS: fresh-mask key and interior MAE of the upstream spline.
    assert dec["fusefss:gelu"]["impl"]["key"] == pytest.approx(15608 / 1064)
    assert dec["fusefss:gelu"]["impl"]["mae"] == pytest.approx(1.1e-4 / 2e-4)
    assert dec["curl:bert_base_16"]["impl"]["time"] == pytest.approx(4.0)
    assert dec["curl:bert_base_16"]["impl"]["key"] is None
    # Against PriX's online phase alone: the artifact's whole run over it.
    assert dec["curl:bert_base_16"]["impl"]["time_online"] == pytest.approx(7.0)
    assert dec["curl:bert_base_16"]["impl"]["time_offline"] is None
    assert dec["curl:bert_base_16"]["cmp"]["rounds"] == pytest.approx(
        105.0 / 84.0
    )
    assert dec["curl:bert_base_16"]["cmp"]["time_offline"] == pytest.approx(
        375.0 / 300.0
    )
    assert dec["curl:bert_base_16"]["prot"]["time_offline"] == pytest.approx(
        300.0 / 100.0
    )
    assert dec["shaft:bert_base_16"]["impl"]["rounds"] == pytest.approx(
        120 / 215
    )

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    p, td = _run_make_tables(
        good_dir,
        {
            "fss_baselines_prix_cpu.json": prix_cpu,
            "sigma_official_cpu.json": sigma_cpu,
            "fusefss_official_cpu.json": fuse_cpu,
            "pytorch_baselines_cpu.json": pt_cpu,
            "fss_baselines_prix_gpu.json": prix_gpu,
            "sigma_official_gpu.json": sigma_gpu,
            "fusefss_official_gpu.json": fuse_gpu,
        },
    )
    assert p.returncode == 0, p.stderr
    tex = (td / "decomp_external.tex").read_text()
    for token in ("SIGMA", "FuseFSS", "Curl", "SHAFT", "Impl."):
        assert token in tex
    assert "SplineX" in tex
    prix_tex = (td / "prix_decomp_external.tex").read_text()
    for token in ("SIGMA", "FuseFSS", "Curl", "SHAFT", "Impl."):
        assert token in prix_tex
    assert "SplineX" not in prix_tex and "deferred shift" not in prix_tex
    assert all(
        r"Official FuseFSS (\texttt{spline}" in line
        for line in prix_tex.splitlines()
        if "spline" in line.lower()
    )
    nums_txt = (td / "numbers.tex").read_text()
    macros = {}
    for line in nums_txt.splitlines():
        if line.startswith(r"\resdef{"):
            k, v = line[len(r"\resdef{") : -1].split("}{", 1)
            macros[k] = v
    assert macros["SysDecompSigmaImplRoundsX"] == "7.8"
    assert macros["SysDecompCurlImplCpuX"] == "4.0"
    assert (
        r"7.8$\times$ / 1.0$\times$ / 1.7$\times$ (\textbf{13.1$\times$})"
        in tex
    )
    assert r"Impl.\ / Ring\ / Prot.\ (Total)" in tex
    for name, want in {
        "DecompSigmaImplRoundsX": "7.8",
        "DecompSigmaRingRoundsX": "1.0",
        "DecompSigmaProtRoundsX": "1.7",
        "DecompSigmaTotRoundsX": "13.1",
        "DecompSigmaRingOnlineX": "0.63",
        "DecompSigmaImplCpuX": "1.3",
        "DecompSigmaTotCpuX": "3.7",
        "DecompSigmaImplCpuOfflineX": "0.60",
        "DecompSigmaProtCpuOnlineX": "3.5",
        "DecompSigmaImplGpuX": "0.80",
        "DecompFuseImplCpuX": "35.7",
        "DecompFuseImplCpuOnlineX": "100",
        "DecompFuseImplCpuOfflineX": "10.0",
        "DecompFuseImplKeyX": "14.7",
        "DecompFuseUnreusedKeyKB": "15.6",
        "DecompFuseModelImplGpuX": "1.4",
        "DecompFuseModelImplGpuOnlineX": "1.3",
        "DecompCurlImplCpuX": "4.0",
        "DecompCurlImplCpuOnlineX": "7.0",
        "DecompCurlCmpRoundsX": "1.2",
        "DecompCurlCmpCpuX": "1.2",
        "DecompCurlProtCpuOnlineX": "2.7",
        "DecompShaftTotCpuOnlineX": "21.3",
        "DecompCurlProtRoundsX": "2.0",
        "DecompShaftImplRoundsX": "0.56",
    }.items():
        assert macros[name] == want, name
    assert "DecompCurlImplKeyX" not in macros  # the artifact reports no keys
    # PriX times in the PyTorch blocks: inline total (offline + online).
    assert r"875.0\,ms (375.0\,ms + 500.0\,ms)" in tex
    assert r"3.50\,s &" in tex  # the artifact has no phases to split
    assert r"240.00\,s (60.00\,s + 180.00\,s)" in tex
    assert r"65.00\,s (39.00\,s + 26.00\,s)" in tex
    assert r"5.00\,s (1.00\,s + 4.00\,s)" in tex
    # No offline time from the SIGMA GPU artifact: the GPU column stays on
    # the online phase for every system of the block.
    assert r"800.0\,ms & $2.2" in tex and r"600.0\,ms & $1.0" in tex
    assert "DecompSigmaImplGpuOfflineX" not in macros
    # The FuseFSS GPU launcher reports its dealer pass, so that block has
    # whole runs; so does a SIGMA GPU entry with parse_sigma_logs' field.
    assert r"3.90\,s (3.00\,s + 900.0\,ms)" in tex
    import tables_fidelity as tf

    rec = tf._model_rec(
        {"online_time_s_median": 0.8, "dealer_time_s_median": 2.0}
    )
    assert rec["total"] == pytest.approx(2.8)
    # PriX entries too: offline (generation of the recorded randomness) adds
    # to online, even when it is shorter than the online phase.
    rec = tf._model_rec({"time_s": 0.3, "time_offline_s": 0.1})
    assert rec["total"] == pytest.approx(0.4)

    # A refused GPU input empties the GPU cells and keeps the CPU table.
    mixed_gpu = {
        **prix_gpu,
        "spline": {
            **prix_gpu["spline"],
            "_env": {**env_gpu, "git": {"commit": "def", "diff_sha256": None}},
        },
    }
    d0 = tmp_path / "mixed_gpu"
    d0.mkdir()
    p_gpu, td_gpu = _run_make_tables(
        d0,
        {
            "fss_baselines_prix_cpu.json": prix_cpu,
            "sigma_official_cpu.json": sigma_cpu,
            "fusefss_official_cpu.json": fuse_cpu,
            "pytorch_baselines_cpu.json": pt_cpu,
            "fss_baselines_prix_gpu.json": mixed_gpu,
            "sigma_official_gpu.json": sigma_gpu,
        },
    )
    assert p_gpu.returncode == 2
    assert "tab:decomp_gpu" in p_gpu.stderr
    nums_gpu = (td_gpu / "numbers.tex").read_text()
    assert "DecompSigmaImplRoundsX" in nums_gpu
    assert "DecompSigmaProtGpuX" not in nums_gpu
    assert "SHAFT" in (td_gpu / "decomp_external.tex").read_text()

    dirty_pt = dict(pt_cpu, metadata={"crypten_tree_clean": False})
    d1 = tmp_path / "dirty_pt"
    d1.mkdir()
    p_bad, td_bad = _run_make_tables(
        d1,
        {
            "fss_baselines_prix_cpu.json": prix_cpu,
            "sigma_official_cpu.json": sigma_cpu,
            "fusefss_official_cpu.json": fuse_cpu,
            "pytorch_baselines_cpu.json": dirty_pt,
        },
    )
    assert p_bad.returncode == 2
    assert "tree_clean" in p_bad.stderr
    assert not (td_bad / "decomp_external.tex").exists()

    mixed_pt = {
        **pt_cpu,
        "prix": {
            **pt_cpu["prix"],
            "spline": {
                **pt_cpu["prix"]["spline"],
                "_env": {
                    **env_cpu,
                    "git": {"commit": "def", "diff_sha256": None},
                },
            },
        },
    }
    d2 = tmp_path / "mixed_pt"
    d2.mkdir()
    p_mix, td_mix = _run_make_tables(
        d2,
        {
            "fss_baselines_prix_cpu.json": prix_cpu,
            "sigma_official_cpu.json": sigma_cpu,
            "fusefss_official_cpu.json": fuse_cpu,
            "pytorch_baselines_cpu.json": mixed_pt,
        },
    )
    assert p_mix.returncode == 2
    assert "mixed code" in p_mix.stderr
    assert not (td_mix / "decomp_external.tex").exists()


def test_pytorch_plain_ref_matches_prix_plaintext_forward():
    """The baselines' float reference equals PriX's on shared weights."""
    import types

    import benchmark_prix_vs_crypten as bpvc

    torch = pytest.importorskip("torch")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from prix.models.bert import BertModel

    model = BertModel(
        vocab_size=16, emb_size=32, seq_len=8, n_heads=4, n_layers=2, full=False
    )

    def mirror(mod, *attrs):
        vals = {a: getattr(mod, a) for a in attrs}
        for name in ("weight", "bias"):
            vals[name] = torch.from_numpy(np.array(getattr(mod, name)))
        return types.SimpleNamespace(**vals)

    layers = []
    for layer in model.encoder.layer:
        sa, so = layer.attention.self, layer.attention.output
        layers.append(
            types.SimpleNamespace(
                attention=types.SimpleNamespace(
                    self=types.SimpleNamespace(
                        n_heads=sa.n_heads,
                        head_size=sa.head_size,
                        query=mirror(sa.query),
                        key=mirror(sa.key),
                        value=mirror(sa.value),
                    ),
                    output=types.SimpleNamespace(
                        dense=mirror(so.dense),
                        LayerNorm=mirror(so.LayerNorm, "eps"),
                    ),
                ),
                intermediate=types.SimpleNamespace(
                    dense=mirror(layer.intermediate.dense)
                ),
                output=types.SimpleNamespace(
                    dense=mirror(layer.output.dense),
                    LayerNorm=mirror(layer.output.LayerNorm, "eps"),
                ),
            )
        )
    twin = types.SimpleNamespace(
        full=False, encoder=types.SimpleNamespace(layer=layers)
    )
    x = np.random.RandomState(0).uniform(-1, 1, (1, 8, 32)).astype(np.float32)
    got = bpvc._pytorch_plain_ref(twin, torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(got, np.asarray(model(x)), atol=2e-5)

    with pytest.raises(NotImplementedError):
        bpvc._pytorch_plain_ref(types.SimpleNamespace(full=True), None)


_LISTING_DRIVER = """
import json
import sys

import numpy as np
import torch

import listing_left
import listing_right
import prix
from listing_left import infer_torch

if __name__ == "__main__":
    rs = np.random.RandomState(0)
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.GELU(),
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 4),
    ).eval()
    x_cal = rs.uniform(-1, 1, (8, 8)).astype(np.float32)
    x_in = rs.uniform(-1, 1, (2, 8)).astype(np.float32)
    ref = net(torch.from_numpy(x_in)).detach().numpy()
    err = {}

    def check(name, got, want):
        err[name] = float(np.abs(np.asarray(got) - np.asarray(want)).max())

    # The left listing's own sweep over presets, with each result checked.
__SWEEP__

    params = {
        "w": rs.uniform(-0.5, 0.5, (8, 4)).astype(np.float32),
        "b": np.zeros(4, np.float32),
    }
    y = prix.run(listing_left.infer_jax, params, x_in, x_in, world_size=2)
    check("jax", y, listing_left.apply(params, x_in))

    x_blk = rs.uniform(-1, 1, (1, 4, 32)).astype(np.float32)
    check("block", *prix.run(listing_right.run_block, x_blk, world_size=2))

    x_b = rs.uniform(0, 1, (4, 784)).astype(np.float32)
    y_b = np.eye(10, dtype=np.float32)[[1, 3, 5, 7]]
    loss = prix.run(listing_right.train_step, x_b, y_b, world_size=2)
    err["loss"] = float(np.asarray(loss))
    json.dump(err, open(sys.argv[1], "w"))
"""


def test_paper_api_listings_run(tmp_path):
    """The code listings of the paper's API figure run as printed.

    Both listings become modules (party workers must be importable), the left
    one's preset sweep runs on a small PyTorch model, and every function they
    define is called under `prix.run` and checked against plaintext.
    """
    import ast
    import json
    import re
    import subprocess
    import textwrap

    pytest.importorskip("torch")
    tex = open(os.path.join(ROOT, "paper", "system.tex")).read()
    left, right = re.findall(
        r"\\begin\{lstlisting\}\[style=pythonstyle\]\n(.*?)\\end\{lstlisting\}",
        tex,
        re.S,
    )
    tree = ast.parse(left)
    sweep = [n for n in tree.body if isinstance(n, ast.For)]
    assert len(sweep) == 1 and "prix.run(infer_torch" in ast.unparse(sweep[0])
    tree.body = [n for n in tree.body if not isinstance(n, ast.For)]
    (tmp_path / "listing_left.py").write_text(ast.unparse(tree) + "\n")
    # A worker for the right listing's Block, which the figure only defines.
    (tmp_path / "listing_right.py").write_text(
        right
        + textwrap.dedent(
            """

            def run_block(x):
                block = Block(d=32, h=4, ffn=64)
                ref = block(x)
                block.make_private(src=1)
                return ref, block(prix.array(x, src=0)).reconstruct()
            """
        )
    )
    sweep_src = ast.unparse(sweep[0]) + "\n    check(mode, y, ref)"
    (tmp_path / "driver.py").write_text(
        _LISTING_DRIVER.replace("__SWEEP__", textwrap.indent(sweep_src, "    "))
    )
    out = tmp_path / "err.json"
    p = subprocess.run(
        [sys.executable, str(tmp_path / "driver.py"), str(out)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(tmp_path), ROOT]),
            "JAX_PLATFORMS": "cpu",
        },
    )
    assert p.returncode == 0, p.stderr[-3000:]
    err = json.loads(out.read_text())
    # Fixed-point tolerances per preset on a 2-layer MLP with a LayerNorm.
    tol = {
        "step": 1e-2,
        "sigma": 5e-2,
        "curl": 0.1,
        "shaft": 5e-2,
        "jax": 2e-3,
        "block": 5e-3,
    }
    assert set(err) == {*tol, "loss"}
    for name, bound in tol.items():
        assert err[name] < bound, (name, err[name])
    # Ten classes at initialization: cross-entropy near ln(10).
    assert abs(err["loss"] - np.log(10)) < 0.5


def test_multidevice_tables_and_oom_row(tmp_path, monkeypatch):
    """Verify multidevice_tables renders OOM/TP/DP rows and MultiDev* macros."""
    import make_tables as mt

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "REFUSED", [])

    env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h_spline",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
    }
    sample = {
        "_env": env,
        "spline": {
            "_env": env,
            "tp_infer": {
                "model": "qwen3_8b",
                "share_gb_total": 62.4,
                "_env": env,
                "runs": {
                    "1": {
                        "tp_degree": 1,
                        "status": "oom",
                        "est_mem_gb_per_chip": 124.8,
                        "_env": env,
                    },
                    "4": {
                        "tp_degree": 4,
                        "status": "ok",
                        "est_mem_gb_per_chip": 31.2,
                        "time_s": 12.0,
                        "tokens_per_min": 640.0,
                        "rounds": 1440,
                        "online_mb": 420.0,
                        "speedup_vs_base": 1.0,
                        "_env": env,
                    },
                    "8": {
                        "tp_degree": 8,
                        "status": "ok",
                        "est_mem_gb_per_chip": 15.6,
                        "time_s": 6.4,
                        "tokens_per_min": 1200.0,
                        "rounds": 1440,
                        "online_mb": 420.0,
                        "speedup_vs_base": 1.875,
                        "_env": env,
                    },
                },
            },
            "dp_train": {
                "model": "bert_small",
                "_env": env,
                "regimes": {
                    "lora": {
                        "1": {
                            "dp_degree": 1,
                            "global_batch": 4,
                            "step_time_s": 2.0,
                            "tokens_per_min": 7680.0,
                            "rounds": 320,
                            "online_mb": 85.0,
                            "throughput_scale_vs_dp1": 1.0,
                            "_env": env,
                        },
                        "4": {
                            "dp_degree": 4,
                            "global_batch": 16,
                            "step_time_s": 2.2,
                            "tokens_per_min": 27927.0,
                            "rounds": 320,
                            "online_mb": 340.0,
                            "throughput_scale_vs_dp1": 3.636,
                            "_env": env,
                        },
                    }
                },
            },
        },
    }
    assert mt.multidevice_tables(sample) is True
    tex = (tmp_path / "multidevice.tex").read_text()
    assert "OOM" in tex
    assert r"qwen3\_8b" in tex
    assert r"bert\_small" in tex
    assert mt.MACROS["MultiDevTpModel"] == r"\texttt{qwen3\_8b}"
    assert mt.MACROS["MultiDevTpShareGB"] == "62.4"
    assert mt.MACROS["MultiDevTpMaxDeg"] == "8"
    assert mt.MACROS["MultiDevTpMaxTokMin"] == "1,200.0"
    assert mt.MACROS["MultiDevTpMaxSpeedupX"] == "1.88"
    assert mt.MACROS["MultiDevTpRounds"] == "1,440"
    assert mt.MACROS["MultiDevDpModel"] == r"\texttt{bert\_small}"
    assert mt.MACROS["MultiDevDpMaxDeg"] == "4"
    assert mt.MACROS["MultiDevDpMaxTokMin"] == "27,927"
    assert mt.MACROS["MultiDevDpMaxScaleX"] == "3.64"
    assert mt.MACROS["MultiDevDpRounds"] == "320"


def test_step_multidevice_ladder_table_and_gqa_params(tmp_path, monkeypatch):
    """Verify GQA parameter counts and `step_multidevice.tex` ladder output."""
    sys.path.insert(0, BENCH)
    import benchmark_multidevice as bm
    import make_tables as mt

    q8 = bm.estimate_tp_model_params(bm.TP_INFER_MODELS["qwen3_8b"])
    g27 = bm.estimate_tp_model_params(bm.TP_INFER_MODELS["gemma2_27b"])
    l70 = bm.estimate_tp_model_params(bm.TP_INFER_MODELS["llama3_70b"])
    assert 6.8e9 < q8 < 7.2e9
    assert 25.5e9 < g27 < 26.5e9
    assert 68.0e9 < l70 < 69.0e9

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "REFUSED", [])

    env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h_step",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
    }
    sample = {
        "_env": env,
        "step": {
            "_env": env,
            "tp_infer": {
                "model": "qwen3_8b",
                "param_count": q8,
                "_env": env,
                "runs": {
                    "1": {
                        "tp_degree": 1,
                        "status": "oom",
                        "param_count": q8,
                        "est_mem_gb_per_chip": 55.6,
                        "_env": env,
                    },
                    "8": {
                        "tp_degree": 8,
                        "status": "ok",
                        "param_count": q8,
                        "est_mem_gb_per_chip": 6.95,
                        "time_s": 8.2,
                        "tokens_per_min": 936.6,
                        "rounds": 3456,
                        "online_mb": 1420.0,
                        "speedup_vs_base": 1.0,
                        "_env": env,
                    },
                },
            },
            "tp_ladder": {
                "qwen3_8b": {
                    "model": "qwen3_8b",
                    "param_count": q8,
                    "_env": env,
                    "runs": {
                        "8": {
                            "tp_degree": 8,
                            "status": "ok",
                            "param_count": q8,
                            "est_mem_gb_per_chip": 6.95,
                            "time_s": 8.2,
                            "tokens_per_min": 936.6,
                            "rounds": 3456,
                            "online_mb": 1420.0,
                            "_env": env,
                        }
                    },
                },
                "llama3_70b": {
                    "model": "llama3_70b",
                    "param_count": l70,
                    "_env": env,
                    "runs": {
                        "8": {
                            "tp_degree": 8,
                            "status": "ok",
                            "param_count": l70,
                            "est_mem_gb_per_chip": 68.45,
                            "time_s": 42.0,
                            "tokens_per_min": 182.9,
                            "rounds": 7680,
                            "online_mb": 8400.0,
                            "_env": env,
                        }
                    },
                },
            },
        },
    }
    assert mt.multidevice_tables(sample) is True
    step_tex = (tmp_path / "step_multidevice.tex").read_text()
    assert "Qwen3-8B" in step_tex
    assert "Llama-3-70B" in step_tex
    assert "68.5B" in step_tex
    assert "OOM" in step_tex
    assert step_tex.count("Qwen3-8B") == 2  # tp=1 + tp=8, ladder deduped
    assert mt.MACROS["StepMultiDevMaxModel"] == "Llama-3-70B"
    assert mt.MACROS["StepMultiDevMaxParamsB"] == "68.5"
    assert mt.MACROS["StepMultiDevMaxOnlineGB"] == "8.40"


def test_run_studies_trimmed_stages_and_gpu_flags():
    """Verify study script syntax, trimmed STAGES_ALL, and mode flags."""
    import re
    import subprocess

    for name in ("run_studies.sh", "run_network.sh", "run_glue_full.sh"):
        subprocess.run(["bash", "-n", os.path.join(BENCH, name)], check=True)

    sh_path = os.path.join(BENCH, "run_studies.sh")
    src = open(sh_path).read()

    m = re.search(r'^STAGES_ALL="([^"]+)"', src, re.M)
    assert m is not None
    stages = m.group(1).split()
    for dropped in (
        "moe",
        "training_mnist",
        "ring_sweep",
        "accuracy",
        "embedding",
        "modern",
        "glue_subset1000",
        "multihost",
        "prg",
    ):
        assert dropped not in stages
    for kept in (
        "smoke",
        "fss_main",
        "throughput",
        "dealer",
        "ablation",
        "glue_full",
        "training_finetune",
        "trunc_failure",
        "real_weights",
        "range",
        "llm_fidelity",
        "baselines",
        "fss_baselines",
        "network",
        "crypten",
        "multidevice",
        "tables",
    ):
        assert kept in stages

    tput_fn = re.search(r"^stage_throughput\(\) \{.*?^\}", src, re.M | re.S)
    assert tput_fn is not None
    assert (
        '--device "$DEVICE" --modes spline,step --nets lan,wan'
        in tput_fn.group(0)
    )

    ft_fn = re.search(
        r"^stage_training_finetune\(\) \{.*?^\}", src, re.M | re.S
    )
    assert ft_fn is not None
    assert "--models bert_small --modes spline,sigma,step" in ft_fn.group(0)
    assert "--net wan" in ft_fn.group(0)
    assert "--iters 3" in ft_fn.group(0)

    dealer_fn = re.search(r"^stage_dealer\(\) \{.*?^\}", src, re.M | re.S)
    assert dealer_fn is not None
    assert "--modes spline,sigma,wave,step,curl" in dealer_fn.group(0)
    assert re.search(r"^stage_hardware\(\) \{", src, re.M) is not None
    assert re.search(r"^stage_compile\(\) \{", src, re.M) is not None

    abl_fn = re.search(r"^stage_ablation\(\) \{.*?^\}", src, re.M | re.S)
    assert abl_fn is not None
    assert "--skip-sublayers --repeats 5 --sessions 3" in abl_fn.group(0)
    assert "glue_ablation" not in abl_fn.group(0)

    mdev_fn = re.search(r"^stage_multidevice\(\) \{.*?^\}", src, re.M | re.S)
    assert mdev_fn is not None
    assert '--modes "${MULTIDEV_MODES:-sigma,spline}"' in mdev_fn.group(0)

    cry_fn = re.search(r"^stage_crypten\(\) \{.*?^\}", src, re.M | re.S)
    assert cry_fn is not None
    assert "baselines/third_party/curl" in cry_fn.group(0)

    fb_fn = re.search(r"^stage_fss_baselines\(\) \{.*?^\}", src, re.M | re.S)
    assert fb_fn is not None
    assert "_wait_load" in fb_fn.group(0)

    net_src = open(os.path.join(BENCH, "run_network.sh")).read()
    assert "PROFILES=${PROFILES:-local lan wan}" in net_src
    assert "MODELS=${MODELS:-bert_base}" in net_src
    assert "--online-only" in net_src

    glue_src = open(os.path.join(BENCH, "run_glue_full.sh")).read()
    assert "PER_LAYER_ALL=${PER_LAYER_ALL:-1}" in glue_src
    assert "LENGTH_BUCKET=${LENGTH_BUCKET:-32}" in glue_src
    assert "MODEL_MAX_SAMPLES=${MODEL_MAX_SAMPLES-}" in glue_src
    assert "VARIANTS=${VARIANTS:-spline,step}" in glue_src
    assert (
        re.search(
            r"^\s*MODEL_MAX_SAMPLES=",
            glue_src[: glue_src.index('if [ "$SMOKE" = "1" ]')],
            re.M,
        )
        is None
    )

    bg_src = open(os.path.join(BENCH, "benchmark_glue.py")).read()
    assert '"--timeout"' in bg_src
    assert "timeout=args.timeout" in bg_src
    m_to = re.search(
        r'"--timeout",\s*type=float,\s*default=([^,\n]+)', bg_src, re.S
    )
    assert m_to is not None
    assert float(eval(m_to.group(1), {"__builtins__": {}})) > 600.0


def test_hardware_and_compile_tables(tmp_path):
    """make_tables renders hardware.tex and compile.tex with provenance."""
    env_cpu = {
        "git": {"commit": "deadbeef", "diff_sha256": None, "dirty": False},
        "cfg_hash": "hw_cpu",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
        "host": {"cpu": "TestCPU", "backend": "cpu"},
    }
    env_tpu = {
        **env_cpu,
        "cfg_hash": "hw_tpu",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
        "host": {"cpu": "TestTPU", "backend": "tpu"},
    }
    hw_cpu = {
        "_meta": {
            "bench": "hardware",
            "device": "cpu",
            "label": "CPU",
            "matmul_impl": "f64",
            "all_bit_exact": True,
        },
        "matmuls": {
            "ffn_up": {
                "ring_ms": 12.5,
                "f32_ms": 2.5,
                "overhead_x": 5.0,
                "bit_exact": True,
                "impl": "f64",
            }
        },
        "block": {
            "mode": "sigma",
            "block_time_s": 0.68,
            "mae": 0.00027,
            "_env": env_cpu,
        },
        "_env": env_cpu,
    }
    hw_tpu = {
        "_meta": {
            "bench": "hardware",
            "device": "tpu",
            "label": "TPU v5e",
            "matmul_impl": "int8",
            "all_bit_exact": True,
        },
        "matmuls": {
            "ffn_up": {
                "ring_ms": 1.2,
                "f32_ms": 0.4,
                "overhead_x": 3.0,
                "bit_exact": True,
                "impl": "int8",
            }
        },
        "block": {
            "mode": "sigma",
            "block_time_s": 0.14,
            "mae": 0.00027,
            "_env": env_tpu,
        },
        "hetero_cpu": {
            "block_time_s": 0.45,
            "mae": 0.00027,
            "_env": {**env_tpu, "cfg_hash": "hw_tpu_cpu"},
        },
        "_env": env_tpu,
    }
    comp_doc = {
        "_meta": {"bench": "compile", "device": "cpu", "label": "CPU"},
        "runs": {
            "spline/bert_base": {
                "mode": "spline",
                "model": "bert_base",
                "cold_s": 18.4,
                "warm_cache_s": 2.3,
                "steady_s": 0.69,
                "cache_speedup_x": 8.0,
                "cache_mb": 42.5,
                "_env": env_cpu,
            },
            "step/bert_base": {
                "mode": "step",
                "model": "bert_base",
                "cold_s": 16.0,
                "warm_cache_s": 2.0,
                "steady_s": 0.88,
                "cache_speedup_x": 8.0,
                "cache_mb": 38.0,
                "_env": env_cpu,
            },
        },
        "_env": env_cpu,
    }
    p, td = _run_make_tables(
        tmp_path,
        {
            "hardware_cpu_test.json": hw_cpu,
            "hardware_tpu_test.json": hw_tpu,
            "compile_cpu_test.json": comp_doc,
        },
    )
    assert p.returncode == 0, p.stderr
    hw_tex = (td / "hardware.tex").read_text()
    assert "CPU" in hw_tex and "TPU v5e" in hw_tex and "+ CPU" not in hw_tex
    assert r"\texttt{int8}" in hw_tex and r"\texttt{f64}" in hw_tex
    assert r"\textbf{Block (\texttt{sigma}, s)}" in hw_tex
    assert not (td / "compile.tex").exists()
    prix_comp_tex = (td / "prix_compile.tex").read_text()
    assert (
        r"\texttt{step}" in prix_comp_tex
        and r"\texttt{bert\_base}" in prix_comp_tex
    )
    assert r"\texttt{spline}" not in prix_comp_tex
    nums = (td / "numbers.tex").read_text()
    assert r"\resdef{HwTpuBlockS}{0.14}" in nums
    assert "HwTpuHeteroBlockS" not in nums
    assert r"\resdef{CompileSplineBertBaseSpeedupX}{8.0}" in nums


def test_hardware_and_compile_tables_multi_backend_and_multi_gpu(tmp_path):
    """Multi-GPU (same device) and multi-backend compile tables stay unique."""
    base_git = {"commit": "deadbeef", "diff_sha256": None, "dirty": False}
    env_cpu = {
        "git": base_git,
        "cfg_hash": "hw_cpu",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
        "host": {"cpu": "TestCPU", "backend": "cpu"},
    }
    env_l4 = {
        "git": base_git,
        "cfg_hash": "hw_l4",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
        "host": {"cpu": "TestCPU", "backend": "gpu"},
    }
    env_a100 = {
        "git": base_git,
        "cfg_hash": "hw_a100",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
        "host": {"cpu": "TestCPU", "backend": "gpu"},
    }

    def _hw(label, impl, bt, env):
        return {
            "_meta": {
                "bench": "hardware",
                "device": "cuda",
                "label": label,
                "matmul_impl": impl,
                "all_bit_exact": True,
            },
            "matmuls": {
                "ffn_up": {
                    "ring_ms": 2.0,
                    "f32_ms": 0.5,
                    "overhead_x": 4.0,
                    "bit_exact": True,
                    "impl": impl,
                }
            },
            "block": {"block_time_s": bt, "mae": 0.00027, "_env": env},
            "_env": env,
        }

    def _comp(dev, label, cold, warm, env):
        return {
            "_meta": {"bench": "compile", "device": dev, "label": label},
            "runs": {
                "spline/bert_base": {
                    "mode": "spline",
                    "model": "bert_base",
                    "cold_s": cold,
                    "warm_cache_s": warm,
                    "steady_s": 0.5,
                    "cache_speedup_x": cold / warm,
                    "cache_mb": 32.0,
                    "_env": env,
                },
                "step/bert_base": {
                    "mode": "step",
                    "model": "bert_base",
                    "cold_s": cold,
                    "warm_cache_s": warm,
                    "steady_s": 0.5,
                    "cache_speedup_x": cold / warm,
                    "cache_mb": 32.0,
                    "_env": env,
                },
            },
            "_env": env,
        }

    p, td = _run_make_tables(
        tmp_path,
        {
            "hardware_gpu_l4.json": _hw("NVIDIA L4", "int8", 0.19, env_l4),
            "hardware_gpu_a100.json": _hw("NVIDIA A100", "f64", 0.11, env_a100),
            "compile_cpu_test.json": _comp("cpu", "CPU", 18.4, 2.3, env_cpu),
            "compile_gpu_test.json": _comp(
                "cuda", "NVIDIA L4", 24.0, 1.5, env_l4
            ),
        },
    )
    assert p.returncode == 0, p.stderr
    hw_tex = (td / "hardware.tex").read_text()
    assert "NVIDIA L4" in hw_tex and "NVIDIA A100" in hw_tex
    assert not (td / "compile.tex").exists()
    comp_tex = (td / "prix_compile.tex").read_text()
    assert r"\textbf{Backend}" in comp_tex
    assert "CPU" in comp_tex and "NVIDIA L4" in comp_tex
    nums = (td / "numbers.tex").read_text()
    assert r"\resdef{HwNvidiaLFourBlockS}{0.19}" in nums
    assert r"\resdef{HwNvidiaAOneZeroZeroBlockS}{0.11}" in nums
    assert r"\resdef{CompileCpuSplineBertBaseSpeedupX}{8.0}" in nums
    assert r"\resdef{CompileCudaSplineBertBaseSpeedupX}{16.0}" in nums
    assert r"\resdef{CompileSplineBertBaseSpeedupX}{8.0}" in nums


def test_hardware_and_compile_tables_per_backend_provenance(tmp_path):
    """Separate backend files may come from different clean commits; mixed
    commits within a single backend file are still refused.
    """
    env_cpu = {
        "git": {"commit": "aaaa1111", "diff_sha256": None, "dirty": False},
        "cfg_hash": "hw_cpu",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
        "host": {"cpu": "TestCPU", "backend": "cpu"},
    }
    env_tpu = {
        "git": {"commit": "bbbb2222", "diff_sha256": None, "dirty": False},
        "cfg_hash": "hw_tpu",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
        "host": {"cpu": "TestTPU", "backend": "tpu"},
    }

    def _hw(dev, lbl, impl, env, hetero_env=None):
        doc = {
            "_meta": {
                "bench": "hardware",
                "device": dev,
                "label": lbl,
                "matmul_impl": impl,
                "all_bit_exact": True,
            },
            "matmuls": {
                "ffn_up": {
                    "ring_ms": 1.0,
                    "f32_ms": 0.5,
                    "overhead_x": 2.0,
                    "impl": impl,
                }
            },
            "block": {"block_time_s": 0.5, "mae": 1e-4, "_env": env},
            "_env": env,
        }
        if hetero_env is not None:
            doc["hetero_cpu"] = {
                "block_time_s": 2.0,
                "mae": 1e-4,
                "_env": hetero_env,
            }
        return doc

    def _comp(dev, lbl, env):
        return {
            "_meta": {"bench": "compile", "device": dev, "label": lbl},
            "runs": {
                "sigma/bert_base": {
                    "mode": "sigma",
                    "model": "bert_base",
                    "cold_s": 10.0,
                    "warm_cache_s": 2.0,
                    "steady_s": 0.5,
                    "cache_speedup_x": 5.0,
                    "cache_mb": 16.0,
                    "_env": env,
                }
            },
            "_env": env,
        }

    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    p, td = _run_make_tables(
        ok_dir,
        {
            "hardware_cpu.json": _hw("cpu", "CPU", "f64", env_cpu),
            "hardware_tpu.json": _hw("tpu", "TPU v5e", "int8", env_tpu),
            "compile_cpu.json": _comp("cpu", "CPU", env_cpu),
            "compile_tpu.json": _comp("tpu", "TPU v5e", env_tpu),
        },
    )
    assert p.returncode == 0, p.stderr
    assert "CPU" in (td / "hardware.tex").read_text()
    assert "TPU v5e" in (td / "hardware.tex").read_text()
    assert "TPU v5e" in (td / "prix_compile.tex").read_text()

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad_comp = _comp("tpu", "TPU v5e", env_tpu)
    bad_comp["runs"]["step/bert_base"] = {
        **bad_comp["runs"]["sigma/bert_base"],
        "mode": "step",
        "_env": env_cpu,
    }
    p_bad, td_bad = _run_make_tables(
        bad_dir,
        {
            "compile_tpu.json": bad_comp,
        },
    )
    assert p_bad.returncode == 2
    assert "mixed code" in p_bad.stderr
    assert not (td_bad / "prix_compile.tex").exists()


def test_hardware_tables_apple_silicon_metal_and_accelerate(
    tmp_path, monkeypatch
):
    """Apple Silicon Accelerate + Metal rows preserve CPU macros and order."""
    import types

    import provenance as prov

    monkeypatch.setattr(prov.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        prov.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(stdout="Apple M2 Pro\n"),
    )
    orig_open = open

    def _no_cpuinfo(path, *a, **kw):
        if str(path) == "/proc/cpuinfo":
            raise FileNotFoundError(path)
        return orig_open(path, *a, **kw)

    monkeypatch.setattr("builtins.open", _no_cpuinfo)
    assert prov.cpu_model() == "Apple M2 Pro"
    assert prov.cpu_slug() == "apple_m2_pro"
    monkeypatch.undo()

    env_cpu = {
        "git": {"commit": "aaaa1111", "diff_sha256": None, "dirty": False},
        "cfg_hash": "hw_cpu",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
        "cpu": "AMD EPYC 7B13",
        "backend": "cpu",
    }
    env_acc = {
        **env_cpu,
        "git": {"commit": "cccc3333", "diff_sha256": None, "dirty": False},
        "cfg_hash": "hw_acc",
        "cpu": "Apple M2 Pro",
    }
    env_metal = {
        **env_acc,
        "cfg_hash": "hw_metal",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
    }

    def _hw(dev, lbl, impl, bt, env):
        return {
            "_meta": {
                "bench": "hardware",
                "device": dev,
                "label": lbl,
                "matmul_impl": impl,
                "all_bit_exact": True,
            },
            "matmuls": {
                "ffn_up": {
                    "ring_ms": 2.0,
                    "f32_ms": 0.5,
                    "overhead_x": 4.0,
                    "bit_exact": True,
                    "impl": impl,
                }
            },
            "block": {"block_time_s": bt, "mae": 1e-4, "_env": env},
            "_env": env,
        }

    def _comp(dev, lbl, cold, warm, env):
        return {
            "_meta": {"bench": "compile", "device": dev, "label": lbl},
            "runs": {
                "sigma/bert_base": {
                    "mode": "sigma",
                    "model": "bert_base",
                    "cold_s": cold,
                    "warm_cache_s": warm,
                    "steady_s": 0.5,
                    "cache_speedup_x": cold / warm,
                    "cache_mb": 2.0,
                    "_env": env,
                }
            },
            "_env": env,
        }

    p, td = _run_make_tables(
        tmp_path,
        {
            "hardware_cpu_amd.json": _hw("cpu", "cpu", "f64", 1.34, env_cpu),
            "hardware_accelerate_apple_m2_pro.json": _hw(
                "cpu", "M2 Pro (Accelerate)", "accelerate", 1.10, env_acc
            ),
            "hardware_metal_apple_m2_pro.json": _hw(
                "metal", "M2 Pro (Metal)", "msl_u64", 0.95, env_metal
            ),
            "compile_cpu_amd.json": _comp("cpu", "cpu", 20.0, 10.0, env_cpu),
            "compile_accelerate_apple_m2_pro.json": _comp(
                "cpu", "M2 Pro (Accelerate)", 12.0, 4.0, env_acc
            ),
            "compile_metal_apple_m2_pro.json": _comp(
                "metal", "M2 Pro (Metal)", 15.0, 5.0, env_metal
            ),
        },
    )
    assert p.returncode == 0, p.stderr
    hw_tex = (td / "hardware.tex").read_text()
    assert hw_tex.index("CPU EPYC 7B13 &") < hw_tex.index("M2 Pro Accelerate")
    assert hw_tex.index("M2 Pro Accelerate") < hw_tex.index("M2 Pro Metal")
    comp_tex = (td / "prix_compile.tex").read_text()
    assert comp_tex.index("CPU EPYC 7B13 &") < comp_tex.index(
        "M2 Pro Accelerate"
    )
    assert comp_tex.index("M2 Pro Accelerate") < comp_tex.index("M2 Pro Metal")
    nums = (td / "numbers.tex").read_text()
    assert r"\resdef{HwCpuBlockS}{1.34}" in nums
    assert r"\resdef{HwMTwoProAccelerateBlockS}{1.10}" in nums
    assert r"\resdef{HwMetalBlockS}{0.95}" in nums
    assert r"\resdef{CompileSigmaBertBaseSpeedupX}{2.0}" in nums
    assert r"\resdef{CompileMetalSigmaBertBaseSpeedupX}{3.0}" in nums
    assert not (td / "step_hardware.tex").exists()


def test_benchmark_hardware_run_hardware_isolates_matmuls(monkeypatch):
    """run_hardware must probe ring matmuls in a child and set PRG pre-init."""
    import json
    from types import SimpleNamespace

    import benchmark_hardware as bh

    monkeypatch.setattr(
        bh,
        "_bench_ring_matmuls",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("ring matmuls must not initialize JAX in parent")
        ),
    )
    sub_calls = []

    def _fake_sub(cmd, **kwargs):
        sub_calls.append(cmd)
        payload = {
            "matmuls": {"ffn_up": {"ring_ms": 1.0, "bit_exact": True}},
            "all_exact": True,
            "impl": "f64",
        }
        return SimpleNamespace(stdout=json.dumps(payload) + "\n")

    run_calls = []

    def _fake_run(fn, mode, prg_ov, device):
        run_calls.append((fn, mode, dict(prg_ov), device))
        return {"block_time_s": 0.5, "mae": 1e-4, "_env": {"prg": {}}}

    monkeypatch.setattr(bh.subprocess, "run", _fake_sub)
    monkeypatch.setattr(bh, "_run_with_mode_and_prg", _fake_run)

    args = SimpleNamespace(
        device="cpu",
        label="CPU",
        mode="spline",
        model="bert_base",
        repeats=1,
        matmul_repeats=2,
        online_only=True,
        hetero_cpu=False,
        smoke=True,
        prng="chacha12",
        fss_prg="auto",
        max_load=2.0,
        ignore_load=True,
    )
    res = bh.run_hardware(args)
    assert len(sub_calls) == 1
    assert "--_child-matmuls" in sub_calls[0]
    assert "--smoke" in sub_calls[0]
    assert len(run_calls) == 1
    _, mode, prg_ov, dev = run_calls[0]
    assert mode == "spline"
    assert prg_ov == {"mpc.prng": "chacha12", "mpc.fss_prg": "auto"}
    assert dev == "cpu"
    assert res["_meta"]["all_bit_exact"] is True


def test_benchmark_embedding_models_and_analytical_costs():
    """Verify benchmark_embedding defines models, presets, and cost formulas."""
    import benchmark_embedding as be

    from prix.step.embedding import f2_embed_online_bytes
    from prix.step.embedding import f2_embed_preproc_bits

    assert set(be.METHOD_PRESETS) == {"fss", "f2", "arithmetic"}
    for key in (
        "tiny",
        "bert_base",
        "smollm2_135m",
        "gpt2",
        "llama3_1b",
        "qwen3_06b",
        "gemma3_270m",
    ):
        v, d, label = be.MODELS[key]
        assert v >= 1 and d >= 1 and label

    # Gemma-3-270M: V = 262144 -> J = 18; FSS key = 16*(18+1) = 304 B/tok vs
    # arithmetic 8*(262144+1) = 2,097,160 B/tok.
    c_fss = be.analytical_costs(
        "fss", 262144, 128, private_table=False, embed_dim=640
    )
    c_f2 = be.analytical_costs(
        "f2", 262144, 128, private_table=False, embed_dim=640
    )
    c_ar = be.analytical_costs(
        "arithmetic", 262144, 128, private_table=False, embed_dim=640
    )
    assert c_fss["dpf_bits"] == 18
    assert c_fss["expected_rounds"] == 1 and c_ar["expected_rounds"] == 1
    assert c_fss["expected_online_bytes_1p"] == 128 * 8
    assert c_ar["expected_online_bytes_1p"] == ((128 * 18 + 63) // 64) * 8
    assert c_fss["one_hot_key_bytes_1p_l128"] == 128 * 16 * 19
    assert c_ar["one_hot_key_bytes_1p_l128"] == 128 * 8 * 262145
    assert c_f2["expected_rounds"] == 3
    assert (
        c_f2["expected_online_bytes_1p"]
        == (f2_embed_online_bytes(128, 262144, 640, 20, False, True)[1])
    )
    assert c_f2["one_hot_key_bytes_1p_l128"] == (
        f2_embed_preproc_bits(128, 262144, 640, 20, False, True) // 8
    )

    c_priv = be.analytical_costs(
        "fss", 256, 4, private_table=True, embed_dim=64
    )
    assert c_priv["expected_rounds"] == 2
    assert c_priv["expected_online_bytes_1p"] == 4 * 8 + 4 * 256 * 8

    # OOM guard cleanly skips oversized `(model, table, seq_len)` cases without
    # spawning party processes when `max_mem_gb` is below the estimate.
    skipped = be.run_benchmark(
        methods=["fss"],
        models=["llama3_8b"],
        tables=["private"],
        seq_lens=[128],
        max_mem_gb=1.0,
    )
    case = skipped["methods"]["fss"]["models"]["llama3_8b"]["cases"][
        "private_L128"
    ]
    assert case["skipped_oom_guard"] is True
    assert case["estimated_peak_gb"] > 1.0


def test_benchmark_embedding_online_dealer_smoke():
    """Verify benchmark_embedding runs under the default online dealer."""
    import benchmark_embedding as be
    import provenance as p

    out = be.run_benchmark(
        methods=["fss", "f2", "arithmetic"],
        models=["tiny"],
        tables=["public", "private"],
        seq_lens=[1, 4],
        batch_size=1,
        repeats=1,
        dealer_mode="online",
        online_only=False,
    )
    for method in ("fss", "f2", "arithmetic"):
        mres = out["methods"][method]
        assert mres["_env"]["simulated_dealer"] is False
        ok, _ = p.env_prg_secure(mres["_env"])
        assert ok is True
        cases = mres["models"]["tiny"]["cases"]
        for seq_len in (1, 4):
            pub = cases[f"public_L{seq_len}"]
            priv = cases[f"private_L{seq_len}"]
            exp_pub = be.analytical_costs(
                method, 256, seq_len, False, embed_dim=64
            )
            exp_priv = be.analytical_costs(
                method, 256, seq_len, True, embed_dim=64
            )
            assert pub["rounds"] == exp_pub["expected_rounds"]
            assert pub["online_bytes_1p"] == exp_pub["expected_online_bytes_1p"]
            assert (
                pub["key_bytes_1p_l128"] == exp_pub["one_hot_key_bytes_1p_l128"]
            )
            assert pub["mae"] < 1e-3
            assert priv["rounds"] == exp_priv["expected_rounds"]
            assert (
                priv["online_bytes_1p"] == exp_priv["expected_online_bytes_1p"]
            )
            assert priv["mae"] < 1e-3


def test_grotto_and_cpu_slug_resolution(tmp_path, monkeypatch):
    """Verify grotto preset coverage and dynamic CPU JSON resolution."""
    import json
    import time

    import accuracy_sweep as acc
    import benchmark_dealer as bd
    import benchmark_glue as bg
    import llm_fidelity as lf
    import make_tables as mt
    import plot_paper as pp
    import range_study as rs
    import real_weights as rw
    import ring_sweep as rsw

    for table in (
        mt.NET_VARIANTS,
        mt.PRG_VARIANTS,
        mt.RW_VARIANTS,
        mt.MODERN_COLS,
        mt.RING_MODES,
        mt.FSS_COLS,
        pp.PRESETS,
    ):
        assert "grotto" in [row[0] for row in table]
    assert "grotto" in acc.DEFAULT_MODES.split(",")
    assert "grotto" in rs.SWEEP_VARIANTS
    assert "grotto" in rw.DEFAULT_VARIANTS
    assert "grotto" in rsw.VARIANTS
    assert "grotto" in lf.DEFAULT_VARIANTS
    assert "grotto" in bg.DEFAULT_VARIANTS
    assert "grotto" in bd.MODES
    assert bd.MODES["wave"] == ("wave", {})

    monkeypatch.setattr(pp, "RESULTS", str(tmp_path))
    monkeypatch.setattr(mt, "RES", str(tmp_path))

    def _cpu_doc(cpu_model, ts):
        env = {
            "git": {"commit": "abc", "diff_sha256": None},
            "cfg_hash": "h1",
            "prg": {"secure": True, "fss_prg_effective": "aes128"},
            "timestamp": ts,
        }
        return {
            "metadata": {"cpu_model": cpu_model},
            "crypten": {m: {"llm": {}, "micro": {}} for m in mt.CRYPTEN_MODES},
            "prix_online": {
                m: {"_env": env, "llm": {}, "micro": {}}
                for m in mt.CRYPTEN_MODES
            },
        }

    p_old = tmp_path / "cpu_intel_xeon.json"
    p_new = tmp_path / "cpu_amd_epyc_7b13.json"
    p_old.write_text(json.dumps(_cpu_doc("Intel(R) Xeon(R) CPU", "2026-11-13")))
    time.sleep(0.01)
    p_new.write_text(json.dumps(_cpu_doc("AMD EPYC 7B13", "2026-11-20")))
    doc, label = pp._load_cpu_crypten()
    assert doc is not None
    assert doc["metadata"]["cpu_model"] == "AMD EPYC 7B13"
    assert label == "CPU (AMD EPYC 7B13)"


def test_make_tables_ignores_stale_cpu_online_file(tmp_path, monkeypatch):
    """_load_matching_online skips commit- or CPU-mismatched online files."""
    import json

    import make_tables as mt

    monkeypatch.setattr(mt, "RES", str(tmp_path))

    def _fss_doc(commit, cpu):
        return {
            "_env": {"git": {"commit": commit}, "cpu": cpu},
            "spline": {"_env": {"git": {"commit": commit}, "cpu": cpu}},
        }

    main_doc = _fss_doc("commit_new", "AMD EPYC 7B13")
    (tmp_path / "fss_modes_cpu_amd_epyc_7b13.json").write_text(
        json.dumps(main_doc)
    )
    on_path = tmp_path / "fss_modes_cpu_online_amd_epyc_7b13.json"

    on_path.write_text(json.dumps(_fss_doc("commit_old", "AMD EPYC 7B13")))
    assert (
        mt._load_matching_online(main_doc, "fss_modes_cpu_online.json") is None
    )

    on_path.write_text(json.dumps(_fss_doc("commit_new", "Intel Xeon")))
    assert (
        mt._load_matching_online(main_doc, "fss_modes_cpu_online.json") is None
    )

    matched = _fss_doc("commit_new", "AMD EPYC 7B13")
    on_path.write_text(json.dumps(matched))
    assert (
        mt._load_matching_online(main_doc, "fss_modes_cpu_online.json")
        == matched
    )


def test_llm_specs_baseline_imports_examples_models(monkeypatch):
    """_llm_specs(is_prix=False) imports Curl models with head_dim."""
    import types

    import benchmark_prix_vs_crypten as bpvc

    seen = {}

    def _rec(name):
        def _ctor(*args, **kwargs):
            seen[name] = kwargs
            return (name, kwargs)

        return _ctor

    pkg_ex = types.ModuleType("examples")
    pkg_llms = types.ModuleType("examples.llms")
    pkg_models = types.ModuleType("examples.llms.models")
    m_bert = types.ModuleType("examples.llms.models.bert")
    m_bert.BertTiny = _rec("BertTiny")
    m_bert.BertModel = _rec("BertModel")
    m_gpt2 = types.ModuleType("examples.llms.models.gpt2")
    m_gpt2.GPT = _rec("GPT")
    m_llama = types.ModuleType("examples.llms.models.llama")
    m_llama.Llama = _rec("Llama")
    m_mb = types.ModuleType("examples.llms.models.modern_bert")
    m_mb.ModernBertModel = _rec("ModernBertModel")

    for mod_name, mod_obj in (
        ("examples", pkg_ex),
        ("examples.llms", pkg_llms),
        ("examples.llms.models", pkg_models),
        ("examples.llms.models.bert", m_bert),
        ("examples.llms.models.gpt2", m_gpt2),
        ("examples.llms.models.llama", m_llama),
        ("examples.llms.models.modern_bert", m_mb),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    specs = bpvc._llm_specs(is_prix=False)
    assert len(specs) == bpvc.N_LLM_SPECS
    for _, builder, _ in specs:
        builder()
    assert seen["Llama"]["head_dim"] == 12
    assert "n_heads" not in seen["Llama"]


def test_plot_paper_load_gpu_crypten_skips_partial(tmp_path, monkeypatch):
    """_load_gpu_crypten skips partial GPU files missing non-FSS modes."""
    import json
    import time

    import make_tables as mt
    import plot_paper as pp

    monkeypatch.setattr(pp, "RESULTS", str(tmp_path))

    def _gpu_doc(name, modes):
        return {
            "metadata": {"gpu_model": name, "timestamp": "2026-11-23"},
            "crypten": {m: {"llm": {}} for m in modes},
            "prix": {m: {"llm": {}} for m in modes},
        }

    p_full = tmp_path / "gpu_a100_full.json"
    p_part = tmp_path / "gpu_t4_partial.json"
    p_full.write_text(json.dumps(_gpu_doc("NVIDIA A100", mt.CRYPTEN_MODES)))
    time.sleep(0.01)
    p_part.write_text(json.dumps(_gpu_doc("NVIDIA Tesla T4", ("curl",))))

    doc, label = pp._load_gpu_crypten()
    assert doc is not None
    assert label == "A100 GPU"


def test_fss_tables_supports_crypten_preset(tmp_path, monkeypatch):
    """fss_tables handles 'crypten' in MAIN_VARIANTS without KeyError."""
    import make_tables as mt

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "guard", lambda *a, **kw: True)

    env = {
        "git": {"commit": "abc1234", "dirty": False},
        "cpu": "Test CPU",
        "prng": "aes128-ni",
        "fss_prg": "aes128-ni",
    }
    prim = {
        "rounds": 10,
        "online_bytes_per_elem": 80.0,
        "key_bytes_per_elem_l128": 160.0,
        "time_ms": 1.0,
        "mae": 1e-3,
    }
    bb = {
        "block_rounds": 100,
        "total_rounds": 1200,
        "online_bytes_1p": 1e6,
        "total_online_gb_1p": 0.012,
        "key_bytes_1p_l128": 2e6,
        "total_key_gb_1p_l128": 0.024,
        "block_time_s": 0.5,
        "total_time_s": 6.0,
        "mae": 1e-3,
    }
    entry = {
        "_env": env,
        "primitives": {
            fn: dict(prim)
            for fn in ("gelu", "silu", "exp", "reciprocal", "inv_sqrt")
        },
        "sublayers": {},
        "models": {"bert_base": dict(bb)},
    }
    doc = {"_env": env, "spline": entry, "crypten": entry}
    md = mt.fss_tables(doc, None)
    assert md is not None
    assert "`crypten`" in md
    assert "CrypTen" in (tmp_path / "fss_bert_base.tex").read_text()

    # Both fss_bert_base.tex and prix_bert_base.tex drop empty GPU (s);
    # with valid real_weights_cpu.json, prix_bert_base.tex gains Real NMAE.
    rw_env = {
        **env,
        "cfg_hash": "h1",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
    }
    rw_doc = {
        "_env": rw_env,
        "qwen3_06b": {
            "6": {
                "variants": {
                    "crypten": {"_env": rw_env, "nmae": 0.45, "mae": 0.23}
                }
            }
        },
    }
    monkeypatch.setattr(
        mt,
        "load",
        lambda name: rw_doc if name == "real_weights_cpu.json" else None,
    )
    mt.fss_tables(doc, None)
    fss_tex = (tmp_path / "fss_bert_base.tex").read_text()
    prix_tex = (tmp_path / "prix_bert_base.tex").read_text()
    assert "Real NMAE" not in fss_tex
    assert "GPU (s)" not in fss_tex
    assert "Real NMAE" in prix_tex
    assert "GPU (s)" not in prix_tex
    assert r"\textbf{0.45}" in prix_tex


def test_benchmark_audit_regression_fixes(tmp_path):
    """Pin benchmark fixes: 6-tuple unpack, preproc keys, GPU decomp, guards."""
    import re

    import compare_fss_baselines as cfb

    # 1. real_weights_attribution unpacks the 6-tuple returned by _load()
    ra_src = open(os.path.join(BENCH, "real_weights_attribution.py")).read()
    assert "weights, x, y, meta, x_cal, _bs_cal = loaded[name]" in ra_src
    assert "(weights, x, _y, meta, _x_cal, _bs_cal)" in ra_src

    # 2. throughput and multidevice read bytes/bytes_l128 from get_preproc_stats
    tp_src = open(os.path.join(BENCH, "benchmark_throughput.py")).read()
    md_src = open(os.path.join(BENCH, "benchmark_multidevice.py")).read()
    assert "bytes_1p" not in re.findall(r'pre_st\.get\("([^"]+)"', tp_src)
    assert "bytes_1p_l128" not in re.findall(r'pre_st\.get\("([^"]+)"', tp_src)
    assert "bytes_1p_l128" not in re.findall(r'pre_st\.get\("([^"]+)"', md_src)

    # 3. run_studies.sh and run_network.sh alignment with paper tables
    rs_src = open(os.path.join(BENCH, "run_studies.sh")).read()
    assert "--n-prim 4096" in rs_src
    m_stages = re.search(r'^STAGES_ALL="([^"]+)"', rs_src, re.M)
    stages = m_stages.group(1).split()
    assert stages.index("trunc_failure") > stages.index("real_weights")
    assert stages.index("trunc_failure") > stages.index("range")
    net_src = open(os.path.join(BENCH, "run_network.sh")).read()
    assert "crypten" in net_src
    assert "_loadavg()" in net_src

    # 4. compare_fss_baselines.compute_decomposition handles device='cuda'
    prix_gpu = {
        "spline": {
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 500,
                    "total_online_gb_1p_extrapolated": 0.4,
                    "total_key_gb_1p_l128_extrapolated": 7.0,
                    "total_time_s_extrapolated": 1.0,
                    "total_time_offline_s_extrapolated": 2.0,
                    "mae": 1e-4,
                }
            }
        },
        "sigma": {
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 900,
                    "total_online_gb_1p_extrapolated": 0.9,
                    "total_key_gb_1p_l128_extrapolated": 24.0,
                    "total_time_s_extrapolated": 2.0,
                    "total_time_offline_s_extrapolated": 4.0,
                    "mae": 1e-3,
                }
            }
        },
        "sigma_paper": {
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 900,
                    "total_online_gb_1p_extrapolated": 0.6,
                    "total_key_gb_1p_l128_extrapolated": 20.0,
                    "total_time_s_extrapolated": 1.5,
                    "total_time_offline_s_extrapolated": 3.0,
                    "mae": 2e-3,
                }
            }
        },
    }
    sigma_gpu = {
        "runs": {
            "bert-base_s128": {
                "variants": {
                    "sigma_official": {
                        "online_time_s_median": 0.5,
                        "dealer_time_s_median": 1.0,
                        "online_comm_bytes_P0": 1.6e9,
                        "key_size_bytes_P0": 23.0e9,
                    }
                }
            }
        }
    }
    dec_gpu = cfb.compute_decomposition(
        prix_gpu, sigma_gpu, None, None, device="cuda"
    )
    assert dec_gpu["sigma:bert_base"]["impl"]["time"] == pytest.approx(
        (1.0 + 0.5) / (3.0 + 1.5)
    )
    assert dec_gpu["sigma:bert_base"]["prot"]["time"] == pytest.approx(
        (4.0 + 2.0) / (2.0 + 1.0)
    )

    # 5. baseline_tables refuses dirty official artifacts and bad provenance
    good_env = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h1",
        "prg": {"fss_prg_effective": "aes128", "secure": True},
        "cpu": "TestCPU",
    }
    prix_glue = {
        "runs": {
            "bert_base_sst2_n128_s64": {
                "model": "bert_base_sst2",
                "variants": {
                    "spline": {
                        "n_samples": 128,
                        "task_acc": 0.92,
                        "agreement": 0.99,
                        "logit_mae": 1e-3,
                        "_env": good_env,
                    }
                },
            }
        }
    }
    shaft_bad = {
        "runs": {
            "bert_base_sst2_n128_s64": {
                "variants": {
                    "shaft_tfp_acc": {
                        "n_samples": 128,
                        "task_acc": 0.50,
                        "agreement": 0.50,
                        "logit_mae": 1.0,
                        "tree_clean": False,
                    }
                }
            }
        }
    }
    puma_ok = {
        "runs": {
            "bert_base_sst2_n128_s64": {
                "variants": {
                    "puma_puma_sim": {
                        "n_samples": 128,
                        "task_acc": 0.91,
                        "agreement": 0.98,
                        "logit_mae": 1e-2,
                        "tree_clean": True,
                    }
                }
            }
        }
    }
    dirty_dir = tmp_path / "dirty"
    dirty_dir.mkdir()
    p_bad, td_bad = _run_make_tables(
        dirty_dir,
        {
            "glue_baselines.json": prix_glue,
            "shaft_glue_cpu.json": shaft_bad,
            "puma_glue_cpu.json": puma_ok,
        },
    )
    assert p_bad.returncode == 2
    assert "tree_clean" in p_bad.stderr
    assert not (td_bad / "baselines_glue.tex").exists()

    shaft_ok = {
        "runs": {
            "bert_base_sst2_n128_s64": {
                "variants": {
                    "shaft_tfp_acc": {
                        **shaft_bad["runs"]["bert_base_sst2_n128_s64"][
                            "variants"
                        ]["shaft_tfp_acc"],
                        "tree_clean": True,
                    }
                }
            }
        }
    }
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    p_ok, td_ok = _run_make_tables(
        clean_dir,
        {
            "glue_baselines.json": prix_glue,
            "shaft_glue_cpu.json": shaft_ok,
            "puma_glue_cpu.json": puma_ok,
        },
    )
    assert p_ok.returncode == 0, p_ok.stderr
    assert (td_ok / "baselines_glue.tex").exists()


def test_plot_tradeoff_aliases_extrapolated_and_tput_macros(
    tmp_path, monkeypatch, capsys
):
    """Verify fig_tradeoff aliasing and TputDec macros."""
    import json

    import make_tables as mt
    import plot_paper as pp
    import tables_throughput as ttp

    # 1. plot_paper.load_json aliases *_extrapolated so fig_tradeoff renders
    res_dir = tmp_path / "res"
    fig_dir = tmp_path / "figs"
    res_dir.mkdir()
    fig_dir.mkdir()
    fss_doc = {
        "spline": {
            "models": {
                "bert_base": {
                    "measured": False,
                    "block_rounds": 42,
                    "total_rounds_extrapolated": 504,
                    "total_key_gb_1p_l128_extrapolated": 7.5,
                    "key_bytes_1p_l128": 6.25e8,
                    "mae": 1e-4,
                }
            }
        },
        "sigma": {
            "models": {
                "bert_base": {
                    "measured": False,
                    "block_rounds": 76,
                    "total_rounds_extrapolated": 912,
                    "total_key_gb_1p_l128_extrapolated": 24.0,
                    "key_bytes_1p_l128": 2.0e9,
                    "mae": 2e-3,
                }
            }
        },
        # missing MAE: left out of the figure, not drawn at a default
        "wave": {
            "models": {
                "bert_base": {"block_rounds": 60},
            }
        },
    }
    (res_dir / "fss_modes_cpu_testcpu.json").write_text(json.dumps(fss_doc))
    monkeypatch.setattr(pp, "RESULTS", str(res_dir))
    monkeypatch.setattr(pp, "FIGS", str(fig_dir))
    monkeypatch.setattr(mt, "RES", str(res_dir))
    assert pp.plot_fig_tradeoff() is True
    assert (fig_dir / "fig_tradeoff.pdf").stat().st_size > 0
    assert "skipping wave" in capsys.readouterr().out

    # 2. system.tex throughput decode macros match tables_throughput.macros()
    system_tex = open(os.path.join(ROOT, "paper", "system.tex")).read()
    for key in (
        "TputDecSmollmTwoBlockStepLanPeakTokMin",
        "TputDecSmollmTwoBlockStepWanPeakTokMin",
        "TputDecSmollmTwoBlockStepWanBatchX",
    ):
        assert f"\\res{{{key}}}" in system_tex
    assert ttp._camel("smollm2_block") == "SmollmTwoBlock"
    # The registered name (after make_tables.macro) is the one system.tex uses.
    monkeypatch.setattr(mt, "MACROS", {})
    mt.macro(f"TputDec{ttp._camel('smollm2_block')}StepLanPeakTokMin", "1")
    assert "TputDecSmollmTwoBlockStepLanPeakTokMin" in mt.MACROS

    # 3. run_studies.sh passes --skip-micro
    rs_src = open(os.path.join(BENCH, "run_studies.sh")).read()
    assert "--skip-micro --llm-models BertBase" in rs_src


def test_step2_benchmark_fixes(tmp_path, monkeypatch):
    """Verify sci/texsci inf/nan guards, GLUE macros, and ablation counts."""
    import math
    import subprocess

    import benchmark_fss_modes as bfm
    import make_tables as mt
    import real_weights_attribution as ra
    import tables_glue

    from prix.models.gpt import GPTBlock

    assert mt.sci(float("inf")) == "div."
    assert mt.sci(float("nan")) == "div."
    assert mt.texsci(float("inf")) == r"\text{div.}"
    assert mt.texsci(float("nan")) == r"\text{div.}"
    assert mt.texsci(0.0) == "0"
    assert not math.isfinite(float("inf"))

    gpt_blk, d, seq_len, n_layers, measured = bfm._build_model("gpt2_128")
    assert isinstance(gpt_blk, GPTBlock)
    assert (d, seq_len, n_layers, measured) == (768, 128, 12, None)
    bert_blk, *_ = bfm._build_model("bert_base")
    assert isinstance(bert_blk, bfm.TransformerBlock)

    assert ("qwen3_06b", "sigma") not in ra.CASES
    assert ("gemma2_2b", "sigma") not in ra.CASES
    assert ("gemma3_270m", "spline") in ra.GEMMA_CASES

    import benchmark_finetuning as bf
    import numpy as np
    import plot_paper as pp

    a_ft = bf.parse_args(["--net", "wan"])
    assert a_ft.net == "wan"
    assert bf.NET_SPECS["lan1g"] == (0.5, 1000.0)
    oct_x, oct_y = pp._octave_worst(
        [1.0, 1.19, 2.0, -2.0], [1e-8, 5e-3, 1e-4, 2e-2]
    )
    assert np.allclose(oct_x, [0.0, 1.0])
    assert np.allclose(oct_y, [5e-3, 2e-2])

    glue_doc = {
        "runs": {
            "full_bert_base_rte": {
                "model": "bert_base_rte",
                "variants": {
                    "spline": {"task_acc": 0.722, "agreement": 0.9964},
                    "step": {"task_acc": 0.718, "agreement": 0.9928},
                    "sigma": {"task_acc": 0.708, "agreement": 0.9675},
                },
            },
            "subset_bert_base_mnli": {
                "model": "bert_base_mnli",
                "variants": {
                    "spline": {"task_acc": 0.844, "agreement": 0.997},
                    "step": {"task_acc": 0.842, "agreement": 0.994},
                    "sigma": {"task_acc": 0.831, "agreement": 0.972},
                },
            },
        }
    }
    gmac = tables_glue.macros(glue_doc)
    assert gmac["GlueRteSplineAgree"] == "99.6"
    assert gmac["GlueRteSplineAcc"] == "72.2"
    assert gmac["GlueRteStepAgree"] == "99.3"
    assert gmac["GlueRteStepAcc"] == "71.8"
    assert gmac["GlueMnliStepAgree"] == "99.4"
    assert gmac["GlueMnliStepAcc"] == "84.2"
    assert gmac["GlueMnliSigmaAgree"] == "97.2"
    assert gmac["GlueMnliSigmaAcc"] == "83.1"
    assert all(k.isalpha() for k in gmac)

    out = subprocess.check_output(
        [
            "bash",
            "-c",
            'eval "$(sed -n "/^ablation_variants()/,/^}/p" '
            'benchmarks/run_studies.sh)"; ablation_variants',
        ],
        cwd=ROOT,
        env={**os.environ, "PY": sys.executable},
        text=True,
    )
    variants = out.strip().splitlines()[-1].split(",")
    assert len(variants) == 41

    monkeypatch.setattr(mt, "TABLES", str(tmp_path))
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "REFUSED", [])
    env_stub = {
        "git": {"commit": "abc", "diff_sha256": None},
        "cfg_hash": "h",
        "prg": {"secure": True, "fss_prg_effective": "aes128-ni"},
    }
    ab_doc = {
        k: {
            "_env": {**env_stub, "cfg_hash": f"h_{k}"},
            "models": {
                "bert_base": {
                    "rounds": 44,
                    "online_bytes_1p": 1e7,
                    "key_bytes_1p_l128": 1e9,
                    "time_s": 0.5,
                    "mae": 1e-3,
                },
                "bert_base_full": {"mae": 2e-3},
            },
        }
        for k in variants
    }
    mt.fss_ablation_table(ab_doc)
    full_tex = (tmp_path / "fss_ablation_full.tex").read_text()
    data_rows = [
        ln
        for ln in full_tex.splitlines()
        if ln.endswith(r"\\")
        and not ln.startswith((r"\multicolumn", r"\textbf"))
    ]
    assert len(data_rows) == 37


def _timed_skew_party():
    """Time a 0-round and a 1-round op with and without replay."""
    import benchmark_fss_modes as bfm

    import prix

    c = prix.comm.get()
    c.set_verbosity(True)
    x = prix.array(np.ones(16, np.float32), src=0)

    def open_once():
        x.reconstruct()
        return x

    out = {}
    prev = bfm.ONLINE_ONLY
    try:
        for online_only in (False, True):
            bfm.ONLINE_ONLY = online_only
            for name, fn in (("noop", lambda: x), ("open1", open_once)):
                _, st = bfm._timed(fn, 3, c)
                out[(name, online_only)] = (st["rounds"], st["time_s"])
    finally:
        bfm.ONLINE_ONLY = prev
    return out


def test_timed_latency_is_linear_in_rounds_under_emulation():
    """Regression: barrier skew and the replay pairing check stay untimed.

    The all-to-all barrier can release parties up to one link delay apart,
    and entering dealer.replay() exchanges bundle ids; either one inside the
    timed region made a 1-round protocol measure like a 2-round one.
    """
    import prix

    lat = 0.04
    res = prix.run(_timed_skew_party, world_size=2, network=(lat * 1e3, None))
    for online_only in (False, True):
        rounds0, t0 = res[("noop", online_only)]
        rounds1, t1 = res[("open1", online_only)]
        assert (rounds0, rounds1) == (0, 1)
        assert t0 < 0.25 * lat, (online_only, t0)
        assert 0.9 * lat < t1 < 1.5 * lat, (online_only, t1)


def test_pareto_sweep_variants_are_valid():
    """Every resolution-sweep point loads, changes only read size keys."""
    import re

    sys.path.insert(0, BENCH)
    import variants_sweep as vs

    import prix
    from prix.config.config import METHOD_KEYS

    assert set(vs.SWEEP_LEVELS) == {
        "spline",
        "grotto",
        "fusefss",
        "sigma",
        "wave",
        "step",
        "curl",
    }
    assert len(vs.SWEEP_VARIANTS) >= 25
    size_keys = set(vs._BITS_KEYS + vs._FLOAT_KEYS + vs._PIECE_KEYS)
    for name, (mode, ov, desc) in vs.SWEEP_VARIANTS.items():
        preset, lvl = vs.sweep_level(name)
        assert preset == mode and lvl != 0.0 and desc, name
        assert ov, name
        with prix.cfg.temp_override({}):
            prix.cfg.load_config(mode)
            for key, val in ov.items():
                _, fn, k = key.split(".")
                assert k in size_keys, key
                method = str(getattr(prix.cfg.functions, fn).method)
                assert k in METHOD_KEYS[fn][method], (name, key, method)
                assert val != getattr(getattr(prix.cfg.functions, fn), k)
            with prix.cfg.temp_override(ov):
                for key, val in ov.items():
                    _, fn, k = key.split(".")
                    assert getattr(getattr(prix.cfg.functions, fn), k) == val
    # Level +1 doubles piece counts and adds one table bit.
    sp = vs.sweep_overrides("spline", 1.0)
    assert sp["functions.gelu.spline_intervals"] == 48
    cu = vs.sweep_overrides("curl", 1.0)
    assert cu["functions.gelu.bior_size_bits"] == 5
    # The pareto stage runs every point and is part of the full study list.
    src = open(os.path.join(BENCH, "run_studies.sh")).read()
    assert re.search(r"^stage_pareto\(\) \{", src, re.M)
    assert '"shaft", "poly", "crypten"' in src
    assert (
        "benchmarks/real_weights.py --models qwen3_06b --layers 6 --seq 128 "
        "--repeats 5 --sessions 3"
    ) in src
    stages = re.search(r'^STAGES_ALL="([^"]+)"', src, re.M).group(1).split()
    assert stages.index("pareto") == stages.index("ablation") + 1


def test_plot_fig_pareto_cpu_and_gpu_layouts(tmp_path, monkeypatch):
    """Figure 5 combines FSS+non-FSS sweeps, pairing TPU or GPU when present."""
    sys.path.insert(0, BENCH)
    import matplotlib.pyplot as plt
    import plot_paper

    def _entry(t, mae, *, online=False):
        return {
            "_env": {"online_only": online},
            "models": {"bert_base": {"block_time_s": t, "mae": mae}},
        }

    cpu_pareto = {
        "spline": _entry(1.7, 2.7e-4),
        "spline@+1": _entry(1.9, 1.0e-4),
        "grotto": _entry(2.3, 8.6e-5),
        "grotto@+1": _entry(2.6, 7.8e-5),
        "fusefss": _entry(8.4, 2.8e-4),
        "fusefss@+1": _entry(13.1, 8.1e-5),
        "sigma": _entry(2.4, 1.2e-3),
        "sigma@+1": _entry(2.8, 6.2e-4),
        "wave": _entry(2.9, 1.7e-4),
        "wave@+1": _entry(4.1, 1.1e-4),
        "step": _entry(2.2, 1.9e-4),
        "step@+1": _entry(2.8, 9.0e-5),
        "curl": _entry(2.2, 1.2e-3),
        "curl@+1": _entry(2.4, 5.3e-4),
    }
    cpu_modes = {
        "spline": _entry(1.77, 2.7e-4),
        "grotto": _entry(2.46, 8.6e-5),
        "fusefss": _entry(8.46, 2.8e-4),
        "sigma": _entry(2.54, 1.2e-3),
        "wave": _entry(2.59, 1.7e-4),
        "step": _entry(2.33, 1.9e-4),
        "curl": _entry(1.93, 1.2e-3),
        "shaft": _entry(5.4, 1.1e-3),
        "poly": _entry(4.8, 1.5e-3),
        "crypten": _entry(6.3, 1.4e-3),
    }
    tpu_modes = {
        k: _entry(
            v["models"]["bert_base"]["block_time_s"] * 0.8,
            v["models"]["bert_base"]["mae"],
        )
        for k, v in cpu_modes.items()
    }
    gpu_pareto = {
        k: _entry(
            v["models"]["bert_base"]["block_time_s"] * 0.25,
            v["models"]["bert_base"]["mae"],
            online=True,
        )
        for k, v in cpu_pareto.items()
    }
    gpu_pareto.update(
        {
            k: _entry(
                v["models"]["bert_base"]["block_time_s"] * 0.25,
                v["models"]["bert_base"]["mae"],
                online=True,
            )
            for k, v in cpu_modes.items()
            if k in ("shaft", "poly", "crypten")
        }
    )

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(tmp_path / name)

    monkeypatch.setattr(plot_paper, "_save", _capture)

    # 1) CPU-only -> 1x1 combined 10-preset panel with figure legend
    # (TPU modes do NOT add a TPU panel to fig_pareto).
    files_cpu = {
        "fss_pareto_cpu.json": cpu_pareto,
        "fss_modes_cpu.json": cpu_modes,
        "fss_modes_tpu.json": tpu_modes,
    }
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_cpu.get(name)
    )
    assert plot_paper.plot_fig_pareto() is True
    name, fig = saved[-1]
    assert name == "fig_pareto.pdf"
    assert len(fig.axes) == 1
    assert not any(ax.texts for ax in fig.axes)
    all_labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert all_labels == [
        "SplineX",
        "Grotto",
        "FuseFSS",
        "SIGMA",
        "Wave",
        "PriX Step",
        "Curl",
        "SHAFT",
        "Poly",
        "CrypTen",
    ]
    plt.close(fig)

    # 2) CPU + GPU -> 1x2 combined layout (CPU left, GPU online right).
    files_both = dict(files_cpu, **{"fss_pareto_gpu_online.json": gpu_pareto})
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_both.get(name)
    )
    assert plot_paper.plot_fig_pareto() is True
    _, fig2 = saved[-1]
    assert len(fig2.axes) == 2
    assert not any(ax.texts for ax in fig2.axes)
    assert fig2.axes[0].get_xlabel() == "CPU time per block (s)"
    assert fig2.axes[1].get_xlabel() == "GPU online time per block (s)"
    assert len(fig2.legends[0].get_texts()) == 10
    plt.close(fig2)

    # 3) With real_weights_pareto_cpu.json, fig_pareto combines all 10 presets
    # (incl. SplineX) across (a) synthetic BERT-base and (b) real Qwen3 L6.
    rw_pareto = {
        "qwen3_06b": {
            "6": {
                "variants": {
                    "step": {"time_s": 5.2, "nmae": 0.001},
                    "step@+1": {"time_s": 7.3, "nmae": 0.0008},
                    "curl": {"time_s": 3.4, "nmae": 0.33},
                    "curl@+3": {"time_s": 5.2, "nmae": 0.28},
                    "shaft": {"time_s": 8.2, "nmae": 0.40},
                    "poly": {"time_s": 6.4, "nmae": 0.45},
                    "crypten": {"time_s": 7.7, "nmae": 0.45},
                }
            }
        }
    }
    fss_keys = ("spline", "grotto", "wave", "sigma", "fusefss")
    rw_defaults = {
        "qwen3_06b": {
            "6": {
                "variants": {
                    k: {"time_s": 3.5 + i, "nmae": 0.0008 * (i + 1)}
                    for i, k in enumerate(fss_keys)
                }
            }
        }
    }
    files_rw = dict(
        files_both,
        **{
            "real_weights_pareto_cpu.json": rw_pareto,
            "real_weights_cpu.json": rw_defaults,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_rw.get(name)
    )
    assert plot_paper.plot_fig_pareto() is True
    pname2, fig3 = saved[-1]
    assert pname2 == "fig_pareto.pdf"
    assert len(fig3.axes) == 2
    assert len(fig3.legends) == 1
    leg_labs = [t.get_text() for t in fig3.legends[0].get_texts()]
    assert "SplineX" in leg_labs
    assert len(leg_labs) == 10
    assert "PriX Step" in leg_labs and "Grotto" in leg_labs
    assert "Qwen3-0.6B" in fig3.axes[1].get_title(loc="left")
    plt.close(fig3)


def test_plot_fig_prix_systems_and_throughput(tmp_path, monkeypatch):
    """PriX systems and throughput figures render 2-panel summaries."""
    sys.path.insert(0, BENCH)
    import matplotlib.pyplot as plt
    import plot_paper

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(tmp_path / name)

    monkeypatch.setattr(plot_paper, "_save", _capture)

    dealer = {
        f"{k}/bert_base": {
            "secure": {
                "gen_s": 2.0 + i * 0.3,
                "recv_s": 3.0 + i * 1.0,
                "online_s": 0.9 + i * 0.2,
                "bundle_mb_1p": 1100.0 + i * 300.0,
            }
        }
        for i, k in enumerate(("curl", "step", "sigma", "wave"))
    }
    comp = {
        "runs": {
            "step/bert_base": {
                "cold_s": 27.1,
                "warm_cache_s": 10.1,
                "steady_s": 2.6,
                "cache_speedup_x": 2.7,
                "cache_mb": 3.8,
            },
            "sigma/bert_base": {
                "cold_s": 19.1,
                "warm_cache_s": 8.1,
                "steady_s": 2.8,
                "cache_speedup_x": 2.3,
                "cache_mb": 2.1,
            },
        }
    }

    def _grid(mult, field):
        return {
            f"B={b},M={m}": {field: mult * (1.0 + 0.1 * b + 0.05 * m)}
            for b in (1, 4, 8, 16)
            for m in (1, 2, 4)
        }

    tput = {
        "step": {
            "nets": {
                "lan": {
                    "prefill": {
                        "bert_base": {"grid": _grid(3000.0, "tokens_per_min")},
                        "smollm2_135m": {
                            "grid": _grid(3800.0, "tokens_per_min")
                        },
                    },
                    "kv_decode": {
                        "smollm2_block": {
                            "grid": _grid(110.0, "decode_tokens_per_min")
                        },
                        "gpt2_block": {
                            "grid": _grid(95.0, "decode_tokens_per_min")
                        },
                    },
                },
                "wan": {
                    "prefill": {
                        "bert_base": {"grid": _grid(770.0, "tokens_per_min")},
                        "smollm2_135m": {
                            "grid": _grid(1020.0, "tokens_per_min")
                        },
                    },
                    "kv_decode": {
                        "smollm2_block": {
                            "grid": _grid(18.0, "decode_tokens_per_min")
                        },
                        "gpt2_block": {
                            "grid": _grid(17.0, "decode_tokens_per_min")
                        },
                    },
                },
            }
        }
    }
    files = {
        "dealer_cpu.json": dealer,
        "compile_cpu.json": comp,
        "throughput_cpu.json": tput,
    }
    monkeypatch.setattr(plot_paper, "load_json", lambda name: files.get(name))

    assert plot_paper.plot_fig_prix_systems() is True
    sname, sfig = saved[-1]
    assert sname == "fig_prix_systems.pdf"
    assert len(sfig.axes) == 2
    plt.close(sfig)

    # With compile_tpu.json + fss_modes_{cpu,tpu}.json -> 2x2 (9 presets).
    comp_tpu = {
        "runs": {
            "step/bert_base": {
                "cold_s": 762.2,
                "warm_cache_s": 34.4,
                "steady_s": 2.5,
                "cache_speedup_x": 22.2,
                "cache_mb": 417.6,
            },
            "sigma/bert_base": {
                "cold_s": 436.4,
                "warm_cache_s": 59.7,
                "steady_s": 3.3,
                "cache_speedup_x": 7.3,
                "cache_mb": 202.4,
            },
        }
    }
    modes_cpu = {
        k: {"models": {"bert_base": {"block_time_s": 2.0 + 0.3 * i}}}
        for i, (k, *_) in enumerate(plot_paper.PRESETS)
    }
    modes_tpu = {
        k: {"models": {"bert_base": {"block_time_s": 1.5 + 0.25 * i}}}
        for i, (k, *_) in enumerate(plot_paper.PRESETS)
    }
    files_tpu = dict(
        files,
        **{
            "compile_tpu.json": comp_tpu,
            "fss_modes_cpu.json": modes_cpu,
            "fss_modes_tpu.json": modes_tpu,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_tpu.get(name)
    )
    assert plot_paper.plot_fig_prix_systems() is True
    _, sfig_tpu = saved[-1]
    assert len(sfig_tpu.axes) == 4
    assert "TPU" in sfig_tpu.axes[1].get_title(loc="left")
    assert "TPU" in sfig_tpu.axes[3].get_title(loc="left")
    assert len(sfig_tpu.axes[1].get_yticklabels()) == 9
    assert "SplineX" not in [
        t.get_text() for t in sfig_tpu.axes[1].get_yticklabels()
    ]
    plt.close(sfig_tpu)

    assert plot_paper.plot_fig_prix_throughput() is True
    tname, tfig = saved[-1]
    assert tname == "fig_prix_throughput.pdf"
    assert len(tfig.axes) == 2
    plt.close(tfig)


def test_decomp_external_rows_hides_empty_gpu_column():
    """decomp_external_rows drops GPU column when all GPU cells are absent."""
    import tables_fidelity as tf

    def _m(t):
        return {
            "total_rounds": 100,
            "total_online_gb_1p": 0.1,
            "total_key_gb_1p_l128": 1.0,
            "total_time_s": t,
            "mae": 1e-3,
        }

    prix_cpu = {
        "sigma_paper": {"models": {"bert_base": _m(10.0)}},
        "sigma": {"models": {"bert_base": _m(12.0)}},
    }
    sigma_cpu = {
        "sigma_official_cpu": {"models": {"bert_base": _m(40.0)}},
    }
    tex_cpu, _ = tf.decomp_external_rows(
        prix_cpu, sigma_cpu, {}, include_spline=False
    )
    assert r"\textbf{GPU}" not in tex_cpu
    assert "@{}llrrrrr@{}" in tex_cpu

    prix_gpu = {
        "sigma_paper": {"models": {"bert_base": _m(1.0)}},
        "sigma": {"models": {"bert_base": _m(1.2)}},
    }
    sigma_gpu = {
        "sigma_official_gpu": {"models": {"bert_base": _m(4.0)}},
    }
    tex_gpu, _ = tf.decomp_external_rows(
        prix_cpu,
        sigma_cpu,
        {},
        prix_gpu=prix_gpu,
        sigma_gpu=sigma_gpu,
        include_spline=False,
    )
    assert r"\textbf{GPU}" in tex_gpu
    assert "@{}llrrrrrr@{}" in tex_gpu


def test_plot_fig_tradeoff_cpu_and_gpu_layouts(tmp_path, monkeypatch):
    """Figure 6 renders 2x2 (CPU-only) and 2x3 (CPU+GPU) with key-size panel."""
    sys.path.insert(0, BENCH)
    import matplotlib.pyplot as plt
    import plot_paper

    modes = {
        "spline": {
            "models": {
                "bert_base": {
                    "block_rounds": 47,
                    "mae": 2.7e-4,
                    "key_bytes_1p_l128": 1.58e9,
                }
            }
        },
        "fusefss": {
            "models": {
                "bert_base": {
                    "block_rounds": 48,
                    "mae": 2.7e-4,
                    "key_bytes_1p_l128": 12.6e9,
                }
            }
        },
        "sigma": {
            "models": {
                "bert_base": {
                    "block_rounds": 68,
                    "mae": 1.2e-3,
                    "key_bytes_1p_l128": 1.98e9,
                }
            }
        },
        "step": {
            "models": {
                "bert_base": {
                    "block_rounds": 87,
                    "mae": 1.9e-4,
                    "key_bytes_1p_l128": 1.42e9,
                }
            }
        },
    }

    def _net(times):
        return {
            k: {"models": {"bert_base": {"block_time_s": t}}}
            for k, t in times.items()
        }

    cpu_lan = _net(
        {"spline": 0.68, "step": 0.92, "sigma": 1.20, "fusefss": 1.50}
    )
    cpu_wan = _net(
        {"spline": 4.47, "fusefss": 5.68, "sigma": 8.51, "step": 8.75}
    )
    gpu_lan = _net(
        {"spline": 0.15, "step": 0.22, "sigma": 0.26, "fusefss": 0.35}
    )
    gpu_wan = _net(
        {"spline": 3.95, "fusefss": 4.55, "sigma": 7.60, "step": 8.05}
    )

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(tmp_path / name)

    monkeypatch.setattr(plot_paper, "_save", _capture)

    # 1) CPU-only -> 2x2: rounds/LAN on top, key-size/WAN on bottom.
    files_cpu = {
        "fss_modes_cpu.json": modes,
        "fss_net_lan_cpu.json": cpu_lan,
        "fss_net_wan_cpu.json": cpu_wan,
    }
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_cpu.get(name)
    )
    assert plot_paper.plot_fig_tradeoff() is True
    name, fig = saved[-1]
    assert name == "fig_tradeoff.pdf"
    assert len(fig.axes) == 4
    assert [a.get_title() for a in fig.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Error vs. key size",
        "(d) Online WAN (CPU)",
    ]
    plt.close(fig)

    assert plot_paper.plot_fig_prix_tradeoff() is True
    pname, pfig = saved[-1]
    assert pname == "fig_prix_tradeoff.pdf"
    assert len(pfig.axes) == 4
    assert all(
        "SplineX" not in t.get_text() for ax in pfig.axes for t in ax.texts
    )
    plt.close(pfig)

    # 2) CPU + GPU -> 2x3: CPU LAN/WAN top row, key-size + GPU LAN/WAN bottom.
    files_both = dict(
        files_cpu,
        **{
            "fss_net_lan_gpu.json": gpu_lan,
            "fss_net_wan_gpu.json": gpu_wan,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_both.get(name)
    )
    assert plot_paper.plot_fig_tradeoff() is True
    _, fig2 = saved[-1]
    assert len(fig2.axes) == 6
    assert [a.get_title() for a in fig2.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Online WAN (CPU)",
        "(d) Error vs. key size",
        "(e) Online LAN (GPU)",
        "(f) Online WAN (GPU)",
    ]
    plt.close(fig2)

    # 3) CPU + Metal -> 2x3 with chip-specific Metal panel titles.
    metal_lan = dict(gpu_lan, _env={"cpu": "Apple M2 Pro"})
    metal_wan = dict(gpu_wan, _env={"cpu": "Apple M2 Pro"})
    files_metal = dict(
        files_cpu,
        **{
            "fss_net_lan_metal.json": metal_lan,
            "fss_net_wan_metal.json": metal_wan,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_metal.get(name)
    )
    assert plot_paper.plot_fig_prix_tradeoff() is True
    _, fig3 = saved[-1]
    assert len(fig3.axes) == 6
    assert [a.get_title() for a in fig3.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Online WAN (CPU)",
        "(d) Error vs. key size",
        "(e) Online LAN (M2 Pro Metal)",
        "(f) Online WAN (M2 Pro Metal)",
    ]
    plt.close(fig3)


def test_plot_fig_tradeoff_prob_cpu_and_gpu_layouts(tmp_path, monkeypatch):
    """fig_tradeoff_prob renders 2x2 (CPU) and 2x3 (CPU+GPU) for *_prob."""
    sys.path.insert(0, BENCH)
    import matplotlib.pyplot as plt
    import plot_paper

    ablation = {
        "spline_prob": {
            "models": {
                "bert_base": {
                    "block_rounds": 45,
                    "mae": 3.3e-4,
                    "key_bytes_1p_l128": 0.55e9,
                }
            }
        },
        "fusefss_prob": {
            "models": {
                "bert_base": {
                    "block_rounds": 47,
                    "mae": 1.6e-4,
                    "key_bytes_1p_l128": 9.38e9,
                }
            }
        },
        "sigma_prob": {
            "models": {
                "bert_base": {
                    "block_rounds": 68,
                    "mae": 1.36e-3,
                    "key_bytes_1p_l128": 1.10e9,
                }
            }
        },
        "step_prob": {
            "models": {
                "bert_base": {
                    "block_rounds": 69,
                    "mae": 1.88e-4,
                    "key_bytes_1p_l128": 1.12e9,
                }
            }
        },
    }

    def _net(times):
        return {
            k: {"models": {"bert_base": {"block_time_s": t}}}
            for k, t in times.items()
        }

    cpu_lan = _net(
        {
            "spline_prob": 0.58,
            "step_prob": 0.80,
            "sigma_prob": 1.20,
            "fusefss_prob": 1.35,
        }
    )
    cpu_wan = _net(
        {
            "spline_prob": 4.15,
            "fusefss_prob": 5.35,
            "step_prob": 7.40,
            "sigma_prob": 8.51,
        }
    )
    gpu_lan = _net(
        {
            "spline_prob": 0.13,
            "step_prob": 0.19,
            "sigma_prob": 0.26,
            "fusefss_prob": 0.31,
        }
    )
    gpu_wan = _net(
        {
            "spline_prob": 3.65,
            "fusefss_prob": 4.25,
            "step_prob": 6.80,
            "sigma_prob": 7.60,
        }
    )

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(tmp_path / name)

    monkeypatch.setattr(plot_paper, "_save", _capture)

    # Without *_prob network results, fig_tradeoff_prob skips cleanly.
    monkeypatch.setattr(
        plot_paper,
        "load_json",
        lambda name: ablation if name == "fss_ablation_cpu.json" else None,
    )
    assert plot_paper.plot_fig_tradeoff_prob() is False

    # 1) CPU-only -> 2x2: rounds/LAN on top, key-size/WAN on bottom.
    files_cpu = {
        "fss_ablation_cpu.json": ablation,
        "fss_net_lan_cpu.json": cpu_lan,
        "fss_net_wan_cpu.json": cpu_wan,
    }
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_cpu.get(name)
    )
    assert plot_paper.plot_fig_tradeoff_prob() is True
    name, fig = saved[-1]
    assert name == "fig_tradeoff_prob.pdf"
    assert len(fig.axes) == 4
    assert [a.get_title() for a in fig.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Error vs. key size",
        "(d) Online WAN (CPU)",
    ]
    plt.close(fig)

    # 2) CPU + GPU -> 2x3: CPU LAN/WAN top row, key-size + GPU LAN/WAN bottom.
    files_both = dict(
        files_cpu,
        **{
            "fss_net_lan_gpu.json": gpu_lan,
            "fss_net_wan_gpu.json": gpu_wan,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_both.get(name)
    )
    assert plot_paper.plot_fig_tradeoff_prob() is True
    _, fig2 = saved[-1]
    assert len(fig2.axes) == 6
    assert [a.get_title() for a in fig2.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Online WAN (CPU)",
        "(d) Error vs. key size",
        "(e) Online LAN (GPU)",
        "(f) Online WAN (GPU)",
    ]
    plt.close(fig2)

    # 3) CPU + Metal -> 2x3 with chip-specific Metal panel titles.
    metal_lan = dict(gpu_lan, _env={"cpu": "Apple M2 Pro"})
    metal_wan = dict(gpu_wan, _env={"cpu": "Apple M2 Pro"})
    files_metal = dict(
        files_cpu,
        **{
            "fss_net_lan_metal.json": metal_lan,
            "fss_net_wan_metal.json": metal_wan,
        },
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_metal.get(name)
    )
    assert plot_paper.plot_fig_tradeoff_prob() is True
    _, fig3 = saved[-1]
    assert len(fig3.axes) == 6
    assert [a.get_title() for a in fig3.axes] == [
        "(a) Error vs. rounds",
        "(b) Online LAN (CPU)",
        "(c) Online WAN (CPU)",
        "(d) Error vs. key size",
        "(e) Online LAN (M2 Pro Metal)",
        "(f) Online WAN (M2 Pro Metal)",
    ]
    plt.close(fig3)

    net_src = open(os.path.join(BENCH, "run_network.sh")).read()
    for k, *_ in plot_paper.PRESETS:
        assert f"{k}_prob" in net_src


def test_plot_fig_trunc_prob_renders_and_skips(monkeypatch):
    """fig_trunc_prob renders 2x2 dumbbell panels (key, rounds, LAN, WAN)."""
    import matplotlib.pyplot as plt
    import plot_paper

    monkeypatch.setattr(plot_paper, "load_json", lambda name: None)
    assert plot_paper.plot_fig_trunc_prob() is False

    def _blk(key_gb, rounds):
        return {
            "models": {
                "bert_base": {
                    "key_bytes_1p_l128": key_gb * 1e9,
                    "block_rounds": rounds,
                }
            }
        }

    def _net(times):
        return {
            k: {"models": {"bert_base": {"block_time_s": t}}}
            for k, t in times.items()
        }

    doc = {
        "spline": _blk(1.58, 47),
        "spline_prob": _blk(0.55, 45),
        "sigma": _blk(1.98, 68),
        "sigma_prob": _blk(1.10, 68),
        "step": _blk(1.42, 87),
        "step_prob": _blk(1.12, 69),
        "crypten": _blk(3.13, 430),
        "crypten_prob": _blk(0.53, 285),
    }
    lan = _net(
        {
            "spline": 0.68,
            "spline_prob": 0.58,
            "sigma": 1.20,
            "sigma_prob": 1.20,
            "step": 0.92,
            "step_prob": 0.80,
            "crypten": 2.47,
            "crypten_prob": 1.95,
        }
    )
    wan = _net(
        {
            "spline": 4.47,
            "spline_prob": 4.15,
            "sigma": 8.51,
            "sigma_prob": 8.51,
            "step": 8.75,
            "step_prob": 7.40,
            "crypten": 40.38,
            "crypten_prob": 31.20,
        }
    )
    saved = []

    def _capture(fig, name):
        saved.append((name, fig))

    monkeypatch.setattr(plot_paper, "_save", _capture)
    # Missing LAN/WAN -> skips cleanly.
    monkeypatch.setattr(
        plot_paper,
        "load_json",
        lambda name: doc if name == "fss_ablation_cpu.json" else None,
    )
    assert plot_paper.plot_fig_trunc_prob() is False

    files = {
        "fss_ablation_cpu.json": doc,
        "fss_net_lan_cpu.json": lan,
        "fss_net_wan_cpu.json": wan,
    }
    monkeypatch.setattr(plot_paper, "load_json", lambda name: files.get(name))
    assert plot_paper.plot_fig_trunc_prob() is True
    assert len(saved) == 1
    name, fig = saved[0]
    assert name == "fig_trunc_prob.pdf"
    assert len(fig.axes) == 4
    assert [a.get_title(loc="left") for a in fig.axes] == [
        "(a) Key size / party",
        "(b) Online rounds",
        "(c) Online LAN (CPU)",
        "(d) Online WAN (CPU)",
    ]
    assert len(fig.axes[0].get_yticks()) == 4
    plt.close(fig)

    assert plot_paper.plot_fig_prix_trunc_prob() is True
    pname, pfig = saved[-1]
    assert pname == "fig_prix_trunc_prob.pdf"
    assert len(pfig.axes) == 4
    yt_labs = [t.get_text() for t in pfig.axes[0].get_yticklabels()]
    assert "SplineX" not in " ".join(yt_labs)
    assert len(pfig.axes[0].get_yticks()) == 3
    plt.close(pfig)


def test_paper_manuscript_untangling():
    """PriX and SplineX form a strict DAG without spline/citation leakage."""
    system_tex = open(os.path.join(ROOT, "paper", "system.tex")).read()
    spline_tex = open(os.path.join(ROOT, "paper", "spline.tex")).read()
    assert "spline" not in system_tex.lower()
    assert "ugurbil2026spline" not in system_tex
    assert "ugurbil2026prix" in spline_tex
    assert "SplineX" in spline_tex


def test_plot_tpu_and_three_backend_coexistence(tmp_path, monkeypatch):
    """Tradeoff, trunc_prob, and throughput plots handle CPU+GPU+TPU."""
    sys.path.insert(0, BENCH)
    import matplotlib.pyplot as plt
    import plot_paper

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(tmp_path / name)

    monkeypatch.setattr(plot_paper, "_save", _capture)

    def _blk(rds, mae, key_gb):
        return {
            "models": {
                "bert_base": {
                    "block_rounds": rds,
                    "mae": mae,
                    "key_bytes_1p_l128": key_gb * 1e9,
                }
            }
        }

    def _net(times):
        return {
            k: {"models": {"bert_base": {"block_time_s": t}}}
            for k, t in times.items()
        }

    modes = {
        "spline": _blk(47, 2.7e-4, 1.58),
        "fusefss": _blk(48, 2.7e-4, 12.6),
        "sigma": _blk(68, 1.2e-3, 1.98),
        "step": _blk(87, 1.9e-4, 1.42),
    }
    ablation = {
        **modes,
        "spline_prob": _blk(45, 3.3e-4, 0.55),
        "fusefss_prob": _blk(47, 1.6e-4, 9.38),
        "sigma_prob": _blk(68, 1.36e-3, 1.10),
        "step_prob": _blk(69, 1.88e-4, 1.12),
    }
    cpu_lan = _net(
        {
            "spline": 0.75,
            "fusefss": 1.62,
            "sigma": 1.30,
            "step": 0.94,
            "spline_prob": 0.60,
            "fusefss_prob": 1.35,
            "sigma_prob": 1.25,
            "step_prob": 0.80,
        }
    )
    cpu_wan = _net(
        {
            "spline": 4.44,
            "fusefss": 5.75,
            "sigma": 8.57,
            "step": 8.72,
            "spline_prob": 4.15,
            "fusefss_prob": 5.35,
            "sigma_prob": 8.50,
            "step_prob": 7.40,
        }
    )
    gpu_lan = _net(
        {
            k: v * 0.25
            for k, v in {
                "spline": 0.75,
                "fusefss": 1.62,
                "sigma": 1.30,
                "step": 0.94,
                "spline_prob": 0.60,
                "fusefss_prob": 1.35,
                "sigma_prob": 1.25,
                "step_prob": 0.80,
            }.items()
        }
    )
    gpu_wan = _net(
        {
            k: v * 0.90
            for k, v in {
                "spline": 4.44,
                "fusefss": 5.75,
                "sigma": 8.57,
                "step": 8.72,
                "spline_prob": 4.15,
                "fusefss_prob": 5.35,
                "sigma_prob": 8.50,
                "step_prob": 7.40,
            }.items()
        }
    )
    tpu_lan = _net(
        {
            k: v * 0.30
            for k, v in {
                "spline": 0.75,
                "fusefss": 1.62,
                "sigma": 1.30,
                "step": 0.94,
                "spline_prob": 0.60,
                "fusefss_prob": 1.35,
                "sigma_prob": 1.25,
                "step_prob": 0.80,
            }.items()
        }
    )
    tpu_wan = _net(
        {
            k: v * 0.92
            for k, v in {
                "spline": 4.44,
                "fusefss": 5.75,
                "sigma": 8.57,
                "step": 8.72,
                "spline_prob": 4.15,
                "fusefss_prob": 5.35,
                "sigma_prob": 8.50,
                "step_prob": 7.40,
            }.items()
        }
    )

    # 1) CPU + TPU -> 2x3 for fig_tradeoff, fig_prix_tradeoff, fig_tradeoff_prob
    #    and 3x2 for fig_trunc_prob / fig_prix_trunc_prob.
    files_tpu = {
        "fss_modes_cpu.json": modes,
        "fss_ablation_cpu.json": ablation,
        "fss_net_lan_cpu.json": cpu_lan,
        "fss_net_wan_cpu.json": cpu_wan,
        "fss_net_lan_tpu.json": tpu_lan,
        "fss_net_wan_tpu.json": tpu_wan,
    }
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_tpu.get(name)
    )
    for fn, exp_name in (
        (plot_paper.plot_fig_tradeoff, "fig_tradeoff.pdf"),
        (plot_paper.plot_fig_prix_tradeoff, "fig_prix_tradeoff.pdf"),
        (plot_paper.plot_fig_tradeoff_prob, "fig_tradeoff_prob.pdf"),
    ):
        assert fn() is True
        name, fig = saved[-1]
        assert name == exp_name
        assert len(fig.axes) == 6
        assert [a.get_title() for a in fig.axes] == [
            "(a) Error vs. rounds",
            "(b) Online LAN (CPU)",
            "(c) Online WAN (CPU)",
            "(d) Error vs. key size",
            "(e) Online LAN (TPU)",
            "(f) Online WAN (TPU)",
        ]
        plt.close(fig)

    for fn in (
        plot_paper.plot_fig_trunc_prob,
        plot_paper.plot_fig_prix_trunc_prob,
    ):
        assert fn() is True
        _, fig = saved[-1]
        assert len(fig.axes) == 6
        assert [a.get_title(loc="left") for a in fig.axes] == [
            "(a) Key size / party",
            "(b) Online rounds",
            "(c) Online LAN (CPU)",
            "(d) Online WAN (CPU)",
            "(e) Online LAN (TPU)",
            "(f) Online WAN (TPU)",
        ]
        plt.close(fig)

    # 2) CPU + GPU + TPU -> 8-axis tradeoff & 4x2 trunc_prob.
    files_all = dict(
        files_tpu,
        **{"fss_net_lan_gpu.json": gpu_lan, "fss_net_wan_gpu.json": gpu_wan},
    )
    monkeypatch.setattr(
        plot_paper, "load_json", lambda name: files_all.get(name)
    )
    assert plot_paper.plot_fig_tradeoff() is True
    _, fig3 = saved[-1]
    assert len(fig3.axes) == 8
    assert [a.get_title() for a in fig3.axes] == [
        "(a) Error vs. rounds",
        "(b) Error vs. key size",
        "(c) Online LAN (CPU)",
        "(d) Online WAN (CPU)",
        "(e) Online LAN (GPU)",
        "(f) Online WAN (GPU)",
        "(g) Online LAN (TPU)",
        "(h) Online WAN (TPU)",
    ]
    plt.close(fig3)

    assert plot_paper.plot_fig_trunc_prob() is True
    _, fig_tp3 = saved[-1]
    assert len(fig_tp3.axes) == 8
    assert [a.get_title(loc="left") for a in fig_tp3.axes[-2:]] == [
        "(g) Online LAN (TPU)",
        "(h) Online WAN (TPU)",
    ]
    plt.close(fig_tp3)

    # 3) Throughput: CPU + TPU -> 2x2, CPU + GPU + TPU -> 3x2.
    def _grid(mult, field):
        return {
            f"B={b},M={m}": {field: mult * (1.0 + 0.2 * b + 0.05 * m)}
            for b in (1, 4, 8, 16)
            for m in (1, 2, 4)
        }

    def _tput(scale):
        return {
            "step": {
                "nets": {
                    "lan": {
                        "prefill": {
                            "bert_base": {
                                "grid": _grid(3000.0 * scale, "tokens_per_min")
                            }
                        },
                        "kv_decode": {
                            "smollm2_block": {
                                "grid": _grid(
                                    110.0 * scale, "decode_tokens_per_min"
                                )
                            }
                        },
                    },
                    "wan": {
                        "prefill": {
                            "bert_base": {
                                "grid": _grid(770.0 * scale, "tokens_per_min")
                            }
                        },
                        "kv_decode": {
                            "smollm2_block": {
                                "grid": _grid(
                                    18.0 * scale, "decode_tokens_per_min"
                                )
                            }
                        },
                    },
                }
            }
        }

    tfiles = {
        "throughput_cpu.json": _tput(1.0),
        "throughput_tpu.json": _tput(3.5),
    }
    monkeypatch.setattr(plot_paper, "load_json", lambda name: tfiles.get(name))
    assert plot_paper.plot_fig_prix_throughput() is True
    _, tf2 = saved[-1]
    assert len(tf2.axes) == 4
    assert [a.get_title(loc="left") for a in tf2.axes] == [
        "(a) Prefill scaling (CPU, L=64)",
        "(b) KV-cached decode (CPU)",
        "(c) Prefill scaling (TPU, L=64)",
        "(d) KV-cached decode (TPU)",
    ]
    plt.close(tf2)

    tfiles["throughput_gpu.json"] = _tput(2.0)
    assert plot_paper.plot_fig_prix_throughput() is True
    _, tf3 = saved[-1]
    assert len(tf3.axes) == 6
    assert "TPU" in tf3.axes[4].get_title(loc="left")
    assert "GPU" in tf3.axes[2].get_title(loc="left")
    plt.close(tf3)


def test_make_tables_tpu_and_gpu_coexistence_and_multidevice_spec(
    tmp_path, monkeypatch
):
    """make_tables supports TPU+GPU online columns, net macros, & throughput."""
    sys.path.insert(0, BENCH)
    import benchmark_multidevice as bm
    import make_tables as mt

    assert (
        mt.gpu_label({"_env": {"backend": "tpu", "device_kind": "TPU v6 lite"}})
        == "TPU v6e"
    )
    assert (
        mt.gpu_label({"_env": {"backend": "tpu", "device_kind": "TPU v5 lite"}})
        == "TPU v5e"
    )

    from prix.runtime import launcher

    monkeypatch.setattr(launcher, "_num_local_tpu_chips", lambda: 4)
    assert bm._single_host_device_spec("tpu", 2) == ["tpu:0,1", "tpu:2,3"]
    monkeypatch.setattr(launcher, "_num_local_tpu_chips", lambda: 8)
    assert bm._single_host_device_spec("tpu", 2) == [
        "tpu:0,1,2,3",
        "tpu:4,5,6,7",
    ]
    monkeypatch.setattr(launcher, "_num_local_tpu_chips", lambda: 2)
    assert bm._single_host_device_spec("tpu", 2) == "tpu"
    monkeypatch.setattr(
        launcher, "_visible_cuda_devices", lambda: ["0", "1", "2", "3"]
    )
    assert bm._single_host_device_spec("cuda", 2) == ["cuda:0,1", "cuda:2,3"]

    env_cpu = {
        "git": {"commit": "abc123", "diff_sha256": None},
        "cfg_hash": "h1",
        "backend": "cpu",
        "prg": {"secure": True, "fss_prg_effective": "aes128"},
    }
    env_gpu = {
        **env_cpu,
        "backend": "gpu",
        "gpu": "NVIDIA L4",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
    }
    env_tpu = {
        **env_cpu,
        "backend": "tpu",
        "device_kind": "TPU v6 lite",
        "prg": {"secure": True, "fss_prg_effective": "chacha12"},
    }

    def _fss_doc(env, t_sp, t_sg):
        return {
            "_env": env,
            "spline": {
                "_env": env,
                "primitives": {},
                "sublayers": {},
                "models": {
                    "bert_base": {
                        "block_rounds": 47,
                        "total_rounds": 564,
                        "online_bytes_1p": 36.2e6,
                        "total_online_gb_1p": 0.434,
                        "key_bytes_1p_l128": 1.58e9,
                        "total_key_gb_1p_l128": 18.96,
                        "block_time_s": t_sp,
                        "total_time_s": t_sp * 12,
                        "mae": 0.00027,
                    }
                },
            },
            "sigma": {
                "_env": {**env, "cfg_hash": "h2"},
                "primitives": {},
                "sublayers": {},
                "models": {
                    "bert_base": {
                        "block_rounds": 68,
                        "total_rounds": 816,
                        "online_bytes_1p": 75.7e6,
                        "total_online_gb_1p": 0.908,
                        "key_bytes_1p_l128": 1.98e9,
                        "total_key_gb_1p_l128": 23.76,
                        "block_time_s": t_sg,
                        "total_time_s": t_sg * 12,
                        "mae": 0.00122,
                    }
                },
            },
        }

    cpu_d = _fss_doc(env_cpu, 1.80, 2.90)
    gpu_on = _fss_doc(env_gpu, 0.18, 0.36)
    tpu_on = _fss_doc(env_tpu, 0.22, 0.44)
    tpu_lan = _fss_doc(env_tpu, 0.25, 0.50)
    tpu_wan = _fss_doc(env_tpu, 3.80, 7.60)
    tpu_lan["spline_prob"] = {
        "_env": {**env_tpu, "cfg_hash": "h3"},
        "models": {"bert_base": {"block_time_s": 0.20}},
    }
    tpu_wan["spline_prob"] = {
        "_env": {**env_tpu, "cfg_hash": "h3"},
        "models": {"bert_base": {"block_time_s": 3.50}},
    }

    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    monkeypatch.setattr(mt, "TABLES", str(tables_dir))
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", {})

    mock_files = {
        "fss_modes_gpu_online.json": gpu_on,
        "fss_modes_tpu_online.json": tpu_on,
        "fss_net_lan_tpu.json": tpu_lan,
        "fss_net_wan_tpu.json": tpu_wan,
    }
    monkeypatch.setattr(mt, "load", lambda name: mock_files.get(name))
    mt.fss_tables(cpu_d)
    mt._accel_net_provenance_and_macros()

    fss_tex = mt.CHECK_OUTPUTS[
        os.path.join(str(tables_dir), "fss_bert_base.tex")
    ]
    prix_tex = mt.CHECK_OUTPUTS[
        os.path.join(str(tables_dir), "prix_bert_base.tex")
    ]
    assert r"\textbf{L4 (s)}" in fss_tex and r"\textbf{TPU v6e (s)}" in fss_tex
    assert (
        r"\textbf{L4 (s)}" in prix_tex and r"\textbf{TPU v6e (s)}" in prix_tex
    )
    assert mt.MACROS["GpuBertBaseSplineBlockOnlineTimeS"] == "0.180"
    assert mt.MACROS["TpuBertBaseSplineBlockOnlineTimeS"] == "0.220"
    assert mt.MACROS["SplineVsSigmaTpuOnlineTimeX"] == "2.0"
    assert mt.MACROS["NetTpuSplineXLanS"] == "0.25"
    assert mt.MACROS["NetTpuSplineXProbWanS"] == "3.50"
    assert mt.MACROS["NetTpuSplineVsSigmaLanTimeX"] == "2.0"

    # Multi-backend throughput table renders Backend column + Tpu* macros.
    def _tput_doc(env, tok):
        cell = {
            "batch_size": 1,
            "microbatches": 1,
            "sec_per_token": 60.0 / tok,
            "tokens_per_min": tok,
            "pipeline_speedup": 1.0,
            "achieved_mbps_1p": 50.0,
            "bandwidth_utilization": 0.5,
            "_env": env,
        }
        return {
            "_env": env,
            "step": {
                "_env": env,
                "nets": {
                    "lan": {
                        "prefill": {"bert_base": {"grid": {"B=1,M=1": cell}}}
                    }
                },
            },
        }

    mt.throughput_tables(
        _tput_doc(env_cpu, 3000.0),
        name="throughput_cpu.json",
        extra_backends=[
            (
                "tpu",
                "Tpu",
                "tpu",
                "throughput_tpu.json",
                _tput_doc(env_tpu, 9000.0),
            )
        ],
    )
    tp_tex = mt.CHECK_OUTPUTS[
        os.path.join(str(tables_dir), "prix_throughput_prefill.tex")
    ]
    assert "Backend" in tp_tex and "CPU" in tp_tex and "TPU v6e" in tp_tex
    assert mt.MACROS["TpuTputPreBertBaseStepLanPeakTokMin"] == "9,000"


def test_checkpoint_pack_and_apply_parity_offline():
    """Verify offline checkpoint weight packing/loading parity without HF."""
    import importlib

    import benchmark_fss_modes as bfm
    import model_registry as _reg

    import prix
    from prix.models.gpt import GPTBlock

    run_sigma = importlib.import_module("baselines.sigma.run_sigma_cpu")

    rng = np.random.default_rng(7)
    d, h, ffn, L = 16, 2, 32, 6

    # 1. BERT 2-layer packing + plaintext parity vs PriX TransformerBlock
    bert_weights = {}
    for li in range(2):
        pfx = f"l{li}_"
        for k, shape in (
            ("q_w", (d, d)),
            ("k_w", (d, d)),
            ("v_w", (d, d)),
            ("o_w", (d, d)),
            ("fc1_w", (ffn, d)),
            ("fc2_w", (d, ffn)),
        ):
            bert_weights[f"{pfx}{k}"] = rng.normal(0.0, 0.2, size=shape).astype(
                np.float32
            )
        for k, sz in (
            ("q_b", d),
            ("k_b", d),
            ("v_b", d),
            ("o_b", d),
            ("ln1_w", d),
            ("ln1_b", d),
            ("fc1_b", ffn),
            ("fc2_b", d),
            ("ln2_w", d),
            ("ln2_b", d),
        ):
            is_ln_w = k.endswith(("ln1_w", "ln2_w"))
            bert_weights[f"{pfx}{k}"] = (
                np.ones((sz,), dtype=np.float32)
                if is_ln_w
                else rng.normal(0.0, 0.05, size=(sz,)).astype(np.float32)
            )
    x_bert = rng.normal(0.0, 1.0, size=(1, L, d)).astype(np.float32)
    bert_ckpt = {
        "weights": bert_weights,
        "x": x_bert,
        "x_cal": x_bert,
        "meta": {
            "kind": "bert_full",
            "repo": "synthetic/bert",
            "layer_start": 0,
            "layer_end": 2,
            "eps": 1e-12,
        },
    }
    layers, flat = _reg.pack_sytorch_weights(bert_ckpt)
    assert len(layers) == 2 and flat.dtype == np.dtype("<f4")
    np.testing.assert_allclose(
        layers[0]["c_attn_w"],
        np.concatenate(
            [
                bert_weights["l0_q_w"].T,
                bert_weights["l0_k_w"].T,
                bert_weights["l0_v_w"].T,
            ],
            axis=1,
        ),
    )
    blk_bert = prix.nn.Sequential(
        bfm.TransformerBlock(d, h, ffn, eps=1e-12),
        bfm.TransformerBlock(d, h, ffn, eps=1e-12),
    )
    _reg.apply_checkpoint_weights(blk_bert, bert_ckpt)
    y_prix = np.asarray(blk_bert(x_bert), dtype=np.float64)
    y_sigma = run_sigma._eval_transformer_ref(
        "bert", x_bert[0], layers, h, eps=1e-12, approx_gelu=False
    )[None, ...]
    assert (
        np.abs(y_prix - y_sigma).max()
        / max(float(np.abs(y_sigma).max()), 1e-12)
        < 1e-5
    )

    # 2. GPT-2 packing + PyTorch Curl GPTLinear (in, out) loading + approx GELU
    gpt_weights = {}
    for k, shape in (
        ("c_attn_w", (3 * d, d)),
        ("c_proj_w", (d, d)),
        ("mlp_fc_w", (ffn, d)),
        ("mlp_proj_w", (d, ffn)),
    ):
        gpt_weights[f"l0_{k}"] = rng.normal(0.0, 0.2, size=shape).astype(
            np.float32
        )
    for k, sz in (
        ("ln1_w", d),
        ("ln1_b", d),
        ("c_attn_b", 3 * d),
        ("c_proj_b", d),
        ("ln2_w", d),
        ("ln2_b", d),
        ("mlp_fc_b", ffn),
        ("mlp_proj_b", d),
    ):
        gpt_weights[f"l0_{k}"] = rng.normal(0.0, 0.1, size=(sz,)).astype(
            np.float32
        )
    x_gpt = rng.normal(0.0, 2.0, size=(1, L, d)).astype(np.float32)
    gpt_ckpt = {
        "weights": gpt_weights,
        "x": x_gpt,
        "x_cal": x_gpt,
        "meta": {
            "kind": "gpt2",
            "repo": "synthetic/gpt2",
            "layer_start": 6,
            "layer_end": 7,
            "eps": 1e-5,
        },
    }
    glayers, _ = _reg.pack_sytorch_weights(gpt_ckpt)
    blk_gpt = GPTBlock(d, h, approximate_gelu=True)
    _reg.apply_checkpoint_weights(blk_gpt, gpt_ckpt)
    yg_prix = np.asarray(blk_gpt(x_gpt), dtype=np.float64)
    yg_sigma = run_sigma._eval_transformer_ref(
        "gpt2", x_gpt[0], glayers, h, eps=1e-5, approx_gelu=True
    )[None, ...]
    assert (
        np.abs(yg_prix - yg_sigma).max()
        / max(float(np.abs(yg_sigma).max()), 1e-12)
        < 1e-5
    )

    # 3. PyTorch Curl-like non-iterable Sequential + (in, out) GPTLinear
    import types

    import benchmark_prix_vs_crypten as bpc
    import torch

    class _SeqNoIter:
        def __init__(self, items):
            self._modules = {str(i): it for i, it in enumerate(items)}

    def _pt_lin(in_f, out_f):
        return types.SimpleNamespace(
            weight=torch.zeros(out_f, in_f),
            bias=torch.zeros(out_f),
        )

    def _pt_ln(dim):
        return types.SimpleNamespace(
            weight=torch.ones(dim), bias=torch.zeros(dim), eps=1e-5
        )

    fake_bert_layers = []
    for _ in range(2):
        sa = types.SimpleNamespace(
            n_heads=h,
            head_size=d // h,
            query=_pt_lin(d, d),
            key=_pt_lin(d, d),
            value=_pt_lin(d, d),
        )
        attn = types.SimpleNamespace(
            self=sa,
            output=types.SimpleNamespace(
                dense=_pt_lin(d, d), LayerNorm=_pt_ln(d)
            ),
        )
        fake_bert_layers.append(
            types.SimpleNamespace(
                attention=attn,
                intermediate=types.SimpleNamespace(dense=_pt_lin(d, ffn)),
                output=types.SimpleNamespace(
                    dense=_pt_lin(ffn, d), LayerNorm=_pt_ln(d)
                ),
            )
        )
    fake_bert = types.SimpleNamespace(
        full=False, encoder=types.SimpleNamespace(layer=fake_bert_layers)
    )
    _reg.apply_checkpoint_weights_pytorch(fake_bert, bert_ckpt)
    yb_pt = (
        bpc._pytorch_plain_ref(fake_bert, torch.from_numpy(x_bert))
        .numpy()
        .astype(np.float64)
    )
    assert (
        np.abs(yb_pt - y_prix).max() / max(float(np.abs(y_prix).max()), 1e-12)
        < 1e-5
    )

    gpt_blk = types.SimpleNamespace(
        ln_1=_pt_ln(d),
        ln_2=_pt_ln(d),
        attn=types.SimpleNamespace(
            c_attn=types.SimpleNamespace(
                weight=torch.zeros(d, 3 * d), bias=torch.zeros(3 * d)
            ),
            c_proj=types.SimpleNamespace(
                weight=torch.zeros(d, d), bias=torch.zeros(d)
            ),
        ),
        mlp=types.SimpleNamespace(
            c_fc=types.SimpleNamespace(
                weight=torch.zeros(d, ffn), bias=torch.zeros(ffn)
            ),
            c_proj=types.SimpleNamespace(
                weight=torch.zeros(ffn, d), bias=torch.zeros(d)
            ),
        ),
    )
    fake_gpt = types.SimpleNamespace(
        transformer=types.SimpleNamespace(h=_SeqNoIter([gpt_blk]))
    )
    _reg.apply_checkpoint_weights_pytorch(fake_gpt, gpt_ckpt)
    np.testing.assert_allclose(
        gpt_blk.attn.c_attn.weight.numpy(),
        gpt_weights["l0_c_attn_w"].T,
    )
    assert gpt_blk.ln_1.eps == 1e-5

    bad_pt_bert = types.SimpleNamespace(
        full=False, encoder=types.SimpleNamespace(layer=fake_bert_layers[:1])
    )
    with pytest.raises(ValueError, match="Expected 2 BERT layers"):
        _reg.apply_checkpoint_weights_pytorch(bad_pt_bert, bert_ckpt)
    bad_prix_bert = types.SimpleNamespace(
        encoder=types.SimpleNamespace(layer=fake_bert_layers[:1])
    )
    with pytest.raises(ValueError, match="Expected 2 BERT layers"):
        _reg.apply_checkpoint_weights(bad_prix_bert, bert_ckpt)


def test_nmae_summarize_and_session_merge():
    """Verify `_err`, `summarize`, and `merge_sessions` pool `nmae_all`."""
    import benchmark_fss_modes as bfm
    import real_weights as rw

    ref = np.array([[2.0, -2.0]], dtype=np.float64)
    got = np.array([[2.2, -1.8]], dtype=np.float64)
    err = bfm._err(got, ref)
    assert np.isclose(err["mae"], 0.2)
    assert np.isclose(err["nmae"], 0.1)

    s1 = {
        "time_samples": [1.0, 2.0],
        "rounds_samples": [10, 10],
        "online_bytes_1p_samples": [100.0, 100.0],
        "key_bytes_1p_samples": [200.0, 200.0],
        "key_bytes_1p_l128_samples": [200.0, 200.0],
        "mae_all": [0.2, 0.4],
        "nmae_all": [0.1, 0.2],
        "max_err_all": [0.3, 0.5],
        "seq_len": 4,
        "d_model": 8,
        "n_layers": 1,
        "measured_layers": 1,
    }
    s2 = {
        **s1,
        "time_samples": [3.0, 4.0],
        "mae_all": [0.6, 0.8],
        "nmae_all": [0.3, 0.4],
        "max_err_all": [0.7, 0.9],
    }
    doc1 = {
        "_env": {"timestamp": "2026-01-01T00:00:00"},
        "spline": {
            "_env": {
                "cfg_hash": "h1",
                "loadavg": 0.1,
                "timestamp": "2026-01-01T00:00:00",
            },
            "primitives": {},
            "sublayers": {},
            "models": {"bert_base": dict(s1)},
        },
    }
    doc2 = {
        "_env": {"timestamp": "2026-01-01T00:01:00"},
        "spline": {
            "_env": {
                "cfg_hash": "h1",
                "loadavg": 0.2,
                "timestamp": "2026-01-01T00:01:00",
            },
            "primitives": {},
            "sublayers": {},
            "models": {"bert_base": dict(s2)},
        },
    }
    merged = bfm.merge_sessions([doc1, doc2])
    bb = merged["spline"]["models"]["bert_base"]
    assert np.isclose(bb["nmae"], 0.25)
    assert np.isclose(bb["nmae_p10"], np.percentile([0.1, 0.2, 0.3, 0.4], 10))
    rw_m = rw.merge_variant_sessions([dict(s1), dict(s2)])
    assert np.isclose(rw_m["nmae"], 0.25)


def test_tables_and_pareto_nmae_divergence_formatting(tmp_path, monkeypatch):
    """Verify NMAE columns, `div.` formatting, and `y_cap` scatter plotting."""
    import make_tables as mt
    import plot_paper as pp
    import tables_fidelity as tf

    assert tf._fmt_x(None) == "--"
    assert tf._fmt_x(float("inf")) == "div."
    assert tf._fmt_x(1.5e5) == r"\ensuremath{1.50\text{e}5}"

    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figures"
    tables_dir.mkdir()
    figs_dir.mkdir()
    monkeypatch.setattr(mt, "TABLES", str(tables_dir))
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", {})
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "guard", lambda *a, **k: True)
    monkeypatch.setattr(mt, "prov_row", lambda *a, **k: None)
    monkeypatch.setattr(mt, "load", lambda name: None)

    def _mk_var(nmae, full_nmae=0.002):
        mod = {
            "total_rounds": 40,
            "block_rounds": 40,
            "total_online_gb_1p": 0.12,
            "online_bytes_1p": 1e7,
            "total_key_gb_1p_l128": 2.4,
            "key_bytes_1p_l128": 2e8,
            "total_time_s": 12.0,
            "block_time_s": 1.0,
            "mae": nmae,
            "nmae": nmae,
            "n_layers": 12,
        }
        full = dict(mod, mae=full_nmae, nmae=full_nmae)
        return {
            "_env": {"prg": {"prng_effective": "aes128"}},
            "primitives": {},
            "sublayers": {},
            "models": {"bert_base": mod, "bert_base_full": full},
        }

    d = {
        "_env": {"prg": {"prng_effective": "aes128"}},
        "spline": _mk_var(0.0012),
        "step": _mk_var(0.0020),
        "sigma": _mk_var(0.0080),
        "curl": _mk_var(2.5e5, full_nmae=float("inf")),
        "crypten": _mk_var(float("nan"), full_nmae=float("inf")),
    }
    md_out = mt.fss_tables(d)
    assert "Block NMAE" in md_out
    assert "2.5e5" in md_out and "div." in md_out
    fss_tex = mt.CHECK_OUTPUTS[str(tables_dir / "fss_bert_base.tex")]
    assert r"\textbf{Block NMAE}" in fss_tex
    assert r"\textbf{div.}" in fss_tex
    assert r"\text{div.}" not in fss_tex
    assert r"\textbf{2.5e5}" in fss_tex
    assert r"\textbf{$" not in fss_tex
    assert mt._fmt_err_tex(1.5, math_sci=True, bold_fail=True) == (
        r"$\boldsymbol{1.50\text{e}0}$"
    )
    assert mt._fmt_err_macro(2.5e5, is_nmae=True) == "2.5e5"
    assert r"\ensuremath{" in mt.MACROS["StepVsCurlMaeX"]

    assert (
        tf._fmt_factor_cell(
            {
                "Impl": {"mae": float("inf")},
                "Prot": {"mae": 2.0},
                "Tot": {"mae": float("inf")},
            },
            "mae",
        )
        == r"div. / 2.0$\times$ (\textbf{div.})"
    )
    assert tf._fmt_factor_cell(
        {"Impl": {"mae": 1.5e5}, "Tot": {"mae": 1.5e5}}, "mae"
    ) == (r"$\boldsymbol{1.50\text{e}5\times}$")

    all_div = {
        "_env": {"prg": {"prng_effective": "aes128"}},
        "spline": _mk_var(float("inf")),
        "step": _mk_var(float("nan")),
    }
    assert "div." in mt.fss_tables(all_div)

    mt.fss_ablation_table(d)
    ab_tex = mt.CHECK_OUTPUTS[str(tables_dir / "fss_ablation.tex")]
    assert r"\textbf{1L NMAE} & \textbf{12L NMAE}" in ab_tex
    assert r"\textbf{div.}" in ab_tex
    assert r"\text{div.}" not in ab_tex

    mod_doc = {
        "_env": {"prg": {"prng_effective": "aes128"}},
        "spline": {
            "_env": {"prg": {"prng_effective": "aes128"}},
            "models": {
                "gemma3_270m": {
                    "block_time_s": 1.5,
                    "mae": 0.002,
                    "nmae": 0.0012,
                }
            },
        },
        "curl": {
            "_env": {"prg": {"prng_effective": "aes128"}},
            "models": {
                "gemma3_270m": {
                    "block_time_s": 1.2,
                    "mae": float("inf"),
                    "nmae": float("inf"),
                }
            },
        },
    }
    monkeypatch.setattr(
        mt,
        "load",
        lambda name: mod_doc if name == "fss_modern_cpu.json" else None,
    )
    md_mod = mt.modern_tables()
    assert "0.0012" in md_mod and "div." in md_mod
    mod_tex = mt.CHECK_OUTPUTS[str(tables_dir / "modern.tex")]
    assert r"\textbf{div.}" in mod_tex
    assert mt.MACROS["ModernGemmaThreeTwoSevenZeroMCurlMae"] == "div."

    def _base_mod(nmae):
        return {
            "total_rounds": 40,
            "total_online_gb_1p": 0.12,
            "total_key_gb_1p": 1.8,
            "total_time_s": 2.5,
            "mae": nmae,
            "nmae": nmae,
        }

    base_sigma_cpu = {
        "variants": {
            "sigma_official_cpu": {"models": {"bert_base": _base_mod(0.01)}}
        }
    }
    base_prix_doc = {
        "sigma": {"models": {"bert_base": _base_mod(float("inf"))}},
        "fusefss": {"models": {"bert_base": _base_mod(0.02)}},
    }
    base_tex, base_macros = tf.fss_baseline_rows(
        base_prix_doc, base_sigma_cpu, {}, include_spline=False
    )
    assert "block NMAE" in base_tex and "div." in base_tex
    assert base_macros["BaseOfficialSigmaBertMae"] == "0.01"

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    style = {k: (lab, col, mk, ls) for k, lab, col, mk, ls in pp.PRESETS}
    cap = pp._draw_pareto_panel(
        ax,
        ["curl"],
        {"curl": [(0.0, 2.0, 120.0), (1.0, 4.0, 0.02)]},
        style,
        y_cap=5.0,
    )
    assert cap is True and len(ax.texts) == 1
    assert ax.texts[0].get_text() == "Curl (120)"
    assert tuple(ax.texts[0].xy) == (2.0, 5.0)
    plt.close(fig)

    monkeypatch.setattr(pp, "FIGS", str(figs_dir))
    pareto_d = {
        "spline@0": _mk_var(0.0015),
        "spline@1": _mk_var(0.0010),
        "curl@0": _mk_var(1.2),
        "curl@1": _mk_var(120.0),
    }
    monkeypatch.setattr(
        pp,
        "load_json",
        lambda name: (
            pareto_d
            if name == "fss_pareto_cpu.json"
            else (d if name == "fss_modes_cpu.json" else None)
        ),
    )
    assert pp.plot_fig_tradeoff() is True
    assert pp.plot_fig_pareto() is True
    assert (figs_dir / "fig_tradeoff.pdf").exists()
    assert (figs_dir / "fig_pareto.pdf").exists()


def test_artifact_check_load_wait_and_plan_cpu_sets(monkeypatch):
    common_dir = os.path.join(ROOT, "baselines", "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    import artifact

    calls = iter([(5.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    slept = []
    monkeypatch.setattr(os, "getloadavg", lambda: next(calls))
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    la = artifact.check_load(2.0, wait_s=30)
    assert la == 1.0 and slept == [15]

    monkeypatch.setattr(os, "getloadavg", lambda: (5.0, 0.0, 0.0))
    with pytest.raises(SystemExit):
        artifact.check_load(2.0, wait_s=0)

    assert artifact.plan_cpu_sets(2, pin_cores=True, available=range(8)) == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    ]
    assert (
        artifact.plan_cpu_sets(2, pin_cores=False, available=range(8)) is None
    )
    assert artifact.plan_cpu_sets(
        2, pin_cores=True, cores_per_process=2, available=range(8)
    ) == [[0, 1], [2, 3]]


def test_external_bert128_comm_and_extrapolation():
    import benchmark_external_bert128 as eb

    c_shaft = eb._normalize_comm_bytes("shaft", 2000)
    assert c_shaft["online_bytes_1p"] == 1000.0
    assert c_shaft["online_bytes_bidir"] == 2000.0

    c_curl = eb._normalize_comm_bytes("curl", 2000)
    assert c_curl["online_bytes_1p"] == 2000.0
    assert c_curl["online_bytes_bidir"] == 4000.0

    meta_1l = {
        "repo": "test/bert",
        "layer_start": 6,
        "layer_end": 7,
    }
    row_1l = eb._build_model_row(
        "bert_base_16",
        16,
        meta_1l,
        "shaft",
        [1.5],
        [200.0],
        [40],
        [2_000_000.0],
        [0.01],
        [0.02],
        [0.05],
        [0.1],
    )
    assert row_1l["measured"] is False
    assert row_1l["n_layers"] == 12
    assert row_1l["measured_layers"] == 1
    assert row_1l["total_rounds_extrapolated"] == 480
    assert row_1l["total_online_gb_1p_extrapolated"] == pytest.approx(0.012)
    assert row_1l["total_time_s_extrapolated"] == pytest.approx(18.0)
    assert "total_rounds" not in row_1l

    meta_12l = {
        "repo": "test/bert",
        "layer_start": 0,
        "layer_end": 12,
    }
    row_12l = eb._build_model_row(
        "bert_base_full",
        128,
        meta_12l,
        "curl",
        [10.0],
        [1000.0],
        [500],
        [5_000_000_000.0],
        [0.004],
        [0.01],
        [0.02],
        [0.05],
    )
    assert row_12l["measured"] is True
    assert row_12l["n_layers"] == 12
    assert row_12l["total_rounds"] == 500
    assert row_12l["total_online_gb_1p"] == pytest.approx(5.0)


def test_ext128_provenance_check_and_plot(tmp_path, monkeypatch):
    import json

    import make_tables as mt
    import plot_paper as pp

    rdir = tmp_path / "res"
    fdir = tmp_path / "figs"
    rdir.mkdir()
    fdir.mkdir()

    net_lan = {
        "name": "lan",
        "latency_ms": 0.1,
        "bandwidth_mbps": 10000.0,
        "rtt_ms": 0.2,
        "method": "Linux tc netem on lo",
    }
    prix_env = {
        "git": {"commit": "abc1234", "diff_sha256": None},
        "cfg_hash": "0123456789abcdef",
        "prg": {
            "fss_prg_effective": "aes128-ni",
            "prng_effective": "aes128-ni",
            "secure": True,
        },
        "timestamp": "2026-12-09T10:00:00Z",
        "cpu": "TestCPU",
        "net_profile": net_lan,
    }

    def _prix_entry(rds, gb, ts, mae, nmae, merr):
        return {
            "_env": dict(prix_env),
            "models": {
                "bert_base_full": {
                    "measured": True,
                    "total_rounds": rds,
                    "total_online_gb_1p": gb,
                    "total_key_gb_1p": gb * 2,
                    "total_time_s": ts,
                    "mae": mae,
                    "nmae": nmae,
                    "max_err": merr,
                }
            },
        }

    prix_doc = {
        "_env": dict(prix_env),
        "spline": _prix_entry(504, 1.1, 4.0, 0.001, 0.002, 0.01),
        "spline_prob": _prix_entry(480, 0.9, 3.6, 0.0015, 0.003, 0.015),
        "step": _prix_entry(660, 0.6, 3.2, 0.0012, 0.0024, 0.012),
        "step_prob": _prix_entry(612, 0.5, 2.9, 0.0018, 0.0035, 0.018),
    }

    def _ext_meta(sys_name, clean=True, overrides=None):
        return {
            "system": sys_name,
            "commit": "deadbeef",
            "tree_clean": clean,
            "lock_sha256": "lockhash",
            "threat_model": "2PC semi-honest",
            "ring": "Z_2^64",
            "frac_bits": 12,
            "provider": "TFP",
            "overrides": overrides or {},
            "host_cpu": "TestCPU",
            "timestamp_utc": "2026-12-09T10:01:00Z",
            "net_profile": net_lan,
        }

    sigma_doc = {
        "meta": _ext_meta("SIGMA CPU"),
        "variants": {
            "sigma_official_cpu": {
                "meta": _ext_meta("SIGMA CPU"),
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 7056,
                        "total_online_gb_1p": 2.4,
                        "total_key_gb_1p": 45.0,
                        "total_time_s": 18.0,
                        "mae": 0.002,
                        "nmae": 0.004,
                        "max_err": 0.02,
                    }
                },
            }
        },
    }
    pytorch_doc = {
        "_meta": {"net_profile": net_lan},
        "variants": {
            "curl_official_cpu": {
                "meta": _ext_meta("Curl", overrides={"mpc.provider": "TFP"}),
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 1500,
                        "total_online_gb_1p": 4.2,
                        "total_time_s": 22.0,
                        "mae": 10.0,
                        "nmae": 20.0,
                        "max_err": 200.0,
                    }
                },
            }
        },
    }
    fss_gpu_doc = {
        "meta": _ext_meta("FuseFSS GPU"),
        "variants": {
            "sigma_official_gpu": {
                "meta": _ext_meta("SIGMA GPU"),
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 600,
                        "total_online_gb_1p": 2.4,
                        "total_time_s": 1.2,
                    }
                },
            },
            "fusefss_official_gpu": {
                "meta": _ext_meta("FuseFSS GPU"),
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_online_gb_1p": 1.8,
                        "total_time_s": 0.9,
                    }
                },
            },
        },
    }

    (rdir / "ext128_prix_lan_cpu_test.json").write_text(json.dumps(prix_doc))
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(json.dumps(sigma_doc))
    (rdir / "ext128_pytorch_lan_cpu_test.json").write_text(
        json.dumps(pytorch_doc)
    )
    (rdir / "ext128_fss_gpu_lan_gpu_test.json").write_text(
        json.dumps(fss_gpu_doc)
    )
    (rdir / "ext128_prix_lan_gpu_test.json").write_text(json.dumps(prix_doc))

    # Timestamp-based ranking prefers newer timestamp over alphabetical stem.
    older = rdir / "ext128_sigma_lan_cpu_z_old.json"
    older.write_text(
        json.dumps(
            {
                "meta": {
                    **_ext_meta("SIGMA CPU"),
                    "timestamp_utc": "2026-12-08T00:00:00Z",
                }
            }
        )
    )
    os.utime(older, (1000, 1000))
    chosen = pp._load_ext128_glob(str(rdir), "sigma", "lan", "cpu")
    assert chosen["meta"]["timestamp_utc"] == "2026-12-09T10:01:00Z"

    monkeypatch.setattr(mt, "RES", str(rdir))
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "PROVENANCE", [])
    assert mt.ext128_provenance_check() is True
    assert mt.REFUSED == []
    assert len(mt.PROVENANCE) == 2

    # Dirty upstream tree triggers refusal.
    dirty_sigma = json.loads(json.dumps(sigma_doc))
    dirty_sigma["variants"]["sigma_official_cpu"]["meta"]["tree_clean"] = False
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(
        json.dumps(dirty_sigma)
    )
    monkeypatch.setattr(mt, "REFUSED", [])
    mt.ext128_provenance_check()
    assert any("tree was modified" in r for _, r in mt.REFUSED)

    # Unshaped LAN run triggers refusal.
    unshaped_sigma = json.loads(json.dumps(sigma_doc))
    unshaped_np = {**net_lan, "method": "loopback (no shaping)"}
    unshaped_sigma["meta"]["net_profile"] = unshaped_np
    unshaped_sigma["variants"]["sigma_official_cpu"]["meta"]["net_profile"] = (
        unshaped_np
    )
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(
        json.dumps(unshaped_sigma)
    )
    monkeypatch.setattr(mt, "REFUSED", [])
    mt.ext128_provenance_check()
    assert any("without tc netem shaping" in r for _, r in mt.REFUSED)

    # Mismatched net_profile across files triggers refusal.
    mismatch_sigma = json.loads(json.dumps(sigma_doc))
    mismatch_np = {**net_lan, "bandwidth_mbps": 100.0}
    mismatch_sigma["meta"]["net_profile"] = mismatch_np
    mismatch_sigma["variants"]["sigma_official_cpu"]["meta"]["net_profile"] = (
        mismatch_np
    )
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(
        json.dumps(mismatch_sigma)
    )
    monkeypatch.setattr(mt, "REFUSED", [])
    mt.ext128_provenance_check()
    assert any("mismatched net_profile" in r for _, r in mt.REFUSED)

    # Restore clean SIGMA doc and render external tradeoff plot.
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(json.dumps(sigma_doc))
    monkeypatch.setattr(pp, "FIGS", str(fdir))
    assert (
        pp.plot_fig_external_tradeoff(
            results_dir=str(rdir), filename="fig_external_tradeoff_test.pdf"
        )
        is True
    )
    assert (fdir / "fig_external_tradeoff_test.pdf").exists()


def test_ext128_plaintext_schema_and_provenance_and_table(
    tmp_path, monkeypatch
):
    import json

    import benchmark_plaintext_bert128 as pb
    import make_tables as mt
    import plot_paper as pp

    meta_12 = {
        "repo": "textattack/bert-base-uncased-SST-2",
        "layer_start": 0,
        "layer_end": 12,
    }
    row_12 = pb._build_model_row(
        "bert_base_full",
        128,
        768,
        meta_12,
        [0.050, 0.052, 0.048],
        [3e-7],
        [7e-7],
        [1e-6],
        [5e-6],
    )
    assert row_12["measured"] is True
    assert row_12["total_rounds"] == 0
    assert row_12["total_online_gb_1p"] == 0.0
    assert row_12["total_key_gb_1p"] is None
    assert row_12["total_time_s"] == pytest.approx(0.050)

    meta_1 = {
        "repo": "textattack/bert-base-uncased-SST-2",
        "layer_start": 6,
        "layer_end": 7,
    }
    row_1 = pb._build_model_row(
        "bert_base_16",
        16,
        768,
        meta_1,
        [0.004, 0.005, 0.006],
        [2e-7],
        [5e-7],
        [1e-6],
        [3e-6],
    )
    assert row_1["measured"] is False
    assert row_1["total_rounds_extrapolated"] == 0
    assert row_1["total_time_s_extrapolated"] == pytest.approx(0.005 * 12)

    rdir = tmp_path / "res"
    tdir = tmp_path / "tables"
    fdir = tmp_path / "figs"
    rdir.mkdir()
    tdir.mkdir()
    fdir.mkdir()

    net_lan = {
        "name": "lan",
        "latency_ms": 0.1,
        "bandwidth_mbps": 10000.0,
        "rtt_ms": 0.2,
        "method": "Linux tc netem on lo",
    }
    prix_env = {
        "git": {"commit": "abc1234", "diff_sha256": None},
        "cfg_hash": "0123456789abcdef",
        "prg": {
            "fss_prg_effective": "aes128-ni",
            "prng_effective": "aes128-ni",
            "secure": True,
        },
        "timestamp": "2026-12-10T10:00:00Z",
        "cpu": "TestCPU",
        "net_profile": net_lan,
    }

    def _prix_entry(rds, gb, ts, toff, mae, nmae):
        return {
            "_env": dict(prix_env),
            "models": {
                "bert_base_full": {
                    "measured": True,
                    "total_rounds": rds,
                    "total_online_gb_1p": gb,
                    "total_key_gb_1p": gb * 2,
                    "total_time_s": ts,
                    "total_time_offline_s": toff,
                    "mae": mae,
                    "nmae": nmae,
                    "max_err": mae * 10,
                }
            },
        }

    prix_doc = {
        "_env": dict(prix_env),
        "spline": _prix_entry(564, 0.435, 6.0, 12.0, 0.001, 0.002),
        "step": _prix_entry(1020, 0.917, 3.2, 5.0, 0.0012, 0.0024),
    }

    def _ext_meta(sys_name, clean=True, frac_bits=12):
        return {
            "system": sys_name,
            "commit": "deadbeef",
            "tree_clean": clean,
            "lock_sha256": "lockhash",
            "threat_model": "2PC semi-honest",
            "ring": "Z_2^64",
            "frac_bits": frac_bits,
            "provider": "none" if frac_bits == 0 else "TFP",
            "overrides": {},
            "host_cpu": "TestCPU",
            "timestamp_utc": "2026-12-10T10:01:00Z",
        }

    sigma_doc = {
        "meta": {**_ext_meta("SIGMA CPU"), "net_profile": net_lan},
        "variants": {
            "sigma_official_cpu": {
                "meta": {**_ext_meta("SIGMA CPU"), "net_profile": net_lan},
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 7056,
                        "total_online_gb_1p": 0.825,
                        "total_key_gb_1p": 23.29,
                        "total_time_s": 150.0,
                        "total_time_offline_s": 180.0,
                        "mae": 0.01,
                        "nmae": 0.038,
                        "max_err": 0.6,
                    }
                },
            }
        },
    }
    pytorch_doc = {
        "_meta": {"net_profile": net_lan},
        "variants": {
            "curl_official_cpu": {
                "meta": {**_ext_meta("Curl"), "net_profile": net_lan},
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 1644,
                        "total_online_gb_1p": 3.488,
                        "total_time_s": 250.0,
                        "mae": 1e8,
                        "nmae": 7e8,
                        "max_err": 1e9,
                    }
                },
            }
        },
    }
    plain_doc = {
        "_meta": {"timestamp_utc": "2026-12-10T10:02:00Z"},
        "variants": {
            "plaintext_pytorch_cpu": {
                "meta": _ext_meta("Plaintext PyTorch", frac_bits=0),
                "models": {"bert_base_full": row_12},
            },
            "plaintext_jax_cpu": {
                "meta": _ext_meta("Plaintext JAX", frac_bits=0),
                "models": {
                    "bert_base_full": {
                        **row_12,
                        "time_s": 0.055,
                        "total_time_s": 0.055,
                    }
                },
            },
        },
    }

    (rdir / "ext128_prix_lan_cpu_test.json").write_text(json.dumps(prix_doc))
    (rdir / "ext128_sigma_lan_cpu_test.json").write_text(json.dumps(sigma_doc))
    (rdir / "ext128_pytorch_lan_cpu_test.json").write_text(
        json.dumps(pytorch_doc)
    )
    plain_path = rdir / "ext128_plaintext_cpu_test.json"
    plain_path.write_text(json.dumps(plain_doc))

    monkeypatch.setattr(mt, "RES", str(rdir))
    monkeypatch.setattr(mt, "TABLES", str(tdir))
    monkeypatch.setattr(mt, "WRITTEN", set())
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", None)

    assert mt.ext128_provenance_check() is True
    assert mt.REFUSED == []

    md_by_dev = mt.ext128_tables()
    tex_path = tdir / "ext128_cpu.tex"
    assert tex_path.exists()
    tex = tex_path.read_text()
    assert "Plaintext (PyTorch FP32)" in tex
    assert "Plaintext (JAX JIT FP32)" in tex
    assert r"vs.\ Plain" in tex
    assert r"64$\times$" in tex
    assert mt.MACROS["ExtBertCpuPlaintextPytorchMs"] == "50.0"
    assert mt.MACROS["ExtBertCpuStepLanVsPlainX"] == "64"
    assert "ExtBertCpuPlaintextPytorchNmae" not in mt.MACROS
    assert "ExtBertCpuPlaintextJaxNmae" not in mt.MACROS
    assert r"1.0$\times$ & -- \\" in tex
    assert r"1.1$\times$ & -- \\" in tex
    step_tex_path = tdir / "step_ext128_cpu.tex"
    assert step_tex_path.exists()
    step_tex = step_tex_path.read_text()
    assert "PriX &" in step_tex
    assert "SplineX" not in step_tex
    assert "Local (s)" not in step_tex
    assert "Local (s)" not in tex
    assert "0.050" in step_tex
    assert r"1.0$\times$ & -- \\" in step_tex
    assert r"1.1$\times$ & -- \\" in step_tex
    assert "ExtBertCpuSigmaVsStepLanX" in mt.MACROS
    assert "ExtBertCpuStepVsSigmaKeyPct" in mt.MACROS
    assert "vs. Plain" in md_by_dev["cpu"]
    assert "64x" in md_by_dev["cpu"]
    assert "| 1.0x | — |" in md_by_dev["cpu"]
    assert "| 1.1x | — |" in md_by_dev["cpu"]

    # Dirty or missing-meta plaintext triggers refusal in provenance check.
    dirty_plain = json.loads(json.dumps(plain_doc))
    dirty_plain["variants"]["plaintext_pytorch_cpu"]["meta"]["tree_clean"] = (
        False
    )
    plain_path.write_text(json.dumps(dirty_plain))
    monkeypatch.setattr(mt, "REFUSED", [])
    mt.ext128_provenance_check()
    assert any("tree was modified" in r for _, r in mt.REFUSED)

    missing_meta_plain = json.loads(json.dumps(plain_doc))
    del missing_meta_plain["variants"]["plaintext_jax_cpu"]["meta"]
    plain_path.write_text(json.dumps(missing_meta_plain))
    monkeypatch.setattr(mt, "REFUSED", [])
    mt.ext128_provenance_check()
    assert any("missing meta" in r for _, r in mt.REFUSED)

    # Without plaintext file, ext128_tables() omits vs. Plain cleanly.
    plain_path.unlink()
    md_no_plain = mt.ext128_tables()
    tex_no_plain = tex_path.read_text()
    assert r"vs.\ Plain" not in tex_no_plain
    assert "vs. Plain" not in md_no_plain["cpu"]

    # Restore clean plaintext and verify figure renders cleanly.
    plain_path.write_text(json.dumps(plain_doc))
    monkeypatch.setattr(pp, "FIGS", str(fdir))
    assert (
        pp.plot_fig_external_tradeoff(
            results_dir=str(rdir), filename="fig_external_tradeoff_plain.pdf"
        )
        is True
    )
    assert (fdir / "fig_external_tradeoff_plain.pdf").exists()
    step_keys = [row[0] for row in pp._STEP_EXT128_STYLES]
    assert "plaintext_pytorch" in step_keys
    assert "plaintext_jax" not in step_keys
    assert (
        pp.plot_fig_step_external_tradeoff(
            results_dir=str(rdir),
            filename="fig_step_external_tradeoff_plain.pdf",
        )
        is True
    )
    assert (fdir / "fig_step_external_tradeoff_plain.pdf").exists()


def test_step_paper_tables_and_plot(tmp_path, monkeypatch):
    """Step-only paper tables, hardware/compile, and WAN+LAN plot."""
    import json

    import make_tables as mt
    import plot_paper as pp

    env = {
        "git": {"commit": "abc1234", "diff_sha256": None},
        "cfg_hash": "0123456789abcdef",
        "prg": {
            "fss_prg_effective": "aes128-ni",
            "prng_effective": "aes128-ni",
            "secure": True,
        },
        "timestamp": "2026-12-10T10:00:00Z",
        "cpu": "AMD EPYC 7B13",
    }
    hw_doc = {
        "_meta": {
            "bench": "hardware",
            "device": "cpu",
            "label": "cpu",
            "matmul_impl": "f64",
            "all_bit_exact": True,
        },
        "matmuls": {
            "ffn_up": {
                "ring_ms": 2.0,
                "f32_ms": 0.5,
                "overhead_x": 4.0,
                "bit_exact": True,
                "impl": "f64",
            }
        },
        "block": {
            "mode": "step",
            "block_time_s": 0.42,
            "mae": 1e-4,
            "_env": env,
        },
        "_env": env,
    }
    comp_doc = {
        "_meta": {"bench": "compile", "device": "cpu", "label": "cpu"},
        "runs": {
            "step/bert_base": {
                "mode": "step",
                "model": "bert_base",
                "cold_s": 12.0,
                "warm_cache_s": 4.0,
                "steady_s": 0.5,
                "cache_speedup_x": 3.0,
                "cache_mb": 2.0,
                "_env": env,
            },
            "step/bert_base_16": {
                "mode": "step",
                "model": "bert_base_16",
                "cold_s": 9.0,
                "warm_cache_s": 3.0,
                "steady_s": 0.2,
                "cache_speedup_x": 3.0,
                "cache_mb": 1.5,
                "_env": env,
            },
        },
        "_env": env,
    }
    glue_doc = {
        "runs": {
            "bert_base_mnli_full_s128": {
                "model": "bert_base_mnli",
                "sample_tag": "full",
                "seq_len": 128,
                "n_samples": 9815,
                "meta": {"task": "mnli"},
                "plaintext": {"acc": 0.846, "acc_ci95": [0.838, 0.853]},
                "variants": {
                    "step": {
                        "_env": env,
                        "n_samples": 9815,
                        "agreement": 0.998,
                        "agreement_k": 9795,
                        "agreement_ci95": [0.997, 0.999],
                        "plaintext_acc": 0.846,
                        "task_acc": 0.845,
                        "task_acc_ci95": [0.837, 0.852],
                        "acc_delta": -0.001,
                        "mcnemar_p": 1.0,
                        "logit_mae": 0.008,
                        "logit_nmae": 0.003,
                    }
                },
            }
        }
    }
    llm_doc = {
        "_env": env,
        "smollm2_135m": {
            "variants": {
                "step": {
                    "_env": env,
                    "ppl_plain": 18.2,
                    "ppl_mpc": 18.4,
                    "top1_agree": 0.97,
                    "kl_mean": 0.002,
                    "layers": [{"nmae": 0.004}],
                }
            }
        },
    }
    rw_doc = {
        "_env": env,
        "gemma3_270m": {
            "6": {
                "x_max_abs": 2500.0,
                "variants": {
                    "step": {
                        "_env": env,
                        "rounds": 12,
                        "online_bytes_1p": 45_000_000,
                        "nmae": 0.006,
                        "mae": 0.003,
                    }
                },
            }
        },
    }

    rdir = tmp_path / "results"
    tdir = tmp_path / "tables"
    fdir = tmp_path / "figures"
    for d in (rdir, tdir, fdir):
        d.mkdir()
    (rdir / "hardware_cpu_amd.json").write_text(json.dumps(hw_doc))
    (rdir / "compile_cpu_amd.json").write_text(json.dumps(comp_doc))
    (rdir / "glue_full_cpu_test.json").write_text(json.dumps(glue_doc))
    (rdir / "llm_fidelity_cpu.json").write_text(json.dumps(llm_doc))
    (rdir / "real_weights_cpu.json").write_text(json.dumps(rw_doc))

    def _prix_entry(rds, gb, ts, toff, nmae):
        return {
            "_env": env,
            "models": {
                "bert_base_full": {
                    "measured": True,
                    "total_rounds": rds,
                    "total_online_gb_1p": gb,
                    "total_key_gb_1p": gb * 2,
                    "total_time_s": ts,
                    "total_time_offline_s": toff,
                    "mae": nmae / 2,
                    "nmae": nmae,
                    "max_err": nmae * 5,
                }
            },
        }

    ext_meta = {
        "system": "SIGMA CPU",
        "commit": "deadbeef",
        "tree_clean": True,
        "lock_sha256": "lockhash",
        "threat_model": "2PC semi-honest",
        "ring": "Z_2^64",
        "frac_bits": 12,
        "provider": "TFP",
        "overrides": {},
        "host_cpu": "AMD EPYC 7B13",
        "timestamp_utc": "2026-12-10T10:01:00Z",
    }
    for prof, scale in (("lan", 1.0), ("wan", 8.0)):
        net_prof = {
            "name": prof,
            "latency_ms": 0.1 if prof == "lan" else 40.0,
            "bandwidth_mbps": 10000.0 if prof == "lan" else 100.0,
            "rtt_ms": 0.2 if prof == "lan" else 80.0,
            "method": "Linux tc netem on lo",
        }
        (rdir / f"ext128_prix_{prof}_cpu_test.json").write_text(
            json.dumps(
                {
                    "_env": {**env, "net_profile": net_prof},
                    "step": _prix_entry(
                        1020, 0.917, 3.2 * scale, 5.0 * scale, 0.0024
                    ),
                    "step_prob": _prix_entry(
                        1010, 0.450, 2.5 * scale, 4.0 * scale, 0.0040
                    ),
                }
            )
        )
        (rdir / f"ext128_sigma_{prof}_cpu_test.json").write_text(
            json.dumps(
                {
                    "meta": {**ext_meta, "net_profile": net_prof},
                    "variants": {
                        "sigma_official_cpu": {
                            "meta": {**ext_meta, "net_profile": net_prof},
                            "models": {
                                "bert_base_full": {
                                    "measured": True,
                                    "total_rounds": 7056,
                                    "total_online_gb_1p": 0.825,
                                    "total_key_gb_1p": 23.29,
                                    "total_time_s": 150.0 * scale,
                                    "total_time_offline_s": 180.0 * scale,
                                    "mae": 0.01,
                                    "nmae": 0.038,
                                    "max_err": 0.6,
                                }
                            },
                        }
                    },
                }
            )
        )

    monkeypatch.setattr(mt, "RES", str(rdir))
    monkeypatch.setattr(mt, "TABLES", str(tdir))
    monkeypatch.setattr(mt, "WRITTEN", set())
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", None)

    assert mt.hardware_tables() is True
    assert mt.compile_tables() is True
    mt.glue_tables()
    assert mt.step_checkpoint_table() is True
    mt.ext128_tables()
    assert mt.REFUSED == []

    step_hw = (tdir / "step_hardware.tex").read_text()
    assert "Block (PriX, s)" in step_hw
    assert mt.MACROS["StepHwCpuBlockS"] == "0.42"
    step_comp = (tdir / "step_compile.tex").read_text()
    assert "Preset" not in step_comp
    assert "Model" not in step_comp
    assert "12.00" in step_comp
    assert "bert_base_16" not in step_comp and "9.00" not in step_comp
    step_glue = (tdir / "step_glue_full.tex").read_text()
    assert "PriX" in step_glue
    assert mt.MACROS["GlueMnliPlainAcc"] == "84.6"
    assert mt.MACROS["GlueFullTotalSamples"] == "9,815"
    step_ckpt = (tdir / "step_checkpoints.tex").read_text()
    assert "SmolLM2-135M (30L)" in step_ckpt
    assert "Gemma 3-270M" in step_ckpt
    assert mt.MACROS["StepRwGemmaThreeMaxAbs"] == "2,500"
    assert "StepRwMinNmae" in mt.MACROS
    assert "StepRwMaxNmae" in mt.MACROS
    step_ext = (tdir / "step_ext128_cpu.tex").read_text()
    assert "PriX &" in step_ext
    assert "PriX-Prob" in step_ext
    assert "SplineX" not in step_ext

    monkeypatch.setattr(pp, "FIGS", str(fdir))
    assert (
        pp.plot_fig_step_external_tradeoff(
            results_dir=str(rdir),
            filename="fig_step_external_tradeoff_wan.pdf",
        )
        is True
    )
    assert (fdir / "fig_step_external_tradeoff_wan.pdf").exists()


def test_crypten_tuple_cache_helpers(tmp_path):
    import benchmark_prix_vs_crypten as pvc
    import torch

    k1 = pvc._tuple_cache_key(
        "generate_additive_triple",
        ([1, 4], [4, 2], "mul"),
        {"device": torch.device("cpu"), "meta": {"b": [2, 1], "a": {3, 1}}},
    )
    k2 = pvc._tuple_cache_key(
        "generate_additive_triple",
        ([1, 4], [4, 2], "mul"),
        {"meta": {"a": {1, 3}, "b": [2, 1]}, "device": torch.device("cpu")},
    )
    assert k1 == k2
    assert hash(k1) == hash(k2)

    class _Inner:
        def __init__(self, t):
            self._tensor = t

        @property
        def device(self):
            return self._tensor.device

        def clone(self):
            return _Inner(self._tensor.clone())

    class _Outer:
        def __init__(self, t):
            self._tensor = _Inner(t)

        @property
        def device(self):
            return self._tensor.device

        def clone(self):
            return _Outer(self._tensor._tensor.clone())

    w = _Outer(torch.zeros((2, 3), dtype=torch.int64))
    assert pvc._tuple_bytes((w, torch.ones((4,), dtype=torch.int64))) == 80

    class _FakeProvider:
        TRACEABLE_FUNCTIONS = ["generate_additive_triple"]
        _DEFAULT_CACHE_PATH = ""

        def __init__(self):
            self.tracing = False
            self.request_cache = []
            self.tuple_cache = {}
            self.calls = 0

        def trace(self, tracing=True):
            self.tracing = tracing

        def __getattribute__(self, name):
            is_traceable = name in _FakeProvider.TRACEABLE_FUNCTIONS
            if is_traceable and object.__getattribute__(self, "tracing"):

                def _traced(*args, **kwargs):
                    object.__getattribute__(self, "request_cache").append(
                        (name, args, kwargs)
                    )
                    return object.__getattribute__(self, name)(*args, **kwargs)

                return _traced
            return object.__getattribute__(self, name)

        def generate_additive_triple(self, s0, s1, op, device=None):
            self.calls += 1
            return (
                _Outer(torch.full(s0, 3, dtype=torch.int64)),
                _Outer(torch.full(s1, 5, dtype=torch.int64)),
                _Outer(torch.full(s0, 15, dtype=torch.int64)),
            )

    prov = _FakeProvider()

    def _workload():
        a1, b1, c1 = prov.generate_additive_triple((2, 2), (2, 2), "mul")
        c1._tensor._tensor += 99
        a2, b2, c2 = prov.generate_additive_triple((2, 2), (2, 2), "mul")
        c2._tensor._tensor += 7
        return int(c1._tensor._tensor[0, 0] + c2._tensor._tensor[0, 0])

    cache_dir = str(tmp_path / "tcache")
    cinfo = pvc.trace_and_fill_tuple_cache(prov, _workload, cache_dir=cache_dir)
    assert prov._DEFAULT_CACHE_PATH == cache_dir
    assert cinfo["n_requests"] == 2
    assert cinfo["n_unique_keys"] == 1
    assert cinfo["key_bytes_1p"] == 2 * (3 * 4 * 8)
    assert cinfo["unique_bytes_1p"] == 3 * 4 * 8
    assert prov.calls == 4  # 2 traced + 2 offline fill

    # Multiple replay passes succeed and clones isolate in-place mutations.
    for _ in range(3):
        with pvc.cached_provider_context(
            prov, cinfo["tuples"], require_zero_misses=True
        ) as stats:
            res = _workload()
        assert res == (15 + 99) + (15 + 7)
        assert stats == {"hits": 2, "misses": 0}
    assert prov.calls == 4

    with pytest.raises(RuntimeError, match="missed 1 request"):
        with pvc.cached_provider_context(
            prov, cinfo["tuples"], require_zero_misses=True
        ):
            prov.generate_additive_triple((3, 3), (3, 3), "mul")


def test_external_bert128_build_model_row_cached_and_extrapolated():
    import benchmark_external_bert128 as eb

    meta_1l = {"repo": "test/bert", "layer_start": 6, "layer_end": 7}
    row_1l = eb._build_model_row(
        "bert_base_16",
        16,
        meta_1l,
        "curl",
        [1.2],
        [100.0],
        [137],
        [1_000_000.0],
        [0.01],
        [0.02],
        [0.05],
        [0.1],
        key_bytes_1p=500_000_000,
        time_offline_s=2.5,
        cache_info={"cache_mode": "cached_online", "cache_misses_per_pass": 0},
    )
    assert row_1l["cache_mode"] == "cached_online"
    assert row_1l["key_bytes_1p"] == pytest.approx(500_000_000.0)
    assert row_1l["time_offline_s"] == pytest.approx(2.5)
    assert row_1l["total_key_gb_1p_extrapolated"] == pytest.approx(6.0)
    assert row_1l["total_time_offline_s_extrapolated"] == pytest.approx(30.0)

    meta_12l = {"repo": "test/bert", "layer_start": 0, "layer_end": 12}
    row_12l = eb._build_model_row(
        "bert_base_full",
        128,
        meta_12l,
        "shaft",
        [10.0],
        [1000.0],
        [1440],
        [10_000_000_000.0],
        [0.004],
        [0.01],
        [0.02],
        [0.05],
        key_bytes_1p=8_480_000_000,
        time_offline_s=45.0,
        cache_info={"cache_mode": "cached_online", "cache_misses_per_pass": 0},
    )
    assert row_12l["total_key_gb_1p"] == pytest.approx(8.48)
    assert row_12l["total_time_offline_s"] == pytest.approx(45.0)


def test_ext128_tables_and_plot_cached_vs_inline(tmp_path, monkeypatch):
    import json

    import make_tables as mt
    import plot_paper as pp

    rdir = tmp_path / "res"
    tdir = tmp_path / "tables"
    fdir = tmp_path / "figs"
    rdir.mkdir()
    tdir.mkdir()
    fdir.mkdir()

    net_lan = {
        "name": "lan",
        "latency_ms": 0.1,
        "bandwidth_mbps": 10000.0,
        "rtt_ms": 0.2,
        "method": "Linux tc netem on lo",
    }
    ext_meta = {
        "system": "Curl",
        "commit": "deadbeef",
        "tree_clean": True,
        "lock_sha256": "lockhash",
        "threat_model": "2PC semi-honest + cached TFP online replay",
        "ring": "Z_2^64",
        "frac_bits": 16,
        "provider": "TFP (cached online, TupleProvider)",
        "overrides": {"mpc.provider": "TFP"},
        "host_cpu": "TestCPU",
        "timestamp_utc": "2026-12-10T10:01:00Z",
        "net_profile": net_lan,
    }
    plain_doc = {
        "_meta": {"timestamp_utc": "2026-12-10T10:00:00Z"},
        "variants": {
            "plaintext_pytorch_cpu": {
                "meta": {
                    **ext_meta,
                    "system": "Plaintext",
                    "frac_bits": 0,
                    "provider": "none",
                    "overrides": {},
                },
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 0,
                        "total_online_gb_1p": 0.0,
                        "total_time_s": 0.05,
                        "nmae": 7e-7,
                    }
                },
            }
        },
    }
    pytorch_cached = {
        "_meta": {"net_profile": net_lan, "pytorch_inline": False},
        "variants": {
            "curl_official_cpu": {
                "meta": ext_meta,
                "models": {
                    "bert_base_full": {
                        "measured": True,
                        "total_rounds": 1644,
                        "total_online_gb_1p": 3.488,
                        "total_key_gb_1p": 7.30,
                        "total_time_s": 140.0,
                        "total_time_offline_s": 60.0,
                        "mae": 1e8,
                        "nmae": 7e8,
                        "max_err": 1e9,
                    }
                },
            }
        },
    }
    (rdir / "ext128_plaintext_cpu_test.json").write_text(json.dumps(plain_doc))
    (rdir / "ext128_pytorch_lan_cpu_test.json").write_text(
        json.dumps(pytorch_cached)
    )

    monkeypatch.setattr(mt, "RES", str(rdir))
    monkeypatch.setattr(mt, "TABLES", str(tdir))
    monkeypatch.setattr(mt, "WRITTEN", set())
    monkeypatch.setattr(mt, "REFUSED", [])
    monkeypatch.setattr(mt, "PROVENANCE", [])
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", None)

    assert mt.ext128_provenance_check() is True
    assert mt.REFUSED == []
    md_by_dev = mt.ext128_tables()
    tex = (tdir / "ext128_cpu.tex").read_text()
    assert "Curl &" in tex
    assert r"Curl$^\ast$" not in tex
    assert "7.30" in tex
    assert "60.00" in tex
    assert mt.MACROS["ExtBertCpuCurlKeyGB"] == "7.30"
    assert mt.MACROS["ExtBertCpuCurlOffS"] == "60.00"
    assert "Curl*" not in md_by_dev["cpu"]

    monkeypatch.setattr(pp, "FIGS", str(fdir))
    assert (
        pp.plot_fig_external_tradeoff(
            results_dir=str(rdir), filename="fig_ext_cached_test.pdf"
        )
        is True
    )
    assert (fdir / "fig_ext_cached_test.pdf").exists()


def test_pytorch_times_cached_vs_inline():
    import tables_fidelity as tf

    lbl = tf.PYTORCH_LABEL
    doc_cached = {
        "crypten": {
            "curl": {
                "llm": {lbl: 7000.0},
                "offline": {"llm": {lbl: 5000.0}},
                "comm": {
                    "llm": {
                        lbl: {
                            "rounds": 137,
                            "bytes": 2.9e8,
                            "key_bytes_1p": 6.08e8,
                        }
                    }
                },
                "accuracy": {"llm": {lbl: {"mae": 3.0}}},
            }
        },
        "prix": {
            "curl": {
                "llm": {lbl: 400.0},
                "comm": {
                    "llm": {
                        lbl: {"rounds": 50, "bytes": 1e8, "key_bytes_1p": 2e8}
                    }
                },
            }
        },
        "prix_online": {
            "curl": {
                "llm": {lbl: 250.0},
                "comm": {
                    "llm": {
                        lbl: {"rounds": 50, "bytes": 1e8, "key_bytes_1p": 2e8}
                    }
                },
            }
        },
    }
    res_cached = tf._pytorch_times(doc_cached, "curl", artifact=True)
    assert res_cached == {
        "time": pytest.approx(7.0),
        "total": pytest.approx(12.0),
    }

    doc_inline = {
        "crypten": {
            "curl": {
                "llm": {lbl: 12300.0},
                "comm": {"llm": {lbl: {"rounds": 137, "bytes": 2.9e8}}},
            }
        }
    }
    res_inline = tf._pytorch_times(doc_inline, "curl", artifact=True)
    assert res_inline == {
        "time": pytest.approx(12.3),
        "total": pytest.approx(12.3),
    }

    res_prix = tf._pytorch_times(doc_cached, "curl", artifact=False)
    assert res_prix == {
        "time": pytest.approx(0.25),
        "total": pytest.approx(0.4),
    }


def test_prix_single_paper_consolidation(tmp_path, monkeypatch):
    """Flagship paper/prix.tex and its range artifacts stay SplineX-free."""
    sys.path.insert(0, BENCH)
    import make_tables as mt
    import matplotlib.pyplot as plt
    import plot_paper as pp

    prix_tex = open(os.path.join(ROOT, "paper", "prix.tex")).read()
    assert "spline" not in prix_tex.lower()
    assert "ugurbil2026spline" not in prix_tex
    for needle in (
        "step_range_stats",
        "fig_step_range",
        r"\label{sec:diagnosis}",
        r"\label{prop:bias}",
        r"\label{sec:security}",
    ):
        assert needle in prix_tex

    agents_md = open(os.path.join(ROOT, "AGENTS.md")).read()
    assert (
        "`spline.tex`, `system.tex`, and `comparison.tex` are unpublished"
        in agents_md
    )

    sample = {
        "stats": {
            "bert_base_sst2": {
                "norm_input": {
                    "min": 2.3e-3,
                    "p50": 0.965,
                    "max": 1828.0,
                    "log2_edges": [-4.0, 0.0, 4.0],
                    "counts": [1, 2],
                    "quantiles": {
                        "min": 0.25,
                        "p1": 0.25,
                        "p50": 1.0,
                        "p99": 4.0,
                        "max": 8.0,
                    },
                },
                "act_input": {"quantiles": {"p99.9": 7.89, "max": 138.0}},
                "fss_domain": {
                    "act_frac_ge_2p12": 0.0,
                    "norm_frac_ge_2p16": 0.0,
                    "norm_frac_ge_2p16_prescaled": 0.0,
                },
            }
        },
        "sweep": {
            "step": {
                "functions": {
                    "inv_sqrt": {
                        "x": [2.0**-16, 1.0, 2.0**15],
                        "rel_err": [1e-3, 1e-3, 1e-3],
                    }
                }
            },
            "sigma": {
                "functions": {
                    "inv_sqrt": {
                        "x": [2.0**-16, 1.0, 2.0**16],
                        "rel_err": [1e-3, 1e-3, 1e-3],
                    }
                }
            },
        },
    }
    tdir = tmp_path / "tables"
    fdir = tmp_path / "figures"
    tdir.mkdir()
    fdir.mkdir()

    monkeypatch.setattr(mt, "load", lambda name: sample)
    monkeypatch.setattr(mt, "guard", lambda *a, **k: True)
    monkeypatch.setattr(mt, "prov_row", lambda *a, **k: None)
    monkeypatch.setattr(mt, "TABLES", str(tdir))
    monkeypatch.setattr(mt, "WRITTEN", set())
    monkeypatch.setattr(mt, "MACROS", {})
    monkeypatch.setattr(mt, "CHECK_OUTPUTS", None)
    mt.range_study_tables()
    step_tbl = (tdir / "step_range_stats.tex").read_text()
    assert r"Outside PriX domain (\%)" in step_tbl
    assert "spline" not in step_tbl.lower()

    saved = []

    def _capture(fig, name):
        saved.append((name, fig))
        fig.savefig(fdir / name)

    monkeypatch.setattr(pp, "load_json", lambda name: sample)
    monkeypatch.setattr(pp, "FIGS", str(fdir))
    monkeypatch.setattr(pp, "_save", _capture)
    assert pp.plot_fig_step_range() is True
    name, fig = saved[-1]
    assert name == "fig_step_range.pdf"
    labs = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert "PriX" in labs
    assert "SplineX" not in labs
    plt.close(fig)

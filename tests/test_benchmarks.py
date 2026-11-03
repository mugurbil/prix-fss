#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for benchmark validity: provenance, drivers, and tables."""

import os
import sys

import pytest

ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
BENCH = os.path.join(ROOT, "benchmarks")
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)


# ------------------------------------------------------------------------------
# provenance (findings #4, #5, #6, #9, #16)
# ------------------------------------------------------------------------------
def test_provenance_records_effective_prg_and_cfg_hash():
    import provenance as p

    from prix.config import cfg

    old = (
        cfg.mpc.prng,
        cfg.mpc.fss_prg,
        cfg.mpc.provider,
        cfg.mpc.get("simulated_dealer", False),
    )
    try:
        cfg.mpc.provider, cfg.mpc.simulated_dealer = (
            "TFP",
            True,
        )  # what use_simulated_dealer() sets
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
        assert e2["prg"]["fss_prg_effective"].startswith("chacha")
        assert "security_profile" in e2 and "runtime_env" in e2
        cfg.mpc.provider, cfg.mpc.simulated_dealer = "TTP", False
        assert p.variant_env()["simulated_dealer"] is False
    finally:
        (
            cfg.mpc.prng,
            cfg.mpc.fss_prg,
            cfg.mpc.provider,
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
        "prg": {"secure": False, "fss_prg_effective": "splitmix64"},
    }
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

    a = b.parse_args(
        ["--fss-prg", "aes128", "--prng", "aes128", "--modes", "default"]
    )
    assert (
        a.fss_prg == "aes128"
        and a.prng == "aes128"
        and a.variants == ["default"]
    )
    assert b.parse_args(["--fss-prg", "auto"]).fss_prg == "auto"
    assert (
        b.parse_args([]).repeats >= 10
    )  # accuracy runs need >= 10 MAE samples (finding #2)
    with pytest.raises(SystemExit):
        b.parse_args(["--rank", "0"])  # --rank without --peers
    a = b.parse_args(["--models", "bert_base,bert_base_16,bert_base_full"])
    assert a.models == ["bert_base", "bert_base_16", "bert_base_full"]
    assert (
        b.MODELS["bert_base"][3] == 128 and b.MODELS["bert_base_16"][3] == 16
    )  # finding #3


def test_fss_auto_prg_resolves_to_aes_or_chacha():
    import benchmark_fss_modes as b

    assert b._resolve_fss_prg("auto") in ("aes128", "chacha")
    assert b._resolve_fss_prg("splitmix64") == "splitmix64"


def test_fss_model_input_independent_of_sections():
    import benchmark_fss_modes as b

    # finding #13: block input depends only on model, not --skip-sublayers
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
    assert out["default"]["_env"]["sessions"] == 2


def test_fss_variant_registry_and_apply_variant():
    import benchmark_fss_modes as b

    from prix.config import cfg

    keys = b.all_variant_keys()
    assert {"default", "sigma", "sigma_ext", "poly", "crypten"} <= set(keys)
    try:
        b.apply_variant(
            "sigma_ext", fss_prg="chacha", fss_prg_rounds=20, prng="siphash24"
        )
        assert cfg.functions.inv_sqrt.method == "haar_scaled"
        assert (
            cfg.mpc.fss_prg == "chacha"
            and cfg.mpc.fss_prg_rounds == 20
            and cfg.mpc.prng == "siphash24"
        )
    finally:
        cfg.set_mode("default")
        from prix.random import sync_prng_mode

        sync_prng_mode()


def test_real_weights_latency_floor_and_cli():
    import real_weights as rw

    assert rw.latency_floor(100)["wan"] == pytest.approx(4.0)
    assert rw.latency_floor(100)["lan"] == pytest.approx(
        0.02
    )  # LAN = 0.1 ms one-way (0.2 ms RTT)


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

    # finding #19: each "range-extended LayerNorm" case changes ONE function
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
            {"_env": {"cfg": _resolved(mode, {"encoder.lut_indexing": "egk"})}},
            _resolved(mode),
        )
        assert case["noop"]
    both = ra.annotate(
        {"_env": {"cfg": _resolved("default", {**ra.WIDE_CMP, **ra.WIDE_LN})}},
        _resolved("default"),
    )
    assert both["multi_change"]
    # every declared case is a single change against its preset, except combos
    for (_, variant), tries in {
        **ra.CASES,
        **ra.GEMMA_CASES,
        **ra.SIGMA_GEMMA2_CASES,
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
        for v in ("default", "sigma", "wave_det")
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
        "fss_prg_splitmix64_testcpu.json": _prg_result(
            "splitmix64", "splitmix64", secure=False
        ),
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
    # empty results differ from committed docs/provenance.md; --check leaves it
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
    assert p.returncode == 1 and "docs/provenance.md" in p.stdout, (
        p.stdout + p.stderr
    )
    with open(path) as f:
        assert f.read() == before
    assert not (tmp_path / "tab").exists()


@pytest.mark.parametrize("script", ["run_studies.sh", "run_glue_night.sh"])
def test_study_scripts_have_no_machine_specific_paths(script):
    with open(os.path.join(BENCH, script)) as f:
        assert "/usr/local/google/" not in f.read()


def test_make_tables_refuses_insecure_or_legacy_fss_results(tmp_path):
    legacy = {
        "default": {"models": {}, "primitives": {}, "sublayers": {}},
        "_env": {"git_commit": "800d345", "fss_prg": "splitmix64"},
    }
    p, td = _run_make_tables(tmp_path, {"fss_modes_cpu.json": legacy})
    assert (
        p.returncode == 2
        and "insecure" in p.stderr
        and not (td / "fss_keysize.tex").exists()
    )


# ---- training ----
# finding #11 / study 5: derived labels, matched init + batch order, MNIST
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

    import prix.nn.module as pm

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
    assert "90.00" in tt.render(d3, allow_insecure_prg=True)
    # legacy files: refused unless allow_legacy; then marked training accuracy
    legacy = {
        "prix": {
            "mlp": {
                "time_s": 0.25,
                "train_acc": 0.375,
                "plain_train_acc": 0.375,
            }
        },
        "crypten": {"mlp": {"time_s": 1.7}},
    }
    with pytest.raises(provenance.ProvenanceError, match="legacy"):
        tt.render(legacy)
    out = tt.render(legacy, allow_insecure_prg=True, allow_legacy=True)
    assert (
        "PriX train acc" in out
        and "784$\\to$128$\\to$128$\\to$10" in out
        and "37.50 & 37.50 & --" in out
    )


# ---- trunc failure ----
# prix/ringprobe.py (PRIX_RING_BITS, k=64 thresholds, truncation detector) and
# benchmarks/trunc_failure_study.py.


def _trunc_div_shares(s0, s1, d):
    """Local 2-party share division (truncation toward zero) with exact ints."""
    import numpy as np

    def tdiv(a):
        q = abs(int(a)) // d
        return q if a >= 0 else -q

    def wrap(v):
        return ((v + (1 << 63)) % (1 << 64)) - (1 << 63)

    y = [
        wrap(tdiv(a) + tdiv(b))
        for a, b in zip(
            np.asarray(s0).tolist(), np.asarray(s1).tolist(), strict=True
        )
    ]
    return np.asarray(y, dtype=np.int64)


def _wrap_shares(x, r):
    import numpy as np

    with np.errstate(over="ignore"):
        return np.asarray(x, np.int64) - np.asarray(r, np.int64), np.asarray(
            r, np.int64
        )


@pytest.fixture
def _trunc_study():
    """Imports driver without leaking PRIX_RING_PROBE / PRIX_RING_BITS."""
    saved = {
        k: os.environ.get(k) for k in ("PRIX_RING_PROBE", "PRIX_RING_BITS")
    }
    try:
        import trunc_failure_study as tfs
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return tfs


def test_trunc_ring_bits_env_parsing(monkeypatch):
    import importlib

    from prix import ringprobe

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
    from prix import ringprobe as rp

    assert rp._threshold("trunc_egk", 64) == 2.0**61  # l = 62, |x| < 2^(l-1)
    assert rp._threshold("trunc_egk", 64, l=rp.EGK_L) == 2.0**61
    assert rp._threshold("trunc_egk", 32) == 2.0**29
    assert (
        rp._threshold("trunc_egk", 32, l=62) == 2.0**29
    )  # same headroom in the k-bit ring
    assert rp._threshold("trunc_egk", 64, l=40) == 2.0**39
    assert rp._threshold("trunc_local", 64) == 2.0**63
    assert rp._threshold("cmp", 64) == 2.0**62
    assert rp._threshold("sigma_tr", 32) == 2.0**31


def test_trunc_local_detector_constructed_wrap():
    import numpy as np

    from prix import ringprobe as rp

    d = 1 << 16
    x = np.array([1 << 40, -(1 << 40), 12345 << 16, 3], dtype=np.int64)
    # failing: r near -2^63 / +2^63 so x - r leaves [-2^63, 2^63) and wraps
    r_bad = np.array(
        [-(1 << 63) + 5, (1 << 63) - 5, -(1 << 63) + 1, -(1 << 63) + 2],
        dtype=np.int64,
    )
    s0, s1 = _wrap_shares(x, r_bad)
    inc = rp.trunc_outcome_core(
        "trunc_local", x, _trunc_div_shares(s0, s1, d), d, ring_bits=(32, 64)
    )
    assert inc["failures"] == 4 and inc["n"] == 4 and inc["kind"] == "local"
    assert inc["max_abs_err"] > 2.0**40  # off by ~2^(64-16)
    # passing: masks that do not wrap -> |error| < 2 ulp, not a failure
    r_ok = np.array([12345, -987654321, 1 << 50, -(1 << 50)], dtype=np.int64)
    s0, s1 = _wrap_shares(x, r_ok)
    inc = rp.trunc_outcome_core(
        "trunc_local", x, _trunc_div_shares(s0, s1, d), d, ring_bits=(32, 64)
    )
    assert inc["failures"] == 0 and inc["max_abs_err_ok"] < 2.0
    # predictions: exact |x|/2^64, bound 2x, k-bit simulated rings
    a = np.abs(x.astype(np.float64))
    assert inc["pred_fail"] == pytest.approx((a / 2.0**64).sum())
    assert inc["pred_fail_bound"] == pytest.approx(2 * inc["pred_fail"])
    assert inc["pred_fail_exact_k32"] == pytest.approx(
        np.minimum(1, a / 2.0**32).sum()
    )
    assert inc["pred_fail_exact_k64"] == pytest.approx(inc["pred_fail"])
    # divisor 1 is exact even on a wrap
    s0, s1 = _wrap_shares(x, r_bad)
    inc = rp.trunc_outcome_core(
        "trunc_local", x, _trunc_div_shares(s0, s1, 1), 1
    )
    assert inc["failures"] == 0 and inc["pred_fail"] == 0.0


def test_trunc_local_detector_rate_matches_abs_x_over_2_64():
    """Uniform shares: wrap rate is |x|/2^64 (|x|/2^63 bound is 2x loose)."""
    from jax import lax
    import jax.numpy as jnp
    import numpy as np

    from prix import ringprobe as rp

    rng = np.random.default_rng(7)
    n, d = 200_000, 1 << 16
    x = np.full(n, 1 << 60, dtype=np.int64)
    r = rng.integers(
        np.iinfo(np.int64).min,
        np.iinfo(np.int64).max,
        size=n,
        dtype=np.int64,
        endpoint=True,
    )
    s0, s1 = _wrap_shares(x, r)
    y = np.asarray(
        lax.div(jnp.asarray(s0), jnp.int64(d))
        + lax.div(jnp.asarray(s1), jnp.int64(d))
    )
    inc = rp.trunc_outcome_core("trunc_local", x, y, d)
    sd = np.sqrt(inc["pred_var"])
    assert abs(inc["failures"] - inc["pred_fail"]) < 5 * sd
    assert abs(inc["failures"] - inc["pred_fail_bound"]) > 20 * sd
    assert inc["max_abs_err_ok"] < 2.0


def test_trunc_egk_detector_range_condition():
    import numpy as np

    from prix import ringprobe as rp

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
        "trunc_egk", x, y, 1 << m, l=62, ring_bits=(32, 64)
    )
    assert inc["kind"] == "egk" and inc["n"] == 6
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
    assert rp.egk_fail_prob(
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

    from prix import ringprobe as rp
    import prix.communicator as pcomm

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
        rp.record_trunc_outcome("trunc_local", np.arange(4), np.arange(4), 2)
        rp.record("trunc_local", np.arange(4))
        assert (
            fake.calls == 0 and rp.trunc_outcomes() == {} and rp.stats() == {}
        )
        rp.enable(True)
        x = np.array([1 << 20, -(1 << 20), 7], dtype=np.int64)
        rp.record_trunc_outcome("trunc_local", x, x // 4, 4)
        rp.record_trunc_outcome("trunc_local", x, x >> 2, 2, bits=True)
        rp.record_trunc_outcome(
            "trunc_egk", x, (x >> 2) + 1000, 2, bits=True, l=62
        )
        assert fake.calls == 3  # one opening of (x, y) per call
        out = rp.trunc_outcomes()
        assert out["trunc_local"]["n"] == 6 and out["trunc_local"]["calls"] == 2
        assert out["trunc_local"]["failures"] == 0
        assert (
            out["trunc_egk"]["failures"] == 3
            and out["trunc_egk"]["fail_in_range"] == 3
        )
        rp.record("trunc_local", x)  # magnitude probe stays backward compatible
        s = rp.stats()["trunc_local"]
        for k in rp.RING_BITS:
            assert (
                f"viol_k{k}" in s
                and f"expected_fail_k{k}" in s
                and f"expected_fail_exact_k{k}" in s
            )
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


def test_trunc_study_report_and_divisor_helpers(_trunc_study):
    import numpy as np

    tfs = _trunc_study
    assert tfs.local_divisor(65536) == 65536 and tfs.local_divisor(4.0) == 4
    assert tfs.local_divisor(2.5) is None and tfs.local_divisor(True) is None
    assert np.array_equal(tfs.local_divisor(np.array([2.0, 4.0])), [2, 4])
    assert tfs.local_divisor(np.array([0.5])) is None
    sites = {
        "trunc_local": {
            "kind": "local",
            "n": 1000,
            "calls": 1,
            "failures": 10,
            "pred_fail": 9.5,
            "pred_var": 9.4,
            "pred_fail_bound": 19.0,
            "pred_fail_paper": 30.0,
            "max_abs_err": 1e10,
            "max_abs_err_ok": 1.0,
            "max_abs_x": 2.0**60,
            "fail_bitlen_hist": {"61": 10},
            "l_values": [],
        }
    }
    acc = tfs.merge_sites({}, sites)
    tfs.merge_sites(acc, sites)
    s = tfs.site_report(acc["trunc_local"])
    assert (
        s["n"] == 2000
        and s["failures"] == 20
        and s["fail_bitlen_hist"] == {"61": 20}
    )
    assert (
        s["predicted_in_ci_exact"] is True
        and s["predicted_in_ci_paper"] is False
    )
    assert s["ci95"][0] < 0.01 < s["ci95"][1]


# ---- glue ----
# findings #8 (sampling, CIs, McNemar), #9 (stale resume key), #17 (ViT),
# study 2 (shards, checkpoints, merge) -- benchmark_glue.py, tables_glue.py
def _glue_df(n0=60, n1=30, n2=10):
    pd = pytest.importorskip("pandas")

    labels = [0] * n0 + [1] * n1 + [2] * n2
    return pd.DataFrame(
        {"text": [f"t{i}" for i in range(len(labels))], "label": labels}
    )


def test_glue_sampling_stratified_random_head():
    from examples.llms.models.hf_weights import _stratified_counts
    from examples.llms.models.hf_weights import sample_frame
    from examples.llms.models.hf_weights import sample_tag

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


def _shard_doc(i, k, rows, code="c1", cfg="h1", variant="default"):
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
    r = doc["runs"]["bert_base_mrpc_full_s64"]["variants"]["default"]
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
    assert "MRPC" in body and "PriX default" in body and "\\\\" in body
    assert tables_glue.layer_drift(doc)["bert_base_mrpc_full_s64"]["default"][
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
        "fss_prg_effective": "splitmix64",
    }
    p0 = tmp_path / "one.json"
    p0.write_text(json.dumps(d))
    import provenance

    with pytest.raises(provenance.ProvenanceError, match="insecure"):
        tables_glue.render(mg.merge([str(p0)]))
    assert tables_glue.render(mg.merge([str(p0)]), allow_insecure_prg=True)


# ---- trunc failure (cont.) ----


def test_trunc_first_failure_attribution():
    import numpy as np

    from prix import ringprobe as rp

    rp.reset_trunc()
    try:
        x = np.array([1 << 30, -(1 << 30)], dtype=np.int64)
        rp.record_trunc_outcome_values("trunc_egk", x, x >> 16, 1 << 16, l=62)
        assert rp.trunc_first_failure() is None
        bad = np.array([1 << 40, 5], dtype=np.int64)
        rp.record_trunc_outcome_values(
            "trunc_local", bad, np.array([1 << 47, 0], dtype=np.int64), 1 << 16
        )
        rp.record_trunc_outcome_values("trunc_egk", x, x >> 16, 1 << 16, l=62)
        f = rp.trunc_first_failure()
        assert (
            f["call"] == 2
            and f["tag"] == "trunc_local"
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
            "fss_trunc_ablation_cpu_testcpu.json": {"wave_det_egk": var},
        },
    )
    assert p.returncode == 0, p.stderr
    assert "L{=}16" in (td / "fss_keysize.tex").read_text()


def test_accuracy_and_ring_sweep_cli_and_prg_args():
    import accuracy_sweep as acc
    import ring_sweep as rs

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
    legacy = {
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
    (tmp_path / "accuracy_sweep.json").write_text(json.dumps(legacy))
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
        "default",
        "fss",
        "wave",
        "sigma",
        "curl",
        "poly",
        "shaft",
        "crypten",
        "shaft_paper",
        "curl_paper",
        "sigma_paper",
        "wave_paper",
        "puma",
        "crypten_paper",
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
        "fss",
        "wave",
        "shaft",
        "shaft_paper",
        "curl",
        "curl_paper",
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
        "crypten",
        "crypten_paper",
        "poly",
        "shaft",
        "shaft_paper",
        "curl",
        "curl_paper",
        "fission",
    ):
        assert expected in mode_keys, f"Missing mode {expected}"

    inputs = bpc._micro_inputs()
    refs = bpc._micro_refs(inputs)
    assert len(refs) == 10
    for name in refs:
        val = refs[name]()
        assert isinstance(val, np.ndarray)
        assert np.all(np.isfinite(val))

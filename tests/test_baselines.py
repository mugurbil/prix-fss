# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the third-party baseline harness in baselines/.

Fast, CPU-only, no MPC: subset selection, result schema, SIGMA weight-export
layout, SIGMA log parsing, script syntax, and upstream SHAFT's trig-triple.
Tests that need the Hugging Face cache or third_party clones skip when absent.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES = os.path.join(ROOT, "baselines")
sys.path.insert(0, os.path.join(BASELINES, "common"))
sys.path.insert(0, os.path.join(BASELINES, "sigma"))

import glue_task as gt  # noqa: E402


def _hf_cached(task):
    try:
        gt.split_path(task)
        gt.resolve_model_dir(gt.GLUE_MODELS[gt.TASK_TO_MODEL[task]][0])
        return True
    except FileNotFoundError:
        return False


# ------------------------------------------------------------------------------
# subset selection
# ------------------------------------------------------------------------------
LABELS = [0] * 70 + [1] * 20 + [2] * 10


def test_head_subset():
    assert gt.select_subset(LABELS, "head", 5) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("n", [0, 100, 1000])
@pytest.mark.parametrize("method", gt.SUBSET_METHODS)
def test_full_split_when_n_large(method, n):
    assert gt.select_subset(LABELS, method, n, seed=3) == list(
        range(len(LABELS))
    )


def test_random_subset_deterministic_sorted_unique():
    a = gt.select_subset(LABELS, "random", 17, seed=1)
    assert a == gt.select_subset(LABELS, "random", 17, seed=1)
    assert a != gt.select_subset(LABELS, "random", 17, seed=2)
    assert a == sorted(set(a)) and len(a) == 17 and all(0 <= i < 100 for i in a)


def test_stratified_quota_proportional():
    idx = gt.select_subset(LABELS, "stratified", 20, seed=0)
    hist = np.bincount([LABELS[i] for i in idx], minlength=3).tolist()
    assert hist == [14, 4, 2] and idx == sorted(set(idx))
    # largest-remainder rounding keeps the total exact
    idx = gt.select_subset(LABELS, "stratified", 7, seed=0)
    assert len(idx) == 7
    assert idx == gt.select_subset(LABELS, "stratified", 7, seed=0)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        gt.select_subset(LABELS, "first", 3)


@pytest.mark.skipif(
    not _hf_cached("sst2"), reason="SetFit/sst2 not in HF cache"
)
def test_committed_subset_files_reproduce():
    for name in sorted(os.listdir(gt.SUBSET_DIR)):
        path = os.path.join(gt.SUBSET_DIR, name)
        with open(path) as f:
            task = json.load(f)["task"]
        if not _hf_cached(task):  # load_subset needs the cached split
            continue
        sub = gt.load_subset(path)  # also checks split sha256
        method = sub["method"]
        n = 0 if sub["n"] >= sub["split_size"] else sub["n"]
        again = gt.make_subset(sub["task"], method, n, sub["seed"] or 0)
        assert again["indices"] == sub["indices"], name
        assert again["labels"] == sub["labels"], name
        assert again["name"] + ".json" == name


@pytest.mark.skipif(
    not _hf_cached("sst2"), reason="SST-2 checkpoint/data not in HF cache"
)
def test_token_digest_matches_prix_tokenization():
    """The digest drivers check matches PriX's benchmark_glue tokenization."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    sub = gt.load_subset("sst2_head_n4")
    tok = AutoTokenizer.from_pretrained(
        gt.resolve_model_dir("textattack/bert-base-uncased-SST-2")
    )
    a, b, _ = gt.subset_texts(sub)
    for L in (64, 128):
        enc = tok(
            a,
            padding="max_length",
            truncation=True,
            max_length=L,
            return_tensors="pt",
        )  # == benchmark_glue
        d = gt.token_digest(
            enc["input_ids"].numpy(),
            enc["token_type_ids"].numpy(),
            enc["attention_mask"].numpy(),
        )
        assert d == sub["token_sha256"][str(L)]
        assert gt.check_token_digest(sub, L, *gt.tokenize(tok, a, b, L))


# ------------------------------------------------------------------------------
# result schema
# ------------------------------------------------------------------------------
BENCHMARK_GLUE_KEYS = {
    "n_samples",
    "batch_size",
    "plaintext_acc",
    "task_acc",
    "acc_delta",
    "agreement",
    "finite_frac",
    "logit_mae",
    "logit_nmae",
    "logit_max_err",
    "layer_mae",
    "layer_nmae",
    "total_time_s",
    "time_per_sample_s",
    "rounds_per_batch",
    "online_bytes_1p_batch",
    "online_mb_per_sample",
    "plaintext_rel_err",
    "norm_prescale_bits",
    "plaintext_f1",
    "task_f1",
}


def test_compute_result_schema_and_values():
    plain = np.array([[2.0, -1.0], [-1.0, 3.0], [0.5, 0.0], [0.0, 1.0]])
    mpc = plain + np.array(
        [[0.1, 0.0], [0.0, -0.1], [-1.0, 0.0], [0.0, 0.0]]
    )  # flips example 2
    labels = np.array([0, 1, 1, 1])
    r = gt.compute_result(
        mpc,
        plain,
        labels,
        indices=[5, 6, 7, 8],
        total_time_s=8.0,
        per_example_time_s=[2] * 4,
    )
    assert BENCHMARK_GLUE_KEYS <= set(r)
    assert (
        r["plaintext_acc"] == 0.75
        and r["task_acc"] == 1.0
        and r["agreement"] == 0.75
    )
    assert r["time_per_sample_s"] == 2.0 and r["indices"] == [5, 6, 7, 8]
    assert np.isclose(r["logit_mae"], 1.2 / 8)
    lo, hi = r["agreement_ci95"]
    assert lo < 0.75 < hi
    json.dumps(r)  # serialisable


def test_non_finite_logits():
    plain = np.array([[1.0, 0.0], [0.0, 1.0]])
    mpc = np.array([[np.nan, 0.0], [0.0, 1.0]])
    r = gt.compute_result(mpc, plain, [0, 1], indices=[0, 1], total_time_s=1.0)
    assert (
        r["finite_frac"] == 0.5
        and np.isnan(r["logit_mae"])
        and r["mpc_preds"][0] == -1
    )
    assert r["diverged_frac"] == 0.5


def test_diverged_frac_flags_blowups_with_agreeing_argmax():
    plain = np.array([[3.6, -3.3], [3.1, -2.6]])
    mpc = np.array(
        [[7e8, 4e8], [3.0, -2.5]]
    )  # SHAFT smoke: argmax agrees, logits blew up
    r = gt.compute_result(mpc, plain, [0, 0], indices=[0, 1], total_time_s=1.0)
    assert r["agreement"] == 1.0 and r["diverged_frac"] == 0.5


def test_mnli_label_perm_matches_prix():
    """PriX permutes classifier rows by (1, 2, 0); output logits match."""
    sys.path.insert(0, ROOT)
    from examples.llms.models.hf_weights import GLUE_MODELS as PRIX_MODELS

    for k, v in gt.GLUE_MODELS.items():
        assert PRIX_MODELS[k] == v
    W, bias, h = (
        np.random.randn(3, 8),
        np.random.randn(3),
        np.random.randn(2, 8),
    )
    perm = list(gt.GLUE_MODELS["bert_base_mnli"][3])
    np.testing.assert_allclose(
        gt.apply_label_perm(h @ W.T + bias, "bert_base_mnli"),
        h @ W[perm].T + bias[perm],
    )


def test_write_result_layout(tmp_path):
    sub = {
        "name": "sst2_head_n4",
        "method": "head",
        "n": 4,
        "seed": None,
        "split_size": 872,
        "split_sha256": "x",
    }
    out = tmp_path / "r.json"
    tag = gt.write_result(
        str(out), "bert_base_sst2", sub, 64, "shaft_ttp_mpc", {"task_acc": 1.0}
    )
    assert (
        tag == "bert_base_sst2_n4_s64"
    )  # == benchmark_glue tag for head subsets
    gt.write_result(
        str(out), "bert_base_sst2", sub, 64, "puma_puma_sim", {"task_acc": 0.5}
    )
    doc = json.loads(out.read_text())
    assert set(doc["runs"][tag]["variants"]) == {
        "shaft_ttp_mpc",
        "puma_puma_sim",
    }
    sub2 = dict(sub, method="stratified", seed=0, n=100, name="x")
    assert (
        gt.run_tag("bert_base_mnli", sub2, 128)
        == "bert_base_mnli_stratified_n100_seed0_s128"
    )


# ------------------------------------------------------------------------------
# SIGMA weight export
# ------------------------------------------------------------------------------
def test_sigma_export_layout_roundtrip_and_forward(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("scipy")
    import export_sigma_weights as ex

    d, nl, nh = 32, 2, 4
    cfg = transformers.BertConfig(
        vocab_size=50,
        hidden_size=d,
        num_hidden_layers=nl,
        num_attention_heads=nh,
        intermediate_size=4 * d,
        max_position_embeddings=16,
        num_labels=3,
    )
    torch.manual_seed(0)
    model = transformers.BertForSequenceClassification(cfg).eval()
    sd = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    path = tmp_path / "w.dat"
    with open(path, "wb") as f:
        for _, a in ex.sytorch_layout(sd, n_layers=nl):
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    w = ex.read_layout(str(path), n_layers=nl, d=d, ff=4 * d)
    ids = torch.randint(0, 50, (1, 8))
    tt = torch.zeros_like(ids)
    with torch.no_grad():
        e = model.bert.embeddings
        raw = (
            e.word_embeddings(ids)
            + e.position_embeddings(torch.arange(8)[None])
            + e.token_type_embeddings(tt)
        )[0]
        ref = model(
            input_ids=ids,
            token_type_ids=tt,
            attention_mask=torch.ones_like(ids),
        ).logits.numpy()[0]
    h = ex.sigma_bert_forward(
        w, raw.numpy().astype(np.float64), n_layers=nl, n_heads=nh
    )
    head = {
        "pooler_W": sd["bert.pooler.dense.weight"].T,
        "pooler_b": sd["bert.pooler.dense.bias"],
        "cls_W": sd["classifier.weight"].T,
        "cls_b": sd["classifier.bias"],
    }
    np.testing.assert_allclose(
        ex.head_logits(head, h[0]), ref, rtol=1e-4, atol=1e-5
    )
    with pytest.raises(ValueError):
        ex.read_layout(str(path), n_layers=nl + 1, d=d, ff=4 * d)


def test_sigma_log_parser(tmp_path):
    import parse_sigma_logs as p

    for r in range(2):
        for party in (0, 1):
            dd = tmp_path / f"rep{r}" / f"P{party}"
            dd.mkdir(parents=True)
            (dd / "dealer.txt").write_text(
                "Total time=5000000 us\nKey size=21474836480 B (20.000000 GB)\n"
            )
            (dd / "evaluator.txt").write_text(
                f"Total time={(1500000 + 100000 * r + party)} us\n"
                "Comm time=400000 us\nTransfer time=1 us\n"
                "MHA time=2 us\nMatmul time=3 us\nTruncate time=4 us\n"
                "Gelu time=5 us\nSoftmax time=6 us\n"
                "Layernorm time=7 us\n\n"
                "Total Comm=1073741824 B (1.000000 GB)\n"
                "Gelu Comm=10 B (0.0 GB)\n"
                "Softmax Comm=20 B (0.0 GB)\nLayernorm Comm=30 B (0.0 GB)\n"
            )
    out = tmp_path / "s.json"
    p.main(["--run-dir", str(tmp_path), "--out", str(out)])
    v = json.loads(out.read_text())["runs"]["bert-base_s128"]["variants"][
        "sigma_official"
    ]
    assert v["n_reps"] == 2
    assert v["online_time_s_reps"] == [1.500001, 1.600001]
    assert (
        v["key_size_bytes_P0"] == 21474836480
        and v["online_comm_bytes_P0"] == 1073741824
    )
    assert (
        v["softmax_comm_bytes_median_P0"] == 20
        and v["layernorm_time_s_median_P0"] == 7e-6
    )


# ------------------------------------------------------------------------------
# scripts
# ------------------------------------------------------------------------------
def _files(ext):
    for dp, dn, fn in os.walk(BASELINES):
        dn[:] = [
            x for x in dn if x not in ("third_party", "runs", "__pycache__")
        ]
        for f in fn:
            if f.endswith(ext):
                yield os.path.join(dp, f)


def test_shell_scripts_parse():
    sh = list(_files(".sh"))
    assert len(sh) >= 4
    for f in sh:
        subprocess.run(["bash", "-n", f], check=True)


def test_python_scripts_compile():
    py = list(_files(".py"))
    assert len(py) >= 6
    for f in py:
        with open(f) as fh:
            compile(fh.read(), f, "exec")


def test_launch_sigma_dry_run():
    r = subprocess.run(
        [
            "bash",
            os.path.join(BASELINES, "sigma", "launch_sigma.sh"),
            "--party",
            "both",
            "--seq-len",
            "128",
            "--reps",
            "1",
            "--threads",
            "4",
            "--dry-run",
            "--out",
            "/nonexistent/x",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "./sigma bert-base 128 0 127.0.0.1 4" in r.stdout
        and "./sigma bert-base 128 1 127.0.0.1 4" in r.stdout
    )
    bad = subprocess.run(
        [
            "bash",
            os.path.join(BASELINES, "sigma", "launch_sigma.sh"),
            "--seq-len",
            "100",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


# ------------------------------------------------------------------------------
# Upstream SHAFT trig triple (pin)
# ------------------------------------------------------------------------------
SHAFT = os.path.join(BASELINES, "third_party", "shaft", "crypten")
SHAFT_PY = os.path.join(
    BASELINES, "third_party", "venvs", "shaft", "bin", "python"
)


@pytest.mark.skipif(
    not os.path.isdir(SHAFT),
    reason="SHAFT clone not present (run baselines/shaft/setup.sh)",
)
def test_upstream_shaft_trig_triple_is_real_valued_in_one_period():
    """Upstream SHAFT draws t ~ U[0, period) as a real number and opens
    (x - t) without a modular reduction, like the CrypTen shim."""
    tfp = open(os.path.join(SHAFT, "mpc", "provider", "tfp_provider.py")).read()
    ttp = open(os.path.join(SHAFT, "mpc", "provider", "ttp_provider.py")).read()
    approx = open(
        os.path.join(SHAFT, "common", "functions", "approximations.py")
    ).read()
    assert "t = torch.rand(size, device=device) * period" in tfp
    assert "t = torch.rand(size, device=self.device) * period" in ttp
    body = approx[approx.index("def _fourier_series") : approx.index("def erf")]
    assert "delta = self - t" in body and "delta.get_plain_text()" in body
    assert (
        "%" not in body.split("delta = self - t")[1].split("get_plain_text")[0]
    )


def test_one_period_mask_leaks_input_range():
    """Why this matters: with t ~ U[0, P) the opened delta = x - t lies in
    (x - P, x], so delta bounds x to one period, and inputs > P apart differ."""
    rng = np.random.default_rng(0)
    P = 16.0
    t = rng.uniform(0, P, 100000)
    for x in (-20.0, 3.0, 40.0):
        delta = x - t
        assert np.all((delta > x - P) & (delta <= x))
    d1, d2 = 0.0 - t, (P + 1.0) - rng.uniform(0, P, 100000)
    assert d1.max() < d2.min()  # disjoint supports
    # A mask uniform over the ring (here mod P) hides x mod P completely.
    k = 16
    xs = np.array([0, 5, 2**k - 1], dtype=np.int64)
    tr = rng.integers(0, 2**k, (3, 100000))
    for row in (xs[:, None] - tr) % 2**k:
        assert abs(row.mean() / 2**k - 0.5) < 0.01


@pytest.mark.skipif(
    not os.path.isfile(SHAFT_PY),
    reason="SHAFT venv not present (run baselines/shaft/setup.sh)",
)
def test_shaft_fourier_leak_recovers_inputs_exactly():
    """Drive the artifact's own generate_trig_triple / _fourier_series: under
    TFP the opened delta plus the src=0 mask recovers every Fourier argument
    exactly (baselines/shaft/fourier_leak.py, README_fourier_leak.md)."""
    out = subprocess.run(
        [
            SHAFT_PY,
            os.path.join(BASELINES, "shaft", "fourier_leak.py"),
            "--n",
            "128",
            "--seed",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    res = json.loads(out.stdout)
    assert res["all_exact"] is True
    assert set(res["functions"]) >= {"gelu", "erf", "silu", "sigmoid", "tanh"}
    for name, m in res["functions"].items():
        # TFP attacker (rank 0 holds t): x = delta + t is bit-exact.
        assert m["tfp_exact_recovered"] == m["n"], name
        assert m["tfp_max_abs_err"] == 0.0, name
        # 2PC attacker: opened delta always bounds x to [delta, delta + P).
        assert m["twopc_interval_contains_x"] == m["n"], name


@pytest.mark.skipif(
    not os.path.isdir(SHAFT),
    reason="SHAFT clone not present (run baselines/shaft/setup.sh)",
)
def test_upstream_shaft_ttp_one_hot_pair_is_inconsistent():
    """Upstream SHAFT's TTP one-hot pair: each party reduces its PRSS share
    of r mod vocab locally, while the dealer reduces the *sum* mod vocab, so
    the parties' r and dealer's one_hot(r) disagree (wrong embedding rows)."""
    ttp = open(os.path.join(SHAFT, "mpc", "provider", "ttp_provider.py")).read()
    client = ttp[
        ttp.index(
            "    def generate_one_hot_pair(self, size, length, device=None):"
        ) :
    ]
    assert (
        "generate_random_ring_element("
        "size, generator=generator, device=device) % length" in client[:600]
    )
    assert "r = self._get_additive_PRSS(size) % length" in ttp
    rng = np.random.default_rng(0)
    L = 30522
    shares = rng.integers(-(2**62), 2**62, (2, 1000), dtype=np.int64)
    parties = (shares % L).sum(0)
    dealer = shares.sum(0) % L
    assert np.mean(parties == dealer) < 0.6


def test_crypten_inv_sqrt_nr_domain():
    """SHAFT/CrypTen LayerNorm: inv_sqrt by 5 NR steps from
    y0 = 2.2 exp(-x/2 - 0.2) + 0.2 - x/1024. textattack BERT-base LayerNorm
    inputs have variances in [2.4e-3, 1.5e3] (SST-2 head-4), but the iteration
    diverges above ~250 and is 35% low at 2.4e-3, which is why the official
    SHAFT artifact produces garbage logits (PriX uses range-extended LN)."""
    import math

    def nr(x, iters=5):
        y = 2.2 * math.exp(-(x / 2 + 0.2)) + 0.2 - x / 1024
        for _ in range(iters):
            y = y * (3 - x * y * y) / 2
        return y

    for x in (0.1, 1.0, 10.0, 100.0, 150.0):
        assert abs(nr(x) * math.sqrt(x) - 1) < 1e-3
    for x in (500.0, 1000.0, 1500.0):
        assert not (abs(nr(x) * math.sqrt(x) - 1) < 0.5)
    assert abs(nr(0.0024) * math.sqrt(0.0024) - 1) > 0.3


def test_ops_task_layernorm_and_accuracy():
    """Verify ops_task has 10 operations (with LayerNorm) and accuracy."""
    import ops_task

    assert "LayerNorm (4x32x64)" in ops_task.OPS
    assert len(ops_task.OPS) == 10

    inp = ops_task.inputs()
    assert "ln" in inp
    assert inp["ln"].shape == (4, 32, 64)

    plain_fn = ops_task.OPS["LayerNorm (4x32x64)"][1]
    ref_val = plain_fn(inp)
    res = ops_task.measure(
        lambda: plain_fn(inp), 1, 1, to_plain=lambda x: x, reference=ref_val
    )
    assert res["ok"] is True
    assert isinstance(res["median_ms"], float)
    assert res["mae"] == pytest.approx(0.0, abs=1e-7)
    assert res["max_abs_err"] == pytest.approx(0.0, abs=1e-7)


def test_shaft_repo_clean_if_present():
    """Verify andeskyl/SHAFT checkout (if present) has a clean git tree."""
    shaft_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "baselines",
        "third_party",
        "shaft",
    )
    if not os.path.isdir(shaft_dir):
        pytest.skip("baselines/third_party/shaft not present")
    out = subprocess.check_output(
        ["git", "-C", shaft_dir, "status", "--porcelain"], text=True
    ).strip()
    assert out == "", f"SHAFT checkout is dirty:\n{out}"


def test_launch_fusefss_gpu_reads_the_stats_files(tmp_path):
    """Times, traffic and key size come from dealer.txt / evaluator.txt."""
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "baselines", "fusefss"))
    import launch_fusefss_gpu as lf

    for party in (0, 1):
        dd = tmp_path / "output" / f"P{party}" / "models" / "bert-base-128"
        dd.mkdir(parents=True)
        (dd / "dealer.txt").write_text(
            f"Batch=1\nTotal time={4000000 + 500000 * party} us\n"
            "Per-inference time=4000000 us\n"
            "Key size=21474836480 B (20.000000 GB)\n"
        )
        (dd / "evaluator.txt").write_text(
            f"Batch=1\nTotal time={900000 - 100000 * party} us\n"
            "Comm time=400000 us\n\n"
            "Total Comm=1073741824 B (1.000000 GB)\n"
        )
    st = lf.read_run_stats(str(tmp_path), "bert-base", 128)
    assert st == {
        "time_s": 0.9,
        "time_offline_s": 4.5,
        "online_bytes_bidir": 1073741824.0,
        "online_bytes_1p": 536870912.0,
        "key_bytes_1p": 21474836480.0,
    }
    os.remove(lf._stats_path(str(tmp_path), 1, "bert-base", 128, "dealer"))
    with pytest.raises(RuntimeError, match="wrote no"):
        lf.read_run_stats(str(tmp_path), "bert-base", 128)


def test_launch_fusefss_gpu_dry_run():
    """Verify FuseFSS GPU launcher dry-run, --single-gpu, and seq-len check."""
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "baselines", "fusefss", "launch_fusefss_gpu.py")

    r = subprocess.run(
        [
            sys.executable,
            script,
            "--dry-run",
            "--models",
            "bert-base",
            "--seq-len",
            "128",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gpu_mpc_vendor/sigma bert-base 128 0" in r.stdout
    assert "gpu_mpc_upstream/sigma bert-base 128 1" in r.stdout
    assert "CUDA_VISIBLE_DEVICES=0" in r.stdout
    assert "CUDA_VISIBLE_DEVICES=1" in r.stdout

    r_single = subprocess.run(
        [
            sys.executable,
            script,
            "--dry-run",
            "--single-gpu",
            "--models",
            "bert-base",
            "--seq-len",
            "128",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CUDA_VISIBLE_DEVICES=0" in r_single.stdout
    assert "CUDA_VISIBLE_DEVICES=1" not in r_single.stdout

    r_bad = subprocess.run(
        [sys.executable, script, "--dry-run", "--seq-len", "100"],
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode == 2


def test_compare_fss_baselines_formatting():
    """Unit-test normalization and table formatting in compare_fss_baselines."""
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from benchmarks import compare_fss_baselines as cmp_mod

    prix_doc = {
        "spline": {
            "primitives": {
                "gelu": {
                    "rounds": 1,
                    "online_bytes_1p": 2048.0,
                    "online_bytes_per_elem": 8.0,
                    "key_bytes_1p": 174080.0,
                    "key_bytes_per_elem": 680.0,
                    "time_s": 0.005,
                    "time_ms": 5.0,
                    "mae": 1.1e-4,
                }
            },
            "models": {
                "bert_base": {
                    "measured": False,
                    "total_rounds_extrapolated": 636,
                    "total_online_gb_1p_extrapolated": 0.4,
                    "total_key_gb_1p_extrapolated": 6.8,
                    "total_time_s_extrapolated": 12.0,
                    "mae": 2.0e-4,
                }
            },
        }
    }
    sigma_doc = {
        "runs": {
            "bert-base_s128": {
                "variants": {
                    "sigma_official": {
                        "online_time_s": 4.2,
                        "online_comm_bytes_P0": 2000.0,
                        "key_bytes_P0": 8000.0,
                    }
                }
            }
        }
    }
    fusefss_doc = {
        "variants": {
            "fusefss_spline_cpu": {
                "primitives": {
                    "silu": {
                        "rounds": 1,
                        "online_bytes_1p": 1024.0,
                        "online_bytes_per_elem": 4.0,
                        "key_bytes_1p": 29432.0,
                        "key_bytes_per_elem": 114.97,
                        "key_bytes_per_elem_unreused": 29432.0,
                        "time_s": 0.05,
                        "time_ms": 50.0,
                        "mae": 1.2e5,
                        "mae_interior": 9.8e-5,
                        "corrupt_elems": 2,
                    }
                }
            }
        }
    }

    rows = cmp_mod.normalize_comparison_rows(
        prix_doc=prix_doc,
        sigma_doc=sigma_doc,
        fusefss_doc=fusefss_doc,
        device="cuda",
    )
    sigma_row = next(r for r in rows if r["variant"] == "sigma_official")
    assert sigma_row["online_bytes_1p"] == pytest.approx(1000.0)
    assert sigma_row["key_bytes_1p"] == pytest.approx(8000.0)
    assert sigma_row["time_s"] == pytest.approx(4.2)

    table = cmp_mod.format_comparison_table(rows)
    assert "prix:spline" in table
    assert "official:sigma_official" in table
    assert "2 bad" in table
    assert "Z_2^64" in table


def test_sigma_and_fusefss_repos_clean_if_present():
    """Verify upstream SIGMA and FuseFSS checkouts have clean git trees."""
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    common = os.path.join(root, "baselines", "common")
    if common not in sys.path:
        sys.path.insert(0, common)
    import artifact

    ezpc_dir = os.path.join(root, "baselines", "third_party", "ezpc")
    fusefss_dir = os.path.join(root, "baselines", "third_party", "FuseFSS")
    if not os.path.isdir(ezpc_dir) and not os.path.isdir(fusefss_dir):
        pytest.skip("neither ezpc nor FuseFSS checkout present")
    if os.path.isdir(os.path.join(ezpc_dir, "GPU-MPC")):
        assert artifact.tree_is_clean(ezpc_dir, paths=("GPU-MPC",))
    if os.path.isdir(fusefss_dir):
        assert artifact.tree_is_clean(fusefss_dir)


def test_sigma_cpu_and_fusefss_cpu_smoke_if_built(tmp_path):
    """Run tiny CPU smoke tests if SIGMA / FuseFSS CPU binaries are built."""
    import json
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sigma_bin = os.path.join(
        root, "baselines", "third_party", "sigma-cpu-build", "bench_sigma_cpu"
    )
    fuse_bin = os.path.join(
        root,
        "baselines",
        "third_party",
        "fusefss-cpu-build",
        "bench_fusefss_cpu",
    )
    if not os.path.isfile(sigma_bin) and not os.path.isfile(fuse_bin):
        pytest.skip("SIGMA / FuseFSS CPU binaries not built")

    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    if os.path.isfile(sigma_bin):
        out_sigma = tmp_path / "sigma_cpu.json"
        subprocess.run(
            [
                sys.executable,
                os.path.join(root, "baselines", "sigma", "run_sigma_cpu.py"),
                "--primitives",
                "gelu",
                "--n-prim",
                "32",
                "--skip-sublayers",
                "--models",
                "",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--threads",
                "1",
                "--out",
                str(out_sigma),
            ],
            env=env,
            check=True,
        )
        doc = json.loads(out_sigma.read_text())
        gelu = doc["variants"]["sigma_official_cpu"]["primitives"]["gelu"]
        assert gelu["rounds"] >= 1
        assert gelu["mae"] < 0.02

    if os.path.isfile(fuse_bin):
        out_default = tmp_path / "fusefss_default.json"
        subprocess.run(
            [
                sys.executable,
                os.path.join(
                    root, "baselines", "fusefss", "run_fusefss_cpu.py"
                ),
                "--variants",
                "lut16,spline",
                "--primitives",
                "gelu,silu",
                "--n-prim",
                "32",
                "--skip-sublayers",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--threads",
                "1",
                "--out",
                str(out_default),
            ],
            env=env,
            check=True,
        )
        doc_def = json.loads(out_default.read_text())["variants"]
        for prim in ("gelu", "silu"):
            lut_mae = doc_def["fusefss_lut16_cpu"]["primitives"][prim]["mae"]
            assert lut_mae < 0.02
            assert (
                doc_def["fusefss_spline_cpu"]["primitives"][prim][
                    "mae_interior"
                ]
                < 0.02
            )

        out_fixed = tmp_path / "fusefss_fixed.json"
        subprocess.run(
            [
                sys.executable,
                os.path.join(
                    root, "baselines", "fusefss", "run_fusefss_cpu.py"
                ),
                "--variants",
                "spline",
                "--primitives",
                "silu",
                "--n-prim",
                "32",
                "--skip-sublayers",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--threads",
                "1",
                "--fix-dcf-leaf",
                "--out",
                str(out_fixed),
            ],
            env=env,
            check=True,
        )
        doc_fix = json.loads(out_fixed.read_text())["variants"]
        silu_fix = doc_fix["fusefss_spline_cpu"]["primitives"]["silu"]
        assert silu_fix["corrupt_elems"] == 0
        assert silu_fix["mae"] < 0.02


def test_fusefss_dcf_leaf_bug_poc(tmp_path):
    """Verify FuseFSS dcf.hpp:149 leaf-sign bug PoC when FuseFSS is present."""
    import json

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fusefss_dir = os.path.join(root, "baselines", "third_party", "FuseFSS")
    if not os.path.isdir(fusefss_dir):
        pytest.skip("baselines/third_party/FuseFSS not present")
    out = tmp_path / "dcf_leaf.json"
    subprocess.run(
        [
            "bash",
            os.path.join(root, "baselines", "fusefss", "run_dcf_leaf_bug.sh"),
            "--trials",
            "40",
            "--seed",
            "1",
            "--out",
            str(out),
        ],
        check=True,
    )
    doc = json.loads(out.read_text())
    assert len(doc["results"]) == 4
    for row in doc["results"]:
        assert row["off_cutpoint_failures"] == 0
        assert row["cutpoint_corrupt"] > 0
        assert row["fixed_failures"] == 0

"""Shared GLUE task definition, subset selection, and result schema.

Pure standard library + numpy so that it runs unchanged inside every baseline
venv (SHAFT: Python 3.10 / torch 2.0.1, SPU: Python 3.10/3.11 / JAX, PriX:
Python 3.13).  Mirrors exactly what PriX's ``benchmarks/benchmark_glue.py``
does:

* checkpoints  ``textattack/bert-base-uncased-{SST-2,MRPC,MNLI}``
               (12 layers, d=768),
* data         ``SetFit/sst2/dev.jsonl``, ``SetFit/mrpc/validation.jsonl``,
               ``SetFit/mnli/validation_matched.jsonl``,
* tokenizer    the checkpoint's own (``bert-base-uncased`` vocab,
               ``do_lower_case=True``), ``padding="max_length",
               truncation=True, max_length=seq_len``,
* MNLI label permutation ``(1, 2, 0)``: textattack's MNLI head emits logits in
  a different class order than SetFit's labels; PriX permutes the classifier
  rows, while the baselines permute the output logits (identical result).

Result documents use PriX's ``glue_cpu.json`` layout::

    {
        "_meta": {...},
        "runs": {
            <tag>: {
                "model", "meta", "seq_len", "n_samples",
                "variants": {<system>: res},
            }
        },
    }

where ``res`` has every key ``benchmark_glue.worker`` emits (``task_acc``,
``plaintext_acc``, ``agreement``, ``logit_mae`` ...) plus per-example arrays
(``indices``, ``labels``, ``mpc_logits``, ``plain_logits``,
``per_example_time_s``) and baseline provenance (``system``, ``commit``,
``threat_model``, ``ring``, ``frac_bits``).
"""

from __future__ import annotations

from collections.abc import Sequence
import datetime
import glob
import hashlib
import json
import os
import platform
import random

import numpy as np

BASELINES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBSET_DIR = os.path.join(BASELINES_DIR, "subsets")
RESULTS_DIR = os.path.join(BASELINES_DIR, "results")

# name -> (checkpoint repo, task, num_labels, label_perm)
# Matches examples/llms/models/hf_weights.py.
GLUE_MODELS = {
    "bert_base_sst2": ("textattack/bert-base-uncased-SST-2", "sst2", 2, None),
    "bert_base_mrpc": ("textattack/bert-base-uncased-MRPC", "mrpc", 2, None),
    "bert_base_mnli": (
        "textattack/bert-base-uncased-MNLI",
        "mnli",
        3,
        (1, 2, 0),
    ),
}
# task -> (dataset repo, file, text columns)
GLUE_DATASETS = {
    "sst2": ("SetFit/sst2", "dev.jsonl", ("text",)),
    "mrpc": ("SetFit/mrpc", "validation.jsonl", ("text1", "text2")),
    "mnli": ("SetFit/mnli", "validation_matched.jsonl", ("text1", "text2")),
}
TASK_TO_MODEL = {v[1]: k for k, v in GLUE_MODELS.items()}
SUBSET_METHODS = ("head", "random", "stratified")
DIVERGED_ABS = (
    10.0  # |mpc - plain| logit error that counts as a numerical blow-up
)


# ----------------------------------------------------------------------------
# Hugging Face cache resolution (offline; no huggingface_hub dependency)
# ----------------------------------------------------------------------------
def hf_hub_cache() -> str:
    """Return the local Hugging Face hub cache directory."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get(
        "HF_HOME",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
    )
    return os.path.join(home, "hub")


def _repo_dir(repo: str, kind: str) -> str:
    return os.path.join(hf_hub_cache(), f"{kind}s--" + repo.replace("/", "--"))


def resolve_cached_file(repo: str, filename: str, kind: str = "model") -> str:
    """Return path of ``filename`` in the newest cached snapshot of ``repo``."""
    rdir = _repo_dir(repo, kind)
    ref = os.path.join(rdir, "refs", "main")
    cands = []
    if os.path.exists(ref):
        with open(ref) as f:
            cands.append(
                os.path.join(rdir, "snapshots", f.read().strip(), filename)
            )
    cands += sorted(
        glob.glob(os.path.join(rdir, "snapshots", "*", filename)),
        key=os.path.getmtime,
        reverse=True,
    )
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"{filename} of {kind} {repo} not found in HF cache {hf_hub_cache()}"
    )


def resolve_model_dir(repo: str) -> str:
    """Return a local snapshot directory usable as ``from_pretrained(path)``.

    Some caches split weights over several snapshots (e.g.
    ``model.safetensors`` in a newer revision); we return the snapshot holding
    ``config.json`` and the tokenizer, which in the textattack repos also
    contains ``pytorch_model.bin``.
    """
    return os.path.dirname(resolve_cached_file(repo, "config.json", "model"))


def resolve_weights_file(repo: str) -> str:
    """Return the cached weights file path for ``repo``."""
    for fn in ("pytorch_model.bin", "model.safetensors"):
        try:
            return resolve_cached_file(repo, fn, "model")
        except FileNotFoundError:
            pass
    raise FileNotFoundError(f"no weights for {repo} in HF cache")


def sha256_file(path: str) -> str:
    """Compute the hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_split(task: str) -> list[dict]:
    """Load all rows of the validation split in file order."""
    repo, fname, _ = GLUE_DATASETS[task]
    path = resolve_cached_file(repo, fname, "dataset")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_path(task: str) -> str:
    """Return the cached dataset file path for ``task``."""
    repo, fname, _ = GLUE_DATASETS[task]
    return resolve_cached_file(repo, fname, "dataset")


def select_subset(
    labels: Sequence[int], method: str, n: int, seed: int = 0
) -> list[int]:
    """Select example indices into the split.

    head       first ``n`` rows (what PriX's GLUE tables used so far).
    random     ``n`` rows uniformly without replacement
               (``random.Random(seed)``), sorted.
    stratified per-class quota proportional to class frequency
               (largest-remainder rounding), drawn uniformly within each class
               with ``random.Random(seed)``, sorted.
    ``n <= 0`` or ``n >= len(labels)`` selects the full split for every method.
    """
    N = len(labels)
    if method not in SUBSET_METHODS:
        raise ValueError(
            f"unknown subset method {method!r}; choose from {SUBSET_METHODS}"
        )
    if n <= 0 or n >= N:
        return list(range(N))
    if method == "head":
        return list(range(n))
    rng = random.Random(seed)
    if method == "random":
        return sorted(rng.sample(range(N), n))
    by_cls: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_cls.setdefault(int(y), []).append(i)
    classes = sorted(by_cls)
    exact = {c: n * len(by_cls[c]) / N for c in classes}
    quota = {c: int(exact[c]) for c in classes}
    rest = n - sum(quota.values())
    for c in sorted(classes, key=lambda c: (-(exact[c] - quota[c]), c))[:rest]:
        quota[c] += 1
    out: list[int] = []
    for c in classes:
        out += rng.sample(by_cls[c], quota[c])
    return sorted(out)


def subset_name(task: str, method: str, n: int, seed: int) -> str:
    """Build canonical subset identifier string."""
    n_tag = "full" if n <= 0 else str(n)
    return f"{task}_{method}_n{n_tag}" + (
        "" if method == "head" or n <= 0 else f"_s{seed}"
    )


def make_subset(task: str, method: str, n: int, seed: int = 0) -> dict:
    """Create a subset dictionary with metadata and selected indices."""
    rows = load_split(task)
    labels = [int(r["label"]) for r in rows]
    idx = select_subset(labels, method, n, seed)
    # n <= 0 or n >= split size: every method selects the full split
    if len(idx) == len(rows):
        method, n = "head", 0
    repo, fname, cols = GLUE_DATASETS[task]
    hist: dict[str, int] = {}
    for i in idx:
        hist[str(labels[i])] = hist.get(str(labels[i]), 0) + 1
    return {
        "name": subset_name(task, method, n, seed),
        "task": task,
        "model": TASK_TO_MODEL[task],
        "dataset": repo,
        "split_file": fname,
        "split_sha256": sha256_file(split_path(task)),
        "split_size": len(rows),
        "text_columns": list(cols),
        "method": method,
        "n": len(idx),
        "seed": None if method == "head" else int(seed),
        "label_hist": hist,
        "indices": idx,
        "labels": [labels[i] for i in idx],
    }


def dump_subset(sub: dict, path: str) -> None:
    """Readable JSON with the long integer lists on one line each."""
    lines = ["{"]
    keys = list(sub)
    for j, k in enumerate(keys):
        v = json.dumps(
            sub[k],
            separators=(",", ":") if isinstance(sub[k], list) else (", ", ": "),
        )
        lines.append(
            f" {json.dumps(k)}: {v}" + ("," if j < len(keys) - 1 else "")
        )
    lines.append("}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def load_subset(path_or_name: str) -> dict:
    """Load a subset JSON file and verify its split SHA-256 digest."""
    path = path_or_name
    if not os.path.exists(path):
        path = os.path.join(
            SUBSET_DIR,
            path_or_name + ("" if path_or_name.endswith(".json") else ".json"),
        )
    with open(path) as f:
        sub = json.load(f)
    actual = sha256_file(split_path(sub["task"]))
    if actual != sub["split_sha256"]:
        raise RuntimeError(
            f"split file for {sub['task']} changed: "
            f"{actual} != {sub['split_sha256']}"
        )
    return sub


def subset_texts(sub: dict, rows: list[dict] | None = None):
    """Return ``(texts_a, texts_b or None, labels)`` in subset order."""
    rows = rows if rows is not None else load_split(sub["task"])
    cols = sub["text_columns"]
    a = [rows[i][cols[0]] for i in sub["indices"]]
    b = [rows[i][cols[1]] for i in sub["indices"]] if len(cols) > 1 else None
    labels = np.asarray(
        [int(rows[i]["label"]) for i in sub["indices"]], dtype=np.int64
    )
    assert labels.tolist() == list(sub["labels"]), (
        "subset labels do not match split"
    )
    return a, b, labels


def tokenize(tokenizer, texts_a, texts_b, seq_len: int):
    """Tokenize into int64 ``(input_ids, token_type_ids, attention_mask)``."""
    kw = dict(
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    enc = (
        tokenizer(list(texts_a), **kw)
        if texts_b is None
        else tokenizer(list(texts_a), list(texts_b), **kw)
    )
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    tt = np.asarray(
        enc.get("token_type_ids", np.zeros_like(ids)), dtype=np.int64
    )
    am = np.asarray(enc["attention_mask"], dtype=np.int64)
    return ids, tt, am


def token_digest(ids, tt, am) -> str:
    """Compute SHA-256 digest of tokenized int64 arrays."""
    h = hashlib.sha256()
    for a in (ids, tt, am):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes())
    return h.hexdigest()


def check_token_digest(
    sub: dict, seq_len: int, ids, tt, am, strict: bool = True
) -> bool:
    """Compare tokenized batch against the digest from make_subsets.py."""
    ref = (sub.get("token_sha256") or {}).get(str(seq_len))
    got = token_digest(ids, tt, am)
    if ref is None:
        print(
            f"[baselines] WARNING: subset {sub['name']} has no token digest "
            f"for seq_len={seq_len}"
        )
        return False
    if ref != got:
        msg = (
            f"tokenization mismatch for {sub['name']} seq_len={seq_len}: "
            f"{got} != {ref}"
        )
        if strict:
            raise RuntimeError(msg)
        print("[baselines] WARNING: " + msg)
        return False
    return True


def apply_label_perm(logits, model_name: str):
    """Permute output logits to match SetFit label ordering."""
    perm = GLUE_MODELS[model_name][3]
    logits = np.asarray(logits, dtype=np.float64)
    return logits if perm is None else logits[:, list(perm)]


def model_meta(model_name: str) -> dict:
    """Return architecture and task metadata for ``model_name``."""
    repo, task, num_labels, perm = GLUE_MODELS[model_name]
    return {
        "name": model_name,
        "repo": repo,
        "task": task,
        "num_labels": num_labels,
        "n_layers": 12,
        "hidden_size": 768,
        "n_heads": 12,
        "eps": 1e-12,
        "label_perm": list(perm) if perm is not None else None,
    }


# ----------------------------------------------------------------------------
# Metrics / schema (keys == benchmark_glue.worker)
# ----------------------------------------------------------------------------
def f1_binary(preds, labels) -> float:
    """Compute binary F1 score."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else 0.0


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    """Compute Wilson score confidence interval for ``k`` successes in ``n``."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def compute_result(
    mpc_logits,
    plain_logits,
    labels,
    *,
    indices,
    total_time_s: float,
    per_example_time_s=None,
    batch_size: int = 1,
    rounds_per_batch=None,
    online_bytes_1p_batch=None,
    plaintext_rel_err=None,
    extra: dict | None = None,
) -> dict:
    """Compute accuracy, agreement, error, and timing metrics for a run."""
    mpc = np.asarray(mpc_logits, dtype=np.float64)
    ref = np.asarray(plain_logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n = len(labels)
    finite = np.all(np.isfinite(mpc), axis=-1)
    all_finite = bool(np.all(finite))
    plain_preds = np.argmax(ref, axis=-1)
    mpc_preds = np.where(
        finite, np.argmax(np.nan_to_num(mpc, nan=-1e9), axis=-1), -1
    )
    err = np.abs(mpc - ref)
    k_task = int(np.sum(mpc_preds == labels))
    k_agree = int(np.sum(mpc_preds == plain_preds))
    res = {
        "n_samples": int(n),
        "batch_size": int(batch_size),
        "plaintext_acc": float(np.mean(plain_preds == labels))
        if n
        else float("nan"),
        "task_acc": float(k_task / n) if n else float("nan"),
        "task_acc_ci95": wilson_ci(k_task, n),
        "acc_delta": float(
            np.mean(mpc_preds == labels) - np.mean(plain_preds == labels)
        )
        if n
        else float("nan"),
        "agreement": float(k_agree / n) if n else float("nan"),
        "agreement_ci95": wilson_ci(k_agree, n),
        "finite_frac": float(np.mean(finite)) if n else float("nan"),
        # Examples whose logits are off by more than DIVERGED_ABS (or
        # non-finite): numerical blow-up, even if argmax agrees.
        "diverged_frac": float(
            np.mean(
                ~finite
                | (np.nan_to_num(err, nan=np.inf).max(-1) > DIVERGED_ABS)
            )
        )
        if n
        else float("nan"),
        "logit_mae": float(np.mean(err)) if all_finite else float("nan"),
        "logit_nmae": float(np.mean(err) / max(np.mean(np.abs(ref)), 1e-12))
        if all_finite
        else float("nan"),
        "logit_max_err": float(np.max(err))
        if all_finite and n
        else float("nan"),
        "layer_mae": None,
        "layer_nmae": None,
        "total_time_s": float(total_time_s),
        "time_per_sample_s": float(total_time_s / max(n, 1)),
        "rounds_per_batch": None
        if rounds_per_batch is None
        else int(rounds_per_batch),
        "online_bytes_1p_batch": None
        if online_bytes_1p_batch is None
        else float(online_bytes_1p_batch),
        "online_mb_per_sample": (
            None
            if online_bytes_1p_batch is None
            else float(online_bytes_1p_batch / max(batch_size, 1) / 1e6)
        ),
        "plaintext_rel_err": None
        if plaintext_rel_err is None
        else float(plaintext_rel_err),
        "norm_prescale_bits": None,
        "indices": [int(i) for i in indices],
        "labels": labels.tolist(),
        "mpc_preds": mpc_preds.tolist(),
        "plain_preds": plain_preds.tolist(),
        "mpc_logits": mpc.tolist(),
        "plain_logits": ref.tolist(),
        "per_example_time_s": None
        if per_example_time_s is None
        else [float(t) for t in per_example_time_s],
    }
    if ref.shape[-1] == 2:
        res["plaintext_f1"] = f1_binary(plain_preds, labels)
        res["task_f1"] = f1_binary(mpc_preds, labels)
    if extra:
        res.update(extra)
    return res


def run_tag(model_name: str, sub: dict, seq_len: int) -> str:
    """Return canonical run tag (e.g. ``bert_base_sst2_n128_s64``)."""
    if sub["method"] == "head" or sub["n"] >= sub["split_size"]:
        n_tag = "full" if sub["n"] >= sub["split_size"] else str(sub["n"])
        return f"{model_name}_n{n_tag}_s{seq_len}"
    return (
        f"{model_name}_{sub['method']}_n{sub['n']}_seed{sub['seed']}_s{seq_len}"
    )


def write_result(
    out_path: str,
    model_name: str,
    sub: dict,
    seq_len: int,
    system: str,
    res: dict,
    meta=None,
):
    """Merge ``res`` into ``out_path`` under ``runs[tag].variants[system]``."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path):
        with open(out_path) as f:
            doc = json.load(f)
    else:
        doc = {"_meta": {}, "runs": {}}
    doc["_meta"].update(
        {
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        }
    )
    if meta:
        doc["_meta"].update(meta)
    tag = run_tag(model_name, sub, seq_len)
    entry = doc["runs"].setdefault(
        tag,
        {
            "model": model_name,
            "meta": model_meta(model_name),
            "seq_len": int(seq_len),
            "n_samples": int(sub["n"]),
            "subset": {
                k: sub[k]
                for k in ("name", "method", "n", "seed", "split_sha256")
            },
            "variants": {},
        },
    )
    entry["variants"][system] = res
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, out_path)
    return tag

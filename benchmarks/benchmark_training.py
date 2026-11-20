#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Private training benchmark: PriX vs plaintext vs CrypTen (2 parties).

Models follow CrypTen's tutorials: logistic regression (784->10), a
2-hidden-layer MLP (784->128->128->10), and LeNet (conv-pool-conv-pool-fc) on
1x28x28 images. The model labels in the result JSON are derived from the model
definitions (`model_label`).

Two things are measured per model and system:

  * time per SGD step (`time_s`, median of --iters steps on a fixed batch after
    warm-up). For PriX also the online part only (`online_time_s`, with
    prix.dealer). Randomness is generated inline by the simulated
    dealer, the setting CrypTen also runs in.
  * convergence: SGD for --epochs epochs over the training set; test-set
    accuracy and mean training loss since the previous evaluation point are
    recorded every --eval-every steps (and at the end of an epoch) in `curve`.

Matched setups: PriX, plaintext JAX and
CrypTen start from the SAME initial parameters (`init_params`, recorded as
`init_sha`), visit the SAME batches in the SAME order (`batch_order`, one
seeded permutation per epoch, recorded as `order_sha`), and use the same
lr / batch size / epochs. PriX evaluates with `model.eval()` + `prix.no_grad()`,
CrypTen with `crypten.no_grad()` + `get_plain_text()`; logits are reconstructed
in chunks of --eval-chunk. CrypTen loads its config through
`benchmark_prix_vs_crypten._merged_config` (PriX's values for every shared
setting), like the CrypTen comparison.

Datasets: `--dataset mnist` (ylecun/mnist from Hugging Face, cached in
benchmarks/results/cache/mnist.npz; 60k train / 10k test, normalized x, one-hot
y) or `--dataset synthetic` (a linearly separable 10-class task on MNIST-shaped
Gaussian inputs).

Every per-model result has `_env` (provenance: code version, host; PRG and
resolved config for PriX via `provenance.variant_env`, the merged CrypTen
config and checkout for CrypTen).

Usage:
  python benchmarks/benchmark_training.py --dataset mnist --epochs 3 \
      --eval-every 200
  python benchmarks/benchmark_training.py --dataset mnist --models logreg,mlp \
      --train-n 512 --test-n 512 --epochs 1 --iters 3 \
      --out /tmp/training_smoke.json         # smoke
  python benchmarks/benchmark_training.py --systems prix,plaintext  # no CrypTen
"""

import argparse
import datetime
import functools
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH_DIR)
for _p in (REPO, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import provenance  # noqa: E402

MODELS = ("logreg", "mlp", "lenet")
SYSTEMS = ("prix", "plaintext", "crypten")
DATASETS = ("synthetic", "mnist")
CACHE_DIR = os.path.join(BENCH_DIR, "results", "cache")
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
_FAMILY = {"logreg": "LogReg", "mlp": "MLP", "lenet": "LeNet"}


# ----------------------------------------------------------------------------
# Models (one definition; the torch model for CrypTen is translated from it)
# ----------------------------------------------------------------------------


def input_shape(name, dataset="mnist"):
    """Per-example input shape (both datasets are MNIST-shaped)."""
    del dataset
    return (1, 28, 28) if name == "lenet" else (784,)


def _prix_model(name):
    import prix.nn as nn

    if name == "logreg":
        return nn.Sequential(nn.Linear(784, 10))
    if name == "mlp":
        return nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
    if name == "lenet":
        return nn.Sequential(
            nn.Conv2d(1, 6, 5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 10),
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


@functools.cache
def _layers(name):
    """Return [(index, kind, module)] of the Sequential model definition.

    Built once, outside any JAX trace, without advancing PriX's global
    parameter-init key.
    """
    import prix.nn.module as pm

    old = pm._PARAM_KEY
    try:
        model = _prix_model(name)
    finally:
        pm._PARAM_KEY = old
    return tuple((k, type(m).__name__, m) for k, m in model._modules.items())


def model_label(name, dataset="mnist"):
    """Return label from model definition, e.g. '784→10', '784→128→128→10'."""
    layers = _layers(name)
    linears = [m for _, kind, m in layers if kind == "Linear"]
    out = linears[-1].out_features
    if any(kind == "Conv2d" for _, kind, _ in layers):
        shp = "×".join(str(s) for s in input_shape(name, dataset))
        return f"{_FAMILY.get(name, name)} {shp}→{out}"
    dims = [linears[0].in_features] + [m.out_features for m in linears]
    return "→".join(str(d) for d in dims)


def init_params(name, seed=0):
    """Return initial shared params: {'<layer>.<param>': float32 ndarray}."""
    import jax

    import prix.nn.module as pm

    old = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(int(seed))
    try:
        model = _prix_model(name)
    finally:
        pm._PARAM_KEY = old
    return {
        k: np.asarray(v, dtype=np.float32) for k, v in model.named_parameters()
    }


def params_sha(params):
    """sha256 (16 hex) of a parameter dict (names, shapes and float32 bytes)."""
    h = hashlib.sha256()
    for k in sorted(params):
        v = np.ascontiguousarray(np.asarray(params[k], dtype=np.float32))
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()[:16]


def _load_into_prix(model, params):
    """Sets the plaintext parameters of a (still public) PriX model."""
    mods = dict(model.named_modules())
    for full, val in params.items():
        mod_name, pname = full.rsplit(".", 1)
        m = mods[mod_name]
        import jax.numpy as jnp

        m.set_parameter(pname, jnp.asarray(val))
        if hasattr(m, f"_plaintext_{pname}"):
            object.__setattr__(m, f"_plaintext_{pname}", jnp.asarray(val))
    return model


def torch_model(name, params=None):
    """Return torch.nn.Sequential translated from the PriX definition."""
    import torch

    layers = []
    for _, kind, m in _layers(name):
        if kind == "Linear":
            layers.append(torch.nn.Linear(m.in_features, m.out_features))
        elif kind == "Conv2d":
            o, i, kh, kw = m.weight.shape
            layers.append(
                torch.nn.Conv2d(
                    i, o, (kh, kw), stride=m.stride, padding=m.padding
                )
            )
        elif kind == "ReLU":
            layers.append(torch.nn.ReLU())
        elif kind == "AvgPool2d":
            layers.append(torch.nn.AvgPool2d(m.kernel_size, stride=m.stride))
        elif kind == "Flatten":
            layers.append(torch.nn.Flatten(m.start_dim, m.end_dim))
        else:
            raise NotImplementedError(kind)
    tm = torch.nn.Sequential(*layers)
    if params is not None:
        tm.load_state_dict(
            {
                k: torch.from_numpy(np.array(v, dtype=np.float32))
                for k, v in params.items()
            },
            strict=True,
        )
    return tm


def plain_apply(name, params, x):
    """Run plaintext JAX forward pass with explicit parameters."""
    import jax
    import jax.numpy as jnp

    for idx, kind, m in _layers(name):
        if kind == "Linear":
            x = x @ params[f"{idx}.weight"].T + params[f"{idx}.bias"]
        elif kind == "Conv2d":
            s = (
                (m.stride, m.stride)
                if isinstance(m.stride, int)
                else tuple(m.stride)
            )
            p = (
                m.padding
                if not isinstance(m.padding, int)
                else [(m.padding, m.padding)] * 2
            )
            x = jax.lax.conv_general_dilated(
                x,
                params[f"{idx}.weight"],
                s,
                p,
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            x = x + params[f"{idx}.bias"][None, :, None, None]
        elif kind == "ReLU":
            x = jnp.maximum(x, 0)
        elif kind == "AvgPool2d":
            k = m.kernel_size
            st = m.stride or k
            x = jax.lax.reduce_window(
                x, 0.0, jax.lax.add, (1, 1, k, k), (1, 1, st, st), "VALID"
            ) / float(k * k)
        elif kind == "Flatten":
            x = x.reshape(x.shape[0], -1)
        else:
            raise NotImplementedError(kind)
    return x


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

# Primary source: Hugging Face `ylecun/mnist` (parquet; needs pyarrow or
# fastparquet). Fallback when no parquet engine is installed: the original IDX
# files from the same dataset mirrors torchvision uses, verified by MD5.
_HF_REPO = "ylecun/mnist"
_HF_FILES = {
    "train": "mnist/train-00000-of-00001.parquet",
    "test": "mnist/test-00000-of-00001.parquet",
}
_IDX_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
_IDX_FILES = {
    "train_x": (
        "train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "train_y": (
        "train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "test_x": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_y": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}


def parse_idx(raw):
    """Parses an (optionally gzipped) IDX file into a numpy array."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    zero, dtype_code, ndim = raw[0] << 8 | raw[1], raw[2], raw[3]
    if zero != 0 or dtype_code != 0x08:
        raise ValueError("not an unsigned-byte IDX file")
    dims = [
        int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)
    ]
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(dims)


def _mnist_from_hf_parquet():
    from huggingface_hub import hf_hub_download
    import pandas as pd
    from PIL import Image

    out = {}
    for split, fn in _HF_FILES.items():
        df = pd.read_parquet(hf_hub_download(_HF_REPO, fn, repo_type="dataset"))
        imgs = [
            np.asarray(Image.open(io.BytesIO(rec["bytes"])), dtype=np.uint8)
            for rec in df["image"]
        ]
        out[f"{split}_x"] = np.stack(imgs)
        out[f"{split}_y"] = df["label"].to_numpy().astype(np.uint8)
    return out, f"hf:{_HF_REPO}"


def _mnist_from_idx():
    import urllib.request

    out, used = {}, None
    for key, (fn, md5) in _IDX_FILES.items():
        err = None
        for base in _IDX_MIRRORS:
            try:
                with urllib.request.urlopen(base + fn, timeout=60) as r:
                    raw = r.read()
                if hashlib.md5(raw).hexdigest() != md5:
                    raise ValueError(f"md5 mismatch for {base + fn}")
                out[key], used = parse_idx(raw), base
                break
            except Exception as e:  # noqa: BLE001
                err = e
        if key not in out:
            raise RuntimeError(f"could not download {fn}: {err}")
    return out, f"idx:{used}"


def _have_parquet_engine():
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            pass
    return False


def mnist_cache_path(cache_dir=None):
    """Return path to cached mnist.npz file."""
    return os.path.join(cache_dir or CACHE_DIR, "mnist.npz")


def download_mnist(cache_dir=None):
    """Download MNIST once into <cache_dir>/mnist.npz (uint8 images/labels)."""
    path = mnist_cache_path(cache_dir)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if _have_parquet_engine():
        try:
            arrs, source = _mnist_from_hf_parquet()
        except Exception as e:  # noqa: BLE001
            print(
                f"[mnist] HF parquet failed ({type(e).__name__}: {e}); "
                "falling back to IDX",
                flush=True,
            )
            arrs, source = _mnist_from_idx()
    else:
        print(
            "[mnist] no parquet engine (pyarrow/fastparquet) installed; "
            "using the IDX files",
            flush=True,
        )
        arrs, source = _mnist_from_idx()
    assert arrs["train_x"].shape == (60000, 28, 28) and arrs[
        "test_x"
    ].shape == (10000, 28, 28)
    tmp = path + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, source=np.array(source), **arrs)
    os.replace(tmp, path)
    return path


def load_mnist(split, cache_dir=None, download=True, flat=True):
    """Return (x, y_onehot, labels) with normalized float32 x."""
    path = mnist_cache_path(cache_dir)
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        download_mnist(cache_dir)
    with np.load(path) as z:
        xu8, labels = z[f"{split}_x"], z[f"{split}_y"].astype(np.int64)
    x = ((xu8.astype(np.float32) / 255.0) - MNIST_MEAN) / MNIST_STD
    x = x.reshape(len(x), -1) if flat else x.reshape(len(x), 1, 28, 28)
    return x.astype(np.float32), np.eye(10, dtype=np.float32)[labels], labels


def _separable(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 784)).astype(np.float32) * 0.5
    w = np.random.default_rng(7).normal(size=(784, 10)).astype(np.float32)
    labels = np.argmax(x @ w, axis=1)
    return x, np.eye(10, dtype=np.float32)[labels], labels


def _subset(n_total, n, seed):
    if not n or n >= n_total:
        return np.arange(n_total)
    return np.sort(
        np.random.default_rng(seed).choice(n_total, size=n, replace=False)
    )


def load_dataset(
    dataset, name, train_n=None, test_n=None, seed=0, cache_dir=None
):
    """Return {'train': (x, y, labels), 'test': (x, y, labels)}."""
    if dataset == "mnist":
        tr, te = load_mnist("train", cache_dir), load_mnist("test", cache_dir)
    elif dataset == "synthetic":
        tr, te = (
            _separable(train_n or 4096, seed=1),
            _separable(test_n or 1024, seed=2),
        )
    else:
        raise ValueError(dataset)
    out = {}
    for split, (x, y, lab), n, s in (
        ("train", tr, train_n, seed + 101),
        ("test", te, test_n, seed + 202),
    ):
        idx = _subset(len(x), n, s)
        x = x[idx].reshape((len(idx),) + input_shape(name, dataset))
        out[split] = (np.ascontiguousarray(x), y[idx], lab[idx])
    return out


def batch_order(n, batch_size, epochs, seed):
    """Return [[idx_batch, ...] per epoch] seeded permutations."""
    rng = np.random.default_rng([int(seed), 0xBA7C4])
    order = []
    for _ in range(epochs):
        perm = rng.permutation(n)
        order.append(
            [
                perm[i : i + batch_size]
                for i in range(0, n - batch_size + 1, batch_size)
            ]
        )
    return order


def order_sha(order):
    """Return short SHA-256 digest of batch order indices."""
    h = hashlib.sha256()
    for ep in order:
        for b in ep:
            h.update(np.asarray(b, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def eval_points(steps_per_epoch, epochs, eval_every):
    """Return 1-based global step numbers at which test set is evaluated."""
    total = steps_per_epoch * epochs
    pts = {steps_per_epoch * (e + 1) for e in range(epochs)}
    if eval_every and eval_every > 0:
        pts |= set(range(eval_every, total + 1, eval_every))
    return sorted(p for p in pts if 0 < p <= total)


def _chunks(n, size):
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def _train_loop(ds, args, *, step_fn, eval_fn, loss_reset, loss_read, log):
    """Run shared SGD loop with identical batches/order/eval points."""
    x_tr, y_tr, _ = ds["train"]
    order = batch_order(len(x_tr), args.batch_size, args.epochs, args.seed)
    spe = len(order[0]) if order else 0
    pts = set(eval_points(spe, args.epochs, args.eval_every))
    curve, step_times, gstep, since = [], [], 0, 0
    acc0 = eval_fn()
    curve.append(
        {"step": 0, "epoch": 0.0, "train_loss": None, "test_acc": acc0}
    )
    log(f"step 0: test_acc={acc0:.4f}")
    loss_reset()
    t_train = time.perf_counter()
    for ep_batches in order:
        for b in ep_batches:
            t0 = time.perf_counter()
            step_fn(x_tr[b], y_tr[b])
            step_times.append(time.perf_counter() - t0)
            gstep, since = gstep + 1, since + 1
            if gstep in pts:
                mean_loss = loss_read() / since
                acc = eval_fn()
                curve.append(
                    {
                        "step": gstep,
                        "epoch": gstep / spe,
                        "train_loss": float(mean_loss),
                        "test_acc": acc,
                    }
                )
                log(
                    f"step {gstep} (epoch {gstep / spe:.2f}): "
                    f"train_loss={mean_loss:.4f} test_acc={acc:.4f}"
                )
                loss_reset()
                since = 0
    total = time.perf_counter() - t_train
    return {
        "curve": curve,
        "test_acc": curve[-1]["test_acc"],
        "steps": gstep,
        "steps_per_epoch": spe,
        "order_sha": order_sha(order),
        "train_step_time_s": float(np.median(step_times[1:] or step_times))
        if step_times
        else None,
        "train_wall_s": total,
    }


def _setup(args, name):
    return {
        "label": model_label(name, args.dataset),
        "dataset": args.dataset,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
    }


# ----------------------------------------------------------------------------
# PriX
# ----------------------------------------------------------------------------


def _prix_party(args):
    from benchmark_fss_modes import apply_variant
    import jax

    import prix
    import prix.dealer as dealer
    import prix.nn as nn

    title = apply_variant(
        args.mode,
        fss_prg=args.fss_prg,
        fss_prg_rounds=args.fss_prg_rounds,
        prng=args.prng,
    )
    out = {}
    for name in args.models:
        params = init_params(name, args.seed)
        model = _load_into_prix(_prix_model(name), params).make_private(src=0)
        model.train()
        loss_fn = nn.CrossEntropyLoss()
        ds = load_dataset(
            args.dataset, name, args.train_n, args.test_n, args.seed
        )
        res = {
            **_setup(args, name),
            "variant": args.mode,
            "variant_title": title,
            "init_sha": params_sha(params),
        }

        def step(xe, ye, model=model, loss_fn=loss_fn):
            model.zero_grad()
            loss = loss_fn(model(xe), ye)
            loss.backward()
            model.update_parameters(args.lr)
            return loss

        if args.iters:
            xb, yb = (
                ds["train"][0][: args.batch_size],
                ds["train"][1][: args.batch_size],
            )
            xt, yt = prix.array(xb, src=1), prix.array(yb, src=1)
            # Timing runs on a throwaway copy so training starts at init_params.
            tmodel = _load_into_prix(_prix_model(name), params).make_private(
                src=0
            )
            tmodel.train()

            def tstep(tmodel=tmodel, loss_fn=loss_fn, xt=xt, yt=yt):
                tmodel.zero_grad()
                loss = loss_fn(tmodel(xt), yt)
                loss.backward()
                tmodel.update_parameters(args.lr)
                return loss

            jax.block_until_ready(tstep().share)  # warm-up / compile
            with dealer.replay(dealer.record(tstep)):  # ... and the replay path
                jax.block_until_ready(tstep().share)
            times, online = [], []
            for _ in range(args.iters):
                prix.comm.get().barrier()
                t0 = time.perf_counter()
                jax.block_until_ready(tstep().share)
                times.append(time.perf_counter() - t0)
            for _ in range(args.iters):
                pre = dealer.record(tstep)
                prix.comm.get().barrier()
                t0 = time.perf_counter()
                with dealer.replay(pre):
                    jax.block_until_ready(tstep().share)
                online.append(time.perf_counter() - t0)
            res.update(
                time_s=float(np.median(times)),
                online_time_s=float(np.median(online)),
                iters=args.iters,
            )
            del tmodel

        if args.epochs:
            acc_box = {"acc": None}

            def train_step(xb, yb, acc_box=acc_box):
                loss = step(prix.array(xb, src=1), prix.array(yb, src=1))
                jax.block_until_ready(loss.share)
                with prix.no_grad():
                    acc_box["acc"] = (
                        loss.clone()
                        if acc_box["acc"] is None
                        else acc_box["acc"] + loss
                    )

            def loss_reset(acc_box=acc_box):
                acc_box["acc"] = None

            def loss_read(acc_box=acc_box):
                return float(
                    np.asarray(acc_box["acc"].reconstruct()).reshape(-1)[0]
                )

            def eval_fn(ds=ds, model=model):
                x_te, _, lab_te = ds["test"]
                model.eval()
                correct = 0
                with prix.no_grad():
                    for a, b in _chunks(len(x_te), args.eval_chunk):
                        logits = np.asarray(
                            model(prix.array(x_te[a:b], src=1)).reconstruct()
                        )
                        correct += int((logits.argmax(-1) == lab_te[a:b]).sum())
                model.train()
                return correct / len(x_te)

            res.update(
                _train_loop(
                    ds,
                    args,
                    step_fn=train_step,
                    eval_fn=eval_fn,
                    loss_reset=loss_reset,
                    loss_read=loss_read,
                    log=lambda s, n=name: prix.print(f"[prix] {n}: {s}"),
                )
            )
        res["_env"] = provenance.variant_env(
            extra={"system": "prix", "variant": args.mode}
        )
        out[name] = res
        prix.print(
            f"[prix] {name}: "
            + json.dumps(
                {k: v for k, v in res.items() if k not in ("_env", "curve")}
            )
        )

    if args.transformer:
        out["tiny_bert_block"] = _prix_transformer(args)
        out["tiny_bert_block"]["_env"] = provenance.variant_env(
            extra={"system": "prix", "variant": args.mode}
        )
    return out


def _prix_transformer(args):
    import jax
    import numpy as np

    import prix
    import prix.nn as nn

    class Block(nn.Module):
        def __init__(self, d=128, h=2, ffn=512):
            super().__init__()
            self.attn, self.ln1, self.ln2 = (
                nn.MultiheadAttention(d, h),
                nn.LayerNorm(d),
                nn.LayerNorm(d),
            )
            self.fc1, self.act, self.fc2 = (
                nn.Linear(d, ffn),
                nn.GELU(),
                nn.Linear(ffn, d),
            )

        def forward(self, x):
            x = self.ln1(x + self.attn(x, x, x))
            return self.ln2(x + self.fc2(self.act(self.fc1(x))))

    block = Block().make_private(src=0)
    block.train()
    head = nn.Linear(128, 2).make_private(src=0)
    head.train()
    x = prix.array(
        np.random.default_rng(0).normal(size=(1, 32, 128)).astype(np.float32),
        src=1,
    )
    y = prix.array(np.eye(2, dtype=np.float32)[[1]], src=1)
    opt = prix.optim.SGD(
        list(block.parameters()) + list(head.parameters()),
        lr=0.01,
        momentum=0.9,
    )

    def step():
        opt.zero_grad()
        loss = head(block(x).mean(dim=1)).cross_entropy(y)
        loss.backward()
        opt.step()
        return loss

    jax.block_until_ready(step().share)
    times = []
    for _ in range(max(1, args.iters // 2)):
        prix.comm.get().barrier()
        t0 = time.perf_counter()
        jax.block_until_ready(step().share)
        times.append(time.perf_counter() - t0)
    res = {"time_s": float(np.median(times)), "seq_len": 32, "d_model": 128}
    prix.print(f"[prix] tiny_bert_block: {res}")
    return res


# ----------------------------------------------------------------------------
# Plaintext JAX (same init, same batches, same lr)
# ----------------------------------------------------------------------------


def _code_host_env(extra=None):
    """Return code + host provenance outside a PriX party."""
    env = {"git": provenance.git_info(), **provenance.host_info()}
    env.update(extra or {})
    return env


def run_plaintext(args):
    """Run plaintext JAX training and timing benchmark."""
    import jax
    import jax.numpy as jnp

    out = {}
    for name in args.models:
        params0 = init_params(name, args.seed)
        _layers(
            name
        )  # build the layer spec eagerly, outside the jit traces below
        ds = load_dataset(
            args.dataset, name, args.train_n, args.test_n, args.seed
        )
        res = {**_setup(args, name), "init_sha": params_sha(params0)}
        state = {
            "p": {k: jnp.asarray(v) for k, v in params0.items()},
            "loss": 0.0,
        }

        def loss_f(p, x, y, n=name):
            z = plain_apply(n, p, x)
            return -jnp.sum(jax.nn.log_softmax(z, -1) * y) / x.shape[0]

        @jax.jit
        def sgd(p, x, y):
            loss, g = jax.value_and_grad(loss_f)(p, x, y)
            return {k: p[k] - args.lr * g[k] for k in p}, loss

        fwd = jax.jit(functools.partial(plain_apply, name))

        if args.iters:
            xb, yb = (
                jnp.asarray(ds["train"][0][: args.batch_size]),
                jnp.asarray(ds["train"][1][: args.batch_size]),
            )
            jax.block_until_ready(sgd(state["p"], xb, yb))
            times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                jax.block_until_ready(sgd(state["p"], xb, yb))
                times.append(time.perf_counter() - t0)
            res.update(time_s=float(np.median(times)), iters=args.iters)

        if args.epochs:

            def train_step(xb, yb, state=state):
                state["p"], loss = sgd(
                    state["p"], jnp.asarray(xb), jnp.asarray(yb)
                )
                state["loss"] += float(loss)

            def loss_reset(state=state):
                state["loss"] = 0.0

            def eval_fn(ds=ds, fwd=fwd, state=state):
                x_te, _, lab_te = ds["test"]
                correct = 0
                for a, b in _chunks(len(x_te), args.eval_chunk):
                    correct += int(
                        (
                            np.asarray(
                                fwd(state["p"], jnp.asarray(x_te[a:b]))
                            ).argmax(-1)
                            == lab_te[a:b]
                        ).sum()
                    )
                return correct / len(x_te)

            res.update(
                _train_loop(
                    ds,
                    args,
                    step_fn=train_step,
                    eval_fn=eval_fn,
                    loss_reset=loss_reset,
                    loss_read=lambda state=state: state["loss"],
                    log=lambda s, n=name: print(
                        f"[plaintext] {n}: {s}", flush=True
                    ),
                )
            )
        res["_env"] = _code_host_env(
            {
                "system": "plaintext",
                "backend": jax.default_backend(),
                "jax": jax.__version__,
            }
        )
        out[name] = res
        print(
            f"[plaintext] {name}: "
            + json.dumps(
                {k: v for k, v in res.items() if k not in ("_env", "curve")}
            ),
            flush=True,
        )
    return out


# ----------------------------------------------------------------------------
# CrypTen (jimouris/curl checkout, package `curl`)
# ----------------------------------------------------------------------------


def default_crypten_root():
    """Return default jimouris/curl checkout directory if found."""
    for cand in (
        os.environ.get("CRYPTEN_ROOT"),
        os.path.join(os.path.dirname(REPO), "curl"),
        os.path.join(os.path.dirname(os.path.dirname(REPO)), "curl"),
    ):
        if cand and os.path.isdir(os.path.join(cand, "curl")):
            return os.path.abspath(cand)
    return None


def _crypten_git(root):
    def g(*a):
        try:
            return subprocess.run(
                ["git", "-C", root, *a],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
        except Exception:  # noqa: BLE001
            return ""

    diff = g("diff", "HEAD")
    return {
        "describe": g("describe", "--always", "--dirty", "--abbrev=12").strip()
        or None,
        "commit": g("rev-parse", "HEAD").strip() or None,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16]
        if diff.strip()
        else None,
    }


def _shim_backend(args):
    """The runtime-shim set for the baseline package: SHAFT's or Curl's."""
    return "shaft" if args.crypten_pkg == "crypten" else "curl"


def _crypten_party(args):
    import importlib

    from benchmark_prix_vs_crypten import _apply_baseline_runtime_shims
    import torch

    # In-memory compatibility shims (NumPy 2, PyTorch 2.6+, jax.lib.xla_bridge)
    # apply per process, so the party process needs them too.
    _apply_baseline_runtime_shims(_shim_backend(args))

    _orig_export = torch.onnx.export
    torch.onnx.export = lambda *a, **kw: _orig_export(
        *a, **{**kw, "dynamo": False}
    )
    crypten = importlib.import_module(args.crypten_pkg)
    from curl.config import cfg as ccfg

    ccfg.load_config(args.crypten_cfg_path)
    torch.manual_seed(args.seed)
    rank = crypten.comm.get().get_rank()
    out = {}
    for name in args.models:
        params = init_params(name, args.seed)
        ds = load_dataset(
            args.dataset, name, args.train_n, args.test_n, args.seed
        )
        tm = torch_model(name, params)
        res = {
            **_setup(args, name),
            "init_sha": params_sha(
                {k: v.detach().numpy() for k, v in tm.state_dict().items()}
            ),
        }
        dummy = torch.from_numpy(ds["train"][0][: args.batch_size])
        loss_fn = crypten.nn.CrossEntropyLoss()

        def make_model(name=name, params=params, dummy=dummy):
            m = crypten.nn.from_pytorch(torch_model(name, params), dummy)
            m.encrypt()
            m.train()
            return m

        def step(m, xe, ye, loss_fn=loss_fn):
            m.zero_grad()
            loss = loss_fn(m(xe), ye)
            loss.backward()
            m.update_parameters(args.lr)
            return loss

        if args.iters:
            tmod = make_model()
            xt = crypten.cryptensor(dummy, src=1)
            yt = crypten.cryptensor(
                torch.from_numpy(ds["train"][1][: args.batch_size]), src=1
            )
            step(tmod, xt, yt)
            times = []
            for _ in range(args.iters):
                if hasattr(crypten.comm.get(), "barrier"):
                    crypten.comm.get().barrier()
                t0 = time.perf_counter()
                step(tmod, xt, yt)
                times.append(time.perf_counter() - t0)
            res.update(time_s=float(np.median(times)), iters=args.iters)
            del tmod

        if args.epochs:
            model = make_model()
            box = {"acc": None}

            def train_step(xb, yb, model=model, box=box):
                loss = step(
                    model,
                    crypten.cryptensor(torch.from_numpy(xb), src=1),
                    crypten.cryptensor(torch.from_numpy(yb), src=1),
                )
                with crypten.no_grad():
                    d = loss.detach() if hasattr(loss, "detach") else loss
                    box["acc"] = d if box["acc"] is None else box["acc"] + d

            def loss_reset(box=box):
                box["acc"] = None

            def loss_read(box=box):
                return float(box["acc"].get_plain_text().reshape(-1)[0])

            def eval_fn(ds=ds, model=model):
                x_te, _, lab_te = ds["test"]
                model.eval()
                correct = 0
                with crypten.no_grad():
                    for a, b in _chunks(len(x_te), args.eval_chunk):
                        xe = crypten.cryptensor(
                            torch.from_numpy(x_te[a:b]), src=1
                        )
                        logits = model(xe).get_plain_text().numpy()
                        correct += int((logits.argmax(-1) == lab_te[a:b]).sum())
                model.train()
                return correct / len(x_te)

            res.update(
                _train_loop(
                    ds,
                    args,
                    step_fn=train_step,
                    eval_fn=eval_fn,
                    loss_reset=loss_reset,
                    loss_read=loss_read,
                    log=lambda s, n=name: (
                        print(f"[crypten] {n}: {s}", flush=True)
                        if rank == 0
                        else None
                    ),
                )
            )
        res["_env"] = _code_host_env(
            {
                "system": "crypten",
                "crypten_root": args.crypten_root,
                "crypten_git": _crypten_git(args.crypten_root),
                "crypten_cfg_file": os.path.basename(args.crypten_cfg_path),
                "crypten_cfg": args.crypten_cfg,
                "cfg_hash": provenance.cfg_hash(args.crypten_cfg),
                "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            }
        )
        out[name] = res
        if rank == 0:
            print(
                f"[crypten] {name}: "
                + json.dumps(
                    {k: v for k, v in res.items() if k not in ("_env", "curve")}
                ),
                flush=True,
            )
    return out


def _crypten_spawn_entry(rank, world_size, rendezvous_file, args, out_path):
    """Spawned worker entry point for 2-party CrypTen/Curl training."""
    os.environ.update(
        {
            "WORLD_SIZE": str(world_size),
            "EVALUATOR_SIZE": "0",
            "RANK": str(rank),
            "RENDEZVOUS": f"file://{rendezvous_file}",
            "DISTRIBUTED_BACKEND": "gloo",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    sys.dont_write_bytecode = True
    root = args.crypten_root
    if root and root not in sys.path:
        sys.path.insert(0, root)

    import importlib

    from benchmark_prix_vs_crypten import _apply_baseline_runtime_shims
    import torch

    _apply_baseline_runtime_shims(_shim_backend(args))
    sym_mod = sys.modules.get("torch.onnx.symbolic_registry")
    if sym_mod is not None and not hasattr(sym_mod, "_registry"):
        sym_mod._registry = {}
    crypten = importlib.import_module(args.crypten_pkg)
    importlib.import_module(f"{args.crypten_pkg}.config").cfg.load_config(
        args.crypten_cfg_path
    )
    cfg_file = args.crypten_cfg_path
    _orig_init = crypten.init
    _orig_init(
        config_file=cfg_file,
        party_name=str(rank),
        device=torch.device("cpu"),
    )
    crypten.init = lambda config_file=None, party_name=None, device=None: (
        _orig_init(
            config_file=cfg_file if config_file is None else config_file,
            party_name=party_name,
            device=torch.device("cpu") if device is None else device,
        )
    )
    crypten.uninit = lambda: None
    try:
        out = _crypten_party(args)
    finally:
        # curl's DistributedCommunicator.shutdown() references `eval_group`
        # instead of `eval_groups`; tear down torch.distributed directly.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if rank == 0 and out_path is not None:
        with open(out_path, "w") as f:
            json.dump(provenance._plain(out), f)


def run_crypten(args):
    """Run CrypTen side; return {model: result} or {'_unavailable': msg}."""
    root = args.crypten_root
    if not root or not os.path.isdir(os.path.join(root, args.crypten_pkg)):
        return {
            "_unavailable": (
                f"crypten unavailable: no checkout (--crypten-root={root!r})"
            )
        }
    try:
        import multiprocessing as mp
        import shutil

        from benchmark_prix_vs_crypten import _merged_config
        import yaml
    except Exception as e:  # noqa: BLE001
        return {"_unavailable": f"crypten unavailable: {type(e).__name__}: {e}"}

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tmp = tempfile.mkdtemp(prefix="prix_train_crypten_")
    try:
        # Same parity rule as the CrypTen comparison: CrypTen default.yaml <-
        # approximations.yaml, then PriX's value for every setting both define.
        args.crypten_cfg_path = _merged_config(
            root, "approximations.yaml", tmp, "crypten", fallback_root=REPO
        )
        with open(args.crypten_cfg_path) as f:
            args.crypten_cfg = yaml.safe_load(f)
        out_path = os.path.join(tmp, "crypten_out.json")
        rendezvous_file = os.path.join(tmp, "rendezvous")
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(
                target=_crypten_spawn_entry,
                args=(
                    rank,
                    2,
                    rendezvous_file,
                    args,
                    out_path if rank == 0 else None,
                ),
            )
            for rank in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        if any(p.exitcode != 0 for p in procs) or not os.path.exists(out_path):
            return {
                "_unavailable": (
                    "crypten failed: a party exited with an error (see log)"
                )
            }
        with open(out_path) as f:
            return json.load(f)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def _default_out(dataset):
    name = (
        "training_cpu.json"
        if dataset == "synthetic"
        else f"training_{dataset}_cpu.json"
    )
    return os.path.join(BENCH_DIR, "results", name)


def parse_args(argv=None):
    """Parse command-line arguments for the training benchmark."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", default="synthetic", choices=DATASETS)
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument(
        "--systems",
        default=",".join(SYSTEMS),
        help="comma list of prix,plaintext,crypten",
    )
    p.add_argument(
        "--batch-size", "--batch", dest="batch_size", type=int, default=64
    )
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument(
        "--epochs", type=int, default=1, help="training epochs (0: timing only)"
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="also evaluate every S steps (0: once per epoch)",
    )
    p.add_argument(
        "--eval-chunk",
        type=int,
        default=1000,
        help="test examples per reconstructed logits chunk",
    )
    p.add_argument(
        "--train-n",
        type=int,
        default=None,
        help="training subset size (default: all; synthetic 4096)",
    )
    p.add_argument(
        "--test-n",
        type=int,
        default=None,
        help="test subset size (default: all; synthetic 1024)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="init parameters, batch order and subsets",
    )
    p.add_argument(
        "--iters",
        type=int,
        default=5,
        help="timed steps on a fixed batch (0: no timing)",
    )
    p.add_argument(
        "--mode",
        default="crypten",
        help="PriX variant key (benchmark_fss_modes; default: crypten)",
    )
    p.add_argument(
        "--fss-prg",
        default="auto",
        choices=["chacha", "aes128", "auto"],
    )
    p.add_argument("--fss-prg-rounds", type=int, default=None)
    p.add_argument(
        "--prng",
        default="auto",
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument(
        "--transformer",
        dest="transformer",
        action="store_true",
        default=None,
        help=(
            "also time a tiny Transformer block step (PriX; default on for "
            "synthetic)"
        ),
    )
    p.add_argument("--no-transformer", dest="transformer", action="store_false")
    p.add_argument(
        "--crypten-root",
        default=default_crypten_root(),
        help="jimouris/curl checkout",
    )
    p.add_argument("--crypten-pkg", default="curl")
    p.add_argument("--max-load", type=float, default=4.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    args.models = [m for m in args.models.split(",") if m]
    args.systems = [s for s in args.systems.split(",") if s]
    bad = [s for s in args.systems if s not in SYSTEMS] + [
        m for m in args.models if m not in MODELS
    ]
    if bad:
        p.error(f"unknown systems/models: {bad}")
    if args.transformer is None:
        args.transformer = (
            args.dataset == "synthetic"
            and "prix" in args.systems
            and bool(args.iters)
        )
    args.out = args.out or _default_out(args.dataset)
    return args


def main(argv=None):
    """Run the private training benchmark CLI."""
    args = parse_args(argv)
    load = provenance.check_load(
        args.max_load, args.ignore_load, what="training benchmark"
    )
    if args.dataset == "mnist":
        download_mnist()  # once, in the parent, before any party starts
    t_all = time.perf_counter()
    results = {
        "_meta": {
            "dataset": args.dataset,
            "systems": args.systems,
            "args": dict(vars(args)),
            "loadavg_start": load,
        }
    }
    wall = {}
    # Order: PriX (own processes), CrypTen (forked), and plaintext last so JAX
    # is not initialized in this process before CrypTen parties fork.
    if "prix" in args.systems:
        from benchmark_fss_modes import variant_spec

        import prix

        t0 = time.perf_counter()
        with prix.cfg.temp_override({}):
            prix.cfg.load_config(variant_spec(args.mode)[0])
            provenance.use_simulated_dealer()
            results["prix"] = prix.run(
                functools.partial(_prix_party, args), world_size=2
            )
        wall["prix"] = time.perf_counter() - t0
    if "crypten" in args.systems:
        t0 = time.perf_counter()
        results["crypten"] = run_crypten(args)
        wall["crypten"] = time.perf_counter() - t0
        if "_unavailable" in results["crypten"]:
            print(f"[crypten] {results['crypten']['_unavailable']}", flush=True)
    if "plaintext" in args.systems:
        t0 = time.perf_counter()
        results["plaintext"] = run_plaintext(args)
        wall["plaintext"] = time.perf_counter() - t0
    results["_meta"]["wall_s"] = {**wall, "total": time.perf_counter() - t_all}
    # labels last: building a model initializes JAX in this process
    results["_meta"]["models"] = {
        m: model_label(m, args.dataset) for m in args.models
    }
    results[
        "_env"
    ] = {  # file-level summary (per-system provenance is in each result's _env)
        "git_commit": (provenance.git_info().get("commit") or "")[:12],
        "host": platform.node(),
        "args": results["_meta"]["args"],
        "python": platform.python_version(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(provenance._plain(results), f, indent=2)
    wall_total = results["_meta"]["wall_s"]["total"]
    print(f"Saved results to {args.out} (wall {wall_total:.1f} s)")


if __name__ == "__main__":
    main()

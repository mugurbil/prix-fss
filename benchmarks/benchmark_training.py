#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Private training benchmark: PriX vs CrypTen time per SGD iteration (2 parties, one host).

Models follow CrypTen's tutorials: logistic regression and a 2-hidden-layer MLP on MNIST-shaped
inputs (784 features, 10 classes), and LeNet (conv-pool-conv-pool-fc) on 1x28x28 images. Inputs
are synthetic but MNIST-shaped (timing does not depend on the values); accuracy is reported on a
synthetic linearly separable 10-class task trained for --acc-steps steps, next to the same model
trained in plaintext JAX.

For PriX we report the full iteration (`time_s`, randomness generated inline by the simulated
dealer, the setting CrypTen also runs in) and, with prix.preprocessing, the online part only
(`online_time_s`). A tiny Transformer block fine-tuning step is timed for PriX only.

Usage:
  python benchmarks/benchmark_training.py                                  # PriX only
  python benchmarks/benchmark_training.py --crypten-root /path/to/curl     # + CrypTen (jimouris/curl)
"""

import argparse
import datetime
import functools
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELS = ("logreg", "mlp", "lenet")


def _data(model, batch, seed=0):
    rng = np.random.default_rng(seed)
    shape = (batch, 1, 28, 28) if model == "lenet" else (batch, 784)
    x = rng.normal(size=shape).astype(np.float32) * 0.5
    y = np.eye(10, dtype=np.float32)[rng.integers(0, 10, size=batch)]
    return x, y


def _separable(model, n, seed=1):
    rng = np.random.default_rng(seed)
    shape = (n, 1, 28, 28) if model == "lenet" else (n, 784)
    x = rng.normal(size=shape).astype(np.float32) * 0.5
    w = np.random.default_rng(7).normal(size=(int(np.prod(shape[1:])), 10)).astype(np.float32)
    labels = np.argmax(x.reshape(n, -1) @ w, axis=1)
    return x, np.eye(10, dtype=np.float32)[labels], labels


# ------------------------------------------------------------------------------------------
# PriX
# ------------------------------------------------------------------------------------------


def _prix_model(name):
    import prix.nn as nn

    if name == "logreg":
        return nn.Sequential(nn.Linear(784, 10))
    if name == "mlp":
        return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
    return nn.Sequential(nn.Conv2d(1, 6, 5), nn.ReLU(), nn.AvgPool2d(2), nn.Conv2d(6, 16, 5), nn.ReLU(),
                         nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16 * 4 * 4, 10))


def _prix_party(args):
    import jax

    import prix
    import prix.nn as nn
    import prix.preprocessing as pp

    out = {}
    for name in args.models:
        prix.nn.module._PARAM_KEY = None
        model = _prix_model(name).encrypt(src=0)
        model.train()
        x_np, y_np = _data(name, args.batch)
        x, y = prix.array(x_np, src=1), prix.array(y_np, src=1)
        loss_fn = nn.CrossEntropyLoss()

        def step():
            model.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            model.update_parameters(args.lr)
            return loss

        jax.block_until_ready(step().share)  # warm-up / compile
        with pp.replay(pp.record(step)):  # ... and the replay path
            jax.block_until_ready(step().share)
        times, online = [], []
        for _ in range(args.iters):
            prix.comm.get().barrier()
            t0 = time.perf_counter()
            jax.block_until_ready(step().share)
            times.append(time.perf_counter() - t0)
        for _ in range(args.iters):
            pre = pp.record(step)
            prix.comm.get().barrier()
            t0 = time.perf_counter()
            with pp.replay(pre):
                jax.block_until_ready(step().share)
            online.append(time.perf_counter() - t0)
        res = {"time_s": float(np.median(times)), "online_time_s": float(np.median(online))}

        if args.acc_steps:
            prix.nn.module._PARAM_KEY = None
            model = _prix_model(name).encrypt(src=0)
            model.train()
            xa, ya, labels = _separable(name, args.batch)
            xe, ye = prix.array(xa, src=1), prix.array(ya, src=1)
            for _ in range(args.acc_steps):
                model.zero_grad()
                loss_fn(model(xe), ye).backward()
                model.update_parameters(args.lr)
            model.eval()
            with prix.no_grad():
                pred = np.asarray(model(xe).reconstruct()).argmax(-1)
            res["train_acc"] = float((pred == labels).mean())
            res["plain_train_acc"] = _plain_acc(name, xa, ya, labels, args)
        out[name] = res
        prix.print(f"[prix] {name}: {res}")

    if args.transformer:
        out["tiny_bert_block"] = _prix_transformer(args)
    return out


def _plain_acc(name, xa, ya, labels, args):
    import jax
    import jax.numpy as jnp

    import prix

    prix.nn.module._PARAM_KEY = None
    model = _prix_model(name)  # plaintext (JAX) module, same init as the private run
    slots = [(m, k) for _, m in model.named_modules() for k in list(m._parameters)]
    params = [jnp.asarray(m._parameters[k]) for m, k in slots]

    def loss(ps):
        for (m, k), v in zip(slots, ps):
            m._parameters[k] = v
        z = _plain_forward(model, jnp.asarray(xa))
        return -jnp.sum(jax.nn.log_softmax(z, -1) * ya) / xa.shape[0]

    for _ in range(args.acc_steps):
        g = jax.grad(loss)(params)
        params = [p - args.lr * gi for p, gi in zip(params, g)]
    for (m, k), v in zip(slots, params):
        m._parameters[k] = v
    return float((np.asarray(_plain_forward(model, jnp.asarray(xa))).argmax(-1) == labels).mean())


def _plain_forward(model, x):
    import jax
    import jax.numpy as jnp

    import prix.nn as nn

    for m in model._modules.values():
        if isinstance(m, nn.Conv2d):
            x = jax.lax.conv_general_dilated(x, m.weight, (1, 1), "VALID",
                                             dimension_numbers=("NCHW", "OIHW", "NCHW")) + m.bias[None, :, None, None]
        elif isinstance(m, nn.AvgPool2d):
            x = jax.lax.reduce_window(x, 0.0, jax.lax.add, (1, 1, 2, 2), (1, 1, 2, 2), "VALID") / 4.0
        else:
            x = m(x)
    return x


def _prix_transformer(args):
    import jax
    import numpy as np

    import prix
    import prix.nn as nn

    class Block(nn.Module):
        def __init__(self, d=128, h=2, ffn=512):
            super().__init__()
            self.attn, self.ln1, self.ln2 = nn.MultiheadAttention(d, h), nn.LayerNorm(d), nn.LayerNorm(d)
            self.fc1, self.act, self.fc2 = nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d)

        def forward(self, x):
            x = self.ln1(x + self.attn(x, x, x))
            return self.ln2(x + self.fc2(self.act(self.fc1(x))))

    block = Block().encrypt(src=0)
    block.train()
    head = nn.Linear(128, 2).encrypt(src=0)
    head.train()
    x = prix.array(np.random.default_rng(0).normal(size=(1, 32, 128)).astype(np.float32), src=1)
    y = prix.array(np.eye(2, dtype=np.float32)[[1]], src=1)
    opt = prix.optim.SGD(list(block.parameters()) + list(head.parameters()), lr=0.01, momentum=0.9)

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


# ------------------------------------------------------------------------------------------
# CrypTen (jimouris/curl checkout, package `curl`)
# ------------------------------------------------------------------------------------------


def _crypten_party(args):
    import importlib

    import torch

    _orig_export = torch.onnx.export
    torch.onnx.export = lambda *a, **kw: _orig_export(*a, **{**kw, "dynamo": False})
    crypten = importlib.import_module(args.crypten_pkg)
    torch.manual_seed(0)
    out = {}
    for name in args.models:
        if name == "logreg":
            tm = torch.nn.Sequential(torch.nn.Linear(784, 10))
        elif name == "mlp":
            tm = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                     torch.nn.ReLU(), torch.nn.Linear(128, 10))
        else:
            tm = torch.nn.Sequential(torch.nn.Conv2d(1, 6, 5), torch.nn.ReLU(), torch.nn.AvgPool2d(2),
                                     torch.nn.Conv2d(6, 16, 5), torch.nn.ReLU(), torch.nn.AvgPool2d(2),
                                     torch.nn.Flatten(), torch.nn.Linear(256, 10))
        x_np, y_np = _data(name, args.batch)
        model = crypten.nn.from_pytorch(tm, torch.from_numpy(x_np))
        model.encrypt()
        model.train()
        x = crypten.cryptensor(torch.from_numpy(x_np), src=1)
        y = crypten.cryptensor(torch.from_numpy(y_np), src=1)
        loss_fn = crypten.nn.CrossEntropyLoss()

        def step():
            model.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            model.update_parameters(args.lr)
            return loss

        step()
        times = []
        for _ in range(args.iters):
            crypten.comm.get().barrier() if hasattr(crypten.comm.get(), "barrier") else None
            t0 = time.perf_counter()
            step()
            times.append(time.perf_counter() - t0)
        out[name] = {"time_s": float(np.median(times))}
        print(f"[crypten] {name}: {out[name]}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--acc-steps", type=int, default=20, help="steps for the accuracy check (0 to skip)")
    p.add_argument("--mode", default="crypten", help="PriX preset (default: crypten, same protocols as CrypTen)")
    p.add_argument("--no-transformer", dest="transformer", action="store_false")
    p.add_argument("--crypten-root", default=None, help="jimouris/curl checkout (adds the CrypTen baseline)")
    p.add_argument("--crypten-pkg", default="curl")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "training_cpu.json"))
    args = p.parse_args()
    args.models = [m for m in args.models.split(",") if m]

    import prix

    results = {"prix": prix.run(functools.partial(_prix_party, args), world_size=2, mode=args.mode)}
    if args.crypten_root:
        sys.path.insert(0, args.crypten_root)
        import importlib
        import torch

        crypten = importlib.import_module(args.crypten_pkg)
        cfg_file = os.path.join(args.crypten_root, "configs", "approximations.yaml")
        _orig_init = crypten.init
        crypten.init = lambda config_file=None, party_name=None, device=None: _orig_init(
            config_file=cfg_file if config_file is None else config_file,
            party_name=party_name,
            device=torch.device("cpu") if device is None else device,
        )
        crypten.uninit = lambda: None
        results["crypten"] = crypten.mpc.run_multiprocess(world_size=2)(functools.partial(_crypten_party, args))()
        if isinstance(results["crypten"], list):
            results["crypten"] = results["crypten"][0]
    import subprocess
    git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    results["_env"] = {
        "git_commit": git_commit,
        "host": platform.node(),
        "loadavg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "args": {k: v for k, v in vars(args).items()},
        "python": platform.python_version(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Private Transformer fine-tuning benchmark: LoRA vs. Full & MPC presets.

Complements `benchmark_training.py` (MNIST LogReg/MLP/LeNet vs. CrypTen) with
Transformer sequence-classification fine-tuning across three axes:

  1. Adaptation regime (`--regimes lora,full`):
     - `lora`: frozen public base weights `W_0` (0 Beaver triples on base
       projections) + secret-shared `(lora_A, lora_B)` adapters (`inject_lora`)
       and secret-shared classification head.
     - `full`: all Transformer block weights, norms, and head secret-shared.
  2. Protocol presets (`--modes spline,sigma,step,curl,poly,crypten`):
     Forward + reverse-mode backward (`loss.backward()`) + `SGD(momentum=0.9)`
     under each preset's nonlinearity approximations, matched against float32
     plaintext JAX from identical initial weights (`init_sha`) and batch
     permutations (`order_sha`).
  3. Pipelined training throughput (`--microbatches 1,2,4`):
     Measures sustained training `tokens/min` and `examples/min` using
     `MicroBatchPipeline` across forward and activation-gradient backward GEMMs.

Usage:
  # Smoke (< 1 min):
  python benchmarks/benchmark_finetuning.py --models tiny_bert \
      --modes spline,crypten --regimes lora,full --train-n 128 --test-n 64 \
      --batch-size 16 --microbatches 1,2 --epochs 1 --iters 2 \
      --ignore-load --out /tmp/finetune_smoke.json

  # Full study:
  python benchmarks/benchmark_finetuning.py --models tiny_bert,bert_small \
      --modes spline,sigma,step,curl,poly,crypten --regimes lora,full --epochs 2
"""

import argparse
import datetime
import functools
import gc
import json
import math
import os
import platform
import sys
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH_DIR)
for _p in (REPO, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_fss_modes import TransformerBlock  # noqa: E402
from benchmark_fss_modes import all_variant_keys  # noqa: E402
from benchmark_fss_modes import apply_variant  # noqa: E402
from benchmark_fss_modes import variant_spec  # noqa: E402
from benchmark_training import batch_order  # noqa: E402
from benchmark_training import eval_points  # noqa: E402
from benchmark_training import order_sha  # noqa: E402
from benchmark_training import params_sha  # noqa: E402
import provenance  # noqa: E402

FINETUNE_MODELS = {
    "tiny_bert": {
        "n_layers": 2,
        "dim": 128,
        "heads": 4,
        "ffn": 512,
        "seq_len": 32,
        "num_classes": 4,
    },
    "bert_small": {
        "n_layers": 4,
        "dim": 256,
        "heads": 4,
        "ffn": 1024,
        "seq_len": 64,
        "num_classes": 4,
    },
}
REGIMES = ("lora", "full")
NET_SPECS = {
    "local": "local",
    "lan": "lan",
    "lan1g": (0.5, 1000.0),
    "wan": "wan",
}


def model_label(name: str) -> str:
    """Return human-readable architecture label for `name`."""
    sp = FINETUNE_MODELS[name]
    return (
        f"{sp['n_layers']}L, d={sp['dim']}, H={sp['heads']}, L={sp['seq_len']}"
    )


def _regime_lr(args, regime: str) -> float:
    """Return SGD learning rate for `regime` (`full` uses smaller step)."""
    if regime == "full":
        lr_full = getattr(args, "lr_full", None)
        return float(0.32 * args.lr if lr_full is None else lr_full)
    return float(args.lr)


def build_sequence_dataset(
    model_name: str, train_n: int, test_n: int, seed: int = 0
) -> dict:
    """Build a deterministic multi-token sequence classification dataset.

    Mixes orthonormal class prototypes with in-subspace overlap, sparse
    non-adjacent token pairs, and heterogeneous sequence amplitudes so
    LayerNorm, self-attention, and GeLU materially affect convergence.
    """
    sp = FINETUNE_MODELS[model_name]
    seq_len, dim, k_cls = sp["seq_len"], sp["dim"], sp["num_classes"]
    rng = np.random.default_rng([int(seed), 0x5E0DA7A, dim, seq_len])

    q, _ = np.linalg.qr(rng.normal(size=(dim, 3 * k_cls)).astype(np.float64))
    proto = q[:, :k_cls].T.astype(np.float32)
    pa = q[:, k_cls : 2 * k_cls].T.astype(np.float32)
    pb = q[:, 2 * k_cls : 3 * k_cls].T.astype(np.float32)
    pos_w = np.linspace(0.5, 1.5, seq_len, dtype=np.float32)[None, :, None]

    out = {}
    for split, n in (("train", int(train_n)), ("test", int(test_n))):
        labels = rng.integers(0, k_cls, size=(n,), dtype=np.int64)
        x = rng.normal(0.0, 0.35, size=(n, seq_len, dim)).astype(np.float32)
        jit = rng.normal(0.0, 0.62, size=(n, k_cls)).astype(np.float32) @ proto
        x += (proto[labels] * 1.50 + jit)[:, None, :] * pos_w
        p1 = rng.integers(0, seq_len // 2, size=(n,))
        p2 = rng.integers(seq_len // 2, seq_len, size=(n,))
        signs = rng.choice([-1.0, 1.0], size=(n,)).astype(np.float32)
        idx = np.arange(n)
        x[idx, p1] += 1.5 * signs[:, None] * pa[labels]
        x[idx, p2] += 1.5 * signs[:, None] * pb[labels]
        scales = (2.0 ** rng.uniform(-0.5, 1.2, size=(n, 1, 1))).astype(
            np.float32
        )
        x = (x * scales).astype(np.float32)
        y = np.eye(k_cls, dtype=np.float32)[labels]
        out[split] = (np.ascontiguousarray(x), y, labels)
    return out


def _make_classifier(model_name: str):
    """Build a PriX Transformer sequence classifier (`blocks` + `head`)."""
    import prix.nn as nn

    sp = FINETUNE_MODELS[model_name]

    class SequenceClassifier(nn.Module):
        """Pre-pooled Transformer encoder blocks with classification head."""

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    TransformerBlock(sp["dim"], sp["heads"], sp["ffn"])
                    for _ in range(sp["n_layers"])
                ]
            )
            self.head = nn.Linear(sp["dim"], sp["num_classes"])

        def forward(self, x):
            h = x
            for blk in self.blocks:
                h = blk(h)
            return self.head(h.mean(dim=1))

    return SequenceClassifier()


def init_finetune_state(
    model_name: str, lora_rank: int = 4, seed: int = 0
) -> dict:
    """Create deterministic base parameters and LoRA adapter parameters."""
    import jax

    import prix.nn as nn
    import prix.nn.base as pm

    old = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(int(seed))
    try:
        base_model = _make_classifier(model_name)
        base_params = {
            k: np.asarray(v, dtype=np.float32)
            for k, v in base_model.named_parameters()
        }
        # Inject LoRA on encoder blocks (leaving `head` full-rank) to sample A/B
        lora_model = _make_classifier(model_name)
        for full_k, val in base_params.items():
            mod_name, p_name = full_k.rsplit(".", 1)
            dict(lora_model.named_modules())[mod_name].set_parameter(
                p_name, val
            )
        nn.experimental.inject_lora(
            lora_model.blocks, rank=lora_rank, alpha=2.0 * lora_rank
        )
        lora_params = {}
        for mod_name, mod in lora_model.blocks.named_modules():
            if isinstance(mod, nn.experimental.LoRALinear):
                lora_params[f"blocks.{mod_name}.lora_A"] = np.asarray(
                    mod.lora_A, dtype=np.float32
                )
                lora_params[f"blocks.{mod_name}.lora_B"] = np.asarray(
                    mod.lora_B, dtype=np.float32
                )
    finally:
        pm._PARAM_KEY = old
    return {"base": base_params, "lora": lora_params}


def state_sha(state: dict) -> str:
    """Return 16-hex SHA-256 digest of combined base + LoRA initial weights."""
    merged = {
        **{f"base:{k}": v for k, v in state["base"].items()},
        **{f"lora:{k}": v for k, v in state["lora"].items()},
    }
    return params_sha(merged)


def build_prix_finetune_model(
    model_name: str,
    regime: str,
    state: dict,
    lora_rank: int,
):
    """Construct and secret-share a PriX classifier for `regime`."""
    import jax.numpy as jnp

    import prix.nn as nn

    model = _make_classifier(model_name)
    mods = dict(model.named_modules())
    for full_k, val in state["base"].items():
        mod_name, p_name = full_k.rsplit(".", 1)
        arr = jnp.asarray(val, dtype=jnp.float32)
        mods[mod_name].set_parameter(p_name, arr)

    if regime == "full":
        model.make_private(src=0)
        model.train()
        trainable = list(model.parameters())
        return model, trainable

    if regime == "lora":
        nn.experimental.inject_lora(
            model.blocks, rank=lora_rank, alpha=float(2 * lora_rank)
        )
        b_mods = dict(model.blocks.named_modules())
        for full_k, val in state["lora"].items():
            rel = full_k[len("blocks.") :]
            mod_name, p_name = rel.rsplit(".", 1)
            b_mods[mod_name].set_parameter(
                p_name, jnp.asarray(val, dtype=jnp.float32)
            )
        # Make LoRA adapters and head private; base weights in LoRALinear stay
        # public frozen `jnp.ndarray`s (0 Beaver triples on base projections).
        model.make_private(src=0)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        adapters = nn.experimental.lora_parameters(
            model.blocks, requires_grad=True
        )
        head_params = list(model.head.parameters())
        for p in head_params:
            p.requires_grad = True
        return model, adapters + head_params

    raise ValueError(f"unknown regime {regime!r}; choose from {REGIMES}")


def run_plaintext_finetune(args) -> dict:
    """Run matched float32 JAX fine-tuning (`lora` and `full`) as reference."""
    import jax
    import jax.numpy as jnp

    out = {}
    for m_name in args.models:
        sp = FINETUNE_MODELS[m_name]
        ds = build_sequence_dataset(
            m_name, args.train_n, args.test_n, seed=args.seed
        )
        st0 = init_finetune_state(m_name, args.lora_rank, seed=args.seed)
        sha = state_sha(st0)
        out[m_name] = {}

        for regime in args.regimes:
            base_j = {
                k: jnp.asarray(v, dtype=jnp.float32)
                for k, v in st0["base"].items()
            }
            lora_j = {
                k: jnp.asarray(v, dtype=jnp.float32)
                for k, v in st0["lora"].items()
            }
            scaling = 2.0  # alpha / rank = 2 * rank / rank

            def _lin(x, prefix, trainable, frozen, scaling=scaling):
                w = frozen.get(
                    f"{prefix}.weight", trainable.get(f"{prefix}.weight")
                )
                b = frozen.get(
                    f"{prefix}.bias", trainable.get(f"{prefix}.bias")
                )
                y = jnp.matmul(x, jnp.swapaxes(w, -1, -2))
                if b is not None:
                    y = y + b
                a_key = f"{prefix}.lora_A"
                if a_key in trainable:
                    la = trainable[a_key]
                    lb = trainable[f"{prefix}.lora_B"]
                    y = (
                        y
                        + jnp.matmul(
                            jnp.matmul(x, jnp.swapaxes(la, -1, -2)),
                            jnp.swapaxes(lb, -1, -2),
                        )
                        * scaling
                    )
                return y

            def _ln(x, prefix, params_all, eps=1e-5):
                w = params_all[f"{prefix}.weight"]
                b = params_all[f"{prefix}.bias"]
                mu = jnp.mean(x, axis=-1, keepdims=True)
                xc = x - mu
                var = jnp.mean(xc * xc, axis=-1, keepdims=True)
                return xc * jax.lax.rsqrt(var + eps) * w + b

            def _forward(trainable, frozen, x, sp=sp):
                all_p = {**frozen, **trainable}
                b_sz, t_len, d_mod = x.shape
                h_cnt = sp["heads"]
                d_h = d_mod // h_cnt
                cur = x
                for i in range(sp["n_layers"]):
                    pfx = f"blocks.{i}"
                    q = _lin(cur, f"{pfx}.attn.q_proj", trainable, frozen)
                    k = _lin(cur, f"{pfx}.attn.k_proj", trainable, frozen)
                    v = _lin(cur, f"{pfx}.attn.v_proj", trainable, frozen)
                    q = jnp.swapaxes(q.reshape(b_sz, t_len, h_cnt, d_h), 1, 2)
                    k = jnp.swapaxes(k.reshape(b_sz, t_len, h_cnt, d_h), 1, 2)
                    v = jnp.swapaxes(v.reshape(b_sz, t_len, h_cnt, d_h), 1, 2)
                    sc = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / math.sqrt(d_h)
                    att = jnp.matmul(jax.nn.softmax(sc, axis=-1), v)
                    att = jnp.swapaxes(att, 1, 2).reshape(b_sz, t_len, d_mod)
                    h_att = _lin(att, f"{pfx}.attn.out_proj", trainable, frozen)
                    cur = _ln(cur + h_att, f"{pfx}.ln1", all_p)
                    ff = jax.nn.gelu(
                        _lin(cur, f"{pfx}.fc1", trainable, frozen),
                        approximate=False,
                    )
                    ff = _lin(ff, f"{pfx}.fc2", trainable, frozen)
                    cur = _ln(cur + ff, f"{pfx}.ln2", all_p)
                pooled = jnp.mean(cur, axis=1)
                return _lin(pooled, "head", trainable, frozen)

            if regime == "full":
                trainable = dict(base_j)
                frozen = {}
            else:
                trainable = {
                    **lora_j,
                    "head.weight": base_j["head.weight"],
                    "head.bias": base_j["head.bias"],
                }
                frozen = {
                    k: v for k, v in base_j.items() if not k.startswith("head.")
                }

            lr_r = _regime_lr(args, regime)
            vel = {k: jnp.zeros_like(v) for k, v in trainable.items()}

            @jax.jit
            def _step(tr, vl, xb, yb, frozen=frozen, lr_r=lr_r):
                def _loss(p):
                    logits = _forward(p, frozen, xb)
                    return (
                        -jnp.sum(jax.nn.log_softmax(logits, -1) * yb)
                        / (xb.shape[0])
                    )

                loss, grads = jax.value_and_grad(_loss)(tr)
                new_vl = {k: args.momentum * vl[k] + grads[k] for k in tr}
                new_tr = {k: tr[k] - lr_r * new_vl[k] for k in tr}
                return new_tr, new_vl, loss

            @jax.jit
            def _pred(tr, xb, frozen=frozen):
                return _forward(tr, frozen, xb)

            def _eval(tr, ds=ds):
                x_te, _, lab_te = ds["test"]
                preds = np.asarray(_pred(tr, jnp.asarray(x_te))).argmax(-1)
                return float((preds == lab_te).mean())

            curve = []
            order = batch_order(
                len(ds["train"][0]), args.batch_size, args.epochs, args.seed
            )
            spe = len(order[0]) if order else 0
            pts = set(eval_points(spe, args.epochs, args.eval_every))
            if args.epochs:
                acc0 = _eval(trainable)
                curve.append(
                    {
                        "step": 0,
                        "epoch": 0.0,
                        "train_loss": None,
                        "test_acc": acc0,
                    }
                )
                gstep, since, loss_acc = 0, 0, 0.0
                for ep_batches in order:
                    for b_idx in ep_batches:
                        xb = jnp.asarray(ds["train"][0][b_idx])
                        yb = jnp.asarray(ds["train"][1][b_idx])
                        trainable, vel, l_val = _step(trainable, vel, xb, yb)
                        loss_acc += float(l_val)
                        gstep += 1
                        since += 1
                        if gstep in pts:
                            acc = _eval(trainable)
                            curve.append(
                                {
                                    "step": gstep,
                                    "epoch": gstep / max(1, spe),
                                    "train_loss": loss_acc / max(1, since),
                                    "test_acc": acc,
                                }
                            )
                            loss_acc, since = 0.0, 0

            n_train_params = int(
                sum(int(np.prod(v.shape)) for v in trainable.values())
            )
            out[m_name][regime] = {
                "label": model_label(m_name),
                "regime": regime,
                "trainable_params": n_train_params,
                "init_sha": sha,
                "order_sha": order_sha(order) if order else None,
                "test_acc": curve[-1]["test_acc"] if curve else None,
                "curve": curve,
                "_env": {
                    "git": provenance.git_info(),
                    **provenance.host_info(),
                    "system": "plaintext",
                },
            }
            print(
                f"[plaintext] {m_name}/{regime}: "
                f"params={n_train_params:,} "
                f"test_acc={out[m_name][regime]['test_acc']}",
                flush=True,
            )
    return out


def _prix_finetune_party(mode_key: str, args, phase: str = "both") -> dict:
    """Module-level party worker running PriX fine-tuning for `mode_key`."""
    import jax

    import prix
    import prix.dealer as dealer
    from prix.distributed.pipeline import MicroBatchPipeline
    import prix.nn as nn

    title = apply_variant(
        mode_key,
        fss_prg=args.fss_prg,
        fss_prg_rounds=args.fss_prg_rounds,
        prng=args.prng,
    )
    env_rec = provenance.variant_env(
        extra={"system": "prix", "variant": mode_key}
    )
    c = prix.comm.get()
    c.set_verbosity(True)

    models_out = {}
    for m_name in args.models:
        sp = FINETUNE_MODELS[m_name]
        seq_len = sp["seq_len"]
        ds = build_sequence_dataset(
            m_name, args.train_n, args.test_n, seed=args.seed
        )
        st0 = init_finetune_state(m_name, args.lora_rank, seed=args.seed)
        sha = state_sha(st0)
        models_out[m_name] = {}

        for regime in args.regimes:
            res = {
                "label": model_label(m_name),
                "regime": regime,
                "variant": mode_key,
                "variant_title": title,
                "net": args.net,
                "batch_size": args.batch_size,
                "seq_len": seq_len,
                "lr": args.lr,
                "momentum": args.momentum,
                "lora_rank": args.lora_rank if regime == "lora" else None,
                "init_sha": sha,
            }

            # 1. Step timing & pipelined training throughput across M
            if args.iters and phase in ("both", "timing"):
                xb = ds["train"][0][: args.batch_size]
                yb = ds["train"][1][: args.batch_size]
                pipe_grid = {}
                valid_ms = [
                    m for m in args.microbatches if 1 <= m <= args.batch_size
                ] or [1]

                for m_mb in valid_ms:
                    t_mod, t_params = build_prix_finetune_model(
                        m_name, regime, st0, args.lora_rank
                    )
                    res["trainable_params"] = int(
                        sum(p.nelement() for p in t_params)
                    )
                    lr_r = _regime_lr(args, regime)
                    t_opt = prix.optim.SGD(
                        t_params, lr=lr_r, momentum=args.momentum
                    )
                    loss_fn = nn.CrossEntropyLoss()
                    xt = prix.array(xb, src=1)
                    yt = prix.array(yb, src=1)
                    pipe = MicroBatchPipeline(num_microbatches=m_mb, dim=0)

                    def _tstep(
                        t_mod=t_mod,
                        t_opt=t_opt,
                        loss_fn=loss_fn,
                        xt=xt,
                        yt=yt,
                        pipe=pipe,
                    ):
                        with pipe:
                            t_opt.zero_grad()
                            loss = loss_fn(t_mod(xt), yt)
                            loss.backward()
                            t_opt.step()
                            return loss

                    # Warm up (including momentum buffer setup on step 1)
                    jax.block_until_ready(_tstep().share)
                    jax.block_until_ready(_tstep().share)

                    times, rounds_l, bytes_l, keys_l = [], [], [], []
                    for _ in range(args.iters):
                        dealer.reset_preproc_stats()
                        c.barrier()
                        c.reset_communication_stats()
                        t0 = time.perf_counter()
                        loss_out = _tstep()
                        jax.block_until_ready(loss_out.share)
                        times.append(time.perf_counter() - t0)
                        rounds_l.append(int(c.comm_rounds))
                        bytes_l.append(int(c.comm_bytes))
                        keys_l.append(
                            int(dealer.get_preproc_stats().get("bytes_l128", 0))
                        )

                    online_times = []
                    if args.record_online and m_mb == valid_ms[0]:
                        pre = dealer.record(_tstep)
                        with dealer.replay(pre):
                            jax.block_until_ready(_tstep().share)
                        del pre
                        gc.collect()
                        for _ in range(max(1, args.iters // 2)):
                            pre = dealer.record(_tstep)
                            c.barrier()
                            t0 = time.perf_counter()
                            with dealer.replay(pre):
                                jax.block_until_ready(_tstep().share)
                            online_times.append(time.perf_counter() - t0)
                            del pre
                            gc.collect()

                    med_t = float(np.median(times))
                    tokens = int(args.batch_size * seq_len)
                    tpm = 60.0 * tokens / max(med_t, 1e-12)
                    epm = 60.0 * args.batch_size / max(med_t, 1e-12)
                    pipe_grid[f"M={m_mb}"] = {
                        "microbatches": int(m_mb),
                        "time_s": med_t,
                        "online_time_s": (
                            float(np.median(online_times))
                            if online_times
                            else None
                        ),
                        "tokens_per_min": float(tpm),
                        "examples_per_min": float(epm),
                        "rounds": int(np.median(rounds_l)),
                        "online_bytes_1p": float(np.median(bytes_l)),
                        "key_bytes_1p_l128": float(np.median(keys_l)),
                    }
                    del t_mod, t_opt, xt, yt, loss_out, _tstep
                    gc.collect()
                    jax.clear_caches()

                m1_cell = pipe_grid.get("M=1") or next(iter(pipe_grid.values()))
                best_cell = max(
                    pipe_grid.values(), key=lambda u: u["tokens_per_min"]
                )
                for cell in pipe_grid.values():
                    cell["pipeline_speedup"] = float(
                        cell["tokens_per_min"]
                        / max(m1_cell["tokens_per_min"], 1e-12)
                    )
                res.update(
                    time_s=m1_cell["time_s"],
                    online_time_s=m1_cell["online_time_s"],
                    tokens_per_min_m1=m1_cell["tokens_per_min"],
                    peak_tokens_per_min=best_cell["tokens_per_min"],
                    peak_microbatches=best_cell["microbatches"],
                    pipeline_speedup=best_cell["pipeline_speedup"],
                    examples_per_min=best_cell["examples_per_min"],
                    rounds=m1_cell["rounds"],
                    online_bytes_1p=m1_cell["online_bytes_1p"],
                    key_bytes_1p_l128=m1_cell["key_bytes_1p_l128"],
                    pipeline_grid=pipe_grid,
                )

            # 2. Multi-epoch convergence run from exact `init_finetune_state`
            if args.epochs and phase in ("both", "train"):
                model, trainable = build_prix_finetune_model(
                    m_name, regime, st0, args.lora_rank
                )
                res.setdefault(
                    "trainable_params",
                    int(sum(p.nelement() for p in trainable)),
                )
                opt = prix.optim.SGD(
                    trainable,
                    lr=_regime_lr(args, regime),
                    momentum=args.momentum,
                )
                loss_fn = nn.CrossEntropyLoss()
                train_m = (
                    max(
                        m
                        for m in args.microbatches
                        if 1 <= m <= args.batch_size
                    )
                    if any(1 <= m <= args.batch_size for m in args.microbatches)
                    else 1
                )
                train_pipe = MicroBatchPipeline(num_microbatches=train_m, dim=0)

                def _eval_priv(
                    model=model, trainable=trainable, ds=ds, regime=regime
                ):
                    x_te, _, lab_te = ds["test"]
                    model.eval()
                    try:
                        correct = 0
                        with prix.no_grad():
                            for i in range(0, len(x_te), args.batch_size):
                                sl = x_te[i : i + args.batch_size]
                                logits = np.asarray(
                                    model(prix.array(sl, src=1)).reconstruct()
                                )
                                correct += int(
                                    (
                                        logits.argmax(-1)
                                        == lab_te[i : i + args.batch_size]
                                    ).sum()
                                )
                    finally:
                        if regime == "full":
                            model.train()
                        for p in trainable:
                            p.requires_grad = True
                    return correct / len(x_te)

                order = batch_order(
                    len(ds["train"][0]), args.batch_size, args.epochs, args.seed
                )
                spe = len(order[0]) if order else 0
                pts = set(eval_points(spe, args.epochs, args.eval_every))
                curve = []
                acc0 = _eval_priv()
                curve.append(
                    {
                        "step": 0,
                        "epoch": 0.0,
                        "train_loss": None,
                        "test_acc": acc0,
                    }
                )
                loss_acc = None
                gstep, since = 0, 0
                t_train0 = time.perf_counter()
                for ep_batches in order:
                    for b_idx in ep_batches:
                        xb = prix.array(ds["train"][0][b_idx], src=1)
                        yb = prix.array(ds["train"][1][b_idx], src=1)
                        with train_pipe:
                            opt.zero_grad()
                            loss = loss_fn(model(xb), yb)
                            loss.backward()
                            opt.step()
                        jax.block_until_ready(loss.share)
                        with prix.no_grad():
                            loss_acc = (
                                loss.clone()
                                if loss_acc is None
                                else loss_acc + loss
                            )
                        gstep += 1
                        since += 1
                        if gstep in pts:
                            mean_l = (
                                float(
                                    np.asarray(loss_acc.reconstruct()).reshape(
                                        -1
                                    )[0]
                                )
                                / since
                            )
                            acc = _eval_priv()
                            curve.append(
                                {
                                    "step": gstep,
                                    "epoch": gstep / max(1, spe),
                                    "train_loss": mean_l,
                                    "test_acc": acc,
                                }
                            )
                            loss_acc, since = None, 0
                res.update(
                    curve=curve,
                    test_acc=curve[-1]["test_acc"],
                    steps=gstep,
                    order_sha=order_sha(order),
                    train_wall_s=time.perf_counter() - t_train0,
                )
                del model, trainable, opt, loss_fn, _eval_priv
                gc.collect()
                jax.clear_caches()

            res["_env"] = env_rec
            models_out[m_name][regime] = res
            prix.print(
                f"[prix:{mode_key}] {m_name}/{regime}: "
                f"params={res.get('trainable_params', 0):,} "
                f"acc={res.get('test_acc')} "
                f"peak={res.get('peak_tokens_per_min', 0.0):,.1f} tok/min"
            )

    return {
        "title": title,
        "models": models_out,
        "_env": env_rec,
    }


def _default_out():
    slug = provenance.cpu_slug()
    return os.path.join(
        BENCH_DIR, "results", f"training_finetune_cpu_{slug}.json"
    )


def parse_args(argv=None):
    """Parse CLI arguments for `benchmark_finetuning.py`."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--models",
        default="tiny_bert",
        help=f"comma-separated models ({','.join(FINETUNE_MODELS)})",
    )
    p.add_argument(
        "--modes",
        default="spline,sigma,step,curl,poly,crypten",
        help="comma-separated PriX presets",
    )
    p.add_argument(
        "--regimes",
        default="lora,full",
        help="comma-separated adaptation regimes (lora,full)",
    )
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--microbatches",
        default="1,2",
        help="comma-separated MicroBatchPipeline depths M for step throughput",
    )
    p.add_argument("--lr", type=float, default=0.025)
    p.add_argument(
        "--lr-full",
        type=float,
        default=None,
        help="learning rate for full fine-tuning (default: 0.32 * --lr)",
    )
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--train-n", type=int, default=512)
    p.add_argument("--test-n", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument(
        "--record-online",
        action="store_true",
        help="also record/replay full-step bundles for online_time_s",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--net", default="local", choices=list(NET_SPECS))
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
    p.add_argument("--max-load", type=float, default=4.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument("--out", default=None)

    args = p.parse_args(argv)
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    args.regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    args.microbatches = [
        int(x) for x in args.microbatches.split(",") if x.strip()
    ]

    bad_m = [m for m in args.models if m not in FINETUNE_MODELS]
    if bad_m:
        p.error(f"unknown models: {bad_m}")
    known_modes = set(all_variant_keys())
    bad_modes = [m for m in args.modes if m not in known_modes]
    if bad_modes:
        p.error(f"unknown modes: {bad_modes}")
    bad_r = [r for r in args.regimes if r not in REGIMES]
    if bad_r:
        p.error(f"unknown regimes: {bad_r}")
    args.out = args.out or _default_out()
    return args


def main(argv=None):
    """Run the Private Transformer fine-tuning benchmark CLI."""
    import prix

    args = parse_args(argv)
    load = provenance.check_load(
        args.max_load, args.ignore_load, what="finetuning benchmark"
    )
    t_all = time.perf_counter()
    results = {
        "_meta": {
            "args": dict(vars(args)),
            "models": {m: model_label(m) for m in args.models},
            "loadavg_start": load,
        },
        "prix": {},
    }

    first_env = None
    for mode_key in args.modes:
        base_mode = variant_spec(mode_key)[0]
        if args.net != "local" and args.iters and args.epochs:
            # Measure step timing/pipelining over the emulated network link,
            # while running multi-epoch SGD accuracy checks locally (identical
            # shares and predictions, without compounding per-epoch WAN delay).
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(base_mode)
                provenance.use_simulated_dealer()
                res_time = prix.run(
                    functools.partial(
                        _prix_finetune_party, mode_key, args, "timing"
                    ),
                    world_size=2,
                    transport="tcp",
                    network=NET_SPECS[args.net],
                )
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(base_mode)
                provenance.use_simulated_dealer()
                res_train = prix.run(
                    functools.partial(
                        _prix_finetune_party, mode_key, args, "train"
                    ),
                    world_size=2,
                    transport="tcp",
                    network="local",
                )
            if res_time["_env"]["cfg_hash"] != res_train["_env"]["cfg_hash"]:
                raise RuntimeError(
                    f"[{mode_key}] cfg_hash mismatch between timing and "
                    "convergence phases"
                )
            for m_name, mod_dict in res_train.get("models", {}).items():
                dst_mod = res_time.setdefault("models", {}).setdefault(
                    m_name, {}
                )
                for reg, tr_res in mod_dict.items():
                    dst = dst_mod.setdefault(reg, {})
                    for k in (
                        "curve",
                        "test_acc",
                        "steps",
                        "order_sha",
                        "train_wall_s",
                    ):
                        if k in tr_res:
                            dst[k] = tr_res[k]
                    dst.setdefault(
                        "trainable_params", tr_res.get("trainable_params")
                    )
            res = res_time
        else:
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(base_mode)
                provenance.use_simulated_dealer()
                res = prix.run(
                    functools.partial(_prix_finetune_party, mode_key, args),
                    world_size=2,
                    transport="tcp",
                    network=NET_SPECS[args.net],
                )
        results["prix"][mode_key] = res
        if first_env is None:
            first_env = res.get("_env")

    # Run plaintext JAX last so parent process stays fork-clean beforehand.
    results["plaintext"] = run_plaintext_finetune(args)
    wall_s = time.perf_counter() - t_all
    results["_meta"]["wall_s"] = wall_s
    results["_env"] = {
        "git": provenance.git_info(),
        "git_commit": (provenance.git_info().get("commit") or "")[:12],
        "host": platform.node(),
        "cpu": provenance.cpu_model(),
        "python": platform.python_version(),
        "prg": (first_env or {}).get("prg"),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(provenance._plain(results), f, indent=2)
    print(f"Saved fine-tuning results to {args.out} (wall {wall_s:.1f} s)")


if __name__ == "__main__":
    main()

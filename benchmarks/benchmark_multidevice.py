#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-Accelerator / Multi-TPU Inference & Training Benchmark for PriX.

Evaluates orthogonal two-tier parallelism (`prix.distributed.sharding` and
`prix.nn.sharded`):
  1. Tensor-Parallel Inference (`tp_infer`): shards large Transformer models
     (e.g., `qwen3_8b`, `qwen3_14b`, `bert_large`) across `tp = 1, 2, 4, 8`
     accelerators per party via `ColumnParallelLinear`, `RowParallelLinear`,
     `ParallelMultiheadAttention`, and `ParallelFFN`, enabling private 2PC
     inference on models whose int64 shares exceed a single 16 GB TPU/GPU chip
     at `tp = 1` with zero extra inter-party MPC rounds or bytes.
  2. Data-Parallel Private Training (`dp_train`): shards mini-batches across
     `dp = 1, 2, 4, 8` accelerators per party (`batch_sharded(mesh)`) while
     replicating weights / LoRA adapters (`replicated(mesh)`), reducing
     parameter gradients locally over TPU ICI / NVLink via XLA GSPMD `psum`
     with zero extra inter-party MPC rounds or bytes.

Supports both execution topologies:
  - Multi-Instance GCP Mode (e.g., 2 Cloud TPU `v5litepod-4` or `v5litepod-8`
    slices, or 2 multi-GPU VMs):
      python benchmarks/benchmark_multidevice.py --device tpu --rank 0 \
        --peers 10.128.0.2:29500,10.128.0.3:29500 --tls-dir /certs \
        --infer-model qwen3_8b --tp-degrees 1,2,4,8 \
        --train-model bert_small --dp-degrees 1,2,4,8
  - Single-Host Multi-Device Mode (or Simulated XLA CPU Devices):
      XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu \
        python benchmarks/benchmark_multidevice.py --infer-model tiny_tp \
        --train-model tiny_bert --tp-degrees 1,2 --dp-degrees 1,2
"""

import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH_DIR)
for _p in (REPO, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_fss_modes import TransformerBlock  # noqa: E402
from benchmark_fss_modes import apply_variant  # noqa: E402
from benchmark_fss_modes import variant_spec  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402
import prix.communicator as comm  # noqa: E402
from prix.communicator import tcp_communicator  # noqa: E402
import prix.dealer as dealer  # noqa: E402
from prix.distributed.sharding import batch_sharded  # noqa: E402
from prix.distributed.sharding import init_device_mesh  # noqa: E402
from prix.distributed.sharding import replicated  # noqa: E402
from prix.distributed.sharding import shard_array  # noqa: E402
import prix.nn as nn  # noqa: E402

TP_INFER_MODELS = {
    "tiny_tp": {
        "label": "Tiny-TP",
        "kind": "encoder",
        "n_layers": 2,
        "dim": 128,
        "heads": 4,
        "kv_heads": 4,
        "head_dim": 32,
        "ffn": 512,
        "seq_len": 32,
        "swiglu": False,
        "act": "gelu",
    },
    "tiny_gqa": {
        "label": "Tiny-GQA",
        "kind": "decoder",
        "n_layers": 2,
        "dim": 128,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 32,
        "ffn": 256,
        "seq_len": 32,
        "swiglu": True,
        "act": "silu",
    },
    "bert_large": {
        "label": "BERT-large",
        "kind": "encoder",
        "n_layers": 24,
        "dim": 1024,
        "heads": 16,
        "kv_heads": 16,
        "head_dim": 64,
        "ffn": 4096,
        "seq_len": 128,
        "swiglu": False,
        "act": "gelu",
    },
    "qwen3_1.7b": {
        "label": "Qwen3-1.7B",
        "kind": "decoder",
        "n_layers": 28,
        "dim": 2048,
        "heads": 16,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 6144,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
    "llama3_8b": {
        "label": "Llama-3-8B",
        "kind": "decoder",
        "n_layers": 32,
        "dim": 4096,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 14336,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
    "qwen3_8b": {
        "label": "Qwen3-8B",
        "kind": "decoder",
        "n_layers": 36,
        "dim": 4096,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 12288,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
    "qwen3_14b": {
        "label": "Qwen3-14B",
        "kind": "decoder",
        "n_layers": 40,
        "dim": 5120,
        "heads": 40,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 17408,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
    "gemma2_27b": {
        "label": "Gemma-2-27B",
        "kind": "decoder",
        "n_layers": 46,
        "dim": 4608,
        "heads": 32,
        "kv_heads": 16,
        "head_dim": 128,
        "ffn": 36864,
        "seq_len": 128,
        "swiglu": True,
        "act": "gelu",
    },
    "qwen3_32b": {
        "label": "Qwen3-32B",
        "kind": "decoder",
        "n_layers": 64,
        "dim": 5120,
        "heads": 40,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 25600,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
    "llama3_70b": {
        "label": "Llama-3-70B",
        "kind": "decoder",
        "n_layers": 80,
        "dim": 8192,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 128,
        "ffn": 28672,
        "seq_len": 128,
        "swiglu": True,
        "act": "silu",
    },
}

DP_TRAIN_MODELS = {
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


class ParallelTransformerBlock(nn.Module):
    """Tensor/head-parallel Transformer encoder layer (Pre-LN + MHA + FFN)."""

    def __init__(self, embed_dim, num_heads, ffn_dim, mesh=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.ParallelMultiheadAttention(
            embed_dim, num_heads, bias=True, mesh=mesh
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.ParallelFFN(
            embed_dim, ffn_dim, activation="gelu", bias=True, mesh=mesh
        )
        self._mesh = mesh
        self.shard_parameters(mesh)

    def shard_parameters(self, mesh=None):
        """Shard layer parameters across the device mesh."""
        if mesh is not None:
            self._mesh = mesh
        m = self._mesh
        for ln in (self.ln1, self.ln2):
            ln.set_parameter("weight", shard_array(ln.weight, replicated(m)))
            ln.set_parameter("bias", shard_array(ln.bias, replicated(m)))
        self.attn.shard_parameters(m)
        return self

    def make_private(self, mode=True, src=0):
        """Secret-share (or open) the block and re-shard parameters."""
        if mode and not self.private:
            self.shard_parameters()
        out = super().make_private(mode=mode, src=src)
        if mode:
            self.shard_parameters()
        return out

    def forward(self, x):
        """Run the sharded Transformer encoder block forward pass."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ParallelDecoderBlock(nn.Module):
    """Tensor/head-parallel Decoder layer (RMSNorm + GQA + SwiGLU FFN)."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        ffn_dim,
        num_kv_heads=None,
        head_dim=None,
        activation="silu",
        mesh=None,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = nn.ParallelMultiheadAttention(
            embed_dim,
            num_heads,
            bias=False,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            mesh=mesh,
        )
        self.norm2 = nn.RMSNorm(embed_dim)
        self.ffn = nn.ParallelFFN(
            embed_dim,
            ffn_dim,
            activation=activation,
            bias=False,
            swiglu=True,
            mesh=mesh,
        )
        self._mesh = mesh
        self.shard_parameters(mesh)

    def shard_parameters(self, mesh=None):
        """Shard decoder block parameters across the device mesh."""
        if mesh is not None:
            self._mesh = mesh
        m = self._mesh
        for rn in (self.norm1, self.norm2):
            rn.set_parameter("weight", shard_array(rn.weight, replicated(m)))
        self.attn.shard_parameters(m)
        return self

    def make_private(self, mode=True, src=0):
        """Secret-share (or open) the block and re-shard parameters."""
        if mode and not self.private:
            self.shard_parameters()
        out = super().make_private(mode=mode, src=src)
        if mode:
            self.shard_parameters()
        return out

    def forward(self, x):
        """Run the sharded Decoder block forward pass."""
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ParallelTransformerStack(nn.Module):
    """Multi-layer tensor-parallel Transformer stack."""

    def __init__(self, spec: dict, mesh):
        super().__init__()
        n_layers = int(spec["n_layers"])
        d, h, f = int(spec["dim"]), int(spec["heads"]), int(spec["ffn"])
        kv_h = int(spec.get("kv_heads", h))
        hd = int(spec.get("head_dim", d // h))
        act = str(
            spec.get("act", "silu" if spec.get("swiglu", False) else "gelu")
        )
        if spec.get("swiglu", False):
            blocks = [
                ParallelDecoderBlock(
                    d,
                    h,
                    f,
                    num_kv_heads=kv_h,
                    head_dim=hd,
                    activation=act,
                    mesh=mesh,
                )
                for _ in range(n_layers)
            ]
        else:
            blocks = [
                ParallelTransformerBlock(d, h, f, mesh=mesh)
                for _ in range(n_layers)
            ]
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = (
            nn.RMSNorm(d) if spec.get("swiglu", False) else nn.LayerNorm(d)
        )
        self.final_norm.set_parameter(
            "weight", shard_array(self.final_norm.weight, replicated(mesh))
        )
        if "bias" in self.final_norm._parameters:
            self.final_norm.set_parameter(
                "bias", shard_array(self.final_norm.bias, replicated(mesh))
            )

    def forward(self, x):
        """Run all sharded Transformer blocks sequentially."""
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


def estimate_tp_model_params(spec: dict) -> int:
    """Return total block + norm parameter count for `spec` (with GQA)."""
    d = int(spec["dim"])
    h = int(spec["heads"])
    kv_h = int(spec.get("kv_heads", h))
    hd = int(spec.get("head_dim", d // h))
    f = int(spec["ffn"])
    n_l = int(spec["n_layers"])
    q_dim = h * hd
    kv_dim = kv_h * hd
    if spec.get("swiglu", False):
        attn = 2 * d * q_dim + 2 * d * kv_dim
        per_block = attn + 3 * d * f + 2 * d
        return n_l * per_block + d
    attn = (d * q_dim + q_dim) + 2 * (d * kv_dim + kv_dim) + (q_dim * d + d)
    per_block = attn + (d * f + f) + (f * d + d) + 4 * d
    return n_l * per_block + 2 * d


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "resource_exhausted",
            "out of memory",
            "oom",
            "cannot allocate memory",
            "failed to allocate",
        )
    )


def _block_until_ready(x):
    if isinstance(x, prix.Array):
        x.share.block_until_ready()
    elif isinstance(x, jax.Array):
        x.block_until_ready()


def _bench_module(mod_fn, x_sh, warmup=1, iters=3):
    for _ in range(warmup):
        out = mod_fn(x_sh)
        _block_until_ready(out)

    c = comm.get()
    c.set_verbosity(True)
    dealer.reset_preproc_stats()
    c.barrier()
    c.reset_communication_stats()
    latencies = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = mod_fn(x_sh)
        _block_until_ready(out)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    pre_st = dealer.get_preproc_stats()
    n_it = max(1, iters)
    return {
        "median_ms": float(np.median(latencies)),
        "mean_ms": float(np.mean(latencies)),
        "rounds": int(round(c.comm_rounds / n_it)),
        "bytes": int(round(c.comm_bytes / n_it)),
        "online_mb": float(c.comm_bytes / n_it / 1e6),
        "key_gb_l128": float(pre_st.get("bytes_l128", 0) / n_it / 1e9),
    }


def _resolve_infer_spec(args, model_name=None) -> tuple[str, dict]:
    name = model_name or args.infer_model
    if name == "custom":
        spec = {
            "label": "Custom",
            "kind": "encoder",
            "n_layers": int(args.n_layers),
            "dim": int(args.embed_dim),
            "heads": int(args.num_heads),
            "kv_heads": int(args.num_heads),
            "head_dim": int(args.embed_dim) // int(args.num_heads),
            "ffn": int(args.ffn_dim),
            "seq_len": int(args.seq_len),
            "swiglu": False,
            "act": "gelu",
        }
    else:
        spec = dict(TP_INFER_MODELS[name])
    if args.seq_len_override is not None:
        spec["seq_len"] = int(args.seq_len_override)
    if args.n_layers_override is not None:
        spec["n_layers"] = int(args.n_layers_override)
    return name, spec


def _run_tp_infer(tp_list, args, env_rec, model_name=None, spec=None):
    if model_name is None or spec is None:
        model_name, spec = _resolve_infer_spec(args)
    b_sz = int(args.batch_size)
    seq_l = int(spec["seq_len"])
    dim = int(spec["dim"])
    kv_h = int(spec.get("kv_heads", spec["heads"]))
    n_params = estimate_tp_model_params(spec)
    offload_plain = bool(getattr(prix.cfg.mpc, "offload_plain_weights", False))
    # Each parameter uses an 8-byte int64 share (+ 8-byte _plain_encoded on
    # owner HBM unless offload_plain_weights keeps _plain_encoded in host RAM).
    bytes_per_param = 8.0 if offload_plain else 16.0
    weight_gb_1p = (n_params * bytes_per_param) / 1e9
    share_only_gb = (n_params * 8.0) / 1e9

    c = comm.get()
    # Total available devices per party:
    all_local = len(jax.local_devices())
    ws = c.get_world_size()
    dedicated = os.environ.get("PRIX_DEDICATED_HOST", "").lower() in (
        "1",
        "true",
        "yes",
    )
    avail = all_local if (dedicated or ws <= 1) else max(1, all_local // ws)

    tp_runs = {}
    for tp in tp_list:
        if tp > avail:
            prix.print(
                f"  [tp_infer:{model_name}] skipping tp={tp} "
                f"(only {avail} devices/party available)"
            )
            continue
        if (
            int(spec["heads"]) % tp != 0
            or kv_h % tp != 0
            or int(spec["ffn"]) % tp != 0
        ):
            prix.print(
                f"  [tp_infer:{model_name}] skipping tp={tp} "
                f"(heads={spec['heads']}, kv_heads={kv_h}, or "
                f"ffn={spec['ffn']} not divisible)"
            )
            continue

        per_chip_gb = weight_gb_1p / tp
        pre_oom = args.max_chip_gb is not None and per_chip_gb > float(
            args.max_chip_gb
        )
        local_oom = 1 if pre_oom else 0
        model = None
        x_sh = None
        stats = None
        err_msg = None

        if not pre_oom:
            try:
                mesh = init_device_mesh(tp_degree=tp, dp_degree=1)
                rng = np.random.default_rng(123)
                x_np = (
                    rng.standard_normal((b_sz, seq_l, dim)).astype(np.float32)
                    * 0.25
                )
                model = ParallelTransformerStack(spec, mesh).make_private(src=1)
                model.eval()
                x_sh = shard_array(prix.array(x_np, src=0), replicated(mesh))
                with prix.no_grad():
                    stats = _bench_module(
                        model, x_sh, warmup=args.warmup, iters=args.iters
                    )
            except Exception as exc:  # noqa: BLE001
                if _is_oom_error(exc):
                    local_oom = 1
                    err_msg = str(exc).splitlines()[0][:200]
                else:
                    raise
        else:
            err_msg = (
                f"estimated {per_chip_gb:.2f} GB/chip exceeds "
                f"--max-chip-gb={args.max_chip_gb:.2f}"
            )

        any_oom = int(
            np.asarray(c.all_reduce(jnp.asarray(local_oom, dtype=jnp.int64)))
        )
        if any_oom > 0 or stats is None:
            rec = {
                "tp_degree": int(tp),
                "status": "oom",
                "error": err_msg or "peer rank OOM",
                "param_count": int(n_params),
                "share_gb_total": float(share_only_gb),
                "est_mem_gb_per_chip": float(per_chip_gb),
                "offload_plain_weights": offload_plain,
                "_env": env_rec,
            }
            prix.print(
                f"  [tp_infer:{model_name}] tp={tp}: OOM "
                f"({per_chip_gb:.2f} GB/chip)"
            )
        else:
            med_s = stats["median_ms"] / 1000.0
            tpm = 60.0 * (b_sz * seq_l) / max(med_s, 1e-12)
            rec = {
                "tp_degree": int(tp),
                "status": "ok",
                "param_count": int(n_params),
                "share_gb_total": float(share_only_gb),
                "est_mem_gb_per_chip": float(per_chip_gb),
                "offload_plain_weights": offload_plain,
                "median_ms": stats["median_ms"],
                "mean_ms": stats["mean_ms"],
                "time_s": float(med_s),
                "tokens_per_min": float(tpm),
                "rounds": stats["rounds"],
                "bytes": stats["bytes"],
                "online_mb": stats["online_mb"],
                "key_gb_l128": stats["key_gb_l128"],
                "_env": env_rec,
            }
            prix.print(
                f"  [tp_infer:{model_name}] tp={tp}: {med_s:.3f} s "
                f"({tpm:,.1f} tok/min), {stats['rounds']} rds, "
                f"{stats['online_mb']:.1f} MB, {per_chip_gb:.2f} GB/chip"
            )
        tp_runs[str(tp)] = rec
        del model, x_sh
        prix.dealer.reset_weight_registry(keep_next_id=True)
        gc.collect()
        jax.clear_caches()

    # Annotate speedup relative to smallest non-OOM tp degree:
    ok_tps = sorted(
        int(k) for k, v in tp_runs.items() if v.get("status") == "ok"
    )
    if ok_tps:
        base_tp = ok_tps[0]
        base_ms = tp_runs[str(base_tp)]["median_ms"]
        for k in ok_tps:
            v = tp_runs[str(k)]
            v["base_tp"] = int(base_tp)
            v["speedup_vs_base"] = float(base_ms / max(v["median_ms"], 1e-12))

    return {
        "model": model_name,
        "spec": spec,
        "batch_size": b_sz,
        "param_count": int(n_params),
        "share_gb_total": float(share_only_gb),
        "runs": tp_runs,
        "_env": env_rec,
    }


def _make_dp_classifier(spec: dict):
    class SequenceClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    TransformerBlock(spec["dim"], spec["heads"], spec["ffn"])
                    for _ in range(spec["n_layers"])
                ]
            )
            self.head = nn.Linear(spec["dim"], spec["num_classes"])

        def forward(self, x):
            h = x
            for blk in self.blocks:
                h = blk(h)
            return self.head(h.mean(dim=1))

    return SequenceClassifier()


def _run_dp_train(dp_list, regimes, args, env_rec):
    model_name = args.train_model
    spec = dict(DP_TRAIN_MODELS[model_name])
    if args.seq_len_override is not None:
        spec["seq_len"] = int(args.seq_len_override)
    seq_l = int(spec["seq_len"])
    dim = int(spec["dim"])
    k_cls = int(spec["num_classes"])
    per_dev_b = max(1, int(args.dp_per_device_batch))

    c = comm.get()
    all_local = len(jax.local_devices())
    ws = c.get_world_size()
    dedicated = os.environ.get("PRIX_DEDICATED_HOST", "").lower() in (
        "1",
        "true",
        "yes",
    )
    avail = all_local if (dedicated or ws <= 1) else max(1, all_local // ws)

    # Sample deterministic initial parameters so every dp degree starts equal
    import prix.nn.base as pm

    old_key = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(42)
    try:
        ref_mod = _make_dp_classifier(spec)
        init_params = {
            k: np.asarray(v, dtype=np.float32)
            for k, v in ref_mod.named_parameters()
        }
    finally:
        pm._PARAM_KEY = old_key

    max_dp = max([d for d in dp_list if d <= avail] or [1])
    max_global_b = max(per_dev_b * max_dp, int(args.dp_global_batch or 0))
    rng = np.random.default_rng(777)
    x_pool = (
        rng.standard_normal((max_global_b, seq_l, dim)).astype(np.float32)
        * 0.35
    )
    y_idx = rng.integers(0, k_cls, size=(max_global_b,), dtype=np.int64)
    y_pool = np.eye(k_cls, dtype=np.float32)[y_idx]

    regime_out = {}
    for regime in regimes:
        dp_runs = {}
        for dp in dp_list:
            if dp > avail:
                prix.print(
                    f"  [dp_train:{model_name}:{regime}] skipping dp={dp} "
                    f"(only {avail} devices/party available)"
                )
                continue
            g_batch = (
                int(args.dp_global_batch)
                if args.dp_global_batch
                else per_dev_b * dp
            )
            if g_batch % dp != 0:
                continue

            mesh = init_device_mesh(tp_degree=1, dp_degree=dp)
            mod = _make_dp_classifier(spec)
            for full_k, val in init_params.items():
                mod_k, p_k = full_k.rsplit(".", 1)
                dict(mod.named_modules())[mod_k].set_parameter(
                    p_k, jnp.asarray(val)
                )
            if regime == "lora":
                nn.experimental.inject_lora(mod.blocks, rank=4, alpha=8.0)
                mod.to(replicated(mesh))
                for sub in mod.blocks.modules():
                    if isinstance(sub, nn.experimental.LoRALinear):
                        sub.make_private(src=1)
                mod.head.make_private(src=1)
            else:
                mod.to(replicated(mesh))
                mod.make_private(src=1)
            mod.train()

            trainable = []
            for p in mod.parameters():
                if isinstance(p, prix.Array):
                    p.requires_grad = True
                    trainable.append(p)
            opt = prix.optim.SGD(trainable, lr=0.02, momentum=0.9)

            x_np = x_pool[:g_batch]
            y_np = y_pool[:g_batch]

            def _step(m=mod, o=opt, msh=mesh, xb=x_np, yb=y_np):
                m.zero_grad()
                x_sh = shard_array(
                    prix.array(xb, src=0), batch_sharded(msh, ndim=3)
                )
                y_sh = shard_array(
                    prix.array(yb, src=0), batch_sharded(msh, ndim=2)
                )
                logits = m(x_sh)
                diff = logits - y_sh
                loss = (diff * diff).mean()
                loss.backward()
                o.step()
                return loss

            for _ in range(args.warmup):
                l_w = _step()
                _block_until_ready(l_w)

            c.set_verbosity(True)
            dealer.reset_preproc_stats()
            c.barrier()
            c.reset_communication_stats()
            step_times = []
            last_loss = None
            for _ in range(args.iters):
                t0 = time.perf_counter()
                last_loss = _step()
                _block_until_ready(last_loss)
                step_times.append(time.perf_counter() - t0)

            pre_st = dealer.get_preproc_stats()
            n_it = max(1, args.iters)
            med_s = float(np.median(step_times))
            tokens_step = int(g_batch * seq_l)
            tpm = 60.0 * tokens_step / max(med_s, 1e-12)
            loss_val = float(np.asarray(last_loss.reconstruct()))
            rds = int(round(c.comm_rounds / n_it))
            mb = float(c.comm_bytes / n_it / 1e6)

            dp_runs[str(dp)] = {
                "dp_degree": int(dp),
                "global_batch": int(g_batch),
                "per_device_batch": int(g_batch // dp),
                "step_time_s": med_s,
                "tokens_per_min": float(tpm),
                "examples_per_min": float(60.0 * g_batch / max(med_s, 1e-12)),
                "rounds": rds,
                "online_mb": mb,
                "key_gb_l128": float(pre_st.get("bytes_l128", 0) / n_it / 1e9),
                "loss": loss_val,
                "_env": env_rec,
            }
            prix.print(
                f"  [dp_train:{model_name}:{regime}] dp={dp} (B={g_batch}): "
                f"{med_s:.3f} s/step ({tpm:,.1f} tok/min), "
                f"{rds} rds, {mb:.1f} MB, loss={loss_val:.4f}"
            )
            del mod, trainable, opt
            gc.collect()
            jax.clear_caches()

        if "1" in dp_runs:
            base_tpm = dp_runs["1"]["tokens_per_min"]
            for v in dp_runs.values():
                v["throughput_scale_vs_dp1"] = float(
                    v["tokens_per_min"] / max(base_tpm, 1e-12)
                )
        regime_out[regime] = dp_runs

    return {
        "model": model_name,
        "spec": spec,
        "regimes": regime_out,
        "_env": env_rec,
    }


def _party_body(args):
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tp_list = [int(x.strip()) for x in args.tp_degrees.split(",") if x.strip()]
    dp_list = [int(x.strip()) for x in args.dp_degrees.split(",") if x.strip()]
    regimes = [r.strip() for r in args.regime.split(",") if r.strip()]

    results = {}
    for mode_name in modes:
        title = apply_variant(
            mode_name,
            fss_prg=args.fss_prg,
            fss_prg_rounds=None,
            prng=args.prng,
        )
        prix.cfg.mpc.offload_plain_weights = bool(args.offload_plain_weights)
        env_rec = provenance.variant_env(extra={"variant": mode_name})
        out = {
            "title": title,
            "backend": jax.default_backend(),
            "local_devices": [str(d) for d in jax.local_devices()],
            "_env": env_rec,
        }
        if args.task in ("all", "tp_infer"):
            out["tp_infer"] = _run_tp_infer(tp_list, args, env_rec)
            if args.infer_models:
                ladder_names = [
                    m.strip() for m in args.infer_models.split(",") if m.strip()
                ]
                ladder_tp = (
                    int(args.ladder_tp)
                    if args.ladder_tp is not None
                    else max(tp_list)
                )
                ladder = {}
                for mname in ladder_names:
                    _, mspec = _resolve_infer_spec(args, model_name=mname)
                    ladder[mname] = _run_tp_infer(
                        [ladder_tp],
                        args,
                        env_rec,
                        model_name=mname,
                        spec=mspec,
                    )
                out["tp_ladder"] = ladder
        if args.task in ("all", "dp_train"):
            out["dp_train"] = _run_dp_train(dp_list, regimes, args, env_rec)
        results[mode_name] = out
    return results


def _tls_for(tls_dir, rank, no_tls=False):
    if no_tls:
        return False
    if not tls_dir:
        return None
    return {
        "certfile": os.path.join(tls_dir, f"party{rank}.pem"),
        "keyfile": os.path.join(tls_dir, f"party{rank}.key"),
        "cafile": os.path.join(tls_dir, "ca.pem"),
    }


def parse_args(argv=None):
    """Parse CLI flags for `benchmark_multidevice.py`."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="accelerator backend: 'cpu', 'cuda', 'rocm', or 'tpu'",
    )
    p.add_argument(
        "--task",
        default="all",
        choices=["all", "tp_infer", "dp_train"],
        help="benchmark section(s) to run (default: all)",
    )
    p.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Party rank (0 or 1) for TCP multi-instance mode",
    )
    p.add_argument(
        "--world-size",
        type=int,
        default=2,
        help="Number of MPC parties (default: 2)",
    )
    p.add_argument(
        "--peers",
        type=str,
        default=None,
        help="Comma-separated host:port list for TCP multi-instance mode",
    )
    p.add_argument(
        "--tls-dir",
        default=None,
        help="directory with ca.pem, party<rank>.pem, party<rank>.key (mTLS)",
    )
    p.add_argument(
        "--no-tls",
        action="store_true",
        help="plaintext TCP on isolated VPC for cost measurement",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="sigma,spline",
        help="Comma-separated PriX mode presets",
    )
    p.add_argument(
        "--infer-model",
        default="tiny_tp",
        choices=[*TP_INFER_MODELS, "custom"],
        help="model preset for tensor-parallel inference",
    )
    p.add_argument(
        "--infer-models",
        type=str,
        default=None,
        help="optional comma-separated model ladder run at --ladder-tp",
    )
    p.add_argument(
        "--ladder-tp",
        type=int,
        default=None,
        help="TP degree for --infer-models ladder (default: max --tp-degrees)",
    )
    p.add_argument(
        "--tp-degrees",
        type=str,
        default="1,2,4,8",
        help="Comma-separated TP degrees to benchmark",
    )
    p.add_argument(
        "--offload-plain-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep _plain_encoded in host CPU RAM (8 B/param HBM on TPU)",
    )
    p.add_argument(
        "--max-chip-gb",
        type=float,
        default=None,
        help="optional per-chip HBM cap in GB (marks larger TP=1 runs as OOM)",
    )
    p.add_argument(
        "--train-model",
        default="tiny_bert",
        choices=list(DP_TRAIN_MODELS),
        help="model preset for data-parallel private training",
    )
    p.add_argument(
        "--dp-degrees",
        type=str,
        default="1,2,4,8",
        help="Comma-separated DP degrees to benchmark",
    )
    p.add_argument(
        "--dp-per-device-batch",
        type=int,
        default=4,
        help="per-accelerator micro-batch size for weak-scaling DP training",
    )
    p.add_argument(
        "--dp-global-batch",
        type=int,
        default=None,
        help="optional fixed global batch size for strong-scaling DP training",
    )
    p.add_argument(
        "--regime",
        default="lora,full",
        help="comma-separated training regimes: lora, full",
    )
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument(
        "--seq-len-override",
        type=int,
        default=None,
        help="override preset sequence length",
    )
    p.add_argument(
        "--n-layers-override",
        type=int,
        default=None,
        help="override preset layer count (useful for smoke tests)",
    )
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=512)
    p.add_argument("--num-experts", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument(
        "--fss-prg",
        default="auto",
        choices=["chacha", "aes128", "auto"],
    )
    p.add_argument(
        "--prng",
        default="auto",
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument(
        "--output", type=str, default="benchmarks/results/multidevice.json"
    )
    return p.parse_args(argv)


def _single_host_device_spec(device: str, world_size: int):
    """Partition local multi-chip TPUs/GPUs evenly across host parties."""
    dev = str(device).strip().lower()
    if world_size < 1:
        return device
    if dev == "tpu":
        from prix.runtime import launcher

        n_chips = launcher._num_local_tpu_chips()
        per_party = n_chips // world_size
        if per_party > 1:
            return [
                "tpu:"
                + ",".join(
                    str(c) for c in range(r * per_party, (r + 1) * per_party)
                )
                for r in range(world_size)
            ]
    elif dev == "cuda":
        from prix.runtime import launcher

        gpus = launcher._visible_cuda_devices()
        per_party = len(gpus) // world_size
        if per_party > 1:
            return [
                "cuda:" + ",".join(gpus[r * per_party : (r + 1) * per_party])
                for r in range(world_size)
            ]
    elif dev == "rocm":
        from prix.runtime import launcher

        gpus = launcher._visible_rocm_devices()
        per_party = len(gpus) // world_size
        if per_party > 1:
            return [
                "rocm:" + ",".join(gpus[r * per_party : (r + 1) * per_party])
                for r in range(world_size)
            ]
    return device


def main(argv=None):
    """Run the multi-accelerator / multi-TPU benchmark CLI."""
    args = parse_args(argv)
    load = provenance.check_load(
        args.max_load, args.ignore_load, what="multidevice benchmark"
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes:
        raise ValueError("--modes must specify at least one mode")
    base_mode = variant_spec(modes[0])[0]
    prix.cfg.load_config(base_mode)
    if args.fss_prg:
        prix.cfg.mpc.fss_prg = args.fss_prg
    if args.prng:
        prix.cfg.mpc.prng = args.prng
    provenance.use_simulated_dealer()

    t_start = time.perf_counter()
    if args.peers is not None:
        if args.rank is None:
            raise ValueError(
                "--rank must be specified when --peers is provided"
            )
        peers = [p.strip() for p in args.peers.split(",") if p.strip()]
        all_loopback = all(
            tcp_communicator.is_local_host(h)
            for h, _ in tcp_communicator.parse_peers(peers)
        )
        if not all_loopback:
            os.environ.setdefault("PRIX_BIND_HOST", "0.0.0.0")
            os.environ.setdefault("PRIX_DEDICATED_HOST", "1")
        prix.init(
            rank=args.rank,
            world_size=args.world_size,
            transport="tcp",
            peers=peers,
            session=os.environ.get("PRIX_SESSION"),
            tls=_tls_for(args.tls_dir, args.rank, args.no_tls),
            device=args.device,
        )
        try:
            party_res = _party_body(args)
        finally:
            prix.uninit()
        if args.rank != 0:
            return
    else:
        dev_spec = _single_host_device_spec(args.device, args.world_size)
        party_res = prix.run(
            _party_body,
            args,
            world_size=args.world_size,
            device=dev_spec,
        )

    wall_s = time.perf_counter() - t_start
    first_res = party_res.get(modes[0]) or {}
    payload = {
        "_meta": {
            "args": dict(vars(args)),
            "loadavg_start": load,
            "wall_s": wall_s,
        },
        "_env": {
            **provenance.host_info(),
            "git": provenance.git_info(),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "prg": (first_res.get("_env") or {}).get("prg"),
            "simulated_dealer": provenance.simulated_dealer(),
        },
        **party_res,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(provenance._plain(payload), indent=2))
        print(
            f"Saved multidevice results to {args.output} (wall {wall_s:.1f} s)"
        )


if __name__ == "__main__":
    main()

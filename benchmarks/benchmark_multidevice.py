#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-Accelerator / Multi-Instance Benchmark for PriX.

Covers `prix.sharding` and `prix.nn.sharded`.

Supports two execution modes:
1. Multi-Instance Distributed Mode (e.g., 2 GCP GPU/TPU VMs, each with K
   accelerators):
   Party 0 (VM 0):
     python benchmarks/benchmark_multidevice.py --rank 0 \
       --peers 10.128.0.2:29500,10.128.0.3:29500 --tp-degrees 1,2,4
   Party 1 (VM 1):
     python benchmarks/benchmark_multidevice.py --rank 1 \
       --peers 10.128.0.2:29500,10.128.0.3:29500 --tp-degrees 1,2,4

2. Single-Host Multi-Device Mode (or Simulated XLA CPU Devices):
   XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu \
     python benchmarks/benchmark_multidevice.py --tp-degrees 1,2
"""

import argparse
import json
import os
from pathlib import Path
import time

import jax
import numpy as np

import prix
import prix.communicator as comm
import prix.nn as nn
from prix.sharding import get_party_devices
from prix.sharding import init_device_mesh
from prix.sharding import replicated
from prix.sharding import shard_array


class ParallelTransformerBlock(nn.Module):
    """Tensor/head-parallel Transformer layer (Pre-LN + MHA + FFN)."""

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

    def shard_parameters(self, mesh=None):
        """Shard layer parameters across the device mesh."""
        m = mesh or self._mesh
        self.ln1.set_parameter(
            "weight", shard_array(self.ln1.weight, replicated(m))
        )
        self.ln1.set_parameter(
            "bias", shard_array(self.ln1.bias, replicated(m))
        )
        self.ln2.set_parameter(
            "weight", shard_array(self.ln2.weight, replicated(m))
        )
        self.ln2.set_parameter(
            "bias", shard_array(self.ln2.bias, replicated(m))
        )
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
        """Run the sharded Transformer block forward pass."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


def _block_until_ready(x):
    if isinstance(x, prix.Array):
        x.share.block_until_ready()
    elif isinstance(x, jax.Array):
        x.block_until_ready()


def _bench_module(mod_fn, x_sh, warmup=1, iters=3):
    for _ in range(warmup):
        out = mod_fn(x_sh)
        _block_until_ready(out)

    prix.cfg.comm.verbose = True
    comm.get().reset_communication_stats()
    latencies = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = mod_fn(x_sh)
        _block_until_ready(out)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    c = comm.get()
    return {
        "median_ms": float(np.median(latencies)),
        "mean_ms": float(np.mean(latencies)),
        "rounds": int(round(c.comm_rounds / max(1, iters))),
        "bytes": int(round(c.comm_bytes / max(1, iters))),
    }


def _run_suite_for_tp(tp_degree, args):
    prix.set_mode(args.mode)
    mesh = init_device_mesh(tp_degree=tp_degree)
    B, T, D = args.batch_size, args.seq_len, args.embed_dim
    H, F = args.num_heads, args.ffn_dim

    rng = np.random.default_rng(123)
    x_np = rng.standard_normal((B, T, D)).astype(np.float32) * 0.5
    x_sh = shard_array(prix.array(x_np), replicated(mesh))

    results = {}

    # 1. ParallelFFN
    ffn = nn.ParallelFFN(
        D, F, activation="gelu", bias=True, mesh=mesh
    ).make_private()
    results["parallel_ffn"] = _bench_module(
        ffn, x_sh, warmup=args.warmup, iters=args.iters
    )

    # 2. ParallelMultiheadAttention
    mha = nn.ParallelMultiheadAttention(
        D, H, bias=True, mesh=mesh
    ).make_private()
    results["parallel_mha"] = _bench_module(
        mha, x_sh, warmup=args.warmup, iters=args.iters
    )

    # 3. Full ParallelTransformerBlock
    block = ParallelTransformerBlock(D, H, F, mesh=mesh).make_private()
    results["transformer_block"] = _bench_module(
        block, x_sh, warmup=args.warmup, iters=args.iters
    )

    # 4. ShardedMoE
    if args.num_experts >= tp_degree:
        moe = nn.ShardedMoE(
            dim=D,
            n_experts=args.num_experts,
            top_k=min(2, args.num_experts),
            ffn_dim=D,
            n_shared=1,
            mesh=mesh,
        ).make_private()
        results["sharded_moe"] = _bench_module(
            moe, x_sh, warmup=args.warmup, iters=args.iters
        )

    return {
        "tp_degree": int(tp_degree),
        "backend": jax.default_backend(),
        "party_devices": [str(d) for d in mesh.devices.flat],
        "config": {
            "mode": args.mode,
            "batch_size": B,
            "seq_len": T,
            "embed_dim": D,
            "num_heads": H,
            "ffn_dim": F,
            "num_experts": args.num_experts,
        },
        "benchmarks": results,
    }


def main():
    """Run the multi-accelerator or multi-instance benchmark CLI."""
    parser = argparse.ArgumentParser(
        description="PriX Multi-Accelerator & Multi-Instance Benchmark"
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Party rank (0 or 1) for TCP multi-instance mode",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=2,
        help="Number of MPC parties (default: 2)",
    )
    parser.add_argument(
        "--peers",
        type=str,
        default=None,
        help=(
            "Comma-separated host:port list for TCP multi-instance mode "
            "(e.g. 10.128.0.2:29500,10.128.0.3:29500)"
        ),
    )
    parser.add_argument(
        "--num-streams",
        type=int,
        default=4,
        help="Parallel TCP streams per peer",
    )
    parser.add_argument(
        "--tp-degrees",
        type=str,
        default="1,2",
        help="Comma-separated TP degrees to benchmark",
    )
    parser.add_argument(
        "--mode", type=str, default="default", help="PriX mode preset"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument(
        "--output", type=str, default="benchmarks/results/multidevice.json"
    )
    args = parser.parse_args()
    import provenance

    # Cost benchmark: explicit opt-in to the simulated dealer.
    provenance.use_simulated_dealer()

    tp_list = [int(x.strip()) for x in args.tp_degrees.split(",") if x.strip()]

    if args.peers is not None:
        if args.rank is None:
            raise ValueError(
                "--rank must be specified when --peers is provided"
            )
        peers = [p.strip() for p in args.peers.split(",") if p.strip()]
        # Multi-host TCP: every process passes the same peers list and session
        # secret (PRIX_SESSION, >= 16 chars, required across hosts).
        prix.init(
            rank=args.rank,
            world_size=args.world_size,
            transport="tcp",
            peers=peers,
            session=os.environ.get("PRIX_SESSION"),
        )
        try:
            avail = len(get_party_devices())
            all_runs = []
            for tp in tp_list:
                if tp > avail:
                    if args.rank == 0:
                        print(
                            f"Skipping tp_degree={tp} "
                            f"(only {avail} local devices available)"
                        )
                    continue
                res = _run_suite_for_tp(tp, args)
                all_runs.append(res)
                if args.rank == 0:
                    print(json.dumps(res, indent=2))
            if args.rank == 0 and args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(all_runs, indent=2))
        finally:
            prix.uninit()
    else:

        def _local_worker():
            avail = len(get_party_devices())
            runs = []
            for tp in tp_list:
                if tp > avail:
                    if comm.get().get_rank() == 0:
                        print(
                            f"Skipping tp_degree={tp} "
                            f"(only {avail} devices per party available)"
                        )
                    continue
                runs.append(_run_suite_for_tp(tp, args))
            return runs

        all_runs = prix.run(_local_worker, world_size=args.world_size)
        print(json.dumps(all_runs, indent=2))
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(all_runs, indent=2))


if __name__ == "__main__":
    main()

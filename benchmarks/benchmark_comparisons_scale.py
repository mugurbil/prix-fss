#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scaling and break-even benchmark for the comparison paper.

Extends `benchmark_comparisons.py` with two measurements for
`paper/comparison.tex`:

1. **Batch-size & seed-compressed dealer break-even sweep** (`batch/...`):
   At `N = --batch-parties` (default 3) over `--batch-sizes` (default
   256, 4096, 16384, 65536) on `--batch-networks` (default lan, wan), measures
   online-only latency (exposing cache-to-RAM memory-bandwidth scaling) and
   the emulated TCP transfer time of the exact seed-compressed corrective-share
   payload from the dealer to P_0 (`DEALER_BYTES_PER_ELEM`), directly testing
   the analytical break-even thresholds b* of Table 4.

2. **Party-count scaling** (`parties/...`):
   At `n = --scale-n` (default 4096) over `--scale-parties` (default
   2, 3, 4, 8) on `--scale-networks` (default lan, wan), measures rounds,
   online bytes per party, preprocessing storage, and online latency on
   `--scale-ops` (default ltz, relu).
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_comparisons as _bc  # noqa: E402
import benchmark_fss_modes as _fm  # noqa: E402
import edabit_baseline as _edabit  # noqa: E402, F401
import provenance  # noqa: E402

import prix  # noqa: E402

BACKENDS = ("step_2r", "step_3r", "malten4_4in", "malten4", "edabit")
SCALE_OPS = ("ltz", "relu")
NETWORKS = ("local", "lan", "wan")

# Exact seed-compressed dealer-to-P0 corrective bytes per element at n = 48
# (Table 2 and Section 7.4 of paper/comparison.tex):
#   step_2r:     56 table words + 47 monomial words = 824.0 B
#   step_3r:     8 table words + 4 merged words + 1 daBit arith word = 104.0 B
#   malten4_4in: arith r (64b) + 172 Mobius + q (1b) + 64 deg>=2 prods
#                + daBit (64b) = 365 bits = 45.625 B
#   malten4:     arith r (64b) + 172 Mobius + q (1b) + 18 AND c-bits
#                + daBit (64b) = 319 bits = 39.875 B
#   edabit:      arith r (64b) + 86 AND c-bits + daBit (64b) = 214 bits
#                = 26.75 B
DEALER_BYTES_PER_ELEM = {
    "step_2r": 824.0,
    "step_3r": 104.0,
    "malten4_4in": 45.625,
    "malten4": 39.875,
    "edabit": 26.75,
}


def _time_dealer_transfer(c, nbytes: int, repeats: int):
    """Time one-way TCP transfer of `nbytes` from rank 1 to rank 0."""
    nbytes = max(1, int(nbytes))
    buf = np.zeros(nbytes, dtype=np.uint8)
    rank = c.get_rank()
    old_v = c.is_verbose()
    c.set_verbosity(False)
    samples = []
    try:
        # One untimed warm-up transfer.
        c.barrier()
        if rank == 1:
            c.send(buf, 0)
        elif rank == 0:
            _ = c.recv(src=1)
        c.barrier()
        for _ in range(max(1, int(repeats))):
            _fm._aligned_start(c)
            t0 = time.perf_counter()
            if rank == 1:
                c.send(buf, 0)
            elif rank == 0:
                _ = c.recv(src=1)
            dt = time.perf_counter() - t0
            c.barrier()
            samples.append(dt)
    finally:
        c.set_verbosity(old_v)
    return {
        "nbytes": nbytes,
        "time_samples": samples,
        "time_s": float(np.median(samples)),
        "time_ms": float(np.median(samples)) * 1e3,
    }


def _batch_party_main(args, network):
    """Run the batch-size & dealer-transfer sweep inside one party session."""
    import jax

    prev_online_only = _fm.ONLINE_ONLY
    _fm.ONLINE_ONLY = True
    c = prix.comm.get()
    c.set_verbosity(True)
    n_parties = c.get_world_size()
    out = {}
    try:
        for b in args.batch_sizes:
            rng = np.random.RandomState(1234)
            x_np = rng.uniform(-1000.0, 1000.0, size=b).astype(np.float32)
            for backend in args.backends:
                _bc._apply_backend(backend, args.bits, args.prng, args.fss_prg)
                key = f"batch/{network}/N{n_parties}/b{b}/{backend}"
                res = {
                    "kind": "batch",
                    "network": network,
                    "parties": n_parties,
                    "batch_size": int(b),
                    "backend": backend,
                    "bits": int(args.bits),
                    "online_only": True,
                    "_env": provenance.variant_env(
                        extra={
                            "variant": key,
                            "network": network,
                            "batch_size": int(b),
                            "online_only": True,
                        }
                    ),
                }
                x = prix.array(x_np, src=0)
                _, st = _fm._timed(
                    _bc._op_fn("ltz", backend, x),
                    args.repeats,
                    c,
                    ref=_bc._ref("ltz", x_np),
                )
                st["time_ms"] = st["time_s"] * 1e3
                if "time_offline_s" in st:
                    st["time_offline_ms"] = st["time_offline_s"] * 1e3
                st["online_bytes_per_elem"] = st["online_bytes_1p"] / b
                st["key_bytes_per_elem"] = st["key_bytes_1p_l128"] / b

                d_bpe = DEALER_BYTES_PER_ELEM[backend]
                xfer_bytes = int(round(d_bpe * b))
                xfer = _time_dealer_transfer(c, xfer_bytes, args.repeats)
                st["dealer_bytes_per_elem"] = d_bpe
                st["dealer_transfer_bytes"] = xfer_bytes
                st["time_dealer_xfer_s"] = xfer["time_s"]
                st["time_dealer_xfer_ms"] = xfer["time_ms"]
                st["time_dealer_xfer_samples"] = xfer["time_samples"]
                st["time_total_pipelined_s"] = st["time_s"] + xfer["time_s"]
                st["time_total_pipelined_ms"] = st["time_ms"] + xfer["time_ms"]
                res["ops"] = {"ltz": st}
                if c.get_rank() == 0:
                    print(
                        f"{key:34s} r={st['rounds']:2d}  "
                        f"on={st['time_ms']:7.2f} ms  "
                        f"xfer={st['time_dealer_xfer_ms']:7.2f} ms  "
                        f"tot={st['time_total_pipelined_ms']:7.2f} ms  "
                        f"off={st.get('time_offline_ms', 0.0):7.2f} ms",
                        flush=True,
                    )
                out[key] = res
                del x
                gc.collect()
                jax.clear_caches()
    finally:
        _fm.ONLINE_ONLY = prev_online_only
    return out


def _parties_party_main(args, network):
    """Run the N-party scaling sweep inside one party session."""
    import jax

    prev_online_only = _fm.ONLINE_ONLY
    _fm.ONLINE_ONLY = True
    c = prix.comm.get()
    c.set_verbosity(True)
    n_parties = c.get_world_size()
    rng = np.random.RandomState(1234)
    x_np = rng.uniform(-1000.0, 1000.0, size=args.scale_n).astype(np.float32)
    out = {}
    try:
        for backend in args.backends:
            _bc._apply_backend(backend, args.bits, args.prng, args.fss_prg)
            key = f"parties/{network}/N{n_parties}/{backend}"
            res = {
                "kind": "parties",
                "network": network,
                "parties": n_parties,
                "n": int(args.scale_n),
                "backend": backend,
                "bits": int(args.bits),
                "online_only": True,
                "ops": {},
                "_env": provenance.variant_env(
                    extra={
                        "variant": key,
                        "network": network,
                        "online_only": True,
                    }
                ),
            }
            for op in args.scale_ops:
                x = prix.array(x_np, src=0)
                _, st = _fm._timed(
                    _bc._op_fn(op, backend, x),
                    args.repeats,
                    c,
                    ref=_bc._ref(op, x_np),
                )
                st["time_ms"] = st["time_s"] * 1e3
                if "time_offline_s" in st:
                    st["time_offline_ms"] = st["time_offline_s"] * 1e3
                st["online_bytes_per_elem"] = (
                    st["online_bytes_1p"] / args.scale_n
                )
                st["key_bytes_per_elem"] = (
                    st["key_bytes_1p_l128"] / args.scale_n
                )
                res["ops"][op] = st
                if c.get_rank() == 0:
                    print(
                        f"{key:30s} {op:4s} r={st['rounds']:2d}  "
                        f"B={st['online_bytes_per_elem']:7.2f}  "
                        f"t={st['time_ms']:7.2f} ms",
                        flush=True,
                    )
                del x
                gc.collect()
            out[key] = res
            jax.clear_caches()
    finally:
        _fm.ONLINE_ONLY = prev_online_only
    return out


def parse_args(argv=None):
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--bits", type=int, default=48)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--batch-parties", type=int, default=3)
    p.add_argument("--batch-sizes", default="256,4096,16384,65536")
    p.add_argument("--batch-networks", default="lan,wan")
    p.add_argument("--scale-parties", default="2,3,4,8")
    p.add_argument("--scale-n", type=int, default=4096)
    p.add_argument("--scale-ops", default=",".join(SCALE_OPS))
    p.add_argument("--scale-networks", default="lan,wan")
    p.add_argument(
        "--fss-prg", default=None, choices=["chacha", "aes128", "auto"]
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    args.backends = [v for v in args.backends.split(",") if v]
    args.batch_sizes = [int(v) for v in args.batch_sizes.split(",") if v]
    args.batch_networks = [v for v in args.batch_networks.split(",") if v]
    args.scale_parties = [int(v) for v in args.scale_parties.split(",") if v]
    args.scale_ops = [v for v in args.scale_ops.split(",") if v]
    args.scale_networks = [v for v in args.scale_networks.split(",") if v]
    for v in args.backends:
        assert v in BACKENDS, f"unknown backend {v!r}"
    for v in args.scale_ops:
        assert v in SCALE_OPS, f"unknown scale op {v!r}"
    for v in args.batch_networks + args.scale_networks:
        assert v in NETWORKS, f"unknown network {v!r}"
    return args


def main(argv=None):
    """Run the comparison scaling and break-even benchmark CLI."""
    args = parse_args(argv)
    provenance.use_simulated_dealer()  # cost measurement only
    loadavg = provenance.check_load(
        args.max_load, args.ignore_load, what="comparison scaling benchmark"
    )
    out_path = args.out or _fm.default_out(args.device, "comparisons_scale")
    results = {}

    for network in args.batch_networks:
        results.update(
            prix.run(
                _batch_party_main,
                args,
                network,
                world_size=args.batch_parties,
                mode="poly",
                device=args.device,
                transport="shm" if network == "local" else "tcp",
                network=None if network == "local" else network,
            )
        )

    for network in args.scale_networks:
        for n_parties in args.scale_parties:
            results.update(
                prix.run(
                    _parties_party_main,
                    args,
                    network,
                    world_size=n_parties,
                    mode="poly",
                    device=args.device,
                    transport="shm" if network == "local" else "tcp",
                    network=None if network == "local" else network,
                )
            )

    results["_env"] = {
        **provenance.host_info(),
        "git": provenance.git_info(),
        "argv": sys.argv[1:],
        "repeats": args.repeats,
        "bits": args.bits,
        "batch_parties": args.batch_parties,
        "batch_sizes": args.batch_sizes,
        "batch_networks": args.batch_networks,
        "scale_parties": args.scale_parties,
        "scale_n": args.scale_n,
        "scale_ops": args.scale_ops,
        "scale_networks": args.scale_networks,
        "online_only": True,
        "loadavg_start": loadavg,
        "ignore_load": bool(args.ignore_load),
        "simulated_dealer": provenance.simulated_dealer(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

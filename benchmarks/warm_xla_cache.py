#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pre-warms JAX/XLA persistent compilation cache for PriX containers."""

import argparse
import os
import sys
import tempfile
import time

import numpy as np
from scipy.special import erf

_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
_BENCH = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODES = ("spline", "wave", "grotto", "sigma", "fusefss")
DEFAULT_MODELS = ("bert_base", "bert_base_16")


def _default_cache_dir():
    return os.environ.get("JAX_COMPILATION_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "prix", "jax"
    )


def _dir_stats(path):
    """Returns `(file_count, total_bytes)` under `path`."""
    n_files = 0
    n_bytes = 0
    for root, _, files in os.walk(path):
        for name in files:
            n_files += 1
            try:
                n_bytes += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return n_files, n_bytes


def _primitive_specs(n_prim):
    return {
        "gelu": (
            np.linspace(-3.8, 3.8, n_prim),
            lambda x: 0.5 * x * (1.0 + erf(x / np.sqrt(2.0))),
        ),
        "silu": (
            np.linspace(-7.5, 7.5, n_prim),
            lambda x: x / (1.0 + np.exp(-x)),
        ),
        "sigmoid": (
            np.linspace(-7.5, 7.5, n_prim),
            lambda x: 1.0 / (1.0 + np.exp(-x)),
        ),
        "tanh": (np.linspace(-4.5, 4.5, n_prim), np.tanh),
        "erf": (np.linspace(-3.5, 3.5, n_prim), erf),
        "exp": (np.linspace(-15.0, -0.01, n_prim), np.exp),
        "reciprocal": (np.linspace(1.0, 30.0, n_prim), lambda x: 1.0 / x),
        "inv_sqrt": (
            np.linspace(0.1, 15.0, n_prim),
            lambda x: 1.0 / np.sqrt(x),
        ),
    }


def _warm_worker(cfg_dict):
    """Runs selected variants/workloads inside a spawned party process."""
    import jax

    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    if _BENCH not in sys.path:
        sys.path.insert(0, _BENCH)

    import benchmark_fss_modes as bfm

    import prix
    import prix.dealer as dealer
    import prix.nn as nn

    def _run_once(fn):
        if cfg_dict["replay"]:
            pre = dealer.record(fn)
            pre.result = None
            with dealer.replay(pre):
                out = fn()
                jax.block_until_ready(out.share)
            del pre, out
        else:
            out = fn()
            jax.block_until_ready(out.share)
            del out

    rank = prix.comm.get().get_rank()
    for vkey in cfg_dict["modes"]:
        if rank == 0:
            print(
                f"  [warm dealer={cfg_dict['dealer_label']}] mode={vkey}",
                flush=True,
            )
        bfm.apply_variant(
            vkey,
            fss_prg=cfg_dict["fss_prg"],
            prng=cfg_dict["prng"],
        )

        if not cfg_dict["skip_primitives"]:
            prims = _primitive_specs(cfg_dict["n_prim"])
            for pname in cfg_dict["primitives"]:
                x_np = prims[pname][0].astype(np.float32)
                x = prix.array(x_np, src=0)
                _run_once(lambda x=x, pname=pname: getattr(x, pname)())
                del x, x_np

        if not cfg_dict["skip_sublayers"]:
            g_np = (
                np.random.RandomState(42)
                .uniform(-3.5, 3.5, size=(1, 128, 3072))
                .astype(np.float32)
            )
            g = prix.array(g_np, src=0)
            _run_once(lambda g=g: g.gelu())
            del g, g_np

            s_np = (
                np.random.RandomState(43)
                .uniform(-4.0, 4.0, size=(1, 12, 128, 128))
                .astype(np.float32)
            )
            s = prix.array(s_np, src=0)
            _run_once(lambda s=s: s.softmax(axis=-1))
            del s, s_np

            l_np = (
                np.random.RandomState(44)
                .normal(0.0, 1.0, size=(1, 128, 768))
                .astype(np.float32)
            )
            ln = nn.LayerNorm(768).make_private()
            lx = prix.array(l_np, src=0)
            _run_once(lambda ln=ln, lx=lx: ln(lx))
            del ln, lx, l_np

        for mname in cfg_dict["models"]:
            if mname == "_smoke_tiny":
                np.random.seed(123)
                blk = bfm.TransformerBlock(16, 2, 32).make_private()
                x_np = (
                    np.random.RandomState(7)
                    .normal(0.0, 0.5, size=(1, 4, 16))
                    .astype(np.float32)
                )
            else:
                blk, d, seq_len, _, _ = bfm._build_model(mname)
                blk.make_private()
                x_np = (
                    np.random.RandomState(bfm.model_input_seed(mname))
                    .normal(0.0, 0.5, size=(1, seq_len, d))
                    .astype(np.float32)
                )
            x = prix.array(x_np, src=0)
            _run_once(lambda blk=blk, x=x: blk(x))
            del blk, x, x_np


def parse_args(argv=None):
    """Parses CLI arguments for XLA cache pre-warming."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Destination JAX compilation cache directory "
            "(default: $JAX_COMPILATION_CACHE_DIR or ~/.cache/prix/jax)"
        ),
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Target device backend: cpu, cuda, rocm, or tpu (default: cpu)",
    )
    p.add_argument(
        "--modes",
        default=None,
        help=(
            "Comma-separated mode variants to warm "
            f"(default: {','.join(DEFAULT_MODES)})"
        ),
    )
    p.add_argument(
        "--models",
        default=None,
        help=(
            "Comma-separated models to warm "
            f"(default: {','.join(DEFAULT_MODELS)}; '' for none)"
        ),
    )
    p.add_argument(
        "--primitives",
        default=None,
        help="Comma-separated primitives to warm (default: all 8)",
    )
    p.add_argument("--n-prim", type=int, default=None)
    p.add_argument("--skip-primitives", action="store_true")
    p.add_argument("--skip-sublayers", action="store_true")
    p.add_argument(
        "--dealer",
        default=None,
        choices=["both", "online", "simulated"],
        help="Dealer modes to warm (default: both; --smoke defaults to online)",
    )
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--fss-prg", default=None)
    p.add_argument("--prng", default=None)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny fast smoke warm-up for CI and tests",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Runs XLA cache pre-warming."""
    args = parse_args(argv)
    cache_dir = os.path.abspath(args.cache_dir or _default_cache_dir())
    os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ["PRIX_COMPILATION_CACHE"] = "1"
    os.environ.setdefault("PRIX_COMPILE_LOCK", "1")
    if str(args.device).lower().startswith("rocm"):
        os.environ.setdefault("JAX_PLATFORMS", "rocm,cpu")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
            None,
            "",
            "cuda_async",
        ):
            os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"

    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    if _BENCH not in sys.path:
        sys.path.insert(0, _BENCH)

    with tempfile.TemporaryDirectory(prefix="prix_warm_ledger_") as ledger:
        os.environ["PRIX_BUNDLE_LEDGER"] = ledger
        import benchmark_fss_modes as bfm
        import provenance

        import prix
        from prix.config import cfg

        if args.smoke:
            modes = (
                [v for v in args.modes.split(",") if v]
                if args.modes is not None
                else ["spline"]
            )
            models = (
                [v for v in args.models.split(",") if v]
                if args.models is not None
                else ["_smoke_tiny"]
            )
            primitives = (
                [v for v in args.primitives.split(",") if v]
                if args.primitives is not None
                else ["gelu"]
            )
            n_prim = 16 if args.n_prim is None else args.n_prim
            skip_sublayers = (
                True if args.models is None else args.skip_sublayers
            )
            if args.skip_sublayers:
                skip_sublayers = True
            dealer_arg = args.dealer or "online"
        else:
            modes = (
                [v for v in args.modes.split(",") if v]
                if args.modes is not None
                else list(DEFAULT_MODES)
            )
            models = (
                [v for v in args.models.split(",") if v]
                if args.models is not None
                else list(DEFAULT_MODELS)
            )
            primitives = (
                [v for v in args.primitives.split(",") if v]
                if args.primitives is not None
                else list(_primitive_specs(1))
            )
            n_prim = 1000 if args.n_prim is None else args.n_prim
            skip_sublayers = args.skip_sublayers
            dealer_arg = args.dealer or "both"

        known_variants = set(bfm.all_variant_keys())
        for v in modes:
            if v not in known_variants:
                raise ValueError(f"Unknown mode variant {v!r}")
        for m in models:
            if m == "_smoke_tiny":
                continue
            base = m.removesuffix("_full")
            if base not in bfm.MODELS and base not in bfm.MODERN_BLOCKS:
                raise ValueError(f"Unknown model {m!r}")
        known_prims = set(_primitive_specs(1))
        for pname in primitives:
            if pname not in known_prims:
                raise ValueError(f"Unknown primitive {pname!r}")

        dealers = (
            ["online", "simulated"] if dealer_arg == "both" else [dealer_arg]
        )
        t0 = time.perf_counter()
        try:
            for dmode in dealers:
                if dmode == "online":
                    provenance.use_simulated_dealer(False)
                    cfg.mpc.dealer = "online"
                    cfg.mpc.simulated_dealer = False
                else:
                    provenance.use_simulated_dealer(True)
                cfg_dict = {
                    "dealer_label": dmode,
                    "modes": modes,
                    "models": models,
                    "primitives": primitives,
                    "n_prim": int(n_prim),
                    "skip_primitives": bool(args.skip_primitives),
                    "skip_sublayers": bool(skip_sublayers),
                    "replay": not bool(args.no_replay),
                    "fss_prg": args.fss_prg,
                    "prng": args.prng,
                }
                prix.run(
                    _warm_worker,
                    cfg_dict,
                    world_size=2,
                    device=args.device,
                )
        finally:
            provenance.use_simulated_dealer(False)
            cfg.mpc.dealer = "online"
            cfg.mpc.simulated_dealer = False

        elapsed = time.perf_counter() - t0
        n_files, n_bytes = _dir_stats(cache_dir)
        print(
            f"Warmed XLA cache in {cache_dir}: "
            f"{n_files} files ({n_bytes / (1 << 20):.2f} MiB) "
            f"in {elapsed:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""FP32 plaintext baselines for 12-layer BERT-base (L=128) on CPU & GPU.

Measures PyTorch (HuggingFace ``BertEncoder``) and JAX (JIT-compiled PriX
module before ``make_private()``) on the exact same checkpoint weights and input
tensor from ``benchmarks/model_registry.py`` (``bert_base_full``:
``textattack/bert-base-uncased-SST-2``, 12 layers, L=128) used by
``benchmark_fss_modes.py``, ``baselines/sigma/run_sigma_cpu.py``, and
``benchmarks/benchmark_external_bert128.py``.

Each backend runs in its own spawned child process with single-party CPU core
pinning (matching one party in 2PC ``ext128`` runs) so PyTorch OpenMP/MKL and
JAX/XLA Eigen pools never interfere.

Usage:
  python benchmarks/benchmark_plaintext_bert128.py --device cpu --out out.json
  python benchmarks/benchmark_plaintext_bert128.py --device cuda --out out.json
  python benchmarks/benchmark_plaintext_bert128.py --smoke --out /tmp/plain.json
"""

import argparse
import datetime
import json
import multiprocessing as mp
import os
import platform
import sys
import tempfile
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
BASELINES_DIR = os.path.join(REPO_ROOT, "baselines")

for _p in (BENCH_DIR, os.path.join(BASELINES_DIR, "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import artifact  # noqa: E402
import model_registry as _reg  # noqa: E402
import provenance  # noqa: E402

BACKENDS = ("pytorch", "jax")

_FULL_LAYERS = {
    "bert_base": 12,
    "bert_base_16": 12,
    "bert_base_full": 12,
    "bert_tiny": 2,
    "bert_tiny_16": 2,
    "bert_large": 24,
}


def _summary(xs, prefix):
    """Compute percentile summary dictionary for numeric samples ``xs``."""
    arr = np.asarray(xs, dtype=np.float64)
    if arr.size == 0:
        return {}
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        prefix: float(p50),
        f"{prefix}_p25": float(p25),
        f"{prefix}_p75": float(p75),
        f"{prefix}_iqr": float(p75 - p25),
        f"{prefix}_p10": float(p10),
        f"{prefix}_p90": float(p90),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
    }


def _build_model_row(
    model_name,
    seq_len,
    d_model,
    meta,
    time_samples,
    mae_all,
    nmae_all,
    p99_all,
    max_err_all,
):
    """Build normalized plaintext model metrics row matching ext128 schema."""
    n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])
    n_layers_full = _FULL_LAYERS.get(model_name, n_blocks)
    measured = n_blocks >= n_layers_full
    row = {
        "model_name": model_name,
        "seq_len": int(seq_len),
        "d_model": int(d_model),
        "n_layers": n_layers_full,
        "measured": bool(measured),
        "measured_layers": n_blocks,
        "checkpoint": meta["repo"],
        "checkpoint_layers": [
            int(meta["layer_start"]),
            int(meta["layer_end"]),
        ],
        "n_samples": len(time_samples),
        "time_samples": time_samples,
        "rounds": 0,
        "block_rounds": 0.0,
        "online_bytes_1p": 0.0,
        "online_bytes_bidir": 0.0,
        "key_bytes_1p": None,
        "mae_all": mae_all,
        "nmae_all": nmae_all,
        "p99_abs_err_all": p99_all,
        "max_err_all": max_err_all,
        "p99_abs_err": float(np.nanmedian(p99_all)),
        "max_err": float(np.nanmax(max_err_all)),
    }
    row.update(_summary(time_samples, "time_s"))
    row["block_time_s"] = row["time_s"] / n_blocks
    row.update(_summary(mae_all, "mae"))
    row.update(_summary(nmae_all, "nmae"))
    if measured:
        row.update(
            {
                "total_rounds": 0,
                "total_online_gb_1p": 0.0,
                "total_online_gb_2p": 0.0,
                "total_key_gb_1p": None,
                "total_time_s": row["time_s"],
            }
        )
    else:
        scale = float(n_layers_full) / float(n_blocks)
        row.update(
            {
                "total_rounds_extrapolated": 0,
                "total_online_gb_1p_extrapolated": 0.0,
                "total_online_gb_2p_extrapolated": 0.0,
                "total_key_gb_1p_extrapolated": None,
                "total_time_s_extrapolated": row["time_s"] * scale,
            }
        )
    return row


def _accuracy_metrics(y_plain, y_ref, is_cuda):
    """Compute MAE, NMAE, p99, and max absolute error vs ``y_ref``."""
    ref_arr = np.asarray(y_ref, dtype=np.float64)
    ref_flat = ref_arr.ravel()
    ref_mean = float(np.mean(np.abs(ref_flat)))
    ref_max = max(float(np.abs(ref_flat).max()), 1e-12)
    diff = np.abs(np.asarray(y_plain, dtype=np.float64).ravel() - ref_flat)
    mae = float(diff.mean())
    nmae = mae / ref_mean if ref_mean > 0.0 else mae
    p99 = float(np.percentile(diff, 99))
    merr = float(diff.max())
    rel_err = merr / ref_max
    tol = 5e-3 if is_cuda else 2e-5
    if rel_err >= tol:
        raise AssertionError(
            f"plaintext parity drift rel_err={rel_err:.3e} >= {tol:.1e}"
        )
    return mae, nmae, p99, merr


def _apply_cpu_pinning(my_cpus):
    if my_cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(my_cpus))


def _pytorch_worker(spec, out_path):
    """Measure PyTorch HuggingFace BertEncoder in an isolated process."""
    _apply_cpu_pinning(spec.get("my_cpus"))
    n_threads = int(spec.get("threads") or 0)
    if n_threads > 0:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            os.environ[var] = str(n_threads)

    device = str(spec["device"])
    is_cuda = device.startswith(("cuda", "rocm"))
    if is_cuda and spec.get("gpu") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(spec["gpu"])
    torch_dev = (
        ("cuda" + device[4:])
        if device.startswith("rocm")
        else ("cuda:0" if device.startswith("cuda") else "cpu")
    )

    import torch
    import transformers
    from transformers import BertConfig
    from transformers import BertModel

    if not is_cuda and n_threads > 0:
        torch.set_num_threads(n_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    ckpt = _reg.load_benchmark_checkpoint(spec["model_name"])
    meta = ckpt["meta"]
    seq_len = int(meta["seq_len"])
    n_layers = int(meta["layer_end"]) - int(meta["layer_start"])
    x_np = np.asarray(ckpt["x"], dtype=np.float32)
    y_ref = np.asarray(ckpt["y_ref"], dtype=np.float64)
    d_model = int(x_np.shape[-1])
    n_heads = {128: 2, 768: 12, 1024: 16}.get(d_model, max(1, d_model // 64))

    cfg = BertConfig(
        vocab_size=30522,
        hidden_size=d_model,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        intermediate_size=4 * d_model,
        layer_norm_eps=float(meta["eps"]),
    )
    model = BertModel(cfg).eval()
    _reg.apply_checkpoint_weights_pytorch(model, ckpt)
    model = model.to(torch_dev)
    x_t = torch.from_numpy(x_np).to(torch_dev)

    def _sync():
        if is_cuda:
            torch.cuda.synchronize()

    time_samples = []
    with torch.inference_mode():
        for _ in range(int(spec["warmup"])):
            _ = model.encoder(x_t).last_hidden_state
            _sync()
        for _ in range(int(spec["repeats"])):
            t0 = time.perf_counter()
            y_out = model.encoder(x_t).last_hidden_state
            _sync()
            time_samples.append(float(time.perf_counter() - t0))
        y_plain = y_out.detach().cpu().numpy()

    mae, nmae, p99, merr = _accuracy_metrics(y_plain, y_ref, is_cuda)
    row = _build_model_row(
        spec["model_name"],
        seq_len,
        d_model,
        meta,
        time_samples,
        [mae],
        [nmae],
        [p99],
        [merr],
    )
    payload = {
        "row": row,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


def _jax_worker(spec, out_path):
    """Measure JIT-compiled JAX PriX plaintext model in an isolated process."""
    _apply_cpu_pinning(spec.get("my_cpus"))
    device = str(spec["device"])
    is_cuda = device.startswith(("cuda", "rocm"))
    n_threads = int(spec.get("threads") or 0)

    if is_cuda:
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        if spec.get("gpu") is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(spec["gpu"])
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
        if n_threads > 0:
            os.environ["OMP_NUM_THREADS"] = str(n_threads)
            os.environ["XLA_FLAGS"] = (
                "--xla_cpu_multi_thread_eigen=true "
                f"intra_op_parallelism_threads={n_threads}"
            )

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    if BENCH_DIR not in sys.path:
        sys.path.insert(0, BENCH_DIR)

    import benchmark_fss_modes as bfm
    import jax
    import jax.numpy as jnp

    blk, d_model, seq_len, _nl, _meas, x_np, _x_cal, y_ref, meta = (
        bfm._load_model_workload(spec["model_name"])
    )
    target_dev = jax.devices("cuda" if is_cuda else "cpu")[0]
    with jax.default_device(target_dev):
        x_j = jnp.asarray(x_np, dtype=jnp.float32)

        @jax.jit
        def fwd(x):
            return blk(x)

        warm_n = max(1, int(spec["warmup"]))
        for _ in range(warm_n):
            y_out = fwd(x_j)
            jax.block_until_ready(y_out)

        time_samples = []
        for _ in range(int(spec["repeats"])):
            t0 = time.perf_counter()
            y_out = fwd(x_j)
            jax.block_until_ready(y_out)
            time_samples.append(float(time.perf_counter() - t0))

    y_plain = np.asarray(y_out, dtype=np.float32)
    mae, nmae, p99, merr = _accuracy_metrics(y_plain, y_ref, is_cuda)
    row = _build_model_row(
        spec["model_name"],
        seq_len,
        d_model,
        meta,
        time_samples,
        [mae],
        [nmae],
        [p99],
        [merr],
    )
    payload = {
        "row": row,
        "versions": {
            "jax": jax.__version__,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


def run_backend(backend, args, my_cpus, eff_threads):
    """Spawn one isolated worker for ``backend`` and return variant dict."""
    is_cuda = str(args.device).startswith(("cuda", "rocm"))
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, f"{backend}.json")
        spec = {
            "backend": backend,
            "device": args.device,
            "gpu": args.gpu,
            "model_name": args.model,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "threads": eff_threads,
            "my_cpus": my_cpus,
        }
        target = _pytorch_worker if backend == "pytorch" else _jax_worker
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=target, args=(spec, out_path))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(
                f"plaintext {backend} worker pid={proc.pid} "
                f"failed with exit code {proc.exitcode}"
            )
        with open(out_path) as f:
            payload = json.load(f)

    row = payload["row"]
    vers = payload["versions"]
    if backend == "pytorch":
        title = "Plaintext PyTorch (HuggingFace BertEncoder, FP32)"
        commit = f"torch=={vers['torch']},transformers=={vers['transformers']}"
        notes = (
            f"Plaintext FP32 HuggingFace BertEncoder; weights from "
            f"model_registry ({args.model})."
        )
    else:
        title = "Plaintext JAX (JIT PriX module, FP32)"
        commit = f"jax=={vers['jax']}"
        notes = (
            f"Plaintext FP32 JAX JIT PriX Transformer module before "
            f"make_private(); weights from model_registry ({args.model})."
        )

    meta = artifact.artifact_meta(
        title,
        clone=None,
        threat_model="Plaintext (no privacy)",
        ring="FP32",
        frac_bits=0,
        provider="none",
        notes=notes,
        commit=commit,
    )
    meta.update(
        device=args.device,
        dtype="float32",
        warmup=args.warmup,
        repeats=args.repeats,
        threads=eff_threads,
        pinned_cpu_sets=[my_cpus] if my_cpus else None,
        cuda_devices=[str(args.gpu)] if is_cuda else None,
        versions=vers,
    )
    return {
        "title": title,
        "system": f"plaintext_{backend}",
        "meta": meta,
        "models": {args.model: row},
    }


def parse_args(argv=None):
    """Parse CLI arguments."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--backends",
        default="pytorch,jax",
        help=f"comma-separated subset of {list(BACKENDS)}",
    )
    ap.add_argument(
        "--model",
        default="bert_base_full",
        help="model_registry checkpoint key (default: bert_base_full)",
    )
    ap.add_argument(
        "--device",
        default="cpu",
        help="device: cpu, cuda, or rocm (default: cpu)",
    )
    ap.add_argument(
        "--gpu",
        default="0",
        help="GPU index when --device is cuda or rocm (default: 0)",
    )
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads (0 = pinned core count or framework default)",
    )
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--ignore-load", action="store_true")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="quick sanity run (bert_base_16, warmup=1, repeats=3)",
    )
    ap.add_argument("--out", required=True, help="output JSON path")
    return ap.parse_args(argv)


def main(argv=None):
    """Run requested plaintext baselines and write JSON."""
    args = parse_args(argv)
    if args.smoke:
        args.model = "bert_base_16"
        args.warmup = 1
        args.repeats = 3
        args.ignore_load = True

    if not args.ignore_load and args.max_load > 0:
        artifact.check_load(args.max_load)

    req = [b.strip() for b in args.backends.split(",") if b.strip()]
    for b in req:
        if b not in BACKENDS:
            raise SystemExit(
                f"unknown backend {b!r}; expected subset of {list(BACKENDS)}"
            )

    is_cuda = str(args.device).startswith(("cuda", "rocm"))
    cpu_sets = None if is_cuda else artifact.plan_cpu_sets(2)
    my_cpus = cpu_sets[0] if cpu_sets else None
    eff_threads = (
        int(args.threads) if args.threads else (len(my_cpus) if my_cpus else 0)
    )

    _reg.ensure_benchmark_checkpoints([args.model])

    variants = {}
    for backend in req:
        print(
            f"[plaintext-bert128] running {backend} ({args.model}, "
            f"device={args.device}, threads={eff_threads}, "
            f"repeats={args.repeats})...",
            flush=True,
        )
        res = run_backend(backend, args, my_cpus, eff_threads)
        variants[f"plaintext_{backend}_{args.device}"] = res
        m = res["models"][args.model]
        sfx = "" if m.get("measured", True) else "_extrapolated"
        print(
            f"[plaintext-bert128] {backend:8s}: "
            f"{m['total_time_s' + sfx] * 1000.0:7.2f} ms | "
            f"MAE {m['mae']:.2e} | MaxErr {m['max_err']:.2e}",
            flush=True,
        )

    out_doc = {
        "_meta": {
            "script": "benchmarks/benchmark_plaintext_bert128.py",
            "timestamp_utc": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": args.device,
            "cpu": provenance.cpu_model(),
            "gpu": (provenance.gpu_model(args.device) if is_cuda else None),
            "model": args.model,
            "PRIX_PIN_CORES": os.environ.get("PRIX_PIN_CORES"),
            "cuda_devices": [str(args.gpu)] if is_cuda else None,
            "prix_git": provenance.git_info(),
        },
        "variants": variants,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(out_doc, f, indent=2)
    os.replace(tmp, args.out)
    print(f"[plaintext-bert128] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

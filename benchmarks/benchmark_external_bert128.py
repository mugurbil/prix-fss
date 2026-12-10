#!/usr/bin/env python3
"""Official PyTorch MPC artifacts on 12-layer BERT-base (L=128), CPU & GPU.

Runs unmodified external PyTorch/CrypTen repositories with their own shipped
configurations (NO PriX config overrides) on the exact same real BERT-base
checkpoint weights and input tensor from ``benchmarks/model_registry.py``
(``bert_base_full``: ``textattack/bert-base-uncased-SST-2``, 12 layers, L=128)
that ``benchmark_fss_modes.py`` and ``baselines/sigma/run_sigma_cpu.py`` use:

  curl      jimouris/curl     configs/default.yaml         (wavelet LUTs)
  shaft     andeskyl/SHAFT    configs/default.yaml         (Fourier + ODE)
  crypten   jimouris/curl     configs/approximations.yaml  (CrypTen approx.)

Each system runs in its own two-party spawn pair over localhost TCP (PyTorch
``gloo``) so an outer ``tc netem`` qdisc on ``lo`` shapes every online round
identically across PriX, SIGMA, FuseFSS, Curl, SHAFT, and CrypTen.

Usage:
  python benchmarks/benchmark_external_bert128.py --device cpu --repeats 3
  python benchmarks/benchmark_external_bert128.py --device cuda --repeats 3
  python benchmarks/benchmark_external_bert128.py --smoke --out /tmp/ext.json
"""

import argparse
import contextlib
import datetime
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
BASELINES_DIR = os.path.join(REPO_ROOT, "baselines")
TP_DIR = os.path.join(BASELINES_DIR, "third_party")

for _p in (BENCH_DIR, os.path.join(BASELINES_DIR, "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import artifact  # noqa: E402
import model_registry as _reg  # noqa: E402
import provenance  # noqa: E402

SYSTEMS = {
    "curl": {
        "title": "Official Curl (PyTorch, jimouris/curl default.yaml)",
        "backend": "curl",
        "config": "default.yaml",
        "truncation": "prob",
        "truncation_note": "cutoff-revealing TruncPr",
    },
    "shaft": {
        "title": "Official SHAFT (PyTorch, andeskyl/SHAFT default.yaml)",
        "backend": "shaft",
        "config": "default.yaml",
        "truncation": "local",
        "truncation_note": "0-round local truncation",
    },
    "crypten": {
        "title": "Official CrypTen (PyTorch, approximations.yaml)",
        "backend": "curl",
        "config": "approximations.yaml",
        "truncation": "local",
        "truncation_note": "0-round local truncation",
    },
}


def _detect_gpu_count():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, text=True
        )
        return sum(1 for line in out.splitlines() if line.strip())
    except Exception:
        return 0


def _summary(xs, prefix):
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


_FULL_LAYERS = {
    "bert_base": 12,
    "bert_base_16": 12,
    "bert_base_full": 12,
    "bert_tiny": 2,
    "bert_tiny_16": 2,
    "bert_large": 24,
}


def _normalize_comm_bytes(backend, raw_bytes):
    """Normalize logged PyTorch/CrypTen comm bytes to 1P sent and bidir."""
    raw = float(raw_bytes)
    if backend == "shaft":
        # SHAFT logs 2 * nelement on all_reduce/all_gather (send + recv).
        return {
            "online_bytes_1p": raw / 2.0,
            "online_bytes_bidir": raw,
            "online_bytes_raw_logged": raw,
            "comm_accounting": "shaft_bidir_halved_to_1p",
        }
    # Curl/CrypTen logs 1 * nelement on all_reduce (one-party sent volume).
    return {
        "online_bytes_1p": raw,
        "online_bytes_bidir": raw * 2.0,
        "online_bytes_raw_logged": raw,
        "comm_accounting": "curl_1p_sent",
    }


def _build_model_row(
    model_name,
    seq_len,
    meta,
    backend,
    time_samples,
    comm_ms_samples,
    rounds_samples,
    bytes_samples,
    mae_all,
    nmae_all,
    p99_all,
    max_err_all,
    *,
    key_bytes_1p=None,
    time_offline_s=None,
    cache_info=None,
):
    """Build normalized model metrics row with 12L extrapolation if needed."""
    n_blocks = int(meta["layer_end"]) - int(meta["layer_start"])
    n_layers_full = _FULL_LAYERS.get(model_name, n_blocks)
    measured = n_blocks >= n_layers_full
    rounds_med = int(round(float(np.median(rounds_samples))))
    comm_ms_med = float(np.median(comm_ms_samples))
    bytes_med = float(np.median(bytes_samples))
    comm_d = _normalize_comm_bytes(backend, bytes_med)
    key_b = float(key_bytes_1p) if key_bytes_1p is not None else None
    off_s = float(time_offline_s) if time_offline_s is not None else None
    row = {
        "model_name": model_name,
        "seq_len": seq_len,
        "d_model": 768,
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
        "comm_ms": comm_ms_med,
        "rounds": rounds_med,
        "block_rounds": float(rounds_med) / n_blocks,
        **comm_d,
        "key_bytes_1p": key_b,
        "time_offline_s": off_s,
        "mae_all": mae_all,
        "nmae_all": nmae_all,
        "p99_abs_err_all": p99_all,
        "max_err_all": max_err_all,
        "p99_abs_err": float(np.nanmedian(p99_all)),
        "max_err": float(np.nanmax(max_err_all)),
    }
    if cache_info:
        row.update(cache_info)
    row.update(_summary(time_samples, "time_s"))
    row["block_time_s"] = row["time_s"] / n_blocks
    row.update(_summary(mae_all, "mae"))
    row.update(_summary(nmae_all, "nmae"))
    if measured:
        row.update(
            {
                "total_rounds": rounds_med,
                "total_online_gb_1p": comm_d["online_bytes_1p"] / 1e9,
                "total_online_gb_2p": comm_d["online_bytes_bidir"] / 1e9,
                "total_key_gb_1p": (key_b / 1e9 if key_b is not None else None),
                "total_time_s": row["time_s"],
                "total_time_offline_s": off_s,
            }
        )
    else:
        scale = float(n_layers_full) / float(n_blocks)
        row.update(
            {
                "total_rounds_extrapolated": int(round(rounds_med * scale)),
                "total_online_gb_1p_extrapolated": (
                    comm_d["online_bytes_1p"] * scale / 1e9
                ),
                "total_online_gb_2p_extrapolated": (
                    comm_d["online_bytes_bidir"] * scale / 1e9
                ),
                "total_key_gb_1p_extrapolated": (
                    key_b * scale / 1e9 if key_b is not None else None
                ),
                "total_time_s_extrapolated": row["time_s"] * scale,
                "total_time_offline_s_extrapolated": (
                    off_s * scale if off_s is not None else None
                ),
            }
        )
    return row


def _deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _prepare_artifact_config(root_dir, cfg_name, tmp_dir):
    """Load artifact's own default.yaml <- cfg_name with provider=TFP."""
    import yaml

    cfg_dir = os.path.join(root_dir, "configs")
    with open(os.path.join(cfg_dir, "default.yaml")) as f:
        conf = yaml.safe_load(f) or {}
    if cfg_name != "default.yaml":
        with open(os.path.join(cfg_dir, cfg_name)) as f:
            conf = _deep_merge(conf, yaml.safe_load(f) or {})
    # 2-party spawn uses inline TFP (upstream's default cost model; TTP
    # requires a 3rd dealer rank and breaks upstream communication counters).
    mpc_cfg = conf.setdefault("mpc", {})
    orig_provider = mpc_cfg.get("provider")
    mpc_cfg["provider"] = "TFP"
    overrides = {"mpc.provider": "TFP"} if orig_provider != "TFP" else {}
    out_path = os.path.join(tmp_dir, f"merged_{cfg_name}")
    with open(out_path, "w") as f:
        yaml.safe_dump(conf, f)
    return out_path, overrides


def _worker_process(
    rank,
    world_size,
    env,
    spec,
    root_dir,
    extra_path,
    cfg_path,
    out_path,
):
    os.environ.update(env)
    os.environ["RANK"] = str(rank)
    if spec.get("cuda_devices"):
        devs = spec["cuda_devices"]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(devs[rank % len(devs)])

    my_cpus = None
    cpu_sets = spec.get("cpu_sets")
    if cpu_sets and hasattr(os, "sched_setaffinity"):
        my_cpus = cpu_sets[rank]
        os.sched_setaffinity(0, set(my_cpus))

    n_threads = (
        int(spec["threads"])
        if spec.get("threads")
        else (len(my_cpus) if my_cpus else 0)
    )
    if n_threads > 0:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            os.environ[var] = str(n_threads)

    if extra_path and os.path.isdir(extra_path) and extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    if root_dir and os.path.isdir(root_dir) and root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    if BENCH_DIR not in sys.path:
        sys.path.insert(0, BENCH_DIR)

    import benchmark_prix_vs_crypten as _pvc

    backend = spec["backend"]
    _pvc._apply_baseline_runtime_shims(backend)

    import torch

    if n_threads > 0:
        torch.set_num_threads(n_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    device = spec["device"]
    is_cuda = str(device).startswith(("cuda", "rocm"))
    torch_dev = (
        ("cuda" + str(device)[4:]) if str(device).startswith("rocm") else device
    )

    if backend == "shaft":
        import crypten as fw
        import crypten.communicator as comm
        from crypten.config import cfg

        cfg.load_config(cfg_path)
        fw.init()
        if is_cuda and hasattr(fw, "generators"):
            for gen_map in fw.generators.values():
                gen = gen_map.get(torch.device(torch_dev)) or gen_map.get(
                    torch.device("cuda", 0)
                )
                if gen is not None:
                    gen_map[torch.device("cuda")] = gen
                    gen_map[torch.device("cuda", 0)] = gen
        sys.modules["curl"] = fw
        sys.modules["curl.nn"] = fw.nn
    else:
        import curl as fw
        import curl.communicator as comm
        from curl.config import cfg

        cfg.load_config(cfg_path)
        if not comm.is_initialized():
            fw.init(
                config_file=None,
                party_name=str(rank),
                device=torch.device(torch_dev),
            )
        if is_cuda:
            for gen_map in fw.generators.values():
                gen = gen_map.get(torch.device(torch_dev))
                if gen is not None:
                    gen_map[torch.device("cuda")] = gen
                    gen_map[torch.device("cuda", 0)] = gen

    from examples.llms.models.bert import BertModel

    ckpt = _reg.load_benchmark_checkpoint(spec["model_name"])
    meta = ckpt["meta"]
    seq_len = int(meta["seq_len"])
    n_layers = int(meta["layer_end"]) - int(meta["layer_start"])
    x_np = np.asarray(ckpt["x"], dtype=np.float32)
    y_ref = np.asarray(ckpt["y_ref"], dtype=np.float64)

    raw_m = BertModel(
        vocab_size=30522,
        emb_size=768,
        seq_len=seq_len,
        n_heads=12,
        n_layers=n_layers,
        full=False,
    )
    _reg.apply_checkpoint_weights_pytorch(raw_m, ckpt)
    raw_m.eval()

    # Encrypt model and input once, then run warmup + timed repeats.
    model = raw_m.encrypt(src=0).to(torch_dev)
    model.eval()
    x_enc = fw.cryptensor(
        torch.from_numpy(x_np).to(torch_dev), device=torch_dev
    )

    c = comm.get()
    type(c).set_verbosity(True)

    def _sync():
        if is_cuda:
            torch.cuda.synchronize()

    inline = bool(spec.get("inline", False))
    provider = fw.mpc.get_default_provider()
    cinfo = None
    last_hits = None
    last_misses = None

    with fw.no_grad():
        if not inline:
            cinfo = _pvc.trace_and_fill_tuple_cache(
                provider,
                lambda: model(x_enc),
                barrier=c.barrier,
                sync=lambda _: _sync(),
                cache_dir=spec.get("cache_dir"),
            )

        for _ in range(int(spec["warmup"])):
            ctx = (
                contextlib.nullcontext()
                if inline
                else _pvc.cached_provider_context(
                    provider, cinfo["tuples"], require_zero_misses=True
                )
            )
            with ctx:
                c.barrier()
                _ = model(x_enc)
                _sync()

        time_samples = []
        comm_ms_samples = []
        rounds_samples = []
        bytes_samples = []
        mae_all = []
        nmae_all = []
        p99_all = []
        max_err_all = []

        ref_flat = y_ref.ravel()
        ref_mean = float(np.mean(np.abs(ref_flat)))

        for _ in range(int(spec["repeats"])):
            ctx = (
                contextlib.nullcontext()
                if inline
                else _pvc.cached_provider_context(
                    provider, cinfo["tuples"], require_zero_misses=True
                )
            )
            with ctx as cstats:
                c.barrier()
                c.reset_communication_stats()
                t0 = time.perf_counter()
                y_enc = model(x_enc)
                _sync()
                dt = time.perf_counter() - t0
                comm_ms = float(getattr(c, "comm_time", 0.0)) * 1000.0
                n_rounds = int(getattr(c, "comm_rounds", 0))
                n_bytes = float(getattr(c, "comm_bytes", 0.0))
            if cstats is not None:
                last_hits = int(cstats["hits"])
                last_misses = int(cstats["misses"])

            y_plain = y_enc.get_plain_text().detach().cpu().numpy()
            if rank == 0:
                diff = np.abs(y_plain.astype(np.float64).ravel() - ref_flat)
                finite = bool(np.all(np.isfinite(diff)))
                mae = float(diff.mean()) if finite else float("nan")
                nmae = (
                    (mae / ref_mean if ref_mean > 0.0 else mae)
                    if finite
                    else float("nan")
                )
                p99 = float(np.percentile(diff, 99)) if finite else float("nan")
                merr = float(diff.max()) if finite else float("nan")
                time_samples.append(float(dt))
                comm_ms_samples.append(comm_ms)
                rounds_samples.append(n_rounds)
                bytes_samples.append(n_bytes)
                mae_all.append(mae)
                nmae_all.append(nmae)
                p99_all.append(p99)
                max_err_all.append(merr)

    if rank == 0:
        if inline:
            cache_info = {"cache_mode": "inline"}
        else:
            cache_info = {
                "cache_mode": "cached_online",
                "cache_requests": int(cinfo["n_requests"]),
                "cache_unique_keys": int(cinfo["n_unique_keys"]),
                "cache_unique_bytes_1p": int(cinfo["unique_bytes_1p"]),
                "cache_hits_per_pass": last_hits,
                "cache_misses_per_pass": last_misses,
            }
        row = _build_model_row(
            spec["model_name"],
            seq_len,
            meta,
            backend,
            time_samples,
            comm_ms_samples,
            rounds_samples,
            bytes_samples,
            mae_all,
            nmae_all,
            p99_all,
            max_err_all,
            key_bytes_1p=(None if inline else cinfo["key_bytes_1p"]),
            time_offline_s=(None if inline else cinfo["offline_s"]),
            cache_info=cache_info,
        )
        with open(out_path, "w") as f:
            json.dump(row, f, indent=2)


def run_system(sys_name, args, cuda_devices):
    """Spawn 2-party PyTorch workers for one external system and load JSON."""
    info = SYSTEMS[sys_name]
    backend = info["backend"]
    if backend == "shaft":
        root_dir = args.shaft_root
        extra_path = args.curl_root
    else:
        root_dir = args.curl_root
        extra_path = None

    if not os.path.isdir(root_dir):
        raise RuntimeError(
            f"{sys_name} requires repository at {root_dir}; run "
            f"baselines/common/env.sh clone_pytorch_baselines first"
        )
    if extra_path and not os.path.isdir(extra_path):
        raise RuntimeError(
            f"{sys_name} requires Curl BERT model wrapper at {extra_path}"
        )

    raw_cfg = os.path.join(root_dir, "configs", info["config"])
    if not os.path.isfile(raw_cfg):
        raise RuntimeError(f"config not found: {raw_cfg}")

    cpu_sets = artifact.plan_cpu_sets(2) if str(args.device) == "cpu" else None
    eff_threads = (
        int(args.threads)
        if args.threads
        else (len(cpu_sets[0]) if cpu_sets else 0)
    )

    with tempfile.TemporaryDirectory() as tmp:
        cfg_path, overrides = _prepare_artifact_config(
            root_dir, info["config"], tmp
        )
        out_path = os.path.join(tmp, f"{sys_name}.json")
        env = os.environ.copy()
        env["WORLD_SIZE"] = "2"
        env["RENDEZVOUS"] = f"file://{tmp}/rendezvous-{uuid.uuid4().hex}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        env.setdefault("TP_SOCKET_IFNAME", "lo")

        spec = {
            "backend": backend,
            "device": args.device,
            "model_name": args.model,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "threads": eff_threads,
            "cpu_sets": cpu_sets,
            "cuda_devices": cuda_devices,
            "inline": bool(args.inline),
            "cache_dir": os.path.join(tmp, "tuple_cache"),
        }

        ctx = mp.get_context("spawn")
        procs = []
        for rank in range(2):
            p = ctx.Process(
                target=_worker_process,
                args=(
                    rank,
                    2,
                    env,
                    spec,
                    root_dir,
                    extra_path,
                    cfg_path,
                    out_path,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(
                    f"{sys_name} worker pid={p.pid} failed with {p.exitcode}"
                )
        with open(out_path) as f:
            row = json.load(f)

    trunc_note = info["truncation_note"]
    if args.inline:
        threat_model = f"2PC semi-honest + inline TFP ({trunc_note})"
        provider_lbl = "TFP (inline, upstream default)"
        cache_mode = "inline"
        notes = (
            f"Unmodified {root_dir} with shipped configs/{info['config']}; "
            f"12L BERT-base weights from model_registry ({args.model})."
        )
    else:
        threat_model = (
            f"2PC semi-honest + cached TFP online replay ({trunc_note}; "
            f"cost model)"
        )
        provider_lbl = "TFP (cached online, TupleProvider)"
        cache_mode = "cached_online"
        notes = (
            f"Unmodified {root_dir} with shipped configs/{info['config']}; "
            f"12L BERT-base weights from model_registry ({args.model}); "
            "traced once and filled across all requests, replayed with "
            "per-hit share cloning to prevent in-place corruption."
        )

    meta = artifact.artifact_meta(
        info["title"],
        root_dir,
        threat_model=threat_model,
        ring="Z_2^64",
        frac_bits=16,
        provider=provider_lbl,
        overrides=overrides,
        notes=notes,
    )
    meta.update(
        device=args.device,
        config_file=f"configs/{info['config']}",
        truncation=info["truncation"],
        cache_mode=cache_mode,
        warmup=args.warmup,
        repeats=args.repeats,
        threads=eff_threads,
        pinned_cpu_sets=cpu_sets,
        cuda_devices=cuda_devices,
    )
    return {
        "title": info["title"],
        "system": sys_name,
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
        "--systems",
        default="curl,shaft,crypten",
        help=f"comma-separated subset of {list(SYSTEMS)}",
    )
    ap.add_argument(
        "--model",
        default="bert_base_full",
        help="model_registry checkpoint key (default: bert_base_full)",
    )
    ap.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device: cpu or cuda (default: cpu)",
    )
    ap.add_argument(
        "--gpus",
        default="",
        help="comma-separated GPU IDs for P0,P1 (auto-detects 0,1 or 0,0)",
    )
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="torch.set_num_threads per party (0 = leave default)",
    )
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--ignore-load", action="store_true")
    ap.add_argument(
        "--curl-root",
        default=os.path.join(TP_DIR, "curl"),
        help="path to unmodified jimouris/curl checkout",
    )
    ap.add_argument(
        "--shaft-root",
        default=os.path.join(TP_DIR, "shaft"),
        help="path to unmodified andeskyl/SHAFT checkout",
    )
    ap.add_argument(
        "--inline",
        action="store_true",
        help=(
            "use inline TFP generation instead of CrypTen TupleProvider "
            "cached online replay"
        ),
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="quick sanity run (bert_base_16, warmup=0, repeats=1)",
    )
    ap.add_argument("--out", required=True, help="output JSON path")
    return ap.parse_args(argv)


def main(argv=None):
    """Run requested official PyTorch baselines and write JSON."""
    args = parse_args(argv)
    if args.smoke:
        args.model = "bert_base_16"
        args.warmup = 0
        args.repeats = 1
        args.ignore_load = True

    if not args.ignore_load and args.max_load > 0:
        artifact.check_load(args.max_load)

    req = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in req:
        if s not in SYSTEMS:
            raise SystemExit(
                f"unknown system {s!r}; expected subset of {list(SYSTEMS)}"
            )

    cuda_devices = None
    if str(args.device).startswith("cuda"):
        if args.single_gpu:
            cuda_devices = ["0", "0"]
        elif args.gpus:
            cuda_devices = [
                g.strip() for g in args.gpus.split(",") if g.strip()
            ]
        else:
            ngpu = _detect_gpu_count()
            cuda_devices = ["0", "1"] if ngpu >= 2 else ["0", "0"]

    _reg.ensure_benchmark_checkpoints([args.model])

    variants = {}
    for sys_name in req:
        print(
            f"[external-bert128] running {sys_name} ({args.model}, "
            f"device={args.device}, repeats={args.repeats})...",
            flush=True,
        )
        res = run_system(sys_name, args, cuda_devices)
        variants[f"{sys_name}_official_{args.device}"] = res
        m = res["models"][args.model]
        sfx = "" if m.get("measured", True) else "_extrapolated"
        kv = m.get("total_key_gb_1p" + sfx)
        ov = m.get("total_time_offline_s" + sfx)
        off_str = (
            f"key {kv:5.2f} GB | off {ov:6.2f} s | "
            if kv is not None and ov is not None
            else ""
        )
        print(
            f"[external-bert128] {sys_name:8s}: "
            f"{m['total_rounds' + sfx]:5d} rds | "
            f"{off_str}"
            f"online {m['total_online_gb_1p' + sfx]:6.3f} GB | "
            f"{m['total_time_s' + sfx]:7.2f} s | "
            f"MAE {m['mae']:.2e} | MaxErr {m['max_err']:.2e}",
            flush=True,
        )

    out_doc = {
        "_meta": {
            "script": "benchmarks/benchmark_external_bert128.py",
            "timestamp_utc": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": args.device,
            "cpu": provenance.cpu_model(),
            "gpu": (
                provenance.gpu_model(args.device)
                if str(args.device).startswith(("cuda", "rocm"))
                else None
            ),
            "model": args.model,
            "pytorch_inline": bool(args.inline),
            "PRIX_PIN_CORES": os.environ.get("PRIX_PIN_CORES"),
            "cuda_devices": cuda_devices,
            "prix_git": provenance.git_info(),
        },
        "variants": variants,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(out_doc, f, indent=2)
    os.replace(tmp, args.out)
    print(f"[external-bert128] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

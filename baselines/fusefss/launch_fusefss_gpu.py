#!/usr/bin/env python3
"""GPU launcher and log parser for unmodified FuseFSS (ponyyuhan/FuseFSS).

Runs the paired CUDA binaries built by ``baselines/fusefss/setup_cuda.sh``:
- ``build/gpu_mpc_vendor/sigma`` (``fusefss_official_gpu``)
- ``build/gpu_mpc_upstream/sigma`` (``sigma_official_gpu``)
- optionally ``build/bench_fusefss_gpu --secure --mask-aware``

Supports 2-GPU (``--gpus 0,1``) and single-GPU Colab setups (``--single-gpu``,
or automatic fallback when 1 GPU is visible). Note that upstream
``ezpc_upstream`` / ``EzPC_vendor`` only supports power-of-two sequence lengths.

Usage:
  python baselines/fusefss/launch_fusefss_gpu.py --models bert-base --seq-len 64
  python baselines/fusefss/launch_fusefss_gpu.py --single-gpu --dry-run
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402

TP = os.path.join(BASELINES, "third_party")
FUSEFSS_DIR = os.path.join(TP, "FuseFSS")

MODELS = ("bert-tiny", "bert-base", "bert-large", "gpt2")
VARIANTS = ("fusefss", "sigma")

_RE_TOTAL_TIME_MS = re.compile(
    r"Total\s+Time\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)", re.I
)
_RE_COMM_BYTES = re.compile(
    r"Total\s+Comm(?:unication)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(B|bytes|KB|MB|GB)?",
    re.I,
)
_RE_KEY_SIZE = re.compile(
    r"(?:Key\s+Size|Total\s+Key)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(B|bytes|KB|MB|GB)?",
    re.I,
)
_RE_BENCH_MS = re.compile(
    r"(?:avg|mean|median|eval)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*ms", re.I
)

_UNIT_MULT = {
    "": 1.0,
    "b": 1.0,
    "bytes": 1.0,
    "kb": 1e3,
    "kib": 1024.0,
    "mb": 1e6,
    "mib": float(1 << 20),
    "gb": 1e9,
    "gib": float(1 << 30),
}


def _detect_gpu_count():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, text=True
        )
        return sum(1 for line in out.splitlines() if line.strip())
    except Exception:
        return 0


def _scale_bytes(val_str, unit):
    val = float(val_str)
    return val * _UNIT_MULT.get((unit or "").lower(), 1.0)


def parse_sigma_gpu_log(text):
    """Extract timing, communication (1P & bidir), and key bytes from logs."""
    time_s = None
    for m in _RE_TOTAL_TIME_MS.finditer(text):
        v = float(m.group(1))
        time_s = v if m.group(2).lower() == "s" else v / 1000.0
    comm_bidir = None
    for m in _RE_COMM_BYTES.finditer(text):
        comm_bidir = _scale_bytes(m.group(1), m.group(2))
    key_bytes = None
    for m in _RE_KEY_SIZE.finditer(text):
        key_bytes = _scale_bytes(m.group(1), m.group(2))
    return {
        "time_s": time_s,
        "online_bytes_bidir": comm_bidir,
        "online_bytes_1p": (
            comm_bidir / 2.0 if comm_bidir is not None else None
        ),
        "key_bytes_1p": key_bytes,
    }


def _variant_paths(variant):
    if variant == "fusefss":
        return (
            os.path.join(FUSEFSS_DIR, "build", "gpu_mpc_vendor", "sigma"),
            os.path.join(
                FUSEFSS_DIR,
                "third_party",
                "EzPC_vendor",
                "GPU-MPC",
                "experiments",
                "sigma",
            ),
            "fusefss_official_gpu",
        )
    return (
        os.path.join(FUSEFSS_DIR, "build", "gpu_mpc_upstream", "sigma"),
        os.path.join(
            FUSEFSS_DIR, "ezpc_upstream", "GPU-MPC", "experiments", "sigma"
        ),
        "sigma_official_gpu",
    )


def _model_key(model, seq_len):
    norm = model.replace("-", "_")
    return norm if seq_len == 128 else f"{norm}_{seq_len}"


def _run_model_pair(
    variant,
    model,
    seq_len,
    gpus,
    peer,
    threads,
    repeats,
    timeout,
    dry_run,
):
    bin_path, work_dir, vkey = _variant_paths(variant)
    g0, g1 = gpus
    cmd0 = [bin_path, model, str(seq_len), "0", peer, str(threads)]
    cmd1 = [bin_path, model, str(seq_len), "1", peer, str(threads)]

    if dry_run:
        c0 = " ".join(cmd0)
        c1 = " ".join(cmd1)
        print(f"+ (cd {work_dir} && CUDA_VISIBLE_DEVICES={g0} {c0})")
        print(f"+ (cd {work_dir} && CUDA_VISIBLE_DEVICES={g1} {c1})")
        return vkey, None

    if not os.path.isfile(bin_path):
        raise SystemExit(
            f"FuseFSS GPU binary missing at {bin_path}; run "
            "bash baselines/fusefss/setup_cuda.sh first"
        )
    os.makedirs(os.path.join(work_dir, "output", "P0"), exist_ok=True)
    os.makedirs(os.path.join(work_dir, "output", "P1"), exist_ok=True)

    times = []
    online_1p = []
    online_bidir = []
    key_sizes = []
    for _ in range(repeats):
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": g0}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": g1}
        t0 = time.perf_counter()
        p0 = subprocess.Popen(
            cmd0,
            cwd=work_dir,
            env=env0,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(0.2)
        p1 = subprocess.Popen(
            cmd1,
            cwd=work_dir,
            env=env1,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out0, _ = p0.communicate(timeout=timeout)
        out1, _ = p1.communicate(timeout=timeout)
        wall = time.perf_counter() - t0
        if p0.returncode != 0 or p1.returncode != 0:
            raise RuntimeError(
                f"{variant} GPU {model} s={seq_len} failed "
                f"(rc0={p0.returncode}, rc1={p1.returncode}):\n"
                f"P0:\n{out0[-800:]}\nP1:\n{out1[-800:]}"
            )
        p0_parsed = parse_sigma_gpu_log(out0)
        p1_parsed = parse_sigma_gpu_log(out1)
        t_meas = p0_parsed["time_s"] or p1_parsed["time_s"] or wall
        times.append(t_meas)
        if p0_parsed["online_bytes_1p"] is not None:
            online_1p.append(p0_parsed["online_bytes_1p"])
            online_bidir.append(p0_parsed["online_bytes_bidir"])
        if p0_parsed["key_bytes_1p"] is not None:
            key_sizes.append(p0_parsed["key_bytes_1p"])

    # Delegate detailed output parsing to baselines/sigma/parse_sigma_logs.py if
    # run logs were written to P0/P1 files cleanly inside a temp dir.
    res = {
        "model": model,
        "seq_len": seq_len,
        "time_samples": times,
        "time_s": float(statistics.median(times)),
        "gpus": list(gpus),
        "n_samples": len(times),
    }
    if online_1p:
        res["online_bytes_1p"] = float(statistics.median(online_1p))
        res["online_bytes_bidir"] = float(statistics.median(online_bidir))
    if key_sizes:
        res["key_bytes_1p"] = float(statistics.median(key_sizes))
    return vkey, res


def _run_gate_bench(gpu0, n_elem, iters, dry_run):
    gate_bin = os.path.join(FUSEFSS_DIR, "build", "bench_fusefss_gpu")
    cmd = [
        gate_bin,
        "--n",
        str(n_elem),
        "--iters",
        str(iters),
        "--intervals",
        "16",
        "--degree",
        "3",
        "--helpers",
        "4",
        "--secure",
        "--mask-aware",
    ]
    if dry_run:
        print(f"+ CUDA_VISIBLE_DEVICES={gpu0} {' '.join(cmd)}")
        return None
    if not os.path.isfile(gate_bin):
        return None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu0}
    proc = subprocess.run(
        cmd, env=env, capture_output=True, text=True, check=True
    )
    m = _RE_BENCH_MS.search(proc.stdout)
    return {
        "n_elem": n_elem,
        "iters": iters,
        "time_ms": float(m.group(1)) if m else None,
        "stdout": proc.stdout.strip(),
    }


def _apply_netem(netem, iface, dry_run):
    if not netem:
        return
    if netem == "lan":
        cmd = (
            f"sudo tc qdisc replace dev {iface} "
            "root netem delay 0.5ms rate 1gbit"
        )
    else:
        cmd = (
            f"sudo tc qdisc replace dev {iface} "
            "root netem delay 20ms rate 100mbit"
        )
    print(f"+ {cmd}")
    if not dry_run:
        subprocess.run(cmd, shell=True, check=True)


def _clear_netem(netem, iface, dry_run):
    if not netem:
        return
    cmd = f"sudo tc qdisc del dev {iface} root || true"
    print(f"+ {cmd}")
    if not dry_run:
        subprocess.run(cmd, shell=True, check=False)


def parse_args(argv=None):
    """Parse CLI arguments for the FuseFSS GPU launcher."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--models",
        default="bert-base",
        help=f"comma-separated subset of {MODELS}",
    )
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument(
        "--variants",
        default="fusefss,sigma",
        help=f"comma-separated subset of {VARIANTS}",
    )
    ap.add_argument("--gpus", default="0,1", help="party0,party1 GPU indices")
    ap.add_argument(
        "--single-gpu",
        action="store_true",
        help="run both parties on GPU 0 (same as --gpus 0,0)",
    )
    ap.add_argument("--peer", default="127.0.0.1")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--netem", choices=("", "lan", "wan"), default="")
    ap.add_argument("--iface", default="lo")
    ap.add_argument("--run-gate-bench", action="store_true", default=True)
    ap.add_argument("--skip-gate-bench", action="store_true")
    ap.add_argument("--n-gate", type=int, default=65536)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--out", default=os.path.join(BASELINES, "results", "fusefss_gpu.json")
    )
    return ap.parse_args(argv)


def main(argv=None):
    """Run FuseFSS / SIGMA GPU benchmarks or print dry-run commands."""
    args = parse_args(argv)
    if args.seq_len <= 0 or (args.seq_len & (args.seq_len - 1)) != 0:
        sys.stderr.write(
            f"SIGMA/FuseFSS GPU supports power-of-two seq lengths only "
            f"(got --seq-len={args.seq_len})\n"
        )
        raise SystemExit(2)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}; expected {MODELS}")

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; expected {VARIANTS}")

    gpus_str = "0,0" if args.single_gpu else args.gpus
    if not args.dry_run and not args.single_gpu and gpus_str == "0,1":
        if _detect_gpu_count() == 1:
            sys.stderr.write(
                "[fusefss-gpu] 1 GPU found; falling back to --single-gpu\n"
            )
            gpus_str = "0,0"
    gpus = tuple(g.strip() for g in gpus_str.split(",") if g.strip())
    if len(gpus) != 2:
        raise SystemExit(
            f"--gpus expects two comma-separated IDs, got {gpus_str!r}"
        )

    run_gates = args.run_gate_bench and not args.skip_gate_bench
    out_variants = {}
    _apply_netem(args.netem, args.iface, args.dry_run)
    try:
        for v in variants:
            _, _, vkey = _variant_paths(v)
            out_variants[vkey] = {
                "title": (
                    "FuseFSS Official GPU (ponyyuhan/FuseFSS + GPU-MPC)"
                    if v == "fusefss"
                    else "SIGMA Official GPU (EzPC GPU-MPC via FuseFSS repo)"
                ),
                "models": {},
                "gates": {},
            }
            for m in models:
                _, mres = _run_model_pair(
                    v,
                    m,
                    args.seq_len,
                    gpus,
                    args.peer,
                    args.threads,
                    args.repeats,
                    args.timeout,
                    args.dry_run,
                )
                if mres is not None:
                    mkey = _model_key(m, args.seq_len)
                    out_variants[vkey]["models"][mkey] = mres

        if run_gates:
            gres = _run_gate_bench(gpus[0], args.n_gate, 20, args.dry_run)
            if gres is not None and "fusefss_official_gpu" in out_variants:
                fuse_gates = out_variants["fusefss_official_gpu"]["gates"]
                fuse_gates["bench_fusefss_gpu"] = gres
    finally:
        _clear_netem(args.netem, args.iface, args.dry_run)

    if args.dry_run:
        return

    meta = artifact.artifact_meta(
        "FuseFSS / SIGMA GPU (ponyyuhan/FuseFSS)",
        FUSEFSS_DIR,
        threat_model="2PC semi-honest + trusted dealer",
        ring="Z_2^50 (Z_2^37 for bert-tiny) in uint64",
        frac_bits=12,
        provider="Dealer (upstream SIGMA/FuseFSS GPU)",
        notes=(
            "Upstream FuseFSS GPU bridge; includes batch scalar mask reuse, "
            "unshared dmpf.deltas mask leak for in_bits>16, and dcf.hpp:149 "
            "cutpoint leaf-sign bug unless patched upstream."
        ),
    )
    meta.update(seq_len=args.seq_len, threads=args.threads, gpus=list(gpus))
    out_doc = {"meta": meta, "variants": out_variants}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=os.path.dirname(os.path.abspath(args.out)),
        delete=False,
        prefix=".fusefss_gpu_",
    ) as tf:
        json.dump(out_doc, tf, indent=1, sort_keys=True)
        tmp_path = tf.name
    os.replace(tmp_path, args.out)
    print(f"[fusefss-gpu] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

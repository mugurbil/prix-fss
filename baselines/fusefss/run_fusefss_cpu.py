#!/usr/bin/env python3
"""Official FuseFSS CPU (ponyyuhan/FuseFSS @ 6f8dbbe) scalar gate benchmark.

Runs unmodified FuseFSS C++17 CPU compiler + interval-LUT/DMPF evaluator
(``compile_operator_spec``, ``gen_interval_lut_v2``,
``eval_interval_lut_v2_cpu``) across a dealer process and two online TCP
loopback parties using ``fusefss-cpu-build/bench_fusefss_cpu``
(built by ``baselines/fusefss/setup_cpu.sh``).

Note: Upstream FuseFSS gates ``GpuSecureSufProgram`` (``secure_program.cpp``)
and the Transformer bridge (``fusefss_sigma_bridge.cu``) behind
``#ifdef SUF_HAVE_CUDA``, so CPU benchmarks cover scalar interval-LUT
(``lut16``) and degree-2 polynomial DMPF (``spline``) gates only.

Usage:
  python baselines/fusefss/run_fusefss_cpu.py --variants lut16,spline
"""

import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402

TP = os.path.join(BASELINES, "third_party")
FUSEFSS_DIR = os.path.join(TP, "FuseFSS")
DEFAULT_BIN = os.path.join(TP, "fusefss-cpu-build", "bench_fusefss_cpu")

_erf = np.vectorize(math.erf)

PRIMITIVES = ("gelu", "silu", "exp", "reciprocal", "inv_sqrt")
VARIANTS = ("lut16", "spline")


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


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


def _parse_json_line(text, context):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            obj = json.loads(line)
            if "fusefss_cpu_result" in obj:
                return obj["fusefss_cpu_result"]
    raise RuntimeError(
        f"{context}: missing fusefss_cpu_result JSON:\n{text[-1000:]}"
    )


def _run_one_pass(
    binary,
    gate,
    variant,
    port,
    threads,
    timeout,
    in_arr,
    seed,
    fix_dcf_leaf=False,
):
    n = int(in_arr.size)
    with tempfile.TemporaryDirectory() as tmp:
        key_dir = os.path.join(tmp, "keys")
        os.makedirs(key_dir, exist_ok=True)
        in_file = os.path.join(tmp, "in.bin")
        out_file = os.path.join(tmp, "out.bin")
        np.ascontiguousarray(in_arr, dtype="<f4").ravel().tofile(in_file)

        base = [
            binary,
            "--gate",
            gate,
            "--variant",
            variant,
            "--n",
            str(n),
            "--ip",
            "127.0.0.1",
            "--port",
            str(port),
            "--threads",
            str(threads),
            "--key-dir",
            key_dir,
            "--seed",
            str(seed),
        ]

        dealer_cmd = [*base, "--party", "dealer"]
        if fix_dcf_leaf:
            dealer_cmd.append("--fix-dcf-leaf")
        t0 = time.perf_counter()
        p_d = subprocess.run(
            dealer_cmd,
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        dealer_wall_s = time.perf_counter() - t0
        if p_d.returncode != 0:
            raise RuntimeError(
                f"FuseFSS CPU dealer failed ({p_d.returncode}):\n"
                f"{p_d.stderr[-1000:]}\n{p_d.stdout[-1000:]}"
            )
        d_res = _parse_json_line(p_d.stdout, "dealer")

        p0 = subprocess.Popen(
            [
                *base,
                "--party",
                "0",
                "--in-file",
                in_file,
                "--out-file",
                out_file,
            ],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.05)
        p1 = subprocess.Popen(
            [*base, "--party", "1"],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out0, err0 = p0.communicate(timeout=timeout)
            out1, err1 = p1.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            p0.kill()
            p1.kill()
            p0.wait()
            p1.wait()
            raise RuntimeError(
                f"FuseFSS CPU {gate}/{variant} timed out after {timeout}s"
            ) from exc

        if p0.returncode != 0 or p1.returncode != 0:
            raise RuntimeError(
                f"FuseFSS CPU {gate}/{variant} failed "
                f"(rc0={p0.returncode}, rc1={p1.returncode}):\n"
                f"P0 stderr:\n{err0[-800:]}\nP1 stderr:\n{err1[-800:]}"
            )

        res0 = _parse_json_line(out0, "party0")
        res1 = _parse_json_line(out1, "party1")
        raw_out = np.fromfile(out_file, dtype="<i8")
        out_scale = int(res0["out_scale"])
        got = raw_out.astype(np.float64) / float(1 << out_scale)
        return {
            "time_s": max(res0["eval_ms"], res1["eval_ms"]) / 1000.0,
            "time_offline_s": max(dealer_wall_s, d_res["dealer_ms"] / 1000.0),
            "rounds": int(res0["rounds"]),
            "online_bytes_1p": int(res0["bytes_sent_1p"]),
            "online_bytes_bidir": int(res0["bytes_bidir"]),
            "key_bytes_1p": int(res0["key_bytes_1p"]),
            "single_gate_key_bytes": int(res0["single_gate_key_bytes"]),
            "in_bits": int(res0["in_bits"]),
            "in_scale": int(res0["in_scale"]),
            "out_scale": out_scale,
            "intervals": int(res0["intervals"]),
            "output": got,
        }


def _pick_free_port(port_box, step=4):
    start = port_box[0]
    for candidate in range(start, 65000, step):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            port_box[0] = candidate + step
            return candidate
    port_box[0] += step
    return start


def _benchmark_gate(
    binary,
    gate,
    variant,
    port_box,
    threads,
    timeout,
    warmup,
    repeats,
    in_arr,
    ref,
    base_seed=12648430,
    fix_dcf_leaf=False,
):
    ref_flat = np.asarray(ref, dtype=np.float64).ravel()
    for w in range(warmup):
        port = _pick_free_port(port_box)
        _run_one_pass(
            binary,
            gate,
            variant,
            port,
            threads,
            timeout,
            in_arr,
            base_seed + w,
            fix_dcf_leaf=fix_dcf_leaf,
        )

    time_samples = []
    offline_samples = []
    rounds_samples = []
    bytes_1p_samples = []
    bytes_bidir_samples = []
    key_samples = []
    gate_key_samples = []
    mae_all = []
    mae_interior_all = []
    corrupt_all = []
    max_err_all = []
    last_meta = {}

    for rep in range(repeats):
        port = _pick_free_port(port_box)
        r = _run_one_pass(
            binary,
            gate,
            variant,
            port,
            threads,
            timeout,
            in_arr,
            base_seed + warmup + rep,
            fix_dcf_leaf=fix_dcf_leaf,
        )
        diff = np.abs(r["output"] - ref_flat)
        interior = diff <= 1.0
        mae_int = (
            float(diff[interior].mean())
            if np.any(interior)
            else float(diff.mean())
        )
        time_samples.append(r["time_s"])
        offline_samples.append(r["time_offline_s"])
        rounds_samples.append(r["rounds"])
        bytes_1p_samples.append(r["online_bytes_1p"])
        bytes_bidir_samples.append(r["online_bytes_bidir"])
        key_samples.append(r["key_bytes_1p"])
        gate_key_samples.append(r["single_gate_key_bytes"])
        mae_all.append(float(diff.mean()))
        mae_interior_all.append(mae_int)
        corrupt_all.append(int(np.sum(~interior)))
        max_err_all.append(float(diff.max()))
        last_meta = r

    n = int(in_arr.size)
    st = {
        "n_samples": len(time_samples),
        "n_elem": n,
        "in_bits": last_meta["in_bits"],
        "in_scale": last_meta["in_scale"],
        "out_scale": last_meta["out_scale"],
        "intervals": last_meta["intervals"],
        "time_samples": time_samples,
        "time_offline_samples": offline_samples,
        "rounds": int(statistics.median(rounds_samples)),
        "online_bytes_1p": float(statistics.median(bytes_1p_samples)),
        "online_bytes_bidir": float(statistics.median(bytes_bidir_samples)),
        "key_bytes_1p": float(statistics.median(key_samples)),
        "single_gate_key_bytes": float(statistics.median(gate_key_samples)),
        "key_bytes_per_elem_unreused": float(
            statistics.median(gate_key_samples)
        ),
        "corrupt_elems": int(math.ceil(statistics.median(corrupt_all))),
        "mae_interior": float(statistics.median(mae_interior_all)),
        "mae_all": mae_all,
        "max_err_all": max_err_all,
        "max_err": float(max(max_err_all)),
    }
    st.update(_summary(time_samples, "time_s"))
    st.update(_summary(offline_samples, "time_offline_s"))
    st.update(_summary(mae_all, "mae"))
    st["time_ms"] = st["time_s"] * 1000.0
    st["online_bytes_per_elem"] = st["online_bytes_1p"] / n
    st["key_bytes_per_elem"] = st["key_bytes_1p"] / n
    return st


def parse_args(argv=None):
    """Parse CLI arguments for the FuseFSS CPU benchmark."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--bin", default=DEFAULT_BIN, help="path to bench_fusefss_cpu"
    )
    ap.add_argument(
        "--variants",
        default="lut16,spline",
        help=f"comma-separated subset of {VARIANTS}",
    )
    ap.add_argument(
        "--primitives",
        default="gelu,silu,exp,reciprocal,inv_sqrt",
        help=f"comma-separated subset of {PRIMITIVES}",
    )
    ap.add_argument("--skip-primitives", action="store_true")
    ap.add_argument("--skip-sublayers", action="store_true")
    ap.add_argument(
        "--include-large-spline",
        action="store_true",
        help="also run gelu_128x3072 under scalar-DCF spline on CPU",
    )
    ap.add_argument(
        "--fix-dcf-leaf",
        action="store_true",
        help="apply dealer-side sign fix for upstream dcf.hpp:149 leaf bug",
    )
    ap.add_argument("--n-prim", type=int, default=65536)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=23200)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-load", type=float, default=0.0)
    ap.add_argument(
        "--out", default=os.path.join(BASELINES, "results", "fusefss_cpu.json")
    )
    return ap.parse_args(argv)


def main(argv=None):
    """Run FuseFSS CPU gate benchmarks and write results JSON."""
    args = parse_args(argv)
    artifact.check_load(args.max_load)
    if not os.path.isfile(args.bin):
        raise SystemExit(
            f"FuseFSS CPU binary not found at {args.bin}; run "
            "bash baselines/fusefss/setup_cpu.sh first"
        )

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; expected {VARIANTS}")

    prims = (
        []
        if args.skip_primitives
        else [p.strip() for p in args.primitives.split(",") if p.strip()]
    )
    for p in prims:
        if p not in PRIMITIVES:
            raise SystemExit(f"unknown primitive {p!r}; expected {PRIMITIVES}")

    prim_inputs = {
        "gelu": (
            np.linspace(-3.8, 3.8, args.n_prim, dtype=np.float32),
            lambda x: _gelu(x.astype(np.float64)),
        ),
        "silu": (
            np.linspace(-7.5, 7.5, args.n_prim, dtype=np.float32),
            lambda x: _silu(x.astype(np.float64)),
        ),
        "exp": (
            np.linspace(-15.0, -0.01, args.n_prim, dtype=np.float32),
            lambda x: np.exp(x.astype(np.float64)),
        ),
        "reciprocal": (
            np.linspace(1.0, 30.0, args.n_prim, dtype=np.float32),
            lambda x: 1.0 / x.astype(np.float64),
        ),
        "inv_sqrt": (
            np.linspace(0.1, 15.0, args.n_prim, dtype=np.float32),
            lambda x: 1.0 / np.sqrt(x.astype(np.float64)),
        ),
    }

    port_box = [args.port]
    out_variants = {}

    for v in variants:
        vkey = f"fusefss_{v}_cpu"
        is_lut16 = v == "lut16"
        title_lut = (
            "FuseFSS Official Direct-LUT16 (ponyyuhan/FuseFSS CPU scalar gates)"
        )
        title_sp = (
            "FuseFSS Official DMPF-Spline (ponyyuhan/FuseFSS CPU scalar gates)"
        )
        res = {
            "title": title_lut if is_lut16 else title_sp,
            "primitives": {},
            "sublayers": {},
            "models": {},
        }
        for p in prims:
            x_np, ref_fn = prim_inputs[p]
            st = _benchmark_gate(
                args.bin,
                p,
                v,
                port_box,
                args.threads,
                args.timeout,
                args.warmup,
                args.repeats,
                x_np,
                ref_fn(x_np),
                fix_dcf_leaf=args.fix_dcf_leaf,
            )
            res["primitives"][p] = st
            err_tag = f"MAE {st['mae']:.2e}"
            if st["corrupt_elems"] > 0:
                err_tag += (
                    f" (interior {st['mae_interior']:.2e}, "
                    f"corrupt {st['corrupt_elems']})"
                )
            print(
                f"[fusefss-{v}] {p:10s}: {st['rounds']:2d} rds | "
                f"{st['online_bytes_per_elem']:5.1f} B | "
                f"key {st['key_bytes_per_elem']:7.2f} B/elem "
                f"(unreused {st['key_bytes_per_elem_unreused']:.0f} B) | "
                f"{st['time_ms']:8.2f} ms | {err_tag}",
                flush=True,
            )

        if not args.skip_sublayers and (is_lut16 or args.include_large_spline):
            g_np = (
                np.random.RandomState(42)
                .uniform(-3.5, 3.5, size=(128, 3072))
                .astype(np.float32)
            )
            st_sub = _benchmark_gate(
                args.bin,
                "gelu_128x3072",
                v,
                port_box,
                args.threads,
                args.timeout,
                args.warmup,
                args.repeats,
                g_np,
                _gelu(g_np.astype(np.float64)),
                fix_dcf_leaf=args.fix_dcf_leaf,
            )
            res["sublayers"]["gelu_128x3072"] = st_sub
            print(
                f"[fusefss-{v}] gelu_128x3072: {st_sub['rounds']} rds | "
                f"{st_sub['online_bytes_1p'] / 1e6:.2f} MB | "
                f"{st_sub['time_s']:.3f} s | MAE {st_sub['mae']:.2e}",
                flush=True,
            )

        caveat = (
            "in_bits=16 direct additive table (524 KB/gate, no delta leak); "
            if is_lut16
            else "in_bits=32 degree-2 DMPF (upstream dmpf.deltas is unshared "
            "and leaks input mask r, see baselines/fusefss/mask_leak.cpp; "
            "upstream include/suf/crypto/dcf.hpp:149 checks (s1.lo & 1) "
            "instead of t1 for leaf g, corrupting exact cutpoint hits unless "
            "--fix-dcf-leaf is passed); "
        )
        overrides = {"fix_dcf_leaf": True} if args.fix_dcf_leaf else {}
        v_meta = artifact.artifact_meta(
            "FuseFSS (ponyyuhan/FuseFSS CPU)",
            FUSEFSS_DIR,
            threat_model=(
                "2PC semi-honest + dealer (CPU scalar gates only; upstream "
                "GpuSecureSufProgram/Transformer bridge requires CUDA)"
            ),
            ring="Z_2^16 / Z_2^32 input -> Z_2^64 payload",
            frac_bits=12 if is_lut16 else 40,
            provider="Dealer (per-gate key serialized to disk, batch reuse)",
            overrides=overrides,
            notes=(
                caveat + "Benchmarks compile_operator_spec + "
                "gen_interval_lut_v2 + eval_interval_lut_v2_cpu; "
                "GpuSecureSufProgram reuses 1 scalar mask r across all N "
                "elements of a tensor; 1-round x+r open without separate ARS "
                "truncation."
            ),
        )
        v_meta.update(
            threads=args.threads, n_prim=args.n_prim, repeats=args.repeats
        )
        res["meta"] = v_meta
        out_variants[vkey] = res

    top_meta = artifact.artifact_meta(
        "FuseFSS (ponyyuhan/FuseFSS CPU)",
        FUSEFSS_DIR,
        threat_model=(
            "2PC semi-honest + dealer (CPU scalar gates only; upstream "
            "Transformer bridge is #ifdef SUF_HAVE_CUDA)"
        ),
        ring="Z_2^16 (lut16) / Z_2^32 (spline) -> Z_2^64",
        frac_bits="12 (lut16), 12->40 (spline)",
        provider="Dealer (batch mask reuse per tensor)",
        overrides={"fix_dcf_leaf": True} if args.fix_dcf_leaf else {},
        notes=(
            "Includes fusefss_lut16_cpu and fusefss_spline_cpu scalar gate "
            "benchmarks; see baselines/fusefss/README.md for mask-reuse, "
            "dcf.hpp:149 leaf-sign bug, and in_bits>16 delta-leak notes."
        ),
    )
    top_meta.update(
        threads=args.threads, n_prim=args.n_prim, repeats=args.repeats
    )
    out_doc = {"meta": top_meta, "variants": out_variants}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(out_doc, f, indent=1, sort_keys=True)
    os.replace(tmp, args.out)
    print(f"[fusefss-cpu] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

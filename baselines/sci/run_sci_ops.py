#!/usr/bin/env python3
"""EzPC SCI (CrypTFlow2/SIRNN) operations, from upstream's own test programs.

The programs run unmodified. SCI is dealerless OT-based 2PC and has no
Transformer front end, so this is op-level only: its programs use their own
fixed sizes, bit widths and scales (recorded per op), which are not the shared
op workload.  Compare ops per second and bytes per op, not whole-op times.

    python baselines/sci/run_sci_ops.py --threads 4
"""

import argparse
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402

TP = os.path.join(BASELINES, "third_party")
EZPC = os.path.join(TP, "ezpc")
BIN = os.path.join(TP, "sci-build", "bin")
LIBS = os.path.join(TP, "sci-deps", "root", "usr", "lib", "x86_64-linux-gnu")
NO_THREADS_FLAG = {"truncation-OT", "matmul-OT"}  # these programs reject nt=
PROGRAMS = {  # label -> (binary, source file holding its parameters)
    "Sigmoid": ("sigmoid-OT", "test_ring_sigmoid.cpp"),
    "Tanh": ("tanh-OT", "test_ring_tanh.cpp"),
    "Exp": ("exp-OT", "test_ring_exp.cpp"),
    "Sqrt / InvSqrt": ("sqrt-OT", "test_ring_sqrt.cpp"),
    "ReLU": ("relu-OT", "test_ring_relu.cpp"),
    "Truncation": ("truncation-OT", "test_ring_truncation.cpp"),
    "MatMul": ("matmul-OT", "test_ring_matmul.cpp"),
}
_NUM = r"([0-9][0-9.e+-]*)"


def parse_output(text):
    """Return time (ms), bytes sent and ULP errors from a program's output.

    Whatever the program does not print stays None.
    """

    def find(pattern):
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    return {
        "time_ms": find(r"Time\s*(?:\(ms\))?[:\s]\s*" + _NUM + r"\s*ms")
        or find(r"Time\s*" + _NUM),
        "bytes": find(r"Bytes Sent\s*" + _NUM),
        "max_ulp_err": find(r"Max ULP error:\s*" + _NUM),
        "ops_per_s": find(r"ops/s:\s*" + _NUM),
    }


def source_params(source):
    """Return the constants a test program runs with, read from its source.

    They are not command-line settings.
    """
    with open(os.path.join(EZPC, "SCI", "tests", source)) as f:
        text = f.read()
    return {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r"^int (dim|bw_x|bw_y|s_x|s_y|bw|sf|shift)\s*=\s*(\d+);", text, re.M
        )
    }


def run_program(binary, threads, port, timeout):
    """Run one program's server and client over loopback and parse them."""
    env = dict(os.environ, LD_LIBRARY_PATH=LIBS)
    cmd = [os.path.join(BIN, binary), f"p={port}"] + (
        [] if binary in NO_THREADS_FLAG else [f"nt={threads}"]
    )
    server = subprocess.Popen(
        [*cmd, "r=1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    time.sleep(0.5)
    client = subprocess.Popen(
        [*cmd, "r=2", "ip=127.0.0.1"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out_s, _ = server.communicate(timeout=timeout)
        out_c, _ = client.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        server.kill()
        client.kill()
        return {"ok": False, "error": f"timed out after {timeout}s"}
    if server.returncode or client.returncode:
        return {
            "ok": False,
            "error": f"exit {server.returncode}/{client.returncode}: "
            f"{(out_s + out_c)[-200:]}",
        }
    # only one party checks and prints the ULP error
    parsed = parse_output(out_s + "\n" + out_c)
    return {
        "ok": parsed["time_ms"] is not None,
        **parsed,
        "error": None if parsed["time_ms"] is not None else "no time in output",
    }


def main(argv=None):
    """Run every SCI program and write the results."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--port", type=int, default=32123)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-load", type=float, default=0.0)
    ap.add_argument(
        "--out", default=os.path.join(BASELINES, "results", "sci_ops_cpu.json")
    )
    args = ap.parse_args(argv)
    artifact.check_load(args.max_load)
    ops = {}
    for k, (label, (binary, source)) in enumerate(PROGRAMS.items()):
        runs = [
            run_program(binary, args.threads, args.port + 10 * k, args.timeout)
            for _ in range(args.repeats)
        ]
        good = sorted((r for r in runs if r["ok"]), key=lambda r: r["time_ms"])
        ops[label] = (
            {
                **good[len(good) // 2],
                "median_ms": good[len(good) // 2]["time_ms"],
                "repeats": len(good),
                "params": source_params(source),
            }
            if good
            else runs[0]
        )
        print(f"[sci] {label}: {str(ops[label])[:200]}", flush=True)
    meta = artifact.artifact_meta(
        "EzPC SCI",
        EZPC,
        threat_model="2PC semi-honest (OT-based), no dealer",
        ring="per program (see params)",
        frac_bits="per program (see params)",
        provider="none (no dealer)",
        clean_paths=("SCI/src", "SCI/tests"),
        notes="upstream's test programs; loopback; dimensions and bit widths "
        "are the programs' own",
    )
    meta.update(threads=args.threads, incomplete=False)
    artifact.write_variant(args.out, "sci_ot", meta, ops)


if __name__ == "__main__":
    main()

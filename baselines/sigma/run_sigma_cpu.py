#!/usr/bin/env python3
"""Official SIGMA CPU (EzPC GPU-MPC/ext/sytorch + ext/llama) benchmark.

Runs unmodified SIGMA C++/OpenMP/AES-NI/Eigen protocols across three OS
processes (DEALER, SERVER, CLIENT) over TCP loopback using
``baselines/third_party/sigma-cpu-build/bench_sigma_cpu`` (built by
``baselines/sigma/setup_cpu.sh``).

Usage:
  python baselines/sigma/run_sigma_cpu.py --models bert_base --repeats 5
  python baselines/sigma/run_sigma_cpu.py --primitives gelu,silu --n-prim 65536
"""

import argparse
import functools
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
ROOT = os.path.dirname(BASELINES)
sys.path.insert(0, os.path.join(BASELINES, "common"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import artifact  # noqa: E402
import model_registry as _reg  # noqa: E402

TP = os.path.join(BASELINES, "third_party")
EZPC_DIR = os.path.join(TP, "ezpc")
DEFAULT_BIN = os.path.join(TP, "sigma-cpu-build", "bench_sigma_cpu")

_erf = np.vectorize(math.erf)

PRIMITIVES = ("gelu", "silu", "relu", "ars", "mul", "matmul")

# name -> (op, d_model, heads, ffn_dim, seq_len, n_layers, measured, bw)
MODELS = {
    "bert_tiny": ("bert_tiny", 128, 2, 512, 128, 2, 2, 37),
    "bert_base": ("bert_base", 768, 12, 3072, 128, 12, None, 50),
    "bert_base_16": ("bert_base", 768, 12, 3072, 16, 12, None, 50),
    "bert_base_full": ("bert_base", 768, 12, 3072, 128, 12, 12, 50),
    "bert_large": ("bert_large", 1024, 16, 4096, 128, 24, None, 50),
    "gpt2_64": ("gpt2", 768, 12, 3072, 64, 12, None, 50),
    "gpt2_128": ("gpt2", 768, 12, 3072, 128, 12, None, 50),
}

KEY_LINKS_GBPS = {"lan_10gbps": 10.0, "lan_1gbps": 1.0, "wan_100mbps": 0.1}
RTT_S = {"lan": 2e-4, "wan": 40e-3}


def _model_input_seed(mname):
    base = mname[: -len("_full")] if mname.endswith("_full") else mname
    return 1000 + zlib.crc32(base.encode()) % 1000


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _gelu_new(x):
    x64 = np.asarray(x, dtype=np.float64)
    return (
        0.5
        * x64
        * (
            1.0
            + np.tanh(
                math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * np.power(x64, 3))
            )
        )
    )


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _softmax(x, causal=False):
    x64 = np.asarray(x, dtype=np.float64)
    if causal:
        L = x64.shape[-1]
        mask = np.triu(np.full((L, L), -1e9), k=1)
        x64 = x64 + mask
    e = np.exp(x64 - x64.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _layernorm(x, gamma, beta, eps=1e-5):
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x64 - mu) / np.sqrt(var + eps) * gamma + beta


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


def _build_transformer_weights(kind, n_layers, d, ffn_dim, seed=123):
    """Build deterministic float32 weights in sytorch execution order."""
    rng = np.random.RandomState(seed)

    def u_mat(rows, cols):
        b = 1.0 / math.sqrt(max(1, rows))
        return rng.uniform(-b, b, size=(rows, cols)).astype(np.float32)

    def u_vec(n, fan_in):
        b = 1.0 / math.sqrt(max(1, fan_in))
        return rng.uniform(-b, b, size=(n,)).astype(np.float32)

    layers = []
    flat = []
    for _ in range(n_layers):
        c_attn_w = u_mat(d, 3 * d)
        c_attn_b = u_vec(3 * d, d)
        c_proj_w = u_mat(d, d)
        c_proj_b = u_vec(d, d)
        ln0_a = np.ones((d,), dtype=np.float32)
        ln0_b = np.zeros((d,), dtype=np.float32)
        up_w = u_mat(d, ffn_dim)
        up_b = u_vec(ffn_dim, d)
        down_w = u_mat(ffn_dim, d)
        down_b = u_vec(d, ffn_dim)
        ln1_a = np.ones((d,), dtype=np.float32)
        ln1_b = np.zeros((d,), dtype=np.float32)

        layer = {
            "c_attn_w": c_attn_w,
            "c_attn_b": c_attn_b,
            "c_proj_w": c_proj_w,
            "c_proj_b": c_proj_b,
            "ln0_a": ln0_a,
            "ln0_b": ln0_b,
            "up_w": up_w,
            "up_b": up_b,
            "down_w": down_w,
            "down_b": down_b,
            "ln1_a": ln1_a,
            "ln1_b": ln1_b,
        }
        layers.append(layer)
        if kind == "gpt2":
            # Gpt2Block order: ln0 -> c_attn -> c_proj -> ln1 -> up -> down
            seq_arrs = [
                ln0_a,
                ln0_b,
                c_attn_w,
                c_attn_b,
                c_proj_w,
                c_proj_b,
                ln1_a,
                ln1_b,
                up_w,
                up_b,
                down_w,
                down_b,
            ]
        else:
            # BertBlock order: c_attn -> c_proj -> ln0 -> up -> down -> ln1
            seq_arrs = [
                c_attn_w,
                c_attn_b,
                c_proj_w,
                c_proj_b,
                ln0_a,
                ln0_b,
                up_w,
                up_b,
                down_w,
                down_b,
                ln1_a,
                ln1_b,
            ]
        for a in seq_arrs:
            flat.append(np.ascontiguousarray(a, dtype="<f4").ravel())
    return layers, np.concatenate(flat)


def _eval_transformer_ref(
    kind, x_np, layers, n_heads, eps=1e-5, approx_gelu=False
):
    h = np.asarray(x_np, dtype=np.float64)
    L, d = h.shape
    dh = d // n_heads
    causal = kind == "gpt2"
    act = _gelu_new if approx_gelu else _gelu

    def mha(inp, w):
        qkv = inp @ w["c_attn_w"].astype(np.float64) + w["c_attn_b"].astype(
            np.float64
        )
        q, k, v = (
            qkv[:, i * d : (i + 1) * d]
            .reshape(L, n_heads, dh)
            .transpose(1, 0, 2)
            for i in range(3)
        )
        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(dh)
        probs = _softmax(scores, causal=causal)
        ctx = (probs @ v).transpose(1, 0, 2).reshape(L, d)
        return ctx @ w["c_proj_w"].astype(np.float64) + w["c_proj_b"].astype(
            np.float64
        )

    def ffn(inp, w):
        mid = act(
            inp @ w["up_w"].astype(np.float64) + w["up_b"].astype(np.float64)
        )
        return mid @ w["down_w"].astype(np.float64) + w["down_b"].astype(
            np.float64
        )

    for w in layers:
        if kind == "gpt2":
            h_norm = _layernorm(
                h,
                w["ln0_a"].astype(np.float64),
                w["ln0_b"].astype(np.float64),
                eps=eps,
            )
            h = h + mha(h_norm, w)
            h_norm2 = _layernorm(
                h,
                w["ln1_a"].astype(np.float64),
                w["ln1_b"].astype(np.float64),
                eps=eps,
            )
            h = h + ffn(h_norm2, w)
        else:
            h = _layernorm(
                h + mha(h, w),
                w["ln0_a"].astype(np.float64),
                w["ln0_b"].astype(np.float64),
                eps=eps,
            )
            h = _layernorm(
                h + ffn(h, w),
                w["ln1_a"].astype(np.float64),
                w["ln1_b"].astype(np.float64),
                eps=eps,
            )
    return h


def _parse_json_line(text, context):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            obj = json.loads(line)
            if "sigma_cpu_result" in obj:
                return obj["sigma_cpu_result"]
    raise RuntimeError(
        f"{context}: missing sigma_cpu_result JSON in output:\n{text[-1000:]}"
    )


def _run_one_pass(
    binary,
    op,
    port,
    threads,
    timeout,
    scale=12,
    bw=None,
    n=None,
    seq=None,
    layers=None,
    in_arr=None,
    w_arr=None,
    tmp_dir=None,
    cpu_sets=None,
):
    if tmp_dir:
        os.makedirs(tmp_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        key_dir = os.path.join(tmp, "keys")
        os.makedirs(key_dir, exist_ok=True)
        in_file = os.path.join(tmp, "in.bin")
        w_file = os.path.join(tmp, "w.bin")
        out_file = os.path.join(tmp, "out.bin")
        if in_arr is not None:
            np.ascontiguousarray(in_arr, dtype="<f4").tofile(in_file)
        if w_arr is not None:
            np.ascontiguousarray(w_arr, dtype="<f4").tofile(w_file)

        base = [
            binary,
            "--op",
            op,
            "--ip",
            "127.0.0.1",
            "--port",
            str(port),
            "--threads",
            str(threads),
            "--scale",
            str(scale),
            "--key-dir",
            key_dir,
        ]
        if bw is not None:
            base.extend(["--bw", str(bw)])
        if n is not None:
            base.extend(["--n", str(n)])
        if seq is not None:
            base.extend(["--seq", str(seq)])
        if layers is not None:
            base.extend(["--layers", str(layers)])

        # Party 1: DEALER
        t0 = time.perf_counter()
        p1 = subprocess.run(
            [*base, "--party", "1"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        dealer_wall_s = time.perf_counter() - t0
        if p1.returncode != 0:
            raise RuntimeError(
                f"SIGMA CPU dealer failed ({p1.returncode}):\n"
                f"{p1.stderr[-1000:]}\n{p1.stdout[-1000:]}"
            )
        dealer_res = _parse_json_line(p1.stdout, "dealer")

        # Party 2 (SERVER) & Party 3 (CLIENT)
        srv_cmd = [*base, "--party", "2"]
        if w_arr is not None:
            srv_cmd.extend(["--w-file", w_file])
        cli_cmd = [*base, "--party", "3", "--out-file", out_file]
        if in_arr is not None:
            cli_cmd.extend(["--in-file", in_file])

        child_env = os.environ.copy()
        child_env["OMP_NUM_THREADS"] = str(threads)
        child_env["OMP_PROC_BIND"] = "false"
        pre2 = (
            functools.partial(os.sched_setaffinity, 0, set(cpu_sets[0]))
            if cpu_sets and hasattr(os, "sched_setaffinity")
            else None
        )
        pre3 = (
            functools.partial(os.sched_setaffinity, 0, set(cpu_sets[1]))
            if cpu_sets and hasattr(os, "sched_setaffinity")
            else None
        )

        p2 = subprocess.Popen(
            srv_cmd,
            cwd=tmp,
            env=child_env,
            preexec_fn=pre2,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.1)
        p3 = subprocess.Popen(
            cli_cmd,
            cwd=tmp,
            env=child_env,
            preexec_fn=pre3,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out2, err2 = p2.communicate(timeout=timeout)
            out3, err3 = p3.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            p2.kill()
            p3.kill()
            p2.wait()
            p3.wait()
            raise RuntimeError(
                f"SIGMA CPU {op} timed out after {timeout}s"
            ) from exc

        if p2.returncode != 0 or p3.returncode != 0:
            raise RuntimeError(
                f"SIGMA CPU {op} failed "
                f"(rc2={p2.returncode}, rc3={p3.returncode}):\n"
                f"SERVER stderr:\n{err2[-800:]}\nCLIENT stderr:\n{err3[-800:]}"
            )

        res2 = _parse_json_line(out2, "server")
        res3 = _parse_json_line(out3, "client")
        raw_out = np.fromfile(out_file, dtype="<i8")
        got = raw_out.astype(np.float64) / float(1 << scale)
        return {
            "time_s": max(res2["eval_ms"], res3["eval_ms"]) / 1000.0,
            "time_offline_s": max(
                dealer_wall_s, dealer_res["eval_ms"] / 1000.0
            ),
            "rounds": int(res2["rounds"]),
            "online_bytes_1p": int(res2["bytes_sent_1p"]),
            "online_bytes_bidir": int(res2["bytes_bidir"]),
            "input_online_bytes": int(res3["input_online_bytes"]),
            "key_bytes_1p": int(res3["key_bytes_1p"]),
            "server_key_bytes": int(res3["server_key_bytes"]),
            "client_key_bytes": int(res3["client_key_bytes"]),
            "output": got,
        }


def _pick_free_port(port_box, step=10):
    start = port_box[0]
    for candidate in range(start, 65000, step):
        try:
            with (
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s0,
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s3,
            ):
                s0.bind(("0.0.0.0", candidate))
                s3.bind(("0.0.0.0", candidate + 3))
        except OSError:
            continue
        port_box[0] = candidate + step
        return candidate
    port_box[0] += step
    return start


def _benchmark_item(
    binary,
    op,
    port_box,
    threads,
    timeout,
    warmup,
    repeats,
    ref,
    scale=12,
    bw=None,
    n=None,
    seq=None,
    layers=None,
    in_arr=None,
    w_arr=None,
    tmp_dir=None,
    cpu_sets=None,
):
    ref_flat = np.asarray(ref, dtype=np.float64).ravel()
    ref_mean = float(np.mean(np.abs(ref_flat)))
    for _ in range(warmup):
        port = _pick_free_port(port_box)
        _run_one_pass(
            binary,
            op,
            port,
            threads,
            timeout,
            scale=scale,
            bw=bw,
            n=n,
            seq=seq,
            layers=layers,
            in_arr=in_arr,
            w_arr=w_arr,
            tmp_dir=tmp_dir,
            cpu_sets=cpu_sets,
        )

    time_samples = []
    offline_samples = []
    rounds_samples = []
    bytes_1p_samples = []
    bytes_bidir_samples = []
    key_samples = []
    srv_key_samples = []
    cli_key_samples = []
    mae_all = []
    nmae_all = []
    p99_err_all = []
    max_err_all = []

    for _ in range(repeats):
        port = _pick_free_port(port_box)
        r = _run_one_pass(
            binary,
            op,
            port,
            threads,
            timeout,
            scale=scale,
            bw=bw,
            n=n,
            seq=seq,
            layers=layers,
            in_arr=in_arr,
            w_arr=w_arr,
            tmp_dir=tmp_dir,
            cpu_sets=cpu_sets,
        )
        diff = np.abs(r["output"] - ref_flat)
        mae = float(diff.mean())
        time_samples.append(r["time_s"])
        offline_samples.append(r["time_offline_s"])
        rounds_samples.append(r["rounds"])
        bytes_1p_samples.append(r["online_bytes_1p"])
        bytes_bidir_samples.append(r["online_bytes_bidir"])
        key_samples.append(r["key_bytes_1p"])
        srv_key_samples.append(r["server_key_bytes"])
        cli_key_samples.append(r["client_key_bytes"])
        mae_all.append(mae)
        nmae_all.append(mae / ref_mean if ref_mean > 0.0 else mae)
        p99_err_all.append(float(np.percentile(diff, 99)))
        max_err_all.append(float(diff.max()))

    st = {
        "n_samples": len(time_samples),
        "time_samples": time_samples,
        "time_offline_samples": offline_samples,
        "rounds": int(statistics.median(rounds_samples)),
        "online_bytes_1p": float(statistics.median(bytes_1p_samples)),
        "online_bytes_bidir": float(statistics.median(bytes_bidir_samples)),
        "key_bytes_1p": float(statistics.median(key_samples)),
        "server_key_bytes": float(statistics.median(srv_key_samples)),
        "client_key_bytes": float(statistics.median(cli_key_samples)),
        "mae_all": mae_all,
        "nmae_all": nmae_all,
        "p99_abs_err_all": p99_err_all,
        "p99_abs_err": float(statistics.median(p99_err_all)),
        "max_err_all": max_err_all,
        "max_err": float(max(max_err_all)),
    }
    st.update(_summary(time_samples, "time_s"))
    st.update(_summary(offline_samples, "time_offline_s"))
    st.update(_summary(mae_all, "mae"))
    st.update(_summary(nmae_all, "nmae"))
    return st


def _add_model_totals(st, n_layers, measured):
    st = dict(st)
    st["measured"] = bool(measured)
    if measured:
        st.update(
            {
                "measured_layers": int(measured),
                "block_rounds": st["rounds"] / measured,
                "block_time_s": st["time_s"] / measured,
                "total_rounds": st["rounds"],
                "total_online_gb_1p": st["online_bytes_1p"] / 1e9,
                "total_online_gb_2p": 2 * st["online_bytes_1p"] / 1e9,
                "total_key_gb_1p": st["key_bytes_1p"] / 1e9,
                "total_time_s": st["time_s"],
                "total_time_offline_s": st["time_offline_s"],
            }
        )
        key_total = st["key_bytes_1p"]
        sfx = ""
    else:
        sfx = "_extrapolated"
        st.update(
            {
                "block_rounds": st["rounds"],
                "block_time_s": st["time_s"],
                "total_rounds" + sfx: st["rounds"] * n_layers,
                "total_online_gb_1p" + sfx: (
                    st["online_bytes_1p"] * n_layers / 1e9
                ),
                "total_online_gb_2p" + sfx: (
                    2 * st["online_bytes_1p"] * n_layers / 1e9
                ),
                "total_key_gb_1p" + sfx: st["key_bytes_1p"] * n_layers / 1e9,
                "total_time_s" + sfx: st["time_s"] * n_layers,
                "total_time_offline_s" + sfx: st["time_offline_s"] * n_layers,
            }
        )
        key_total = st["key_bytes_1p"] * n_layers
    st["key_transfer_s" + sfx] = {
        k: key_total * 8 / (g * 1e9) for k, g in KEY_LINKS_GBPS.items()
    }
    st["latency_floor_s" + sfx] = {
        k: st["total_rounds" + sfx] * rtt for k, rtt in RTT_S.items()
    }
    return st


def parse_args(argv=None):
    """Parse CLI arguments for the SIGMA CPU benchmark."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--bin", default=DEFAULT_BIN, help="path to bench_sigma_cpu"
    )
    ap.add_argument(
        "--primitives",
        default="gelu,silu",
        help=f"comma-separated subset of {PRIMITIVES}",
    )
    ap.add_argument("--skip-primitives", action="store_true")
    ap.add_argument("--skip-sublayers", action="store_true")
    ap.add_argument(
        "--models",
        default="bert_base",
        help=f"comma-separated subset of {list(MODELS)} (or '')",
    )
    ap.add_argument("--n-prim", type=int, default=65536)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=23100)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-load", type=float, default=0.0)
    ap.add_argument(
        "--tmp-dir",
        default=None,
        help="directory for temporary key files (useful for ~45 GB 12L keys)",
    )
    ap.add_argument(
        "--out", default=os.path.join(BASELINES, "results", "sigma_cpu.json")
    )
    return ap.parse_args(argv)


def main(argv=None):
    """Run SIGMA CPU benchmarks and write results JSON."""
    args = parse_args(argv)
    artifact.check_load(args.max_load)
    if not os.path.isfile(args.bin):
        raise SystemExit(
            f"SIGMA CPU binary not found at {args.bin}; run "
            "bash baselines/sigma/setup_cpu.sh first"
        )

    prims = (
        []
        if args.skip_primitives
        else [p.strip() for p in args.primitives.split(",") if p.strip()]
    )
    for p in prims:
        if p not in PRIMITIVES:
            raise SystemExit(f"unknown primitive {p!r}; expected {PRIMITIVES}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model {m!r}; expected {list(MODELS)}")

    ckpt_models = list(models)
    if not args.skip_sublayers and "bert_base" not in ckpt_models:
        ckpt_models.append("bert_base")
    _reg.ensure_benchmark_checkpoints(ckpt_models)
    cpu_sets = artifact.plan_cpu_sets(2)

    port_box = [args.port]
    res = {
        "title": "SIGMA Official (EzPC GPU-MPC/ext/sytorch + ext/llama CPU)",
        "primitives": {},
        "sublayers": {},
        "models": {},
    }

    prim_specs = {
        "gelu": (
            "gelu",
            np.linspace(-3.8, 3.8, args.n_prim, dtype=np.float32),
            lambda x: _gelu(x.astype(np.float64)),
            args.n_prim,
        ),
        "silu": (
            "silu",
            np.linspace(-7.5, 7.5, args.n_prim, dtype=np.float32),
            lambda x: _silu(x.astype(np.float64)),
            args.n_prim,
        ),
        "relu": (
            "relu",
            np.linspace(-3.8, 3.8, args.n_prim, dtype=np.float32),
            lambda x: np.maximum(x.astype(np.float64), 0.0),
            args.n_prim,
        ),
        "ars": (
            "ars",
            np.linspace(-3.8, 3.8, args.n_prim, dtype=np.float32),
            lambda x: x.astype(np.float64),
            args.n_prim,
        ),
        "mul": (
            "mul",
            np.concatenate(
                [
                    np.linspace(-2.0, 2.0, args.n_prim, dtype=np.float32),
                    np.linspace(-1.5, 1.5, args.n_prim, dtype=np.float32),
                ]
            ),
            lambda x: (
                x[: args.n_prim].astype(np.float64)
                * x[args.n_prim :].astype(np.float64)
            ),
            args.n_prim,
        ),
        "matmul": (
            "matmul",
            np.concatenate(
                [
                    np.random.RandomState(42)
                    .uniform(-1.0, 1.0, size=(128, 128))
                    .astype(np.float32)
                    .ravel(),
                    np.random.RandomState(43)
                    .uniform(-1.0, 1.0, size=(128, 128))
                    .astype(np.float32)
                    .ravel(),
                ]
            ),
            lambda x: (
                x[: 128 * 128].reshape(128, 128).astype(np.float64)
                @ x[128 * 128 :].reshape(128, 128).astype(np.float64)
            ),
            128,
        ),
    }

    for p in prims:
        op, x_in, ref_fn, n_arg = prim_specs[p]
        st = _benchmark_item(
            args.bin,
            op,
            port_box,
            args.threads,
            args.timeout,
            args.warmup,
            args.repeats,
            ref_fn(x_in),
            n=n_arg,
            in_arr=x_in,
            tmp_dir=args.tmp_dir,
            cpu_sets=cpu_sets,
        )
        n_elem = 128 * 128 if p == "matmul" else args.n_prim
        st["time_ms"] = st["time_s"] * 1000.0
        st["online_bytes_per_elem"] = st["online_bytes_1p"] / n_elem
        st["key_bytes_per_elem"] = st["key_bytes_1p"] / n_elem
        res["primitives"][p] = st
        print(
            f"[sigma-cpu] {p:10s}: {st['rounds']:2d} rds | "
            f"{st['online_bytes_per_elem']:6.1f} B | "
            f"key {st['key_bytes_per_elem']:7.1f} B | "
            f"{st['time_ms']:8.2f} ms | MAE {st['mae']:.2e}",
            flush=True,
        )

    if not args.skip_sublayers:
        ckpt_sub = _reg.load_benchmark_checkpoint("bert_base")
        sub_meta = ckpt_sub["meta"]
        subs = ckpt_sub["sublayers"]

        g_np = np.asarray(subs["sub_gelu_in"], dtype=np.float32).reshape(
            128, 3072
        )
        res["sublayers"]["gelu_128x3072"] = _benchmark_item(
            args.bin,
            "gelu_128x3072",
            port_box,
            args.threads,
            args.timeout,
            args.warmup,
            args.repeats,
            _gelu(g_np.astype(np.float64)),
            in_arr=g_np,
            tmp_dir=args.tmp_dir,
            cpu_sets=cpu_sets,
        )
        res["sublayers"]["gelu_128x3072"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["gelu_128x3072"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        print(
            f"[sigma-cpu] gelu_128x3072     : "
            f"{res['sublayers']['gelu_128x3072']['rounds']} rds | "
            f"{res['sublayers']['gelu_128x3072']['time_s']:.3f} s | "
            f"NMAE {res['sublayers']['gelu_128x3072']['nmae']:.2e}",
            flush=True,
        )

        s_np = np.asarray(subs["sub_softmax_in"], dtype=np.float32).reshape(
            12 * 128, 128
        )
        res["sublayers"]["softmax_12x128x128"] = _benchmark_item(
            args.bin,
            "softmax_12x128x128",
            port_box,
            args.threads,
            args.timeout,
            args.warmup,
            args.repeats,
            _softmax(s_np),
            in_arr=s_np,
            tmp_dir=args.tmp_dir,
            cpu_sets=cpu_sets,
        )
        res["sublayers"]["softmax_12x128x128"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["softmax_12x128x128"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        print(
            f"[sigma-cpu] softmax_12x128x128: "
            f"{res['sublayers']['softmax_12x128x128']['rounds']} rds | "
            f"{res['sublayers']['softmax_12x128x128']['time_s']:.3f} s | "
            f"NMAE {res['sublayers']['softmax_12x128x128']['nmae']:.2e}",
            flush=True,
        )

        l_np = np.asarray(subs["sub_ln_in"], dtype=np.float32).reshape(128, 768)
        ln_w = np.asarray(subs["sub_ln_w"], dtype=np.float32)
        ln_b = np.asarray(subs["sub_ln_b"], dtype=np.float32)
        ln_wb = np.concatenate([ln_w, ln_b])
        res["sublayers"]["layernorm_128x768"] = _benchmark_item(
            args.bin,
            "layernorm_128x768",
            port_box,
            args.threads,
            args.timeout,
            args.warmup,
            args.repeats,
            _layernorm(
                l_np,
                ln_w.astype(np.float64),
                ln_b.astype(np.float64),
                eps=float(sub_meta["eps"]),
            ),
            in_arr=l_np,
            w_arr=ln_wb,
            tmp_dir=args.tmp_dir,
            cpu_sets=cpu_sets,
        )
        res["sublayers"]["layernorm_128x768"]["checkpoint"] = sub_meta["repo"]
        res["sublayers"]["layernorm_128x768"]["checkpoint_layer"] = int(
            sub_meta["layer_start"]
        )
        print(
            f"[sigma-cpu] layernorm_128x768 : "
            f"{res['sublayers']['layernorm_128x768']['rounds']} rds | "
            f"{res['sublayers']['layernorm_128x768']['time_s']:.3f} s | "
            f"NMAE {res['sublayers']['layernorm_128x768']['nmae']:.2e}",
            flush=True,
        )

    for mname in models:
        op, d, n_heads, ffn_dim, seq_len, n_layers, measured, bw = MODELS[mname]
        run_layers = measured if measured else 1
        kind = "gpt2" if op == "gpt2" else "bert"
        ckpt_meta = None
        if _reg.has_benchmark_checkpoint(mname):
            ckpt = _reg.load_benchmark_checkpoint(mname)
            ckpt_meta = dict(ckpt["meta"])
            w_layers, w_flat = _reg.pack_sytorch_weights(ckpt)
            x_np = np.asarray(ckpt["x"][0], dtype=np.float32)
            eps = float(ckpt_meta["eps"])
            ref = _eval_transformer_ref(
                kind,
                x_np,
                w_layers,
                n_heads,
                eps=eps,
                approx_gelu=(kind == "gpt2"),
            )
            y_ref = np.asarray(ckpt["y_ref"][0], dtype=np.float64)
            rel = float(
                np.abs(ref - y_ref).max()
                / max(float(np.abs(y_ref).max()), 1e-12)
            )
            assert rel < 2e-5, (
                f"{mname} SIGMA plaintext parity drift {rel:.3e} >= 2e-5"
            )
        else:
            w_layers, w_flat = _build_transformer_weights(
                kind, run_layers, d, ffn_dim
            )
            x_np = (
                np.random.RandomState(_model_input_seed(mname))
                .normal(0.0, 0.5, size=(seq_len, d))
                .astype(np.float32)
            )
            ref = _eval_transformer_ref(kind, x_np, w_layers, n_heads)
        st = _benchmark_item(
            args.bin,
            op,
            port_box,
            args.threads,
            args.timeout,
            args.warmup,
            args.repeats,
            ref,
            bw=bw,
            seq=seq_len,
            layers=run_layers,
            in_arr=x_np,
            w_arr=w_flat,
            tmp_dir=args.tmp_dir,
            cpu_sets=cpu_sets,
        )
        st.update(
            {
                "seq_len": seq_len,
                "d_model": d,
                "n_layers": n_layers,
                "bw": bw,
                "scale": 12,
                "input_seed": (
                    None if ckpt_meta is not None else _model_input_seed(mname)
                ),
            }
        )
        if ckpt_meta is not None:
            st["checkpoint"] = ckpt_meta["repo"]
            st["checkpoint_layer"] = int(ckpt_meta["layer_start"])
            if int(ckpt_meta["layer_end"]) - int(ckpt_meta["layer_start"]) > 1:
                st["checkpoint_layers"] = [
                    int(ckpt_meta["layer_start"]),
                    int(ckpt_meta["layer_end"]),
                ]
        res["models"][mname] = _add_model_totals(st, n_layers, measured)
        sfx = "" if measured else "_extrapolated"
        m_row = res["models"][mname]
        print(
            f"[sigma-cpu] {mname:14s}: "
            f"{m_row['total_rounds' + sfx]:5d} rds | "
            f"online {m_row['total_online_gb_1p' + sfx]:6.3f} GB | "
            f"key {m_row['total_key_gb_1p' + sfx]:7.3f} GB | "
            f"{m_row['total_time_s' + sfx]:7.2f} s | "
            f"NMAE {m_row['nmae']:.2e} (MAE {m_row['mae']:.2e})",
            flush=True,
        )

    meta = artifact.artifact_meta(
        "SIGMA (sytorch/LLAMA CPU)",
        EZPC_DIR,
        threat_model="2PC semi-honest + trusted dealer (FSS keys)",
        ring="Z_2^50 (bw=37 for bert_tiny) in uint64",
        frac_bits=12,
        provider="Dealer (offline key file preloaded to RAM)",
        clean_paths=("GPU-MPC",),
        notes=(
            "Runs unmodified GPU-MPC/ext/sytorch + ext/llama LlamaTransformer "
            "over TCP loopback; AES-NI PRG; online_bytes_1p = bytesSent "
            "during forward pass."
        ),
    )
    meta.update(
        threads=args.threads,
        pinned_cpu_sets=cpu_sets,
        n_prim=args.n_prim,
        repeats=args.repeats,
    )
    out_doc = {
        "meta": meta,
        "variants": {"sigma_official_cpu": {**res, "meta": meta}},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(out_doc, f, indent=1, sort_keys=True)
    os.replace(tmp, args.out)
    print(f"[sigma-cpu] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

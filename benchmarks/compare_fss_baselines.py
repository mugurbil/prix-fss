#!/usr/bin/env python3
"""Side-by-side comparison of PriX vs. official SIGMA and FuseFSS baselines.

Supports both ``--device cpu`` (PriX ``fss,fusefss,sigma,sigma_paper``,
``run_sigma_cpu.py``, and ``run_fusefss_cpu.py``) and ``--device cuda``
(PriX CUDA modes, ``launch_sigma.sh``, and ``launch_fusefss_gpu.py``).

Usage:
  JAX_PLATFORMS=cpu .venv/bin/python benchmarks/compare_fss_baselines.py --smoke
  python benchmarks/compare_fss_baselines.py --device cuda --single-gpu
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
BASELINES_DIR = os.path.join(REPO_ROOT, "baselines")
TP = os.path.join(BASELINES_DIR, "third_party")

PRIX_MODELS = {
    "bert_base",
    "bert_base_16",
    "bert_base_full",
    "bert_large",
    "gpt2_64",
    "gpt2_128",
    "gemma3_270m",
    "gemma2_2b",
    "qwen3_06b",
    "smollm2_135m",
    "vit_b16",
    "moonlight_moe",
}

MODEL_TO_GPU_SPEC = {
    "bert_tiny": ("bert-tiny", 128),
    "bert_base": ("bert-base", 128),
    "bert_base_16": ("bert-base", 16),
    "bert_base_full": ("bert-base", 128),
    "bert_large": ("bert-large", 128),
    "gpt2_64": ("gpt2", 64),
    "gpt2_128": ("gpt2", 128),
}


def _extract_model_metrics(entry):
    if not isinstance(entry, dict):
        return None
    if "measured" in entry:
        sfx = "" if entry.get("measured") else "_extrapolated"
        rounds = entry.get("total_rounds" + sfx, entry.get("rounds"))
        online_gb = entry.get("total_online_gb_1p" + sfx)
        key_gb = entry.get("total_key_gb_1p" + sfx)
        time_s = entry.get("total_time_s" + sfx, entry.get("time_s"))
        online_1p = (
            online_gb * 1e9
            if online_gb is not None
            else entry.get("online_bytes_1p")
        )
        key_1p = (
            key_gb * 1e9 if key_gb is not None else entry.get("key_bytes_1p")
        )
        return {
            "rounds": rounds,
            "online_bytes_1p": online_1p,
            "key_bytes_1p": key_1p,
            "time_s": time_s,
            "mae": entry.get("mae"),
            "mae_interior": entry.get("mae_interior"),
            "corrupt_elems": int(entry.get("corrupt_elems", 0) or 0),
        }
    online_1p = entry.get("online_bytes_1p")
    if online_1p is None and entry.get("online_comm_bytes_P0") is not None:
        # Upstream GPU-MPC Total Comm logs sum bytesSent + bytesReceived.
        online_1p = float(entry["online_comm_bytes_P0"]) / 2.0
    key_1p = entry.get("key_bytes_1p", entry.get("key_bytes_P0"))
    time_s = entry.get("time_s", entry.get("online_time_s"))
    if time_s is None and entry.get("online_time_ms") is not None:
        time_s = float(entry["online_time_ms"]) / 1000.0
    return {
        "rounds": entry.get("rounds"),
        "online_bytes_1p": online_1p,
        "key_bytes_1p": key_1p,
        "time_s": time_s,
        "mae": entry.get("mae"),
        "mae_interior": entry.get("mae_interior"),
        "corrupt_elems": int(entry.get("corrupt_elems", 0) or 0),
    }


def _collect_prix_rows(prix_doc):
    if not prix_doc:
        return []
    variants = prix_doc.get("variants", prix_doc)
    rows = []
    for vname, body in variants.items():
        if not isinstance(body, dict) or vname.startswith("_"):
            continue
        for p, st in (body.get("primitives") or {}).items():
            rows.append(
                {
                    "section": "primitive",
                    "workload": p,
                    "system": f"prix:{vname}",
                    "variant": vname,
                    "rounds": st.get("rounds"),
                    "online_bytes_1p": st.get("online_bytes_1p"),
                    "online_bytes_per_elem": st.get("online_bytes_per_elem"),
                    "key_bytes_1p": st.get("key_bytes_1p"),
                    "key_bytes_per_elem": st.get("key_bytes_per_elem"),
                    "time_s": st.get("time_s"),
                    "time_ms": st.get("time_ms"),
                    "mae": st.get("mae"),
                    "mae_interior": None,
                    "corrupt_elems": 0,
                    "note": "",
                }
            )
        for s, st in (body.get("sublayers") or {}).items():
            rows.append(
                {
                    "section": "sublayer",
                    "workload": s,
                    "system": f"prix:{vname}",
                    "variant": vname,
                    "rounds": st.get("rounds"),
                    "online_bytes_1p": st.get("online_bytes_1p"),
                    "key_bytes_1p": st.get("key_bytes_1p"),
                    "time_s": st.get("time_s"),
                    "mae": st.get("mae"),
                    "mae_interior": None,
                    "corrupt_elems": 0,
                    "note": "",
                }
            )
        for m, st in (body.get("models") or {}).items():
            mm = _extract_model_metrics(st)
            if mm:
                rows.append(
                    {
                        "section": "model",
                        "workload": m,
                        "system": f"prix:{vname}",
                        "variant": vname,
                        "note": (
                            "extrapolated"
                            if not st.get("measured", True)
                            else "measured"
                        ),
                        **mm,
                    }
                )
    return rows


def _collect_baseline_rows(doc, prefix):
    if not doc:
        return []
    rows = []
    variants = doc.get("variants") or {}
    for vname, body in variants.items():
        if not isinstance(body, dict):
            continue
        for p, st in (body.get("primitives") or {}).items():
            corrupt = int(st.get("corrupt_elems", 0) or 0)
            note = (
                f"corrupt={corrupt} (dcf.hpp:149)"
                if corrupt > 0
                else ("batch-reuse" if "fusefss" in vname else "")
            )
            rows.append(
                {
                    "section": "primitive",
                    "workload": p,
                    "system": f"{prefix}:{vname}",
                    "variant": vname,
                    "rounds": st.get("rounds"),
                    "online_bytes_1p": st.get("online_bytes_1p"),
                    "online_bytes_per_elem": st.get("online_bytes_per_elem"),
                    "key_bytes_1p": st.get("key_bytes_1p"),
                    "key_bytes_per_elem": st.get("key_bytes_per_elem"),
                    "key_bytes_per_elem_unreused": st.get(
                        "key_bytes_per_elem_unreused"
                    ),
                    "time_s": st.get("time_s"),
                    "time_ms": st.get("time_ms"),
                    "mae": st.get("mae"),
                    "mae_interior": st.get("mae_interior"),
                    "corrupt_elems": corrupt,
                    "note": note,
                }
            )
        for s, st in (body.get("sublayers") or {}).items():
            rows.append(
                {
                    "section": "sublayer",
                    "workload": s,
                    "system": f"{prefix}:{vname}",
                    "variant": vname,
                    "rounds": st.get("rounds"),
                    "online_bytes_1p": st.get("online_bytes_1p"),
                    "key_bytes_1p": st.get("key_bytes_1p"),
                    "time_s": st.get("time_s"),
                    "mae": st.get("mae"),
                    "mae_interior": st.get("mae_interior"),
                    "corrupt_elems": int(st.get("corrupt_elems", 0) or 0),
                    "note": "",
                }
            )
        for m, st in (body.get("models") or {}).items():
            mm = _extract_model_metrics(st)
            if mm:
                rows.append(
                    {
                        "section": "model",
                        "workload": m,
                        "system": f"{prefix}:{vname}",
                        "variant": vname,
                        "note": "",
                        **mm,
                    }
                )

    for run_tag, run_body in (doc.get("runs") or {}).items():
        if not isinstance(run_body, dict):
            continue
        m_name = run_tag.split("_s")[0].replace("-", "_")
        seq_part = ""
        if "_s" in run_tag:
            tail = run_tag.split("_s", 1)[1].split("_")[0]
            if tail.isdigit() and int(tail) != 128:
                seq_part = f"_{tail}"
        workload = f"{m_name}{seq_part}"
        for vname, st in (run_body.get("variants") or {}).items():
            mm = _extract_model_metrics(st)
            if mm:
                rows.append(
                    {
                        "section": "model",
                        "workload": workload,
                        "system": f"{prefix}:{vname}",
                        "variant": vname,
                        "note": "bidir/2=1P",
                        **mm,
                    }
                )
    return rows


def normalize_comparison_rows(
    prix_doc=None, sigma_doc=None, fusefss_doc=None, device="cpu"
):
    """Normalize PriX, official SIGMA, and official FuseFSS results.

    Converts GPU bidirectional ``online_comm_bytes_P0`` to directional 1-party
    bytes (``/ 2``) and standardizes timing and error fields across backends.
    """
    rows = []
    rows.extend(_collect_prix_rows(prix_doc))
    rows.extend(_collect_baseline_rows(sigma_doc, "official"))
    rows.extend(_collect_baseline_rows(fusefss_doc, "official"))
    for row in rows:
        row["device"] = device
    return rows


def _fmt_bytes(val):
    if val is None:
        return "-"
    v = float(val)
    if v >= 1e9:
        return f"{v / 1e9:.3f} GB"
    if v >= 1e6:
        return f"{v / 1e6:.2f} MB"
    if v >= 1e3:
        return f"{v / 1e3:.2f} KB"
    return f"{v:.1f} B"


def _fmt_err(row):
    mae = row.get("mae")
    if mae is None:
        return "-"
    corrupt = row.get("corrupt_elems", 0) or 0
    if corrupt > 0 and row.get("mae_interior") is not None:
        return f"{mae:.2e} (int {row['mae_interior']:.2e}, {corrupt} bad)"
    return f"{mae:.2e}"


def format_comparison_table(rows):
    """Format normalized comparison rows into Markdown tables with caveats."""
    if not rows:
        return "No comparison rows available."
    sections = ("primitive", "sublayer", "model")
    out_lines = []
    for sec in sections:
        sec_rows = [r for r in rows if r.get("section") == sec]
        if not sec_rows:
            continue
        dev = sec_rows[0].get("device", "")
        out_lines.append(f"\n### {sec.capitalize()}s ({dev})")
        if sec == "primitive":
            out_lines.append(
                "| Workload | System | Rounds | Online/elem | "
                "Key/elem | Time | MAE |"
            )
            out_lines.append("|---|---|---:|---:|---:|---:|---|")
            key_fn = lambda x: (x["workload"], x["system"])  # noqa: E731
            for r in sorted(sec_rows, key=key_fn):
                rds = str(r["rounds"]) if r.get("rounds") is not None else "-"
                on_b = (
                    f"{r['online_bytes_per_elem']:.1f} B"
                    if r.get("online_bytes_per_elem") is not None
                    else _fmt_bytes(r.get("online_bytes_1p"))
                )
                key_b = (
                    f"{r['key_bytes_per_elem']:.1f} B"
                    if r.get("key_bytes_per_elem") is not None
                    else _fmt_bytes(r.get("key_bytes_1p"))
                )
                if r.get("key_bytes_per_elem_unreused") is not None:
                    key_b += (
                        f" (1g={_fmt_bytes(r['key_bytes_per_elem_unreused'])})"
                    )
                t_str = (
                    f"{r['time_ms']:.2f} ms"
                    if r.get("time_ms") is not None
                    else (
                        f"{r['time_s'] * 1000:.2f} ms"
                        if r.get("time_s") is not None
                        else "-"
                    )
                )
                out_lines.append(
                    f"| {r['workload']} | {r['system']} | {rds} | {on_b} | "
                    f"{key_b} | {t_str} | {_fmt_err(r)} |"
                )
        else:
            out_lines.append(
                "| Workload | System | Rounds | Online 1P | "
                "Key 1P | Time | MAE |"
            )
            out_lines.append("|---|---|---:|---:|---:|---:|---|")
            key_fn = lambda x: (x["workload"], x["system"])  # noqa: E731
            for r in sorted(sec_rows, key=key_fn):
                rds = str(r["rounds"]) if r.get("rounds") is not None else "-"
                t_str = (
                    f"{r['time_s']:.3f} s"
                    if r.get("time_s") is not None
                    else "-"
                )
                out_lines.append(
                    f"| {r['workload']} | {r['system']} | {rds} | "
                    f"{_fmt_bytes(r.get('online_bytes_1p'))} | "
                    f"{_fmt_bytes(r.get('key_bytes_1p'))} | {t_str} | "
                    f"{_fmt_err(r)} |"
                )

    out_lines.append("\nNotes:")
    out_lines.append(
        "- PriX presets run on 64-bit rings (Z_2^64, f=16), whereas official "
        "SIGMA runs on Z_2^50 (Z_2^37 for bert_tiny) with f=12."
    )
    out_lines.append(
        "- Official FuseFSS CPU covers scalar interval-LUT/DMPF gates only "
        "(upstream Transformer bridge requires CUDA), reuses 1 scalar mask "
        "per tensor, leaks r on in_bits>16 via unshared dmpf.deltas "
        "(baselines/fusefss/mask_leak.cpp), and exhibits upstream dcf.hpp:149 "
        "leaf-sign corruption on exact cutpoint hits unless --fix-dcf-leaf."
    )
    return "\n".join(out_lines)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _ensure_cpu_setups(run_sigma, run_fusefss, auto_setup):
    sigma_bin = os.path.join(TP, "sigma-cpu-build", "bench_sigma_cpu")
    fuse_bin = os.path.join(TP, "fusefss-cpu-build", "bench_fusefss_cpu")
    if run_sigma and not os.path.isfile(sigma_bin):
        if not auto_setup:
            raise SystemExit(
                f"SIGMA CPU binary missing at {sigma_bin}; run "
                "bash baselines/sigma/setup_cpu.sh (or pass --auto-setup)"
            )
        subprocess.run(
            ["bash", os.path.join(BASELINES_DIR, "sigma", "setup_cpu.sh")],
            check=True,
        )
    if run_fusefss and not os.path.isfile(fuse_bin):
        if not auto_setup:
            raise SystemExit(
                f"FuseFSS CPU binary missing at {fuse_bin}; run "
                "bash baselines/fusefss/setup_cpu.sh (or pass --auto-setup)"
            )
        subprocess.run(
            ["bash", os.path.join(BASELINES_DIR, "fusefss", "setup_cpu.sh")],
            check=True,
        )


def _ensure_cuda_setups(run_sigma, run_fusefss, auto_setup):
    sigma_bin = os.path.join(
        TP, "ezpc", "GPU-MPC", "experiments", "sigma", "sigma"
    )
    fuse_bin = os.path.join(TP, "FuseFSS", "build", "gpu_mpc_vendor", "sigma")
    if run_sigma and not os.path.isfile(sigma_bin):
        if not auto_setup:
            raise SystemExit(
                f"SIGMA GPU binary missing at {sigma_bin}; run "
                "bash baselines/sigma/setup_cuda.sh (or pass --auto-setup)"
            )
        subprocess.run(
            ["bash", os.path.join(BASELINES_DIR, "sigma", "setup_cuda.sh")],
            check=True,
        )
    if run_fusefss and not os.path.isfile(fuse_bin):
        if not auto_setup:
            raise SystemExit(
                f"FuseFSS GPU binary missing at {fuse_bin}; run "
                "bash baselines/fusefss/setup_cuda.sh (or pass --auto-setup)"
            )
        subprocess.run(
            ["bash", os.path.join(BASELINES_DIR, "fusefss", "setup_cuda.sh")],
            check=True,
        )


def parse_args(argv=None):
    """Parse CLI arguments for side-by-side PriX vs. SIGMA/FuseFSS runs."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--modes", default="fss,fusefss,sigma,sigma_paper")
    ap.add_argument("--models", default=None)
    ap.add_argument("--primitives", default="gelu,silu,exp,reciprocal,inv_sqrt")
    ap.add_argument("--n-prim", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--single-gpu", action="store_true")
    ap.add_argument("--auto-setup", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-sublayers", action="store_true")
    ap.add_argument("--skip-prix", action="store_true")
    ap.add_argument("--skip-sigma", action="store_true")
    ap.add_argument("--skip-fusefss", action="store_true")
    ap.add_argument("--fix-dcf-leaf", action="store_true")
    ap.add_argument("--prix-json", default=None)
    ap.add_argument("--sigma-json", default=None)
    ap.add_argument("--fusefss-json", default=None)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    """Run requested PriX and baseline benchmarks and write comparison JSON."""
    args = parse_args(argv)
    n_prim = (
        args.n_prim
        if args.n_prim is not None
        else (256 if args.smoke else 65536)
    )
    repeats = (
        args.repeats if args.repeats is not None else (1 if args.smoke else 5)
    )
    models_str = (
        args.models
        if args.models is not None
        else ("bert_base_16" if args.smoke else "bert_base")
    )
    skip_sublayers = args.skip_sublayers or args.smoke
    out_path = args.out
    if out_path is None:
        out_path = (
            "/tmp/compare_fss_smoke.json"
            if args.smoke
            else os.path.join(
                BENCH_DIR, "results", f"compare_fss_{args.device}.json"
            )
        )

    model_list = [m.strip() for m in models_str.split(",") if m.strip()]
    prix_models = [m for m in model_list if m in PRIX_MODELS]
    prim_list = [p.strip() for p in args.primitives.split(",") if p.strip()]
    sigma_set = {"gelu", "silu", "relu", "ars", "mul", "matmul"}
    fuse_set = {"gelu", "silu", "exp", "reciprocal", "inv_sqrt"}
    sigma_prims = [p for p in prim_list if p in sigma_set]
    fuse_prims = [p for p in prim_list if p in fuse_set]

    child_env = dict(os.environ)
    if args.device == "cpu":
        child_env["JAX_PLATFORMS"] = "cpu"
    else:
        child_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        child_env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"

    run_prix = not args.skip_prix and args.prix_json is None
    run_sigma = not args.skip_sigma and args.sigma_json is None
    run_fusefss = not args.skip_fusefss and args.fusefss_json is None

    if args.device == "cpu":
        _ensure_cpu_setups(run_sigma, run_fusefss, args.auto_setup)
    else:
        _ensure_cuda_setups(run_sigma, run_fusefss, args.auto_setup)

    with tempfile.TemporaryDirectory() as tmp:
        prix_json = args.prix_json
        sigma_json = args.sigma_json
        fuse_json = args.fusefss_json

        if run_prix:
            prix_json = os.path.join(tmp, "prix.json")
            cmd = [
                sys.executable,
                os.path.join(BENCH_DIR, "benchmark_fss_modes.py"),
                "--device",
                args.device,
                "--modes",
                args.modes,
                "--models",
                ",".join(prix_models),
                "--n-prim",
                str(n_prim),
                "--repeats",
                str(repeats),
                "--online-only",
                "--ignore-load",
                "--out",
                prix_json,
            ]
            if prim_list:
                cmd.extend(["--primitives", ",".join(prim_list)])
            else:
                cmd.append("--skip-primitives")
            if skip_sublayers:
                cmd.append("--skip-sublayers")
            subprocess.run(cmd, env=child_env, check=True)

        if run_sigma:
            sigma_json = os.path.join(tmp, "sigma.json")
            if args.device == "cpu":
                cmd = [
                    sys.executable,
                    os.path.join(BASELINES_DIR, "sigma", "run_sigma_cpu.py"),
                    "--n-prim",
                    str(n_prim),
                    "--warmup",
                    "0" if args.smoke else "1",
                    "--repeats",
                    str(repeats),
                    "--threads",
                    str(args.threads),
                    "--models",
                    ",".join(model_list),
                    "--out",
                    sigma_json,
                ]
                if sigma_prims:
                    cmd.extend(["--primitives", ",".join(sigma_prims)])
                else:
                    cmd.append("--skip-primitives")
                if skip_sublayers:
                    cmd.append("--skip-sublayers")
                subprocess.run(cmd, env=child_env, check=True)
            else:
                sigma_runs_dir = os.path.join(tmp, "sigma_gpu_runs")
                for m in model_list:
                    g_mod, g_seq = MODEL_TO_GPU_SPEC.get(m, ("bert-base", 128))
                    rdir = os.path.join(sigma_runs_dir, f"{g_mod}_s{g_seq}")
                    cmd = [
                        "bash",
                        os.path.join(BASELINES_DIR, "sigma", "launch_sigma.sh"),
                        "--model",
                        g_mod,
                        "--seq-len",
                        str(g_seq),
                        "--threads",
                        str(args.threads),
                        "--reps",
                        str(repeats),
                        "--out",
                        rdir,
                    ]
                    if args.single_gpu:
                        cmd.append("--single-gpu")
                    subprocess.run(cmd, env=child_env, check=True)
                    subprocess.run(
                        [
                            sys.executable,
                            os.path.join(
                                BASELINES_DIR, "sigma", "parse_sigma_logs.py"
                            ),
                            "--run-dir",
                            rdir,
                            "--model",
                            g_mod,
                            "--seq-len",
                            str(g_seq),
                            "--out",
                            sigma_json,
                        ],
                        env=child_env,
                        check=True,
                    )

        if run_fusefss:
            fuse_json = os.path.join(tmp, "fusefss.json")
            if args.device == "cpu":
                cmd = [
                    sys.executable,
                    os.path.join(
                        BASELINES_DIR, "fusefss", "run_fusefss_cpu.py"
                    ),
                    "--n-prim",
                    str(n_prim),
                    "--warmup",
                    "0" if args.smoke else "1",
                    "--repeats",
                    str(repeats),
                    "--threads",
                    str(args.threads),
                    "--out",
                    fuse_json,
                ]
                if fuse_prims:
                    cmd.extend(["--primitives", ",".join(fuse_prims)])
                else:
                    cmd.append("--skip-primitives")
                if skip_sublayers:
                    cmd.append("--skip-sublayers")
                if args.fix_dcf_leaf:
                    cmd.append("--fix-dcf-leaf")
                subprocess.run(cmd, env=child_env, check=True)
            else:
                # Group GPU models by seq_len cleanly.
                by_seq = {}
                for m in model_list:
                    g_mod, g_seq = MODEL_TO_GPU_SPEC.get(m, ("bert-base", 128))
                    by_seq.setdefault(g_seq, []).append(g_mod)
                merged_fuse = {"variants": {}}
                for idx, (g_seq, g_mods) in enumerate(sorted(by_seq.items())):
                    part = os.path.join(tmp, f"fusefss_s{g_seq}.json")
                    cmd = [
                        sys.executable,
                        os.path.join(
                            BASELINES_DIR, "fusefss", "launch_fusefss_gpu.py"
                        ),
                        "--models",
                        ",".join(sorted(set(g_mods))),
                        "--seq-len",
                        str(g_seq),
                        "--threads",
                        str(args.threads),
                        "--repeats",
                        str(repeats),
                        "--out",
                        part,
                    ]
                    if args.single_gpu:
                        cmd.append("--single-gpu")
                    if idx > 0 or args.smoke:
                        cmd.append("--skip-gate-bench")
                    subprocess.run(cmd, env=child_env, check=True)
                    pdoc = _load_json(part)
                    merged_fuse["meta"] = pdoc.get("meta", {})
                    for vk, vb in pdoc.get("variants", {}).items():
                        blank = {
                            "title": vb.get("title", vk),
                            "models": {},
                            "gates": {},
                        }
                        dst = merged_fuse["variants"].setdefault(vk, blank)
                        dst["models"].update(vb.get("models", {}))
                        dst["gates"].update(vb.get("gates", {}))
                with open(fuse_json, "w") as f:
                    json.dump(merged_fuse, f)

        prix_doc = _load_json(prix_json) if prix_json else None
        sigma_doc = _load_json(sigma_json) if sigma_json else None
        fuse_doc = _load_json(fuse_json) if fuse_json else None

    rows = normalize_comparison_rows(
        prix_doc=prix_doc,
        sigma_doc=sigma_doc,
        fusefss_doc=fuse_doc,
        device=args.device,
    )
    table_text = format_comparison_table(rows)
    print(table_text, flush=True)

    out_doc = {
        "device": args.device,
        "rows": rows,
        "prix": prix_doc,
        "sigma": sigma_doc,
        "fusefss": fuse_doc,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_out = f"{out_path}.tmp{os.getpid()}"
    with open(tmp_out, "w") as f:
        json.dump(out_doc, f, indent=1, sort_keys=True)
    os.replace(tmp_out, out_path)
    print(f"\n[compare] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

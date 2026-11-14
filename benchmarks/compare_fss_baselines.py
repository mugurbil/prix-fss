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
import re
import shutil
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
    key_1p = entry.get(
        "key_bytes_1p",
        entry.get("key_bytes_P0", entry.get("key_size_bytes_P0")),
    )
    time_s = entry.get(
        "time_s",
        entry.get(
            "online_time_s",
            entry.get("online_time_s_median", entry.get("time_per_sample_s")),
        ),
    )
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


def _collect_pytorch_rows(pytorch_doc):
    if not isinstance(pytorch_doc, dict):
        return []
    rows = []
    px_map = pytorch_doc.get("prix_online") or pytorch_doc.get("prix") or {}
    ct_map = pytorch_doc.get("crypten") or {}
    pairs = []
    for mode, body in ct_map.items():
        if isinstance(body, dict):
            pairs.append((f"official:{mode}", mode, body))
    for mode, body in px_map.items():
        if isinstance(body, dict):
            pairs.append((f"prix:{mode}_pt", mode, body))
    for sys_name, mode, body in pairs:
        llm = body.get("llm") or {}
        comm_llm = (body.get("comm") or {}).get("llm") or {}
        acc_llm = (body.get("accuracy") or {}).get("llm") or {}
        for label, ms in llm.items():
            cm = comm_llm.get(label) or {}
            ac = acc_llm.get(label) or {}
            rows.append(
                {
                    "section": "model",
                    "workload": f"{label} (PyTorch bench)",
                    "system": sys_name,
                    "variant": mode,
                    "rounds": cm.get("rounds"),
                    "online_bytes_1p": cm.get("bytes"),
                    "key_bytes_1p": cm.get("key_bytes_1p_l128")
                    or cm.get("key_bytes_1p"),
                    "time_s": float(ms) / 1000.0 if ms is not None else None,
                    "mae": ac.get("mae") if isinstance(ac, dict) else None,
                    "mae_interior": None,
                    "corrupt_elems": 0,
                    "note": "BertBase L=16",
                }
            )
    return rows


def _ratio(num, den):
    if num is None or den is None or den <= 0:
        return None
    v = float(num) / float(den)
    return v if v == v else None


def _decomp_pair(
    art, mid, target, keys=("rounds", "online", "key", "time", "mae")
):
    impl_x, prot_x, tot_x = {}, {}, {}
    for k in keys:
        a = (art or {}).get(k)
        m = (mid or {}).get(k)
        t = (target or {}).get(k)
        impl_x[k] = _ratio(a, m)
        prot_x[k] = _ratio(m, t)
        tot_x[k] = _ratio(a, t)
    return {"impl_x": impl_x, "prot_x": prot_x, "total_x": tot_x}


def _find_sigma_model(sigma_doc, workload):
    variants = (sigma_doc or {}).get("variants") or {}
    for vk in ("sigma_official_cpu", "sigma_official_gpu"):
        m = (variants.get(vk) or {}).get("models", {}).get(workload)
        if m:
            return _extract_model_metrics(m)
    spec = MODEL_TO_GPU_SPEC.get(workload)
    if spec:
        tag = f"{spec[0]}_s{spec[1]}"
        rbody = (sigma_doc or {}).get("runs", {}).get(tag, {})
        for vbody in (rbody.get("variants") or {}).values():
            mm = _extract_model_metrics(vbody)
            if mm:
                return mm
    return None


def compute_decomposition(
    prix_doc=None, sigma_doc=None, fusefss_doc=None, pytorch_doc=None
):
    """Factor external-artifact gaps into implementation and protocol gains.

    For each 2PC baseline family X in {SIGMA, FuseFSS, Curl, SHAFT}, reports:
      impl_x  = Artifact(X) / PriX(mode=x)
      prot_x  = PriX(mode=x) / PriX(mode=fss)
      total_x = Artifact(X) / PriX(mode=fss) == impl_x * prot_x
    """
    decomp = {}
    p_vars = (
        prix_doc.get("variants", prix_doc) if isinstance(prix_doc, dict) else {}
    )
    fss_b = p_vars.get("fss") or {}
    sig_b = p_vars.get("sigma") or {}
    fuse_b = p_vars.get("fusefss") or {}

    for m_name in ("bert_base", "bert_base_16"):
        sm = _find_sigma_model(sigma_doc, m_name)
        pm_s = _extract_model_metrics((sig_b.get("models") or {}).get(m_name))
        pm_f = _extract_model_metrics((fss_b.get("models") or {}).get(m_name))
        if sm and pm_s and pm_f:
            art = {
                "rounds": sm.get("rounds"),
                "online": sm.get("online_bytes_1p"),
                "key": sm.get("key_bytes_1p"),
                "time": sm.get("time_s"),
                "mae": sm.get("mae"),
            }
            mid = {
                "rounds": pm_s.get("rounds"),
                "online": pm_s.get("online_bytes_1p"),
                "key": (sig_b.get("models", {}).get(m_name) or {}).get(
                    "total_key_gb_1p_l128",
                    (sig_b.get("models", {}).get(m_name) or {}).get(
                        "total_key_gb_1p_l128_extrapolated"
                    ),
                ),
                "time": pm_s.get("time_s"),
                "mae": pm_s.get("mae"),
            }
            if mid["key"] is not None:
                mid["key"] = float(mid["key"]) * 1e9
            else:
                mid["key"] = pm_s.get("key_bytes_1p")
            tgt = {
                "rounds": pm_f.get("rounds"),
                "online": pm_f.get("online_bytes_1p"),
                "key": (fss_b.get("models", {}).get(m_name) or {}).get(
                    "total_key_gb_1p_l128",
                    (fss_b.get("models", {}).get(m_name) or {}).get(
                        "total_key_gb_1p_l128_extrapolated"
                    ),
                ),
                "time": pm_f.get("time_s"),
                "mae": pm_f.get("mae"),
            }
            if tgt["key"] is not None:
                tgt["key"] = float(tgt["key"]) * 1e9
            else:
                tgt["key"] = pm_f.get("key_bytes_1p")
            decomp[f"sigma:{m_name}"] = _decomp_pair(art, mid, tgt)
            break

    fg_sp = (
        (
            ((fusefss_doc or {}).get("variants") or {}).get(
                "fusefss_spline_cpu"
            )
            or {}
        )
        .get("primitives", {})
        .get("gelu")
    )
    pf_g = (fuse_b.get("primitives") or {}).get("gelu")
    px_g = (fss_b.get("primitives") or {}).get("gelu")
    if fg_sp and pf_g and px_g:
        art = {
            "rounds": fg_sp.get("rounds"),
            "online": fg_sp.get("online_bytes_per_elem"),
            "key": fg_sp.get(
                "key_bytes_per_elem_unreused", fg_sp.get("key_bytes_per_elem")
            ),
            "time": fg_sp.get("time_ms"),
            "mae": fg_sp.get("mae_interior", fg_sp.get("mae")),
        }
        mid = {
            "rounds": pf_g.get("rounds"),
            "online": pf_g.get("online_bytes_per_elem"),
            "key": pf_g.get("key_bytes_per_elem_l128"),
            "time": pf_g.get("time_ms"),
            "mae": pf_g.get("mae"),
        }
        tgt = {
            "rounds": px_g.get("rounds"),
            "online": px_g.get("online_bytes_per_elem"),
            "key": px_g.get("key_bytes_per_elem_l128"),
            "time": px_g.get("time_ms"),
            "mae": px_g.get("mae"),
        }
        decomp["fusefss:gelu"] = _decomp_pair(art, mid, tgt)

    if isinstance(pytorch_doc, dict):
        ct = pytorch_doc.get("crypten") or {}
        px = pytorch_doc.get("prix_online") or pytorch_doc.get("prix") or {}
        lbl = "BertBase (1-Block, seq=16)"
        f_px = px.get("fss") or {}
        if lbl in (f_px.get("llm") or {}):
            f_cm = ((f_px.get("comm") or {}).get("llm") or {}).get(lbl) or {}
            f_ac = ((f_px.get("accuracy") or {}).get("llm") or {}).get(
                lbl
            ) or {}
            tgt = {
                "rounds": f_cm.get("rounds"),
                "online": f_cm.get("bytes"),
                "key": f_cm.get("key_bytes_1p_l128")
                or f_cm.get("key_bytes_1p"),
                "time": f_px["llm"].get(lbl),
                "mae": f_ac.get("mae") if isinstance(f_ac, dict) else None,
            }
            for base_m in ("curl", "shaft"):
                ab = ct.get(base_m) or {}
                mb = px.get(base_m) or {}
                a_llms = ab.get("llm") or {}
                m_llms = mb.get("llm") or {}
                if lbl in a_llms and lbl in m_llms:
                    acm = ((ab.get("comm") or {}).get("llm") or {}).get(
                        lbl
                    ) or {}
                    mcm = ((mb.get("comm") or {}).get("llm") or {}).get(
                        lbl
                    ) or {}
                    aac = ((ab.get("accuracy") or {}).get("llm") or {}).get(
                        lbl
                    ) or {}
                    mac = ((mb.get("accuracy") or {}).get("llm") or {}).get(
                        lbl
                    ) or {}
                    art = {
                        "rounds": acm.get("rounds"),
                        "online": acm.get("bytes"),
                        "key": None,
                        "time": ab["llm"].get(lbl),
                        "mae": (
                            aac.get("mae") if isinstance(aac, dict) else None
                        ),
                    }
                    mid = {
                        "rounds": mcm.get("rounds"),
                        "online": mcm.get("bytes"),
                        "key": mcm.get("key_bytes_1p_l128")
                        or mcm.get("key_bytes_1p"),
                        "time": mb["llm"].get(lbl),
                        "mae": (
                            mac.get("mae") if isinstance(mac, dict) else None
                        ),
                    }
                    decomp[f"{base_m}:bert_base_16"] = _decomp_pair(
                        art, mid, tgt
                    )
    return decomp


def normalize_comparison_rows(
    prix_doc=None,
    sigma_doc=None,
    fusefss_doc=None,
    device="cpu",
    pytorch_doc=None,
):
    """Normalize PriX, SIGMA, FuseFSS, Curl, and SHAFT results.

    Converts GPU bidirectional ``online_comm_bytes_P0`` to directional 1-party
    bytes (``/ 2``) and standardizes timing and error fields across backends.
    """
    rows = []
    rows.extend(_collect_prix_rows(prix_doc))
    rows.extend(_collect_baseline_rows(sigma_doc, "official"))
    rows.extend(_collect_baseline_rows(fusefss_doc, "official"))
    rows.extend(_collect_pytorch_rows(pytorch_doc))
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


def format_comparison_table(rows, decomp=None):
    """Format normalized comparison rows and decomposition into Markdown."""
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

    if decomp:
        out_lines.append("\n### Implementation vs. Protocol Decomposition")
        out_lines.append(
            "| Family | Rounds (Impl / Prot / Tot) | Online (I/P/T) | "
            "Key (I/P/T) | Time (I/P/T) |"
        )
        out_lines.append("|---|---|---|---|---|")

        def _triplet(d_pair, metric):
            iv = d_pair["impl_x"].get(metric)
            pv = d_pair["prot_x"].get(metric)
            tv = d_pair["total_x"].get(metric)
            fmt = lambda x: f"{x:.2f}x" if x is not None else "-"  # noqa: E731
            return f"{fmt(iv)} / {fmt(pv)} / {fmt(tv)}"

        for fam, dp in sorted(decomp.items()):
            out_lines.append(
                f"| {fam} | {_triplet(dp, 'rounds')} | "
                f"{_triplet(dp, 'online')} | {_triplet(dp, 'key')} | "
                f"{_triplet(dp, 'time')} |"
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


def _hw_slug(device):
    if device == "cpu":
        if BENCH_DIR not in sys.path:
            sys.path.insert(0, BENCH_DIR)
        import provenance

        return provenance.cpu_slug()
    try:
        gpu = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .splitlines()[0]
            .strip()
        )
        return re.sub(r"[^a-z0-9]+", "_", gpu.lower()).strip("_") or "cuda"
    except Exception:
        return "cuda"


def _write_json_atomic(path, doc):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_out = f"{path}.tmp{os.getpid()}"
    with open(tmp_out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp_out, path)


def _ensure_pytorch_clones(auto_setup, crypten_root, shaft_root):
    need_curl = not os.path.isdir(crypten_root)
    need_shaft = not os.path.isdir(shaft_root)
    if (need_curl or need_shaft) and auto_setup:
        subprocess.run(
            [
                "bash",
                "-c",
                "source baselines/common/env.sh && "
                'clone_pinned https://github.com/jimouris/curl.git "$TP/curl" '
                "b1147490af77706c83c810604cac3c059d2ae457 && "
                "clone_pinned https://github.com/andeskyl/SHAFT.git "
                '"$TP/shaft" e7536c94d256a7437f543c0a47fa2208247c91e2',
            ],
            cwd=REPO_ROOT,
            check=True,
        )
    if not os.path.isdir(crypten_root):
        raise SystemExit(
            f"Curl checkout missing at {crypten_root}; pass --crypten-root or "
            "--auto-setup"
        )
    if not os.path.isdir(shaft_root):
        raise SystemExit(
            f"SHAFT checkout missing at {shaft_root}; pass --shaft-root or "
            "--auto-setup"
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
    ap.add_argument("--include-pytorch", action="store_true")
    ap.add_argument("--fix-dcf-leaf", action="store_true")
    ap.add_argument("--prix-json", default=None)
    ap.add_argument("--sigma-json", default=None)
    ap.add_argument("--fusefss-json", default=None)
    ap.add_argument("--pytorch-json", default=None)
    ap.add_argument("--crypten-root", default=None)
    ap.add_argument("--shaft-root", default=None)
    ap.add_argument("--out-dir", default=None)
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
    run_pytorch = args.include_pytorch and args.pytorch_json is None

    if args.device == "cpu":
        _ensure_cpu_setups(run_sigma, run_fusefss, args.auto_setup)
    else:
        _ensure_cuda_setups(run_sigma, run_fusefss, args.auto_setup)

    croot = args.crypten_root or os.path.join(TP, "curl")
    if not os.path.isdir(croot) and os.path.isdir(
        os.path.join(REPO_ROOT, "..", "curl")
    ):
        croot = os.path.abspath(os.path.join(REPO_ROOT, "..", "curl"))
    sroot = args.shaft_root or os.path.join(TP, "shaft")
    if run_pytorch:
        _ensure_pytorch_clones(args.auto_setup, croot, sroot)

    with tempfile.TemporaryDirectory() as tmp:
        prix_json = args.prix_json
        sigma_json = args.sigma_json
        fuse_json = args.fusefss_json
        pytorch_json = args.pytorch_json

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
                common_dir = os.path.join(BASELINES_DIR, "common")
                if common_dir not in sys.path:
                    sys.path.insert(0, common_dir)
                import artifact  # noqa: E402

                sdoc = _load_json(sigma_json)
                sdoc["meta"] = artifact.artifact_meta(
                    "SIGMA (GPU-MPC)",
                    os.path.join(TP, "ezpc"),
                    threat_model="2PC semi-honest + trusted dealer",
                    ring="Z_2^50 (Z_2^37 for bert-tiny) in uint64",
                    frac_bits=12,
                    provider="SIGMAKeygen (in-process dealer pass)",
                )
                _write_json_atomic(sigma_json, sdoc)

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

        if run_pytorch:
            pytorch_json = os.path.join(tmp, "pytorch.json")
            pt_cmd = [
                sys.executable,
                os.path.join(BENCH_DIR, "benchmark_prix_vs_crypten.py"),
                "--framework",
                "rotate",
                "--device",
                args.device,
                "--modes",
                "curl,shaft,fss",
                "--comm-stats",
                "--llm-models",
                "BertBase",
                "--crypten-root",
                croot,
                "--shaft-root",
                sroot,
                "--warmup",
                "0" if args.smoke else "2",
                "--repeats",
                "1" if args.smoke else str(repeats),
                "--llm-warmup",
                "0" if args.smoke else "1",
                "--llm-repeats",
                "1" if args.smoke else str(repeats),
                "--out",
                pytorch_json,
                "--overwrite",
            ]
            if args.smoke:
                pt_cmd.append("--skip-micro")
            subprocess.run(pt_cmd, env=child_env, check=True)

        prix_doc = _load_json(prix_json) if prix_json else None
        sigma_doc = _load_json(sigma_json) if sigma_json else None
        fuse_doc = _load_json(fuse_json) if fuse_json else None
        pytorch_doc = _load_json(pytorch_json) if pytorch_json else None

        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            dev_tag = "gpu" if args.device == "cuda" else "cpu"
            slug = _hw_slug(args.device)
            exports = (
                (prix_json, f"fss_baselines_prix_{dev_tag}_{slug}.json"),
                (sigma_json, f"sigma_official_{dev_tag}_{slug}.json"),
                (fuse_json, f"fusefss_official_{dev_tag}_{slug}.json"),
                (pytorch_json, f"pytorch_baselines_{dev_tag}_{slug}.json"),
            )
            for src_p, dst_name in exports:
                if src_p and os.path.isfile(src_p):
                    shutil.copy2(src_p, os.path.join(args.out_dir, dst_name))

    rows = normalize_comparison_rows(
        prix_doc=prix_doc,
        sigma_doc=sigma_doc,
        fusefss_doc=fuse_doc,
        device=args.device,
        pytorch_doc=pytorch_doc,
    )
    decomp = compute_decomposition(
        prix_doc=prix_doc,
        sigma_doc=sigma_doc,
        fusefss_doc=fuse_doc,
        pytorch_doc=pytorch_doc,
    )
    table_text = format_comparison_table(rows, decomp=decomp)
    print(table_text, flush=True)

    out_doc = {
        "device": args.device,
        "rows": rows,
        "decomposition": decomp,
        "prix": prix_doc,
        "sigma": sigma_doc,
        "fusefss": fuse_doc,
        "pytorch": pytorch_doc,
    }
    _write_json_atomic(out_path, out_doc)
    print(f"\n[compare] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

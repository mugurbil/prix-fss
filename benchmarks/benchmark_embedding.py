#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark 2-party FSS DPF, N-party F_2, and arithmetic embedding lookups.

Embedding lookups in PriX depend only on the sharing/lookup family, not on the
downstream nonlinearity preset:
  - All four FSS presets (`spline`, `fusefss`, `sigma`, `wave`) have
    `mpc.protocol: "fss"`, `encoder.precision_bits: 16`, and run the exact same
    BGI16 full-domain arithmetic-leaf DPF lookup (`prix.fss.fss_embed`,
    `O(N log V)` key size).
  - Non-FSS presets (`step`, `curl`, `poly`, `shaft`, `crypten`) default to
    `method="f2"` (`prix.step.f2_embed`: bit-packed F_2 one-hot, F_2 XOR-dot on
    `k`-bit encodings, output-only B2A).
  - Explicit `method="arithmetic"` runs wrap-free `V_pad = 2^B` arithmetic
    one-hot Beaver lookup (`dealer.generate_one_hot`, `O(N V_pad)` keys).

Benchmarking `method="fss"` vs. `method="f2"` vs. `method="arithmetic"` across
model `(vocab_size, embed_dim)` shapes, public vs. secret-shared tables, and
decode (`L=1`) vs. prefill (`L=32`) regimes therefore characterizes the
embedding cost for every protocol family.

Usage:
  JAX_PLATFORMS=cpu python benchmarks/benchmark_embedding.py
  JAX_PLATFORMS=cpu python benchmarks/benchmark_embedding.py \
      --models bert_base,smollm2_135m --tables public --seq-lens 1,32
"""

import argparse
import gc
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import provenance  # noqa: E402

import prix  # noqa: E402
from prix.dealer import get_preproc_stats  # noqa: E402
from prix.dealer import reset_preproc_stats  # noqa: E402
from prix.fss import embed_dpf_bits  # noqa: E402
import prix.nn as nn  # noqa: E402
from prix.step.embedding import embed_pad_bits  # noqa: E402
from prix.step.embedding import f2_embed_online_bytes  # noqa: E402
from prix.step.embedding import f2_embed_preproc_bits  # noqa: E402

# Model vocabulary and hidden dimensions from released checkpoints:
#   key -> (vocab_size, embed_dim, human_label)
MODELS = {
    "tiny": (256, 64, "Tiny (256x64)"),
    "bert_tiny": (30522, 128, "BERT-tiny (30.5kx128)"),
    "bert_base": (30522, 768, "BERT-base (30.5kx768)"),
    "smollm2_135m": (49152, 576, "SmolLM2-135M (49.2kx576)"),
    "gpt2": (50257, 768, "GPT-2 (50.3kx768)"),
    "modern_bert": (50368, 768, "ModernBERT (50.4kx768)"),
    "qwen3_06b": (151936, 1024, "Qwen3-0.6B (151.9kx1024)"),
    "gemma3_270m": (262144, 640, "Gemma-3-270M (262.1kx640)"),
    "llama3_1b": (128256, 2048, "Llama-3.2-1B (128.3kx2048)"),
    "gemma2_2b": (256000, 2304, "Gemma-2-2B (256kx2304)"),
    "llama3_8b": (128256, 4096, "Llama-3-8B (128.3kx4096)"),
}

# Memory-friendly default model set (all <= 39M embedding params); larger 100k+
# vocabularies (`qwen3_06b`, `gemma3_270m`, `llama3_1b`, ...) can be selected
# via `--models`, with an automatic host-RAM guard preventing OOM crashes.
DEFAULT_MODELS = "bert_tiny,bert_base,smollm2_135m,gpt2"

# Canonical preset for each embedding family (`spline` for `fss`, `step` for
# `f2`, and `curl` for explicit `arithmetic`).
METHOD_PRESETS = {
    "fss": "spline",
    "f2": "step",
    "arithmetic": "curl",
}


def available_mem_bytes() -> int | None:
    """Return Linux `MemAvailable` in bytes, or None when unavailable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def estimate_peak_bytes(
    method: str,
    vocab_size: int,
    embed_dim: int,
    n_tokens: int,
    private_table: bool,
    online_only: bool,
    dealer_mode: str = "simulated",
) -> int:
    """Conservative 2-party (+ dealer) peak RAM estimate in bytes."""
    v, d, n = int(vocab_size), int(embed_dim), int(n_tokens)
    n_procs = 3 if dealer_mode == "online" else 2
    # Base runtime / XLA overhead per process (~350 MiB).
    base = n_procs * (350 << 20)
    # Table storage across both parties: public holds f32 + encoded i64; private
    # holds share W, static mask B, opened delta (W - B), plus f32/plain on p0.
    table_b = 2 * v * d * (28 if private_table else 16)
    # Per-call limb tile workspace (`_CPU_LIMB_TILE_ELEMS` <= 256 MiB / party).
    limb_b = 0 if n == 1 else 2 * min(v * d * 32, 320 << 20)
    # One-hot / DPF working buffers across parties (and recorded bundle).
    if method == "arithmetic":
        oh_copies = 3 if (online_only or private_table) else 2
        oh_b = n_procs * oh_copies * n * v * 8
    elif method == "f2":
        w_v_act = (v + 63) // 64
        table_b = 2 * v * d * (12 if private_table else 8)
        oh_b = n_procs * 2 * n * w_v_act * 8 + n_procs * 4 * n * d * 8
    else:
        eff_n = n if (private_table or online_only) else min(n, 128)
        oh_b = 2 * (2 if private_table else 1) * eff_n * v * 8
    return base + table_b + limb_b + oh_b


def analytical_costs(
    method: str,
    vocab_size: int,
    n_tokens: int,
    private_table: bool,
    embed_dim: int | None = None,
    k_bits: int = 20,
    use_lift: bool = True,
) -> dict:
    """Return exact analytical round, online-byte, and key-byte counts (1P)."""
    v = int(vocab_size)
    n = int(n_tokens)
    d = 0 if embed_dim is None else int(embed_dim)
    j = embed_dpf_bits(v)
    if method == "fss":
        rounds = 2 if private_table else 1
        online_bytes_1p = n * 8 + (n * v * 8 if private_table else 0)
        base_key_1p = n * 16 * (j + 1)
    elif method == "f2":
        rounds, online_bytes_1p = f2_embed_online_bytes(
            n, v, d, k_bits, private_table, use_lift
        )
        base_key_1p = (
            f2_embed_preproc_bits(n, v, d, k_bits, private_table, use_lift) + 7
        ) // 8
    elif method == "arithmetic":
        b_bits, v_pad = embed_pad_bits(v)
        rounds = 2 if private_table else 1
        r1_b = ((n * b_bits + 63) // 64) * 8
        online_bytes_1p = r1_b + (n * v * 8 if private_table else 0)
        base_key_1p = n * 8 * (v_pad + 1)
    else:
        raise ValueError(f"Unknown method {method!r}")
    return {
        "dpf_bits": j if method == "fss" else None,
        "expected_rounds": rounds,
        "expected_online_bytes_1p": online_bytes_1p,
        "one_hot_key_bytes_1p_l128": base_key_1p,
    }


def _summarize_case(
    samples: dict,
    method: str,
    vocab_size: int,
    embed_dim: int,
    batch_size: int,
    seq_len: int,
    table_kind: str,
) -> dict:
    """Aggregate per-repeat timings, communication, key sizes, and accuracy."""
    t_s = np.asarray(samples["time_s"], dtype=np.float64)
    t_ms = t_s * 1e3
    q25, q75 = np.percentile(t_ms, [25, 75])
    p10, p90 = np.percentile(t_ms, [10, 90])
    n_tokens = int(batch_size) * int(seq_len)
    rounds = int(np.median(samples["rounds"]))
    on_b = int(np.median(samples["online_bytes_1p"]))
    key_b = int(np.median(samples["key_bytes_1p"]))
    key_l128 = int(np.median(samples["key_bytes_1p_l128"]))

    out = {
        "method": method,
        "table": table_kind,
        "vocab_size": int(vocab_size),
        "embed_dim": int(embed_dim),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "n_tokens": n_tokens,
        "dpf_bits": embed_dpf_bits(vocab_size) if method == "fss" else None,
        "rounds": rounds,
        "online_bytes_1p": on_b,
        "online_bytes_per_token": float(on_b) / max(1, n_tokens),
        "key_bytes_1p": key_b,
        "key_bytes_1p_l128": key_l128,
        "key_bytes_per_token_l128": float(key_l128) / max(1, n_tokens),
        "key_transfer_ms_10gbit": float(key_l128 * 8.0 / 1e10 * 1e3),
        "key_transfer_ms_1gbit": float(key_l128 * 8.0 / 1e9 * 1e3),
        "key_transfer_ms_100mbit": float(key_l128 * 8.0 / 1e8 * 1e3),
        "latency_floor_ms_lan": float(rounds * 1.0),
        "latency_floor_ms_wan": float(rounds * 40.0),
        "time_s": float(np.median(t_s)),
        "time_ms": float(np.median(t_ms)),
        "time_ms_iqr": float(q75 - q25),
        "time_ms_p10": float(p10),
        "time_ms_p90": float(p90),
        "times_ms": [float(v) for v in t_ms],
        "mae": float(np.median(samples["mae"])),
        "max_err": float(np.max(samples["max_err"])),
    }
    if samples["time_offline_ms"]:
        off_ms = np.asarray(samples["time_offline_ms"], dtype=np.float64)
        held = np.asarray(samples["preproc_held_bytes_1p"], dtype=np.float64)
        out["time_offline_ms"] = float(np.median(off_ms))
        out["times_offline_ms"] = [float(v) for v in off_ms]
        out["preproc_held_bytes_1p"] = int(np.median(held))
        out["preproc_held_mb_1p"] = float(np.median(held) / 1e6)
    return out


def _bench_model_worker(spec: dict) -> dict:
    """Party worker measuring one `(method, model)` in an isolated session."""
    import prix.dealer as dealer

    method = spec["method"]
    mname = spec["model"]
    m_idx = int(spec["model_idx"])
    active_cases = spec["active_cases"]
    batch_size = int(spec["batch_size"])
    repeats = max(1, int(spec["repeats"]))
    online_only = bool(spec["online_only"])

    c = prix.comm.get()
    c.set_verbosity(True)
    env = provenance.variant_env(
        extra={
            "method": method,
            "model": mname,
            "online_only": online_only,
            "batch_size": batch_size,
            "repeats": repeats,
        }
    )

    vocab_size, embed_dim, label = MODELS[mname]
    rng_w = np.random.default_rng(1000 + m_idx)
    w_np = rng_w.normal(0.0, 0.02, size=(vocab_size, embed_dim)).astype(
        np.float32
    )
    cases_out = {}

    for table_kind, seq_lens in active_cases:
        emb = nn.Embedding(vocab_size, embed_dim, method=method)
        emb.weight = jnp.asarray(w_np)
        if table_kind == "private":
            emb.make_private(src=0)
        emb.eval()

        for s_idx, seq_len in enumerate(seq_lens):
            rng_x = np.random.default_rng(5000 + 31 * m_idx + s_idx)
            idx_np = rng_x.integers(
                0, vocab_size, size=(batch_size, seq_len), dtype=np.int64
            )
            ref = w_np[idx_np].astype(np.float64)
            idx = prix.array(idx_np, precision=0, src=1)

            def _step(emb_mod=emb, idx_arr=idx):
                return emb_mod(idx_arr)

            # Untimed warm-up: compiles XLA kernels, populates public encoded
            # table cache, and (under online dealer + private table) runs the
            # one-time static masked-weight opening before timing.
            c.barrier()
            if online_only:
                w_pre = dealer.record(_step)
                w_pre.result = None
                with dealer.replay(w_pre):
                    w_out = _step()
                jax.block_until_ready(w_out.share)
                del w_pre, w_out
            else:
                w_out = _step()
                jax.block_until_ready(w_out.share)
                del w_out

            samples = {
                "time_s": [],
                "time_offline_ms": [],
                "preproc_held_bytes_1p": [],
                "rounds": [],
                "online_bytes_1p": [],
                "key_bytes_1p": [],
                "key_bytes_1p_l128": [],
                "mae": [],
                "max_err": [],
            }
            for _ in range(repeats):
                pre = None
                if online_only:
                    c.barrier()
                    reset_preproc_stats()
                    pre = dealer.record(_step)
                    samples["time_offline_ms"].append(float(pre.offline_ms))
                    samples["preproc_held_bytes_1p"].append(int(pre.nbytes))
                    ks = get_preproc_stats()
                    pre.result = None
                c.barrier()
                c.reset_communication_stats()
                if pre is None:
                    reset_preproc_stats()
                t0 = time.perf_counter()
                if pre is None:
                    out = _step()
                else:
                    with dealer.replay(pre):
                        out = _step()
                    pre = None
                jax.block_until_ready(out.share)
                samples["time_s"].append(time.perf_counter() - t0)
                samples["rounds"].append(int(c.comm_rounds))
                samples["online_bytes_1p"].append(int(c.comm_bytes))
                if not online_only:
                    ks = get_preproc_stats()
                samples["key_bytes_1p"].append(int(ks["bytes"]))
                samples["key_bytes_1p_l128"].append(int(ks["bytes_l128"]))
                got = np.asarray(out.reconstruct(), dtype=np.float64)
                diff = np.abs(got - ref)
                samples["mae"].append(float(np.mean(diff)))
                samples["max_err"].append(float(np.max(diff)))
                del out
                if online_only:
                    gc.collect()

            case_key = f"{table_kind}_L{seq_len}"
            st = _summarize_case(
                samples,
                method=method,
                vocab_size=vocab_size,
                embed_dim=embed_dim,
                batch_size=batch_size,
                seq_len=seq_len,
                table_kind=table_kind,
            )
            st["_env"] = env
            cases_out[case_key] = st

        del emb
        gc.collect()

    return {
        "label": label,
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "_env": env,
        "cases": cases_out,
    }


def run_benchmark(
    methods: list[str],
    models: list[str],
    tables: list[str],
    seq_lens: list[int],
    batch_size: int = 1,
    repeats: int = 5,
    dealer_mode: str = "simulated",
    online_only: bool = True,
    prng: str = "auto",
    fss_prg: str = "auto",
    fss_prg_rounds: int | None = None,
    network: str | None = None,
    max_mem_gb: float | None = None,
    mem_guard: bool = True,
) -> dict:
    """Run the embedding benchmark across `methods` and return result dict."""
    for m in methods:
        if m not in METHOD_PRESETS:
            raise ValueError(
                f"Unknown method {m!r}; expected {tuple(METHOD_PRESETS)}"
            )
    for m in models:
        if m not in MODELS:
            raise ValueError(f"Unknown model {m!r}; expected {tuple(MODELS)}")
    for t in tables:
        if t not in ("public", "private"):
            raise ValueError(
                f"Unknown table kind {t!r}; expected ('public', 'private')"
            )
    if dealer_mode not in ("simulated", "online"):
        raise ValueError(
            f"Unsupported --dealer {dealer_mode!r}; expected 'simulated' or "
            "'online'"
        )
    eff_online_only = bool(online_only and dealer_mode == "simulated")

    mem_limit_b = None
    if mem_guard:
        if max_mem_gb is not None:
            mem_limit_b = int(float(max_mem_gb) * (1 << 30))
        else:
            avail = available_mem_bytes()
            if avail is not None:
                mem_limit_b = int(avail * 0.65)

    out = {"methods": {}}
    for method in methods:
        preset = METHOD_PRESETS[method]
        m_models = {}
        first_env = None
        for m_idx, mname in enumerate(models):
            vocab_size, embed_dim, label = MODELS[mname]
            active_cases = []
            skipped_cases = {}
            for table_kind in tables:
                kept_lens = []
                for seq_len in seq_lens:
                    n_tokens = int(batch_size) * int(seq_len)
                    est_b = estimate_peak_bytes(
                        method,
                        vocab_size,
                        embed_dim,
                        n_tokens,
                        private_table=(table_kind == "private"),
                        online_only=eff_online_only,
                        dealer_mode=dealer_mode,
                    )
                    if mem_limit_b is not None and est_b > mem_limit_b:
                        ck = f"{table_kind}_L{seq_len}"
                        skipped_cases[ck] = {
                            "method": method,
                            "table": table_kind,
                            "vocab_size": vocab_size,
                            "embed_dim": embed_dim,
                            "batch_size": int(batch_size),
                            "seq_len": int(seq_len),
                            "n_tokens": n_tokens,
                            "skipped_oom_guard": True,
                            "estimated_peak_gb": round(est_b / (1 << 30), 2),
                            "mem_limit_gb": round(mem_limit_b / (1 << 30), 2),
                            **analytical_costs(
                                method,
                                vocab_size,
                                n_tokens,
                                private_table=(table_kind == "private"),
                                embed_dim=embed_dim,
                            ),
                        }
                    else:
                        kept_lens.append(int(seq_len))
                if kept_lens:
                    active_cases.append((table_kind, kept_lens))

            if active_cases:
                with prix.cfg.temp_override({}):
                    prix.cfg.load_config(preset)
                    if dealer_mode == "simulated":
                        provenance.use_simulated_dealer(True)
                    else:
                        provenance.use_simulated_dealer(False)
                        prix.cfg.mpc.dealer = "online"
                        prix.cfg.mpc.simulated_dealer = False
                    prix.cfg.mpc.prng = prng
                    prix.cfg.mpc.fss_prg = fss_prg
                    if fss_prg_rounds is not None:
                        prix.cfg.mpc.fss_prg_rounds = int(fss_prg_rounds)

                    spec = {
                        "method": method,
                        "model": mname,
                        "model_idx": m_idx,
                        "active_cases": active_cases,
                        "batch_size": batch_size,
                        "repeats": repeats,
                        "online_only": eff_online_only,
                    }
                    m_res = prix.run(
                        _bench_model_worker,
                        spec,
                        world_size=2,
                        mode=preset,
                        network=None if network in (None, "local") else network,
                        timeout=3600,
                    )
                if first_env is None:
                    first_env = m_res.get("_env")
                m_res["cases"].update(skipped_cases)
                m_models[mname] = m_res
            else:
                m_models[mname] = {
                    "label": label,
                    "vocab_size": vocab_size,
                    "embed_dim": embed_dim,
                    "cases": skipped_cases,
                }
        out["methods"][method] = {
            "method": method,
            "_env": first_env,
            "models": m_models,
        }
    return out


def _format_row(mname: str, st: dict) -> str:
    """Format a concise console summary line for one benchmark case."""
    if st.get("skipped_oom_guard"):
        return (
            f"  {mname:13s} {st['table']:7s} L={st['seq_len']:<4d} | "
            f"{st['method']:10s} | SKIP (est {st['estimated_peak_gb']:.1f} GiB "
            f"> limit {st['mem_limit_gb']:.1f} GiB)"
        )
    off = (
        f" | off {st['time_offline_ms']:7.2f} ms"
        if "time_offline_ms" in st
        else ""
    )
    key_kb = st["key_bytes_1p_l128"] / 1e3
    key_str = (
        f"{key_kb / 1e3:7.2f} MB" if key_kb >= 1000.0 else f"{key_kb:7.2f} KB"
    )
    return (
        f"  {mname:13s} {st['table']:7s} L={st['seq_len']:<4d} | "
        f"{st['method']:10s} | {st['rounds']} rds | "
        f"on {st['online_bytes_1p'] / 1e3:8.2f} KB | "
        f"key {key_str} | "
        f"{st['time_ms']:8.2f} ms (IQR {st['time_ms_iqr']:5.2f}){off} | "
        f"MAE {st['mae']:.1e}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--methods",
        default="fss,f2,arithmetic",
        help="comma-separated lookup methods: fss,f2,arithmetic",
    )
    ap.add_argument(
        "--models",
        default=DEFAULT_MODELS,
        help=f"comma-separated model keys ({','.join(MODELS)})",
    )
    ap.add_argument(
        "--tables",
        default="public,private",
        help="comma-separated table visibilities: public,private",
    )
    ap.add_argument(
        "--seq-lens",
        default="1,32",
        help="comma-separated sequence lengths (default: 1,32)",
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="timed iterations per case after 1 warm-up (medians reported)",
    )
    ap.add_argument(
        "--dealer",
        default="simulated",
        choices=("simulated", "online"),
        help="simulated (opt-in cost measurement) or online (real dealer proc)",
    )
    ap.add_argument(
        "--online-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="under --dealer simulated, separate offline record from replay",
    )
    ap.add_argument(
        "--max-mem-gb",
        type=float,
        default=None,
        help="max estimated 2-party GiB per case (default: 65%% MemAvailable)",
    )
    ap.add_argument(
        "--mem-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip cases whose estimated RAM exceeds --max-mem-gb",
    )
    ap.add_argument("--prng", default="auto")
    ap.add_argument("--fss-prg", default="auto")
    ap.add_argument("--fss-prg-rounds", type=int, default=None)
    ap.add_argument(
        "--net",
        default="local",
        help="network profile passed to prix.run (local, lan, wan)",
    )
    ap.add_argument("--max-load", type=float, default=2.0)
    ap.add_argument("--ignore-load", action="store_true")
    ap.add_argument(
        "--out",
        default=None,
        help="output JSON path (default: results/embedding_cpu_<cpu>.json)",
    )
    return ap


def main(argv=None):
    """CLI entry point."""
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    provenance.check_load(
        max_load=a.max_load, ignore=a.ignore_load, what="embedding benchmark"
    )

    methods = [s.strip() for s in a.methods.split(",") if s.strip()]
    models = [s.strip() for s in a.models.split(",") if s.strip()]
    tables = [s.strip() for s in a.tables.split(",") if s.strip()]
    seq_lens = [int(s.strip()) for s in a.seq_lens.split(",") if s.strip()]

    out = run_benchmark(
        methods=methods,
        models=models,
        tables=tables,
        seq_lens=seq_lens,
        batch_size=a.batch_size,
        repeats=a.repeats,
        dealer_mode=a.dealer,
        online_only=a.online_only,
        prng=a.prng,
        fss_prg=a.fss_prg,
        fss_prg_rounds=a.fss_prg_rounds,
        network=a.net,
        max_mem_gb=a.max_mem_gb,
        mem_guard=a.mem_guard,
    )

    for mname in models:
        for table_kind in tables:
            for seq_len in seq_lens:
                ck = f"{table_kind}_L{seq_len}"
                for method in methods:
                    st = out["methods"][method]["models"][mname]["cases"][ck]
                    print(_format_row(mname, st), flush=True)

    out_path = a.out or os.path.join(
        HERE, "results", f"embedding_cpu_{provenance.cpu_slug()}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()

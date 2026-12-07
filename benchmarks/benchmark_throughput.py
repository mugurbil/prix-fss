#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Inference throughput (`tokens/min`) and pipelining benchmark for PriX.

Instead of measuring only single-sequence latency (`seconds/token` at `B = 1`),
this driver sweeps batch size `B` and `MicroBatchPipeline(num_microbatches=M)`
across network profiles (`local`, `lan`, `lan1g`, `wan`) for two workloads:

  1. `prefill`: parallel encoder / prompt-prefill blocks (`BERT-base`,
     `SmolLM2-135M`, `tiny_encoder`), reporting sustained `tokens/min`,
     `sec/token`, pipelining speedup over `M = 1`, batch scaling over
     `(B = 1, M = 1)`, achieved per-party Mbit/s, link bandwidth utilization,
     and output MAE vs. float64.
  2. `kv_decode`: autoregressive token-by-token generation with secret-shared
     `KVCache` (`CachedDecoderLM`, without speculative decoding), separating
     prompt prefill (`prefill_tokens_per_min`) from steady-state cached decode
     (`decode_tokens_per_min`, `decode_sec_per_token`) and end-to-end throughput
     (`e2e_tokens_per_min`), plus greedy token agreement vs. float32 plaintext.

All runs opt in explicitly to `provenance.use_simulated_dealer()` for cost
measurement (never a secure deployment) and store `provenance.variant_env()`
inside every variant and cell record.

Usage:
  # Smoke check (< 1 min):
  python benchmarks/benchmark_throughput.py --modes spline --nets local,lan \
      --prefill-models tiny_encoder --decode-models tiny_decoder \
      --batch-sizes 1,4 --microbatches 1,2 --prompt-len 8 --new-tokens 4 \
      --warmup 1 --repeats 2 --ignore-load --out /tmp/throughput_smoke.json

  # Full study:
  python benchmarks/benchmark_throughput.py --modes spline,sigma,curl \
      --nets local,lan,lan1g,wan --batch-sizes 1,4,8,16 --microbatches 1,2,4
"""

import argparse
import datetime
import functools
import json
import os
import platform
import sys
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH_DIR)
for _p in (REPO, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_fss_modes import TransformerBlock  # noqa: E402
from benchmark_fss_modes import all_variant_keys  # noqa: E402
from benchmark_fss_modes import apply_variant  # noqa: E402
from benchmark_fss_modes import variant_spec  # noqa: E402
import model_registry as _reg  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402
import prix.dealer as dealer  # noqa: E402
from prix.distributed.pipeline import MicroBatchPipeline  # noqa: E402
import prix.nn as nn  # noqa: E402

# Prefill / encoder specs:
# name -> dict(kind, dim, heads, kv_heads, ffn, seq_len, n_layers, measured)
PREFILL_MODELS = {
    "tiny_encoder": {
        "kind": "encoder",
        "dim": 128,
        "heads": 4,
        "kv_heads": 4,
        "ffn": 512,
        "seq_len": 32,
        "n_layers": 1,
        "measured_layers": 1,
    },
    "bert_base_16": {
        "kind": "encoder",
        "dim": 768,
        "heads": 12,
        "kv_heads": 12,
        "ffn": 3072,
        "seq_len": 16,
        "n_layers": 12,
        "measured_layers": 1,
    },
    "bert_base": {
        "kind": "encoder",
        "dim": 768,
        "heads": 12,
        "kv_heads": 12,
        "ffn": 3072,
        "seq_len": 128,
        "n_layers": 12,
        "measured_layers": 1,
    },
    "bert_base_full": {
        "kind": "encoder",
        "dim": 768,
        "heads": 12,
        "kv_heads": 12,
        "ffn": 3072,
        "seq_len": 128,
        "n_layers": 12,
        "measured_layers": 12,
    },
    "smollm2_135m": {
        "kind": "decoder_block",
        "dim": 576,
        "heads": 9,
        "kv_heads": 3,
        "ffn": 1536,
        "seq_len": 128,
        "n_layers": 30,
        "measured_layers": 1,
    },
}

# KV-cached autoregressive decode specs (no speculative decoding):
# name -> dict(vocab, dim, heads, kv_heads, ffn, n_layers, model_layers)
DECODE_MODELS = {
    "tiny_decoder": {
        "vocab": 256,
        "dim": 128,
        "heads": 4,
        "kv_heads": 2,
        "ffn": 256,
        "n_layers": 2,
        "model_layers": 2,
    },
    "smollm2_block": {
        "vocab": 4096,
        "dim": 576,
        "heads": 9,
        "kv_heads": 3,
        "ffn": 1536,
        "n_layers": 1,
        "model_layers": 30,
    },
    "smollm2_4l": {
        "vocab": 4096,
        "dim": 576,
        "heads": 9,
        "kv_heads": 3,
        "ffn": 1536,
        "n_layers": 4,
        "model_layers": 4,
    },
    "gpt2_block": {
        "vocab": 4096,
        "dim": 768,
        "heads": 12,
        "kv_heads": 12,
        "ffn": 3072,
        "n_layers": 1,
        "model_layers": 12,
    },
}

# Network profiles: name -> (launcher `network` arg, one-way ms, Mbit/s or None)
NET_SPECS = {
    "local": ("local", 0.0, None),
    "lan": ("lan", 0.1, 10000.0),
    "lan1g": ((0.5, 1000.0), 0.5, 1000.0),
    "wan": ("wan", 20.0, 100.0),
}


def net_profile_dict(net_name: str) -> dict:
    """Return metadata dictionary describing an emulated network profile."""
    _, lat_ms, bw_mbps = NET_SPECS[net_name]
    return {
        "name": net_name,
        "latency_ms": float(lat_ms),
        "rtt_ms": float(2.0 * lat_ms),
        "bandwidth_mbps": float(bw_mbps) if bw_mbps is not None else None,
    }


def valid_grid(batch_sizes: list[int], microbatches: list[int]) -> list[tuple]:
    """Return `(B, M)` pairs where `1 <= M <= B` in deterministic order."""
    pairs = []
    for b in batch_sizes:
        for m in microbatches:
            if 1 <= m <= b and (b, m) not in pairs:
                pairs.append((b, m))
    return pairs


def _build_prefill_module(spec: dict, seed: int = 0):
    """Build a seeded plaintext encoder/decoder prefill module."""
    import jax

    import prix.nn.base as pm

    old = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(int(seed))
    try:
        n_meas = int(spec["measured_layers"])
        if spec["kind"] == "encoder":
            blocks = [
                TransformerBlock(spec["dim"], spec["heads"], spec["ffn"])
                for _ in range(n_meas)
            ]
            return blocks[0] if n_meas == 1 else nn.Sequential(*blocks)
        blocks = [
            nn.CachedDecoderBlock(
                spec["dim"],
                spec["heads"],
                spec["ffn"],
                n_kv_heads=spec["kv_heads"],
                layer_idx=i,
            )
            for i in range(n_meas)
        ]
        return blocks[0] if n_meas == 1 else nn.Sequential(*blocks)
    finally:
        pm._PARAM_KEY = old


def _build_decode_module(spec: dict, seed: int = 0):
    """Build a seeded `CachedDecoderLM` and embedding lookup table."""
    import jax

    import prix.nn.base as pm

    old = pm._PARAM_KEY
    pm._PARAM_KEY = jax.random.PRNGKey(int(seed))
    try:
        model = nn.CachedDecoderLM(
            vocab_size=spec["vocab"],
            dim=spec["dim"],
            n_layers=spec["n_layers"],
            n_heads=spec["heads"],
            ffn_dim=spec["ffn"],
            n_kv_heads=spec["kv_heads"],
        )
    finally:
        pm._PARAM_KEY = old
    rng = np.random.default_rng(int(seed) + 17)
    emb = rng.normal(0.0, 0.25, size=(spec["vocab"], spec["dim"])).astype(
        np.float32
    )
    return model, emb


def _sync_share(out):
    """Block until a `prix.Array` (or container of shares) completes."""
    import jax

    if hasattr(out, "share"):
        jax.block_until_ready(out.share)
    elif isinstance(out, (list, tuple)):
        for item in out:
            _sync_share(item)


def _bandwidth_metrics(online_bytes: float, time_s: float, bw_mbps) -> dict:
    """Compute sustained per-party Mbit/s and link utilization fraction."""
    if time_s <= 0:
        return {"achieved_mbps_1p": 0.0, "bandwidth_utilization": None}
    mbps = (float(online_bytes) * 8.0 / 1e6) / float(time_s)
    util = (mbps / float(bw_mbps)) if bw_mbps else None
    return {
        "achieved_mbps_1p": float(mbps),
        "bandwidth_utilization": float(util) if util is not None else None,
    }


def _annotate_scaling(grid: dict, metric_key: str) -> dict:
    """Annotate grid cells with `pipeline_speedup` and `batch_scaling`.

    Returns the peak-throughput cell summary.
    """
    base_b1 = None
    m1_by_b = {}
    for cell in grid.values():
        b, m = cell["batch_size"], cell["microbatches"]
        if m == 1:
            m1_by_b[b] = cell.get(metric_key)
            if b == 1:
                base_b1 = cell.get(metric_key)
    if base_b1 is None and m1_by_b:
        min_b = min(m1_by_b)
        base_b1 = m1_by_b[min_b]

    best_key, best_val = None, -1.0
    for k, cell in grid.items():
        val = float(cell.get(metric_key) or 0.0)
        b = cell["batch_size"]
        m1_val = m1_by_b.get(b)
        cell["pipeline_speedup"] = (
            float(val / m1_val) if (m1_val and m1_val > 0) else 1.0
        )
        cell["batch_scaling"] = (
            float(val / base_b1) if (base_b1 and base_b1 > 0) else 1.0
        )
        if val > best_val:
            best_val = val
            best_key = k

    if best_key is None:
        return {}
    best = grid[best_key]
    return {
        "cell": best_key,
        "batch_size": best["batch_size"],
        "microbatches": best["microbatches"],
        metric_key: best[metric_key],
        "pipeline_speedup": best["pipeline_speedup"],
        "batch_scaling": best["batch_scaling"],
        "achieved_mbps_1p": best.get("achieved_mbps_1p"),
        "bandwidth_utilization": best.get("bandwidth_utilization"),
    }


def _prefill_checkpoint_name(name: str, seq_len: int):
    """Map a prefill model + sequence length to a cached HF checkpoint."""
    if name == "bert_base" and seq_len == 16:
        return "bert_base_16"
    if name in ("bert_base", "bert_base_16", "bert_base_full") and (
        seq_len == PREFILL_MODELS[name]["seq_len"]
    ):
        return name
    return None


def _run_prefill_model(name: str, spec: dict, args, bw_mbps, env_rec: dict):
    """Benchmark prefill/encoder throughput across `(B, M)` inside a party."""
    c = prix.comm.get()
    c.set_verbosity(True)
    seq_len = int(args.seq_len or spec["seq_len"])
    dim = int(spec["dim"])
    n_layers = int(spec["n_layers"])
    meas_layers = int(spec["measured_layers"])
    scale_layers = n_layers / max(1, meas_layers)

    pairs = valid_grid(args.batch_sizes, args.microbatches)
    max_b = max(b for b, _ in pairs)
    ckpt_name = _prefill_checkpoint_name(name, seq_len)
    ckpt_meta = None
    prescale = {}
    if ckpt_name is not None:
        import jax

        ckpt = _reg.load_benchmark_checkpoint(ckpt_name)
        ckpt_meta = dict(ckpt["meta"])
        eps = float(ckpt_meta["eps"])
        n_meas = int(spec["measured_layers"])
        plain_blocks = [
            TransformerBlock(spec["dim"], spec["heads"], spec["ffn"], eps=eps)
            for _ in range(n_meas)
        ]
        priv_blocks = [
            TransformerBlock(spec["dim"], spec["heads"], spec["ffn"], eps=eps)
            for _ in range(n_meas)
        ]
        plain_mod = (
            plain_blocks[0] if n_meas == 1 else nn.Sequential(*plain_blocks)
        )
        priv_mod = (
            priv_blocks[0] if n_meas == 1 else nn.Sequential(*priv_blocks)
        )
        _reg.apply_checkpoint_weights(plain_mod, ckpt)
        _reg.apply_checkpoint_weights(priv_mod, ckpt)
        x_single = np.asarray(ckpt["x"], dtype=np.float32)
        x_cal = np.asarray(ckpt["x_cal"], dtype=np.float32)
        y_ref = np.asarray(ckpt["y_ref"], dtype=np.float64)
        with jax.default_device(jax.devices("cpu")[0]):
            ref_single = np.asarray(plain_mod(x_single), dtype=np.float64)
            rel = float(
                np.abs(ref_single - y_ref).max()
                / max(float(np.abs(y_ref).max()), 1e-12)
            )
            assert rel < 2e-5, (
                f"{name} prefill plaintext parity drift {rel:.3e} >= 2e-5"
            )
            prescale = {
                k: int(v[1])
                for k, v in nn.calibrate_norm_prescale(priv_mod, x_cal).items()
                if v[1] > 0
            }
        priv_mod.make_private(src=0)
        priv_mod.eval()
        x_pool = np.repeat(x_single, max_b, axis=0)
    else:
        plain_mod = _build_prefill_module(spec, seed=args.seed)
        priv_mod = _build_prefill_module(spec, seed=args.seed).make_private(
            src=0
        )
        priv_mod.eval()
        rng = np.random.default_rng(args.seed + 101)
        x_pool = rng.normal(0.0, 0.4, size=(max_b, seq_len, dim)).astype(
            np.float32
        )

    import gc

    import jax

    grid = {}
    for b, m in pairs:
        x_np = x_pool[:b]
        with jax.default_device(jax.devices("cpu")[0]):
            ref = np.asarray(plain_mod(x_np), dtype=np.float64)
        x_enc = prix.array(x_np, src=1)
        pipe = MicroBatchPipeline(num_microbatches=m, dim=0)

        def _pass(pipe=pipe, priv_mod=priv_mod, x_enc=x_enc):
            with prix.no_grad(), pipe:
                return priv_mod(x_enc)

        # Untimed warm-up / XLA compilation
        for _ in range(max(1, args.warmup)):
            _sync_share(_pass())
        if args.online_only:
            pre_w = dealer.record(_pass)
            pre_w.result = None
            with dealer.replay(pre_w):
                _sync_share(_pass())
            del pre_w

        times = []
        rounds_list, bytes_list, key_list, key_l128_list, maes, nmaes = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for _ in range(args.repeats):
            if args.online_only:
                dealer.reset_preproc_stats()
                pre = dealer.record(_pass)
                pre.result = None
                pre_st = dealer.get_preproc_stats()
                with dealer.replay(pre):
                    c.barrier()
                    c.reset_communication_stats()
                    t0 = time.perf_counter()
                    out = _pass()
                    _sync_share(out)
                    dt = time.perf_counter() - t0
                del pre
            else:
                dealer.reset_preproc_stats()
                c.barrier()
                c.reset_communication_stats()
                t0 = time.perf_counter()
                out = _pass()
                _sync_share(out)
                dt = time.perf_counter() - t0
                pre_st = dealer.get_preproc_stats()
            times.append(dt)
            rounds_list.append(int(c.comm_rounds))
            bytes_list.append(int(c.comm_bytes))
            key_list.append(int(pre_st.get("bytes", 0)))
            key_l128_list.append(int(pre_st.get("bytes_l128", 0)))
            got = np.asarray(out.reconstruct(), dtype=np.float64)
            diff = np.abs(got - ref)
            mae = float(np.mean(diff))
            ref_mean = float(np.mean(np.abs(ref)))
            maes.append(mae)
            nmaes.append(mae / ref_mean if ref_mean > 0.0 else mae)
            del out
        del x_enc, ref
        jax.clear_caches()
        gc.collect()

        med_t = float(np.median(times))
        tokens = int(b * seq_len)
        tok_per_min = 60.0 * tokens / max(med_t, 1e-12)
        sec_per_tok = med_t / max(tokens, 1)
        med_bytes = float(np.median(bytes_list))
        cell = {
            "batch_size": int(b),
            "microbatches": int(m),
            "seq_len": seq_len,
            "tokens": tokens,
            "online_only": bool(args.online_only),
            "time_s": med_t,
            "time_samples": [float(t) for t in times],
            "sec_per_token": float(sec_per_tok),
            "tokens_per_min": float(tok_per_min),
            "rounds": int(np.median(rounds_list)),
            "online_bytes_1p": med_bytes,
            "key_bytes_1p": float(np.median(key_list)),
            "key_bytes_1p_l128": float(np.median(key_l128_list)),
            "mae": float(np.median(maes)),
            "nmae": float(np.median(nmaes)),
            **_bandwidth_metrics(med_bytes, med_t, bw_mbps),
            "_env": env_rec,
        }
        if meas_layers == n_layers:
            cell["tokens_per_min_full"] = float(tok_per_min)
        else:
            cell["tokens_per_min_full_extrapolated"] = float(
                tok_per_min / scale_layers
            )
        key = f"B={b},M={m}"
        grid[key] = cell
        prix.print(
            f"  [prefill:{name}] {key}: {tok_per_min:,.1f} tok/min "
            f"({sec_per_tok * 1e3:.2f} ms/tok, {med_t:.3f}s, "
            f"bw={cell['achieved_mbps_1p']:.1f} Mbps)"
        )

    peak = _annotate_scaling(grid, "tokens_per_min")
    out = {
        "model": name,
        "seq_len": seq_len,
        "dim": dim,
        "n_layers": n_layers,
        "measured_layers": meas_layers,
        "measured": meas_layers == n_layers,
        "grid": grid,
        "peak": peak,
    }
    if ckpt_meta is not None:
        out["checkpoint"] = ckpt_meta["repo"]
        out["checkpoint_layer"] = int(ckpt_meta["layer_start"])
        if int(ckpt_meta["layer_end"]) - int(ckpt_meta["layer_start"]) > 1:
            out["checkpoint_layers"] = [
                int(ckpt_meta["layer_start"]),
                int(ckpt_meta["layer_end"]),
            ]
        out["prescale"] = prescale
    return out


def _run_decode_model(name: str, spec: dict, args, bw_mbps, env_rec: dict):
    """Benchmark KV-cached autoregressive decode throughput across `(B, M)`.

    Uses `CachedDecoderLM` + `KVCache` exclusively (no speculative decoding).
    """
    c = prix.comm.get()
    c.set_verbosity(True)
    prompt_len = int(args.prompt_len)
    new_tokens = int(args.new_tokens)

    plain_lm, emb_table = _build_decode_module(spec, seed=args.seed)
    priv_lm, _ = _build_decode_module(spec, seed=args.seed)
    priv_lm.make_private(src=0)
    priv_lm.eval()

    pairs = valid_grid(args.batch_sizes, args.microbatches)
    max_b = max(b for b, _ in pairs)
    rng = np.random.default_rng(args.seed + 211)
    prompt_ids_pool = rng.integers(
        0, spec["vocab"], size=(max_b, prompt_len), dtype=np.int64
    )

    def embed_plain(ids):
        return emb_table[np.asarray(ids, dtype=np.int64)]

    def embed_priv(ids):
        return prix.array(emb_table[np.asarray(ids, dtype=np.int64)], src=1)

    grid = {}
    for b, m in pairs:
        p_ids = prompt_ids_pool[:b]
        p_emb_np = embed_plain(p_ids)
        # Reference greedy tokens in float32 plaintext on CPU using KVCache:
        import jax

        with jax.default_device(jax.devices("cpu")[0]):
            ref_toks, _ = nn.generate_cached(
                plain_lm,
                p_emb_np,
                new_tokens=new_tokens + 1,
                embed_fn=embed_plain,
                last_only=True,
            )

        p_emb = prix.array(p_emb_np, src=1)
        pipe = MicroBatchPipeline(num_microbatches=m, dim=0)

        def _prefill_step(cache, pipe=pipe, p_emb=p_emb):
            with prix.no_grad(), pipe:
                logits = priv_lm(p_emb, kv_cache=cache, last_only=True)
                idx_enc = logits[:, -1, :].argmax(dim=-1, one_hot=False)
                return idx_enc

        def _decode_loop(cache, first_tok, pipe=pipe, b=b):
            tok = first_tok
            emitted = [tok]
            with prix.no_grad(), pipe:
                for _ in range(new_tokens):
                    step_emb = embed_priv(tok[:, None])
                    logits = priv_lm(step_emb, kv_cache=cache)
                    idx_enc = logits[:, -1, :].argmax(dim=-1, one_hot=False)
                    tok = (
                        np.rint(np.asarray(idx_enc.reconstruct()))
                        .reshape(b)
                        .astype(np.int64)
                    )
                    emitted.append(tok)
            return np.stack(emitted, axis=1)

        # Warm-up prefill + 1 cached decode step to compile kernels
        for _ in range(max(1, args.warmup)):
            w_cache = priv_lm.init_cache()
            w_idx = _prefill_step(w_cache)
            w_tok = (
                np.rint(np.asarray(w_idx.reconstruct()))
                .reshape(b)
                .astype(np.int64)
            )
            with prix.no_grad(), pipe:
                s_emb = embed_priv(w_tok[:, None])
                s_log = priv_lm(s_emb, kv_cache=w_cache)
                _ = s_log[:, -1, :].argmax(dim=-1, one_hot=False).reconstruct()

        pre_times, dec_times, tot_times = [], [], []
        dec_rounds, dec_bytes, dec_keys_l128, agrees = [], [], [], []

        for _ in range(args.repeats):
            cache = priv_lm.init_cache()
            c.barrier()
            t0 = time.perf_counter()
            idx0 = _prefill_step(cache)
            tok0 = (
                np.rint(np.asarray(idx0.reconstruct()))
                .reshape(b)
                .astype(np.int64)
            )
            t_pre = time.perf_counter() - t0

            dealer.reset_preproc_stats()
            c.barrier()
            c.reset_communication_stats()
            t1 = time.perf_counter()
            gen_toks = _decode_loop(cache, tok0)
            t_dec = time.perf_counter() - t1
            pre_st = dealer.get_preproc_stats()

            pre_times.append(t_pre)
            dec_times.append(t_dec)
            tot_times.append(t_pre + t_dec)
            dec_rounds.append(int(c.comm_rounds))
            dec_bytes.append(int(c.comm_bytes))
            dec_keys_l128.append(int(pre_st.get("bytes_l128", 0)))
            agrees.append(float(np.mean(gen_toks == ref_toks)))

        med_pre = float(np.median(pre_times))
        med_dec = float(np.median(dec_times))
        med_tot = float(np.median(tot_times))
        pre_tokens = int(b * prompt_len)
        dec_tokens = int(b * new_tokens)
        e2e_tokens = int(b * (new_tokens + 1))

        pre_tpm = 60.0 * pre_tokens / max(med_pre, 1e-12)
        dec_tpm = 60.0 * dec_tokens / max(med_dec, 1e-12)
        e2e_tpm = 60.0 * e2e_tokens / max(med_tot, 1e-12)
        dec_spt = med_dec / max(dec_tokens, 1)
        med_dec_bytes = float(np.median(dec_bytes))

        cell = {
            "batch_size": int(b),
            "microbatches": int(m),
            "prompt_len": prompt_len,
            "new_tokens": new_tokens,
            "prefill_tokens": pre_tokens,
            "decode_tokens": dec_tokens,
            "prefill_time_s": med_pre,
            "prefill_tokens_per_min": float(pre_tpm),
            "decode_time_s": med_dec,
            "decode_step_latency_s": float(med_dec / max(new_tokens, 1)),
            "decode_sec_per_token": float(dec_spt),
            "decode_tokens_per_min": float(dec_tpm),
            "total_time_s": med_tot,
            "e2e_tokens_per_min": float(e2e_tpm),
            "decode_rounds": int(np.median(dec_rounds)),
            "decode_online_bytes_1p": med_dec_bytes,
            "decode_key_bytes_1p_l128": float(np.median(dec_keys_l128)),
            "token_agree": float(np.median(agrees)),
            **_bandwidth_metrics(med_dec_bytes, med_dec, bw_mbps),
            "_env": env_rec,
        }
        key = f"B={b},M={m}"
        grid[key] = cell
        prix.print(
            f"  [kv_decode:{name}] {key}: decode {dec_tpm:,.1f} tok/min "
            f"({dec_spt:.3f} s/tok), prefill {pre_tpm:,.1f} tok/min, "
            f"agree={cell['token_agree'] * 100:.1f}%"
        )
        import gc

        jax.clear_caches()
        gc.collect()

    peak = _annotate_scaling(grid, "decode_tokens_per_min")
    return {
        "model": name,
        "vocab": int(spec["vocab"]),
        "dim": int(spec["dim"]),
        "n_layers": int(spec["n_layers"]),
        "model_layers": int(spec["model_layers"]),
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "grid": grid,
        "peak": peak,
    }


def _party_worker(mode_key: str, net_name: str, args):
    """Module-level party worker for `(mode_key, net_name)`."""
    title = apply_variant(
        mode_key,
        fss_prg=args.fss_prg,
        fss_prg_rounds=args.fss_prg_rounds,
        prng=args.prng,
    )
    prof = net_profile_dict(net_name)
    _, _, bw_mbps = NET_SPECS[net_name]
    env_rec = provenance.variant_env(
        extra={
            "variant": mode_key,
            "net_profile": prof,
        }
    )
    prix.print(f"=== mode={mode_key} ({title}) | net={net_name} ===")

    prefill_res = {}
    for m_name in args.prefill_models:
        prefill_res[m_name] = _run_prefill_model(
            m_name, PREFILL_MODELS[m_name], args, bw_mbps, env_rec
        )

    decode_res = {}
    for m_name in args.decode_models:
        decode_res[m_name] = _run_decode_model(
            m_name, DECODE_MODELS[m_name], args, bw_mbps, env_rec
        )

    return {
        "title": title,
        "net_profile": prof,
        "prefill": prefill_res,
        "kv_decode": decode_res,
        "_env": env_rec,
    }


def _default_out(device: str = "cpu"):
    dev = device.replace(":", "")
    if dev == "cpu":
        return os.path.join(
            BENCH_DIR, "results", f"throughput_cpu_{provenance.cpu_slug()}.json"
        )
    prefix = "gpu" if dev.startswith(("cuda", "rocm")) else dev
    return os.path.join(BENCH_DIR, "results", f"throughput_{prefix}_{dev}.json")


def parse_args(argv=None):
    """Parse CLI flags for `benchmark_throughput.py`."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--device",
        default="cpu",
        help=(
            "accelerator backend: 'cpu', 'cuda', 'rocm', or 'tpu' "
            "(default: cpu)"
        ),
    )
    p.add_argument(
        "--modes",
        default="spline,step",
        help="comma-separated PriX variant keys (default: spline,step)",
    )
    p.add_argument(
        "--nets",
        default="local,lan,wan",
        help=f"comma-separated network profiles ({','.join(NET_SPECS)})",
    )
    p.add_argument(
        "--prefill-models",
        default="bert_base,smollm2_135m",
        help=(
            "comma-separated prefill models "
            f"({','.join(PREFILL_MODELS)}; empty to skip)"
        ),
    )
    p.add_argument(
        "--decode-models",
        default="smollm2_block",
        help=(
            "comma-separated KV-cached decode models "
            f"({','.join(DECODE_MODELS)}; empty to skip)"
        ),
    )
    p.add_argument(
        "--batch-sizes",
        default="1,4,8,16",
        help="comma-separated batch sizes B (default: 1,4,8,16)",
    )
    p.add_argument(
        "--microbatches",
        default="1,2,4",
        help="comma-separated MicroBatchPipeline depths M (1 = synchronous)",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="override prefill sequence length L (default: per-model)",
    )
    p.add_argument(
        "--prompt-len",
        type=int,
        default=64,
        help="prompt length prefilled into KVCache before decode (default: 64)",
    )
    p.add_argument(
        "--new-tokens",
        type=int,
        default=16,
        help="autoregressive KVCache decode steps to time (default: 16)",
    )
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--online-only",
        action="store_true",
        help="time replay of recorded randomness on prefill passes",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fss-prg",
        default="auto",
        choices=["chacha", "aes128", "auto"],
    )
    p.add_argument("--fss-prg-rounds", type=int, default=None)
    p.add_argument(
        "--prng",
        default="auto",
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument("--out", default=None)

    args = p.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    args.nets = [n.strip() for n in args.nets.split(",") if n.strip()]
    args.prefill_models = [
        m.strip() for m in args.prefill_models.split(",") if m.strip()
    ]
    args.decode_models = [
        m.strip() for m in args.decode_models.split(",") if m.strip()
    ]
    args.batch_sizes = [
        int(x) for x in args.batch_sizes.split(",") if x.strip()
    ]
    args.microbatches = [
        int(x) for x in args.microbatches.split(",") if x.strip()
    ]

    known_modes = set(all_variant_keys())
    bad_modes = [m for m in args.modes if m not in known_modes]
    if bad_modes:
        p.error(f"unknown modes: {bad_modes}")
    bad_nets = [n for n in args.nets if n not in NET_SPECS]
    if bad_nets:
        p.error(f"unknown nets {bad_nets}; choose from {list(NET_SPECS)}")
    bad_pre = [m for m in args.prefill_models if m not in PREFILL_MODELS]
    if bad_pre:
        p.error(f"unknown prefill models: {bad_pre}")
    bad_dec = [m for m in args.decode_models if m not in DECODE_MODELS]
    if bad_dec:
        p.error(f"unknown decode models: {bad_dec}")
    if not valid_grid(args.batch_sizes, args.microbatches):
        p.error("no valid (B, M) pairs with 1 <= M <= B")
    if args.new_tokens < 1 or args.prompt_len < 1:
        p.error("--prompt-len and --new-tokens must be >= 1")
    args.out = args.out or _default_out(args.device)
    return args


def main(argv=None):
    """Run the throughput and pipelining benchmark CLI."""
    args = parse_args(argv)
    load = provenance.check_load(
        args.max_load, args.ignore_load, what="throughput benchmark"
    )
    ckpt_models = [
        name
        for m in args.prefill_models
        for name in (
            _prefill_checkpoint_name(
                m, int(args.seq_len or PREFILL_MODELS[m]["seq_len"])
            ),
        )
        if name is not None
    ]
    _reg.ensure_benchmark_checkpoints(ckpt_models)
    t_start = time.perf_counter()
    results = {
        "_meta": {
            "args": dict(vars(args)),
            "grid": valid_grid(args.batch_sizes, args.microbatches),
            "loadavg_start": load,
        }
    }

    first_env = None
    for mode_key in args.modes:
        base_mode = variant_spec(mode_key)[0]
        mode_entry = {"nets": {}}
        for net_name in args.nets:
            net_arg, _, _ = NET_SPECS[net_name]
            with prix.cfg.temp_override({}):
                prix.cfg.load_config(base_mode)
                provenance.use_simulated_dealer()
                net_res = prix.run(
                    functools.partial(_party_worker, mode_key, net_name, args),
                    world_size=2,
                    device=args.device,
                    transport="tcp",
                    network=net_arg,
                )
            mode_entry["title"] = net_res["title"]
            mode_entry.setdefault("_env", net_res["_env"])
            if first_env is None:
                first_env = net_res["_env"]
            mode_entry["nets"][net_name] = {
                "net_profile": net_res["net_profile"],
                "prefill": net_res["prefill"],
                "kv_decode": net_res["kv_decode"],
            }
        results[mode_key] = mode_entry

    wall_s = time.perf_counter() - t_start
    results["_meta"]["wall_s"] = wall_s
    results["_env"] = {
        "git": provenance.git_info(),
        "git_commit": (provenance.git_info().get("commit") or "")[:12],
        "host": platform.node(),
        "cpu": provenance.cpu_model(),
        "python": platform.python_version(),
        "prg": (first_env or {}).get("prg"),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(provenance._plain(results), f, indent=2)
    print(f"Saved throughput results to {args.out} (wall {wall_s:.1f} s)")


if __name__ == "__main__":
    main()

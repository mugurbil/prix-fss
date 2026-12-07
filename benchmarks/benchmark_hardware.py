#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Cross-hardware ring-kernel, 2PC block, and XLA compile-time benchmarks.

Two sub-benchmarks share this driver (selectable via `--bench`):

1. `hardware` (default): measures bit-exactness and latency of PriX's mod-2^64
   ring matmuls (`prix.ring._int64_matmul`) against float32 plaintext on the
   active backend (`cpu`, `cuda`, `rocm`, `tpu`, `metal`), followed by a 2PC
   Transformer block under `mode=sigma` (plus an optional heterogeneous
   `[device, "cpu"]` parity/latency check when `--hetero-cpu` is passed).
   Drop one JSON per hardware target (`hardware_<dev>_<slug>.json`) into
   `benchmarks/results/` and `make_tables.py` merges them into `hardware.tex`.

2. `compile`: measures JAX/XLA cold compilation time (empty persistent cache),
   warm-cache process startup time (new process reusing `~/.cache/prix/jax`),
   steady-state execution latency, and on-disk cache size. Writes
   `compile_<dev>_<slug>.json` -> `compile.tex`.

Usage:
  python benchmarks/benchmark_hardware.py --bench hardware --device cpu \\
      --out benchmarks/results/hardware_cpu.json
  python benchmarks/benchmark_hardware.py --bench compile --device cpu \\
      --out benchmarks/results/compile_cpu.json
"""

import argparse
import functools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import provenance as _prov  # noqa: E402

MATMUL_SHAPES = {
    "ffn_up": ((128, 768), (768, 3072), "BERT FFN up (128x768x3072)"),
    "ffn_down": ((128, 3072), (3072, 768), "BERT FFN down (128x3072x768)"),
    "attn_qk": ((1, 12, 128, 64), (1, 12, 64, 128), "Attn QK^T (12x128x64)"),
}
SMOKE_MATMUL_SHAPES = {
    "ffn_up": ((16, 64), (64, 128), "Tiny FFN up (16x64x128)"),
    "attn_qk": ((1, 2, 16, 32), (1, 2, 32, 16), "Tiny QK^T (2x16x32)"),
}
BLOCK_MODELS = {
    "bert_base": (768, 12, 3072, 128),
    "bert_base_16": (768, 12, 3072, 16),
    "gpt2_64": (768, 12, 3072, 64),
    "tiny": (64, 2, 256, 16),
}


def _block(d, h, ffn, eps=1e-5):
    from benchmark_fss_modes import TransformerBlock

    return TransformerBlock(d, h, ffn, eps=eps)


def _load_hardware_workload(model_name, calibrate=True):
    """Build block, load real HF checkpoint if registered, and calibrate."""
    import jax
    import model_registry as _reg

    from prix.models.gpt import GPTBlock
    import prix.nn as nn

    d, h, ffn, L = BLOCK_MODELS[model_name]
    np.random.seed(123)
    if model_name.startswith("gpt2"):
        blk = GPTBlock(d, h, approximate_gelu=True)
    else:
        eps = 1e-12 if model_name.startswith("bert") else 1e-5
        blk = _block(d, h, ffn, eps=eps)
    if _reg.has_benchmark_checkpoint(model_name):
        ckpt = _reg.load_benchmark_checkpoint(model_name)
        _reg.apply_checkpoint_weights(blk, ckpt)
        x_np = np.asarray(ckpt["x"], dtype=np.float32)
        x_cal = np.asarray(ckpt["x_cal"], dtype=np.float32)
        y_ref = np.asarray(ckpt["y_ref"], dtype=np.float64)
        with jax.default_device(jax.devices("cpu")[0]):
            ref = np.asarray(blk(x_np), dtype=np.float64)
            rel = float(
                np.abs(ref - y_ref).max()
                / max(float(np.abs(y_ref).max()), 1e-12)
            )
            assert rel < 2e-5, (
                f"{model_name} hardware parity drift {rel:.3e} >= 2e-5"
            )
            prescale = (
                {
                    k: int(v[1])
                    for k, v in nn.calibrate_norm_prescale(blk, x_cal).items()
                    if v[1] > 0
                }
                if calibrate
                else {}
            )
        return blk, x_np, ref, dict(ckpt["meta"]), prescale
    x_np = (
        np.random.default_rng(0)
        .normal(0.0, 0.5, size=(1, L, d))
        .astype(np.float32)
    )
    with jax.default_device(jax.devices("cpu")[0]):
        ref = np.asarray(blk(x_np), dtype=np.float64)
    return blk, x_np, ref, None, {}


def _rand_i64(rng, shape):
    info = np.iinfo(np.int64)
    return rng.integers(
        info.min, info.max, size=shape, dtype=np.int64, endpoint=True
    )


def _detect_matmul_impl(device):
    """Return the active ring matmul implementation label on this host."""
    override = os.environ.get("PRIX_MATMUL_IMPL", "auto").strip().lower()
    if override and override != "auto":
        return override
    if device in ("metal", "mps"):
        return os.environ.get("PRIX_METAL_MATMUL_IMPL", "msl_u64").strip()
    import jax

    backend = jax.default_backend()
    if backend == "tpu":
        return "int8"
    if backend == "gpu":
        try:
            import prix.ring as ring

            return "int8" if ring._use_int8_matmul() else "f64"
        except Exception:  # noqa: BLE001
            return "f64"
    try:
        from prix.runtime.csrc_loader import cpu_matmul_isa

        isa = cpu_matmul_isa()
        if isa == 2:
            return "avx512"
        if isa == 1:
            return "avx2"
    except Exception:  # noqa: BLE001
        pass
    return "f64"


def _bench_ring_matmuls(device, shapes, repeats):
    """Benchmark bit-exact mod-2^64 ring matmuls vs float32 plaintext."""
    if device == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    elif device in ("metal", "mps"):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("PRIX_DEVICE", "metal")
    elif str(device).startswith("rocm"):
        os.environ.setdefault("JAX_PLATFORMS", "rocm,cpu")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR") in (
            None,
            "",
            "cuda_async",
        ):
            os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "default"
    elif str(device).startswith("cuda"):
        os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import prix.ring as ring

    rng = np.random.default_rng(0)
    impl = _detect_matmul_impl(device)
    out = {}
    all_exact = True

    ring_fn = ring._int64_matmul
    f32_fn = jax.jit(jnp.matmul)

    for key, (sa, sb, label) in shapes.items():
        a_np = _rand_i64(rng, sa)
        b_np = _rand_i64(rng, sb)
        ref = np.matmul(a_np, b_np)

        a_j = jnp.asarray(a_np)
        b_j = jnp.asarray(b_np)
        y = ring_fn(a_j, b_j)
        jax.block_until_ready(y)
        exact = bool(np.array_equal(np.asarray(y, dtype=np.int64), ref))
        all_exact = all_exact and exact

        r_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(ring_fn(a_j, b_j))
            r_times.append((time.perf_counter() - t0) * 1e3)

        af = jnp.asarray(rng.standard_normal(sa, dtype=np.float32))
        bf = jnp.asarray(rng.standard_normal(sb, dtype=np.float32))
        jax.block_until_ready(f32_fn(af, bf))
        f_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            jax.block_until_ready(f32_fn(af, bf))
            f_times.append((time.perf_counter() - t0) * 1e3)

        r_ms = float(statistics.median(r_times))
        f_ms = float(statistics.median(f_times))
        out[key] = {
            "label": label,
            "lhs": list(sa),
            "rhs": list(sb),
            "bit_exact": exact,
            "ring_ms": r_ms,
            "f32_ms": f_ms,
            "overhead_x": r_ms / f_ms if f_ms > 0 else None,
            "impl": impl,
        }
    return out, all_exact, impl


def _block_party(model_name, mode, repeats, online_only):
    """2PC worker run under `prix.run` for block timing + provenance."""
    import gc

    import jax

    import prix
    import prix.communicator as comm
    import prix.dealer as dealer

    blk, x_np, ref, ckpt_meta, prescale = _load_hardware_workload(
        model_name, calibrate=True
    )
    blk.make_private(src=0)
    blk.eval()
    x_enc = prix.array(x_np, src=1)
    c = comm.get()
    c.set_verbosity(True)

    def _run_forward():
        out = blk(x_enc)
        jax.block_until_ready(out.share)
        return out

    # Warmup / compile pass
    y0 = _run_forward().reconstruct()
    diff = np.abs(np.asarray(y0, dtype=np.float64) - ref)
    mae = float(np.mean(diff))
    ref_mean = float(np.mean(np.abs(ref)))
    nmae = mae / ref_mean if ref_mean > 0.0 else mae

    times = []
    rounds = 0
    online_bytes_1p = 0
    if online_only:
        bundle = dealer.record(blk, prix.zeros(*x_np.shape))
        bundle.result = None
        with dealer.replay(bundle):
            _run_forward()
        del bundle
        gc.collect()
        for _ in range(repeats):
            bundle = dealer.record(blk, prix.zeros(*x_np.shape))
            bundle.result = None
            with dealer.replay(bundle):
                c.barrier()
                c.reset_communication_stats()
                t0 = time.perf_counter()
                _run_forward()
                times.append(time.perf_counter() - t0)
                st = c.get_communication_stats()
                rounds = int(st.get("rounds", 0))
                online_bytes_1p = int(st.get("bytes", 0))
            del bundle
            gc.collect()
    else:
        for _ in range(repeats):
            c.barrier()
            c.reset_communication_stats()
            t0 = time.perf_counter()
            _run_forward()
            times.append(time.perf_counter() - t0)
            st = c.get_communication_stats()
            rounds = int(st.get("rounds", 0))
            online_bytes_1p = int(st.get("bytes", 0))

    out = {
        "model": model_name,
        "mode": mode,
        "online_only": bool(online_only),
        "block_time_s": float(statistics.median(times)),
        "times_s": [float(t) for t in times],
        "rounds": rounds,
        "online_bytes_1p": online_bytes_1p,
        "mae": mae,
        "nmae": nmae,
        "_env": _prov.variant_env(),
    }
    if ckpt_meta is not None:
        out["checkpoint"] = ckpt_meta["repo"]
        out["checkpoint_layer"] = int(ckpt_meta["layer_start"])
        out["prescale"] = prescale
    return out


def _compile_party(model_name):
    """Single-session 2PC worker used to time cold vs cached XLA runs."""
    import prix

    blk, x_np, _, _, _ = _load_hardware_workload(model_name, calibrate=True)
    blk.make_private(src=0)
    blk.eval()
    x_enc = prix.array(x_np, src=1)

    t0 = time.perf_counter()
    blk(x_enc).reconstruct()
    first_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    blk(x_enc).reconstruct()
    second_s = time.perf_counter() - t1

    return {
        "first_s": float(first_s),
        "second_s": float(second_s),
        "_env": _prov.variant_env(),
    }


def _dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _run_with_mode_and_prg(fn, mode, prg_ov, device):
    """Run 2PC `fn` with `mode` and PRG overrides loaded before `prix.init`."""
    import prix

    with prix.cfg.temp_override({}):
        prix._load_config_keeping_opt_ins(mode, prg_ov)
        for k, v in prg_ov.items():
            prix.cfg[k] = v
        return prix.run(fn, world_size=2, device=device)


def _run_compile_probe_child(args):
    """Run one compile probe inside a fresh Python process."""
    _prov.use_simulated_dealer(True)
    prg_ov = _prg_overrides(args)
    dev = None if args.device == "auto" else args.device
    res = _run_with_mode_and_prg(
        functools.partial(_compile_party, args.child_model),
        args.child_mode,
        prg_ov,
        dev,
    )
    print(json.dumps(res))


def _run_matmuls_probe_child(args):
    """Run ring matmul benchmark inside a fresh Python process."""
    shapes = SMOKE_MATMUL_SHAPES if args.smoke else MATMUL_SHAPES
    matmuls, all_exact, impl = _bench_ring_matmuls(
        args.device, shapes, args.matmul_repeats
    )
    print(
        json.dumps(
            {
                "matmuls": matmuls,
                "all_exact": all_exact,
                "impl": impl,
            }
        )
    )


def _prg_overrides(args):
    ov = {}
    if getattr(args, "prng", None):
        ov["mpc.prng"] = args.prng
    if getattr(args, "fss_prg", None):
        ov["mpc.fss_prg"] = args.fss_prg
    return ov


def run_hardware(args):
    """Run ring matmul + 2PC block benchmark on one hardware target."""
    if not args.ignore_load:
        _prov.check_load(args.max_load)

    mm_cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_child-matmuls",
        "--device",
        args.device,
        "--matmul-repeats",
        str(args.matmul_repeats),
    ]
    if args.smoke:
        mm_cmd.append("--smoke")
    mm_raw = subprocess.run(mm_cmd, capture_output=True, text=True, check=True)
    mm_res = json.loads(mm_raw.stdout.strip().splitlines()[-1])
    matmuls = mm_res["matmuls"]
    all_exact = bool(mm_res["all_exact"])
    impl = mm_res["impl"]
    if not all_exact:
        raise RuntimeError("Ring matmul bit-exactness check failed!")

    _prov.use_simulated_dealer(True)
    prg_ov = _prg_overrides(args)
    model = "tiny" if args.smoke else args.model
    import model_registry as _reg

    _reg.ensure_benchmark_checkpoints([model])
    dev = None if args.device == "auto" else args.device

    block_res = _run_with_mode_and_prg(
        functools.partial(
            _block_party,
            model,
            args.mode,
            args.repeats,
            args.online_only,
        ),
        args.mode,
        prg_ov,
        dev,
    )
    out = {
        "_meta": {
            "bench": "hardware",
            "device": args.device,
            "label": args.label
            or ("CPU" if args.device == "cpu" else args.device),
            "matmul_impl": impl,
            "all_bit_exact": all_exact,
        },
        "matmuls": matmuls,
        "block": block_res,
        "_env": block_res["_env"],
    }

    if args.hetero_cpu and args.device != "cpu":
        hetero = _run_with_mode_and_prg(
            functools.partial(
                _block_party,
                model,
                args.mode,
                args.repeats,
                args.online_only,
            ),
            args.mode,
            prg_ov,
            [args.device, "cpu"],
        )
        out["hetero_cpu"] = hetero

    return out


def run_compile(args):
    """Measure cold XLA compile vs cached warm start in fresh processes."""
    if not args.ignore_load:
        _prov.check_load(args.max_load)

    models = (
        ["tiny"]
        if args.smoke
        else [m.strip() for m in args.compile_models.split(",") if m.strip()]
    )
    modes = (
        ["sigma"]
        if args.smoke
        else [m.strip() for m in args.compile_modes.split(",") if m.strip()]
    )
    import model_registry as _reg

    _reg.ensure_benchmark_checkpoints(models)
    runs = {}
    env0 = None

    for mode in modes:
        for model in models:
            with tempfile.TemporaryDirectory(prefix="prix_compile_") as cdir:
                env = os.environ.copy()
                env["JAX_COMPILATION_CACHE_DIR"] = cdir
                env["PRIX_COMPILATION_CACHE"] = "1"
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--_child-compile",
                    "--child-model",
                    model,
                    "--child-mode",
                    mode,
                    "--device",
                    args.device,
                    "--fss-prg",
                    args.fss_prg,
                    "--prng",
                    args.prng,
                ]
                cold_raw = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, check=True
                )
                cold = json.loads(cold_raw.stdout.strip().splitlines()[-1])
                cache_mb = _dir_bytes(cdir) / 1e6

                warm_raw = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, check=True
                )
                warm = json.loads(warm_raw.stdout.strip().splitlines()[-1])

                key = f"{mode}/{model}"
                runs[key] = {
                    "mode": mode,
                    "model": model,
                    "cold_s": cold["first_s"],
                    "warm_cache_s": warm["first_s"],
                    "steady_s": min(cold["second_s"], warm["second_s"]),
                    "cache_speedup_x": (
                        cold["first_s"] / warm["first_s"]
                        if warm["first_s"] > 0
                        else None
                    ),
                    "cache_mb": float(cache_mb),
                    "_env": warm["_env"],
                }
                if env0 is None:
                    env0 = warm["_env"]

    return {
        "_meta": {
            "bench": "compile",
            "device": args.device,
            "label": args.label
            or ("CPU" if args.device == "cpu" else args.device),
        },
        "runs": runs,
        "_env": env0 or _prov.host_info(),
    }


def main():
    """CLI entry point for hardware and XLA compile-time benchmarks."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bench", choices=("hardware", "compile"), default="hardware"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--label", default="")
    p.add_argument("--mode", default="sigma")
    p.add_argument("--model", default="bert_base")
    p.add_argument("--compile-models", default="bert_base_16,bert_base")
    p.add_argument("--compile-modes", default="sigma,step")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--matmul-repeats", type=int, default=10)
    p.add_argument("--online-only", action="store_true")
    p.add_argument("--hetero-cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fss-prg", default="auto")
    p.add_argument("--prng", default="auto")
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument("--out", default="")
    # Internal single-process child modes for compile & ring-matmul probes.
    p.add_argument(
        "--_child-compile", action="store_true", help=argparse.SUPPRESS
    )
    p.add_argument(
        "--_child-matmuls", action="store_true", help=argparse.SUPPRESS
    )
    p.add_argument("--child-model", default="tiny", help=argparse.SUPPRESS)
    p.add_argument("--child-mode", default="spline", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._child_compile:
        _run_compile_probe_child(args)
        return
    if args._child_matmuls:
        _run_matmuls_probe_child(args)
        return

    res = run_compile(args) if args.bench == "compile" else run_hardware(args)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {args.out}")
    else:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

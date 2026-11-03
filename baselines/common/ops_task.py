"""The operation workload every system runs: same inputs, same references.

Needs numpy only. ``run_ops`` takes a framework adapter, so PriX and each
CrypTen-family library execute the same list, and a failing op is recorded with
its error rather than stopping the run: an upstream defect is a result, not
something to fix.
"""

import math
import statistics
import time

import numpy as np

_erf = np.vectorize(math.erf)


def inputs():
    """Return the fixed plaintext inputs of every op."""
    rng = np.random.RandomState(42)
    return {
        "a": rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32),
        "b": rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32),
        "pos": rng.uniform(0.5, 4.0, size=(32, 64)).astype(np.float32),
        "act": rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32),
        "attn": rng.uniform(-2.0, 2.0, size=(4, 32, 32)).astype(np.float32),
        "ln": rng.uniform(-2.0, 2.0, size=(4, 32, 64)).astype(np.float32),
    }


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def _silu(x):
    return x / (1 + np.exp(-x))


def _layernorm(x, eps=1e-5):
    x64 = np.asarray(x, dtype=np.float64)
    m = x64.mean(axis=-1, keepdims=True)
    v = ((x64 - m) ** 2).mean(axis=-1, keepdims=True)
    return (x64 - m) / np.sqrt(v + eps)


def _private_layernorm(x, eps=1e-5):
    if hasattr(x, "layernorm"):
        try:
            return x.layernorm(1, 0)
        except Exception:
            pass
    mean = x.mean(-1, keepdim=True)
    diff = x - mean
    var = diff.square().mean(-1, keepdim=True)
    return diff * (var + eps).inv_sqrt()


# name -> (private computation on the shared tensors, plaintext reference)
OPS = {
    "Private MatMul (128x128)": (
        lambda t: t["a"].matmul(t["b"]),
        lambda v: v["a"] @ v["b"],
    ),
    "Private Mul (128x128)": (
        lambda t: t["a"] * t["b"],
        lambda v: v["a"] * v["b"],
    ),
    "Comparison / ReLU (32x64)": (
        lambda t: t["act"].relu(),
        lambda v: np.maximum(v["act"], 0),
    ),
    "Exp (32x64)": (lambda t: t["act"].exp(), lambda v: np.exp(v["act"])),
    "Reciprocal (32x64)": (
        lambda t: t["pos"].reciprocal(),
        lambda v: 1 / v["pos"],
    ),
    "InvSqrt (32x64)": (
        lambda t: t["pos"].inv_sqrt(),
        lambda v: v["pos"] ** -0.5,
    ),
    "GeLU (32x64)": (lambda t: t["act"].gelu(), lambda v: _gelu(v["act"])),
    "SiLU (32x64)": (lambda t: t["act"].silu(), lambda v: _silu(v["act"])),
    "Softmax (4x32x32)": (
        lambda t: t["attn"].softmax(dim=-1),
        lambda v: _softmax(v["attn"]),
    ),
    "LayerNorm (4x32x64)": (
        lambda t: _private_layernorm(t["ln"]),
        lambda v: _layernorm(v["ln"]),
    ),
}


def measure(fn, warmup, repeats, to_plain=None, reference=None, comm=None):
    """Return the median wall time of ``fn``.

    Adds the rounds and bytes of one run from ``comm`` (reset, read) when
    available. The dict always has ``ok``; a failure holds ``error`` instead
    of timings.
    """
    try:
        out = None
        for _ in range(warmup):
            out = fn()
        samples = []
        stats = None
        for _ in range(repeats):
            if comm:
                comm[0]()
            t0 = time.perf_counter()
            out = fn()
            samples.append((time.perf_counter() - t0) * 1e3)
            if comm:
                stats = comm[1]()
        res = {
            "ok": True,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
            "repeats": repeats,
        }
        if stats:
            res.update(stats)
        if to_plain is not None and reference is not None:
            got = np.asarray(to_plain(out), dtype=np.float64)
            ref64 = np.asarray(reference, dtype=np.float64)
            diff = np.abs(got - ref64)
            res["mae"] = float(diff.mean())
            res["max_abs_err"] = float(diff.max())
        return res
    # An upstream failure is the measurement.
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def run_ops(
    to_private, to_plain, warmup, repeats, comm=None, names=None, log=None
):
    """Run every op through the framework's adapters.

    ``to_private(ndarray)`` shares an input and ``to_plain(result)`` opens one.
    """
    plain = inputs()
    shared = {k: to_private(v) for k, v in plain.items()}
    results = {}
    for name, (private, reference) in OPS.items():
        if names and name not in names:
            continue
        results[name] = measure(
            lambda private=private: private(shared),
            warmup,
            repeats,
            to_plain,
            reference(plain),
            comm,
        )
        if log:
            log(f"{name}: {results[name]}")
    return results

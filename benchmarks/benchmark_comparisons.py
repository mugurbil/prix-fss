#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Comparison micro-benchmark for the comparison paper (paper/comparison.tex).

Measures standalone comparison primitives for N in --parties on identical
inputs, with a simulated dealer (cost measurement only):
  step_2r      2-round Pi_Cmp (ring monomials, mpc.cmp = step_2r)
  step_3r      3-round Pi_Cmp^(3) (merged F_2 + daBit, mpc.cmp = step_3r)
  malten4_4in  4-round nu=4 Mobius chunks + 4-input AND tree + daBit
  malten4      6-round Malten et al. P^{logR, nu=4} (Mobius + tree + daBit)
  edabit       8-round edaBit + binary prefix-borrow tree + daBit (any N >= 2)
  gmw          GMW carry-lookahead circuit (mpc.cmp = gmw; full A2B)
  fss          2-party DCF comparison (mode sigma, N = 2 only)
All comparisons use n = --bits (mpc.cmp_bits / mpc.fss_bits). Operations:
  ltz       1{x < 0}
  relu      (max(x, 0), 1{x < 0}) fused
  trunc     faithful deterministic truncation by 16 bits (Step, edaBit & FSS)
  rowmax    Softmax row max over rows of 128 entries (7-level pairwise max tree;
            per-element costs are per input entry)

For each (network, N, backend, op) we report medians over --repeats timed runs
after one untimed warm-up (benchmark_fss_modes._timed): rounds, online bytes
sent by ONE party, materialized preprocessing storage ONE party holds (at
lambda = 128; including the 16 B root seed for FSS DCF keys to match Step and
GMW storage accounting), wall-clock time and MAE against float64. With
--online-only, each repeat records correlated randomness via dealer.record
first (measuring offline generation time as time_offline_s / time_offline_ms)
and times only the replay online phase (time_s / time_ms). Each variant records
provenance.variant_env() in the party process after its overrides.
"""

import argparse
import gc
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_fss_modes as _fm  # noqa: E402
import edabit_baseline as _edabit  # noqa: E402, F401
import provenance  # noqa: E402

import prix  # noqa: E402
from prix.config import cfg  # noqa: E402

BACKENDS = (
    "step_2r",
    "step_3r",
    "malten4_4in",
    "malten4",
    "edabit",
    "gmw",
    "fss",
)
OPS = ("ltz", "relu", "gate", "trunc", "rowmax")
NETWORKS = ("local", "lan", "wan")
TRUNC_SHIFT = 16
GATE_WIDTH = 8.0
# rowmax: Softmax max over rows of this length (a log2(L)-level max tree).
ROWMAX_L = 128
# prix.dealer._acct_fss_key omits the 128-bit DCF root seed (seed-derivable),
# while Step and GMW accounting report full materialized per-party storage
# including seed-derivable masks/shares. Adding 16 B aligns FSS storage with
# Step/GMW and with paper/comparison.tex Tables 3 and 5.
FSS_ROOT_SEED_BYTES = 16.0


def _apply_backend(backend, bits, prng=None, fss_prg=None):
    """Load the preset for `backend` inside a party process."""
    if backend == "fss":
        prix.set_mode("sigma", overrides={"mpc.fss_bits": int(bits)})
    else:
        prix.set_mode(
            "poly",
            overrides={"mpc.cmp": backend, "mpc.cmp_bits": int(bits)},
        )
    if prng is not None:
        cfg.mpc.prng = prng
    if fss_prg is not None:
        cfg.mpc.fss_prg = _fm._resolve_fss_prg(fss_prg)
    from prix.runtime.jit import sync_prng_mode

    sync_prng_mode()


def _rowmax_len(n):
    """Row length for the rowmax op: ROWMAX_L, or n if n is not a multiple."""
    return ROWMAX_L if n % ROWMAX_L == 0 else n


def _op_fn(op, backend, x):
    from prix import comparisons

    if op == "rowmax":
        n = int(x.size(0))
        rows = x.reshape(n // _rowmax_len(n), _rowmax_len(n))

        def _rowmax():
            # Pairwise max tree; each level is one max_pairwise on the
            # active comparison backend (Pi_ReLU, Pi_ReLU^(3), GMW or DCF).
            with cfg.temp_override({"functions.max.method": "tree"}):
                return rows.max(dim=-1, return_argmax=False)

        return _rowmax
    if op == "ltz":
        return lambda: comparisons.ltz(x)
    if op == "relu":
        return lambda: comparisons.relu(x, return_ltz=True)[0]
    if op == "gate":

        def _gate():
            _is_neg, in_band, neg_part = comparisons.ltz_and_abs_lt(
                x, GATE_WIDTH, return_neg_part=True
            )
            # Local combination (zero comm) keeps all gate outputs live and
            # lets _timed verify both x * 1{x < 0} and 1{|x| < GATE_WIDTH}.
            return neg_part + in_band

        return _gate
    if backend == "fss":
        from prix import fss

        return lambda: fss.sigma_ars_trunc(x, TRUNC_SHIFT, round_nearest=True)
    if backend == "edabit":
        return lambda: _edabit.edabit_trunc(x, TRUNC_SHIFT, round_nearest=True)
    if backend == "malten4_4in":
        return lambda: _edabit.malten4_4in_trunc(
            x, TRUNC_SHIFT, round_nearest=True
        )
    if backend == "malten4":
        return lambda: _edabit.malten4_trunc(x, TRUNC_SHIFT, round_nearest=True)
    from prix import step

    return lambda: step.step_ars(
        x, TRUNC_SHIFT, round_nearest=True, f2_monos=(backend == "step_3r")
    )


def _ref(op, x_np):
    x = x_np.astype(np.float64)
    if op == "ltz":
        return (x < 0).astype(np.float64)
    if op == "relu":
        return np.maximum(x, 0.0)
    if op == "gate":
        return np.where(x < 0.0, x, 0.0) + (np.abs(x) < GATE_WIDTH).astype(
            np.float64
        )
    if op == "rowmax":
        return x.reshape(-1, _rowmax_len(x.size)).max(axis=1)
    return None  # trunc changes the fixed-point scale; costs only


def _party_main(args, network):
    """Run every backend and op in one party session."""
    import jax

    prev_online_only = _fm.ONLINE_ONLY
    _fm.ONLINE_ONLY = bool(args.online_only)
    c = prix.comm.get()
    c.set_verbosity(True)  # count rounds and bytes
    n_parties = c.get_world_size()
    rng = np.random.RandomState(1234)
    x_np = rng.uniform(-1000.0, 1000.0, size=args.n).astype(np.float32)
    out = {}
    try:
        for backend in args.backends:
            if backend == "fss" and n_parties != 2:
                continue
            _apply_backend(backend, args.bits, args.prng, args.fss_prg)
            key = f"{network}/N{n_parties}/{backend}"
            res = {
                "network": network,
                "parties": n_parties,
                "backend": backend,
                "bits": int(args.bits),
                "n": int(args.n),
                "online_only": bool(args.online_only),
                "ops": {},
            }
            res["_env"] = provenance.variant_env(
                extra={
                    "variant": key,
                    "network": network,
                    "online_only": bool(args.online_only),
                }
            )
            for op in args.ops:
                if op == "trunc" and backend not in (
                    "step_2r",
                    "step_3r",
                    "malten4_4in",
                    "malten4",
                    "edabit",
                    "fss",
                ):
                    continue
                x = prix.array(x_np, src=0)
                _, st = _fm._timed(
                    _op_fn(op, backend, x), args.repeats, c, ref=_ref(op, x_np)
                )
                st["time_ms"] = st["time_s"] * 1000.0
                if "time_offline_s" in st:
                    st["time_offline_ms"] = st["time_offline_s"] * 1000.0
                st["online_bytes_per_elem"] = st["online_bytes_1p"] / args.n
                if op == "rowmax":
                    st["rowmax_len"] = _rowmax_len(args.n)
                root_seed_b = FSS_ROOT_SEED_BYTES if backend == "fss" else 0.0
                st["key_bytes_per_elem_cw"] = st["key_bytes_1p_l128"] / args.n
                st["key_bytes_per_elem"] = (
                    st["key_bytes_per_elem_cw"] + root_seed_b
                )
                res["ops"][op] = st
                if c.get_rank() == 0:
                    off_str = (
                        f"  off {st['time_offline_ms']:8.2f} ms"
                        if "time_offline_ms" in st
                        else ""
                    )
                    print(
                        f"{key:28s} {op:6s} rounds {st['rounds']:3d}  "
                        f"online {st['online_bytes_per_elem']:8.3f} B  "
                        f"preproc {st['key_bytes_per_elem']:9.2f} B  "
                        f"{st['time_ms']:9.2f} ms{off_str}",
                        flush=True,
                    )
                del x
                gc.collect()
            out[key] = res
            jax.clear_caches()
    finally:
        _fm.ONLINE_ONLY = prev_online_only
    return out


def parse_args(argv=None):
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--parties", default="2,3,4", help="comma-separated N")
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--ops", default=",".join(OPS))
    p.add_argument(
        "--networks",
        default=",".join(NETWORKS),
        help="local (shared memory) and/or emulated lan / wan TCP links",
    )
    p.add_argument("--bits", type=int, default=48, help="comparison width n")
    p.add_argument("--n", type=int, default=4096, help="elements per op")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--online-only",
        action="store_true",
        help=(
            "record correlated randomness via dealer.record (measuring "
            "offline generation as time_offline_s) and time only the replay "
            "online phase as time_s"
        ),
    )
    p.add_argument(
        "--fss-prg", default=None, choices=["chacha", "aes128", "auto"]
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument("--max-load", type=float, default=2.0)
    p.add_argument("--ignore-load", action="store_true")
    p.add_argument(
        "--out",
        default=None,
        help="JSON path (default: results/comparisons_<device>_<cpu>.json)",
    )
    args = p.parse_args(argv)
    args.parties = [int(v) for v in args.parties.split(",") if v]
    args.backends = [v for v in args.backends.split(",") if v]
    args.ops = [v for v in args.ops.split(",") if v]
    args.networks = [v for v in args.networks.split(",") if v]
    for v in args.backends:
        assert v in BACKENDS, f"unknown backend {v!r}"
    for v in args.ops:
        assert v in OPS, f"unknown op {v!r}"
    for v in args.networks:
        assert v in NETWORKS, f"unknown network {v!r}"
    assert all(n >= 2 for n in args.parties), "--parties needs N >= 2"
    return args


def main(argv=None):
    """Run the comparison micro-benchmark CLI."""
    args = parse_args(argv)
    provenance.use_simulated_dealer()  # cost measurement only
    loadavg = provenance.check_load(
        args.max_load, args.ignore_load, what="comparison benchmark"
    )
    out_path = args.out or _fm.default_out(args.device, "comparisons")
    results = {}
    for network in args.networks:
        for n_parties in args.parties:
            results.update(
                prix.run(
                    _party_main,
                    args,
                    network,
                    world_size=n_parties,
                    mode="poly",  # launcher check: FSS presets are 2-party
                    device=args.device,
                    transport="shm" if network == "local" else "tcp",
                    network=None if network == "local" else network,
                )
            )
    results["_env"] = {
        **provenance.host_info(),
        "git": provenance.git_info(),
        "argv": sys.argv[1:],
        "repeats": args.repeats,
        "n": args.n,
        "bits": args.bits,
        "parties": args.parties,
        "networks": args.networks,
        "online_only": bool(args.online_only),
        "loadavg_start": loadavg,
        "ignore_load": bool(args.ignore_load),
        "simulated_dealer": provenance.simulated_dealer(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

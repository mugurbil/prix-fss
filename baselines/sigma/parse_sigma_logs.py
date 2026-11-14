#!/usr/bin/env python3
r"""Convert SIGMA's per-party output files to JSON.

Reads ``<run-dir>/rep*/P*/{dealer,evaluator}.txt`` as written by
``experiments/sigma/sigma.cu``:

  dealer.txt     Total time=<us> us / Key size=<bytes> B (<GB> GB)
  evaluator.txt  Total time=, Comm time=, Transfer time=, MHA time=,
                 Matmul time=, Truncate time=, Gelu time=, Softmax time=,
                 Layernorm time= (us); Total Comm=, Gelu Comm=, Softmax Comm=,
                 Layernorm Comm= (<bytes> B (<GB> GB))

Lines are matched by key (not position, unlike upstream run_experiment.py).
``Total Comm`` is one party's bytesSent + bytesReceived. Output is merged into
``--out`` as ``runs["<model>_s<seq>"]["variants"]["sigma_official"]`` with
per-rep values and medians.

  python baselines/sigma/parse_sigma_logs.py \
      --run-dir baselines/runs/sigma/bert-base_s128 \
      --model bert-base --seq-len 128 --out baselines/results/sigma_latency.json
"""

import argparse
import datetime
import glob
import json
import os
import re
import statistics

LINE = re.compile(r"^\s*([A-Za-z ]+?)\s*=\s*([0-9.eE+-]+)\s*(us|B)\b")


def parse_file(path):
    """Parse ``{'total_time_s': ..., ...}`` from one SIGMA stats file."""
    out = {}
    with open(path) as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            key = m.group(1).strip().lower().replace(" ", "_")
            val = float(m.group(2))
            if m.group(3) == "us":
                out[key + "_s"] = val / 1e6
            else:
                out[key + "_bytes"] = val
    return out


def collect(run_dir):
    """Collect parsed dealer and evaluator stats across repetitions."""
    reps = {}
    for d in sorted(glob.glob(os.path.join(run_dir, "rep*", "P*"))):
        rep = os.path.basename(os.path.dirname(d))
        party = os.path.basename(d)
        entry = {}
        for name in ("dealer", "evaluator"):
            p = os.path.join(d, f"{name}.txt")
            if os.path.exists(p):
                entry[name] = parse_file(p)
        if entry:
            reps.setdefault(rep, {})[party] = entry
    return reps


def summarize(reps):
    """Compute median timing and communication metrics across repetitions."""

    def med(vals):
        vals = [v for v in vals if v is not None]
        return statistics.median(vals) if vals else None

    def get(rep, party, kind, key):
        return rep.get(party, {}).get(kind, {}).get(key)

    rlist = list(reps.values())
    # online latency of a run = slower of the two parties
    online = [
        max(
            filter(
                None,
                [
                    get(r, "P0", "evaluator", "total_time_s"),
                    get(r, "P1", "evaluator", "total_time_s"),
                ],
            ),
            default=None,
        )
        for r in rlist
    ]
    s = {
        "n_reps": len(rlist),
        "online_time_s_median": med(online),
        "online_time_s_reps": online,
        "dealer_time_s_median": med(
            [
                max(
                    filter(
                        None,
                        [
                            get(r, "P0", "dealer", "total_time_s"),
                            get(r, "P1", "dealer", "total_time_s"),
                        ],
                    ),
                    default=None,
                )
                for r in rlist
            ]
        ),
        "dealer_time_s_median_P0": med(
            [get(r, "P0", "dealer", "total_time_s") for r in rlist]
        ),
        "key_size_bytes_P0": med(
            [get(r, "P0", "dealer", "key_size_bytes") for r in rlist]
        ),
        "key_size_bytes_P1": med(
            [get(r, "P1", "dealer", "key_size_bytes") for r in rlist]
        ),
        "online_comm_bytes_P0": med(
            [get(r, "P0", "evaluator", "total_comm_bytes") for r in rlist]
        ),
        "online_comm_bytes_P1": med(
            [get(r, "P1", "evaluator", "total_comm_bytes") for r in rlist]
        ),
    }
    for k in (
        "comm_time_s",
        "transfer_time_s",
        "mha_time_s",
        "matmul_time_s",
        "truncate_time_s",
        "gelu_time_s",
        "softmax_time_s",
        "layernorm_time_s",
        "gelu_comm_bytes",
        "softmax_comm_bytes",
        "layernorm_comm_bytes",
    ):
        s[k + "_median_P0"] = med([get(r, "P0", "evaluator", k) for r in rlist])
    s["online_mb_per_sample"] = (
        None
        if s["online_comm_bytes_P0"] is None
        else s["online_comm_bytes_P0"] / 1e6
    )
    s["time_per_sample_s"] = s["online_time_s_median"]
    return s


def main(argv=None):
    """Parse CLI arguments and merge SIGMA log summaries into JSON."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", default="bert-base")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--netem", default="none")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--variant", default="sigma_official")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    reps = collect(args.run_dir)
    if not reps:
        raise SystemExit(
            f"no rep*/P*/{{dealer,evaluator}}.txt under {args.run_dir}"
        )
    res = summarize(reps)
    res.update(
        {
            "system": "SIGMA (GPU-MPC, official artifact)",
            "threat_model": (
                "2PC semi-honest + trusted dealer (FSS keys; dealer pass "
                "emulated in each party's process)"
            ),
            "ring": "Z_2^64 storage, bw=50 effective bitwidth for bert-base",
            "frac_bits": 12,
            "weights": (
                "all-zero (net->zero()) and all-zero input as released: "
                "latency/communication only"
            ),
            "attention_mask": "none (SIGMA's BERT attends to every position)",
            "netem": args.netem,
            "gpu": args.gpu,
            "raw": reps,
        }
    )
    doc = {"_meta": {}, "runs": {}}
    if os.path.exists(args.out):
        with open(args.out) as f:
            doc = json.load(f)
    doc["_meta"]["date"] = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()
    tag = f"{args.model}_s{args.seq_len}" + (
        "" if args.netem in ("", "none") else f"_{args.netem}"
    )
    doc["runs"].setdefault(
        tag, {"model": args.model, "seq_len": args.seq_len, "variants": {}}
    )["variants"][args.variant] = res
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(
        f"[sigma] {tag}: online median {res['online_time_s_median']} s over "
        f"{res['n_reps']} reps; comm P0 {res['online_comm_bytes_P0']} B; "
        f"key P0 {res['key_size_bytes_P0']} B -> {args.out}"
    )


if __name__ == "__main__":
    main()

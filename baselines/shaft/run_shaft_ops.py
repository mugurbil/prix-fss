#!/usr/bin/env python3
"""Official SHAFT (andeskyl/SHAFT) on the shared op workload.

Uses SHAFT's shipped configs/default.yaml. Installed from the pinned clone by
setup.sh, so `import crypten` here is SHAFT's fork.  Only ``mpc.provider`` is
chosen here.  Model-level SHAFT numbers come from run_shaft_glue.py, which runs
SHAFT's own from_pytorch path.

    baselines/third_party/venvs/shaft/bin/python \
        baselines/shaft/run_shaft_ops.py --provider TFP
"""

import argparse
import json
import multiprocessing
import os
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402
import ops_task  # noqa: E402

SHAFT_DIR = os.path.join(BASELINES, "third_party", "shaft")
THREAT = {
    "TFP": (
        "2PC, rank 0 generates correlated randomness (TFP): cost model, not "
        "secure against rank 0"
    ),
    "TTP": "2PC semi-honest + trusted third-party dealer (TTP)",
}
LEAK = (
    "SHAFT's Fourier evaluation opens x - t with t in [0, period), which "
    "reveals x to within one period (baselines/README.md)"
)


def party(a):
    """Run the op workload in one SHAFT party and write rank 0's results."""
    import crypten as ct
    import crypten.communicator as comm
    import torch

    rank = comm.get().get_rank()

    def log(msg):
        if rank == 0:
            print(f"[shaft ops/{a.provider}] {str(msg)[:220]}", flush=True)

    def reset():
        ct.reset_communication_stats()

    def read():
        s = ct.get_communication_stats()
        return {"rounds": int(s["rounds"]), "bytes": int(s["bytes"])}

    to_private = lambda v: ct.cryptensor(torch.from_numpy(v))  # noqa: E731
    to_plain = lambda y: y.get_plain_text().numpy()  # noqa: E731
    with ct.no_grad():
        ops = ops_task.run_ops(
            to_private,
            to_plain,
            a.warmup,
            a.repeats,
            comm=(reset, read),
            log=log,
        )
    if rank == 0:
        cfg = __import__("crypten.config", fromlist=["cfg"]).cfg
        meta = artifact.artifact_meta(
            "SHAFT",
            SHAFT_DIR,
            threat_model=THREAT[a.provider],
            ring="Z_2^64",
            frac_bits=int(cfg.encoder.precision_bits),
            provider=a.provider,
            overrides={"mpc.provider": a.provider}
            if a.provider != "TFP"
            else {},
            notes=LEAK,
        )
        meta.update(
            threads=a.threads or torch.get_num_threads(),
            torch=torch.__version__,
            incomplete=False,
        )
        artifact.write_variant(a.out, f"shaft_{a.provider.lower()}", meta, ops)


def child(rank, env, args_json):
    """Start one process: a SHAFT party or, under TTP, the dealer."""
    for k, v in env.items():
        os.environ[k] = v
    os.environ["RANK"] = str(rank)
    a = argparse.Namespace(**json.loads(args_json))
    import crypten as ct
    from crypten.config import cfg

    cfg.mpc.provider = a.provider
    cfg.cost.estimate_cost = False
    if a.threads:
        __import__("torch").set_num_threads(a.threads)
    ct.init()
    if rank == 2:
        ct.mpc.provider.TTPServer()
    else:
        party(a)


def main(argv=None):
    """Spawn the SHAFT parties (and dealer) and wait for them."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--provider", choices=("TFP", "TTP"), default="TFP")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-load", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument(
        "--out",
        default=os.path.join(BASELINES, "results", "shaft_ops_cpu.json"),
    )
    args = ap.parse_args(argv)
    artifact.check_load(args.max_load)
    args.out = os.path.abspath(args.out)
    env = os.environ.copy()
    env.update(
        WORLD_SIZE="2",
        RENDEZVOUS=f"file:///tmp/crypten-rendezvous-{uuid.uuid1()}",
    )
    ctx = multiprocessing.get_context("spawn")
    n = 3 if args.provider == "TTP" else 2
    procs = [
        ctx.Process(target=child, args=(r, env, json.dumps(vars(args))))
        for r in range(n)
    ]
    for p in procs:
        p.start()
    failed = False
    for p in procs[:2]:
        p.join(args.timeout)
        failed = failed or p.exitcode != 0
    for p in procs:
        if p.is_alive():
            p.kill()
    if failed:
        raise SystemExit("[shaft ops] a party failed or timed out")


if __name__ == "__main__":
    main()

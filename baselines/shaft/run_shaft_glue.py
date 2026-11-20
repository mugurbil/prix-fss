#!/usr/bin/env python3
r"""Private BERT-base GLUE inference with the official SHAFT artifact.

Follows SHAFT's ``examples/text-classification/run_glue_private.py``
(``ct.nn.from_pytorch`` of the Hugging Face
``BertForSequenceClassification``, secret-shared ``input_ids`` /
``attention_mask`` / ``token_type_ids``, batch size 1, SHAFT's
``configs/default.yaml``: Z_2^64, 16 fractional bits, ODE softmax, Fourier
GELU/erf), with these deliberate changes so the task matches PriX's:

* inputs: the shared subset file (``baselines/subsets/*.json``) and PriX's
  tokenization (``truncation=True, max_length=--seq-len``; the token digest
  recorded by make_subsets.py is checked).  ``--padding dynamic`` (default, as
  upstream) then strips the padding, so each example runs at its own length
  (mathematically identical to PriX's padded+masked forward);
  ``--padding max_length`` runs at the fixed length with a finite mask bias
  (needed because HF's ``finfo(float32).min`` mask bias overflows CrypTen's
  fixed-point ring);
* checkpoints: ``textattack/bert-base-uncased-{SST-2,MRPC,MNLI}`` from the local
  HF cache (upstream uses ``andeskyl/bert-base-cased-*``);
* device ``cpu`` (upstream hard-codes ``cuda``);
* roles: model shared by rank 0 (server), inputs by rank 1 (client) (upstream
  shares both from rank 0; costs are identical);
* provider: ``--provider TFP`` (default = upstream config; rank 0 generates all
  correlated randomness itself, which is insecure against rank 0 and only a
  cost model) or ``TTP`` (a separate dealer process == PriX's trusted dealer).
  Upstream's TTP ``generate_one_hot_pair`` is broken (each party reduces its
  PRSS share of r mod vocab locally and r is precision-0 while the token ids
  are fixed-point), so the private embedding returns wrong rows and the logits
  are garbage; TTP is kept only for cost measurements.

Modes:
  mpc   2 parties (+ TTP dealer) as processes with real (localhost gloo)
        communication; reports per-example wall time and rank-0 communication
        rounds/bytes.                                                [default]
  acc   SHAFT's ``--acc`` mode: single process, same fixed-point arithmetic and
        approximations, no communication; fast fidelity measurement.

Usage (SHAFT venv, see baselines/shaft/setup.sh):
  baselines/third_party/venvs/shaft/bin/python \
      baselines/shaft/run_shaft_glue.py --subset sst2_head_n4 --seq-len 64 \
      --mode mpc --out baselines/results/shaft_smoke.json
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402
import glue_task as gt  # noqa: E402

SHAFT_DIR = os.path.join(BASELINES, "third_party", "shaft")


def parse_args(argv=None):
    """Parse CLI arguments for the SHAFT GLUE driver."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--subset",
        required=True,
        help="subset name in baselines/subsets or path to a subset json",
    )
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--mode", choices=("mpc", "acc"), default="mpc")
    ap.add_argument(
        "--provider",
        choices=("TFP", "TTP"),
        default="TFP",
        help=(
            "TFP (default, upstream config): rank 0 generates correlations "
            "(cost model, not secure vs rank 0). TTP: separate dealer process; "
            "BROKEN upstream for the private embedding "
            "(generate_one_hot_pair reduces each party's share mod vocab "
            "separately and mixes precisions, so the lookup index is wrong) "
            "-> garbage logits"
        ),
    )
    ap.add_argument(
        "--padding",
        choices=("dynamic", "max_length"),
        default="dynamic",
        help=(
            "dynamic (default, = upstream run_glue_private.py): each example "
            "is run at its own token length, no padding; max_length: padded "
            "to --seq-len with the HF mask bias replaced by --mask-bias (HF "
            "uses finfo(float32).min, which overflows CrypTen's fixed point)"
        ),
    )
    ap.add_argument("--mask-bias", type=float, default=-1e4)
    ap.add_argument(
        "--cfg",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help=(
            "override a SHAFT/CrypTen config value, e.g. "
            "--cfg functions.sqrt_nr_iters=10 (repeatable; results are then "
            "no longer 'official SHAFT')"
        ),
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="torch threads per party (0 = torch default)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only the first K examples of the subset (debug)",
    )
    ap.add_argument(
        "--system-name",
        default=None,
        help="variant key in the output (default shaft_<provider>_<mode>)",
    )
    ap.add_argument(
        "--out", default=os.path.join(gt.RESULTS_DIR, "shaft_glue_cpu.json")
    )
    ap.add_argument("--no-token-check", action="store_true")
    ap.add_argument(
        "--trunc-audit",
        choices=("off", "count", "exact"),
        default="off",
        help=(
            "debug only, --mode mpc (breaks privacy: reconstructs every "
            "truncated value): count = count CrypTen 2PC local-truncation "
            "outputs off by more than 1 ULP; exact = also replace each "
            "truncation by the exact quotient (reshared), to attribute "
            "mpc-vs-acc differences to truncation"
        ),
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "HF repo to evaluate instead of the subset's textattack model, "
            "e.g. andeskyl/bert-base-cased-sst2 (SHAFT's own checkpoints); "
            "the subset's texts are re-tokenized with its tokenizer and its "
            "labels are used in GLUE order"
        ),
    )
    return ap.parse_args(argv)


def _git_rev(path):
    try:
        import subprocess

        return subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def prepare(args):
    """Load tokenized inputs and plaintext reference logits."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification
    from transformers import AutoTokenizer

    sub = gt.load_subset(args.subset)
    model_name = sub["model"]
    repo = args.checkpoint or gt.GLUE_MODELS[model_name][0]
    mdir = gt.resolve_model_dir(repo)
    tok = AutoTokenizer.from_pretrained(mdir)
    a, b, labels = gt.subset_texts(sub)
    ids, tt, am = gt.tokenize(tok, a, b, args.seq_len)
    tok_ok = (
        None
        if args.checkpoint
        else gt.check_token_digest(
            sub, args.seq_len, ids, tt, am, strict=not args.no_token_check
        )
    )
    idx = list(sub["indices"])
    if args.limit > 0:
        ids, tt, am, labels, idx = (
            ids[: args.limit],
            tt[: args.limit],
            am[: args.limit],
            labels[: args.limit],
            idx[: args.limit],
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        mdir, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval()
    if args.padding == "max_length":
        bias = float(args.mask_bias)

        def _ext_mask(
            attention_mask, input_shape=None, device=None, dtype=None
        ):
            m = attention_mask[:, None, None, :].to(torch.float32)
            return (1.0 - m) * bias

        model.bert.get_extended_attention_mask = _ext_mask
    with torch.no_grad():
        plain = []
        for i in range(0, len(ids), 16):
            out = model(
                input_ids=torch.from_numpy(ids[i : i + 16]),
                attention_mask=torch.from_numpy(am[i : i + 16]),
                token_type_ids=torch.from_numpy(tt[i : i + 16]),
            )
            plain.append(out.logits.numpy())
    plain = (
        np.concatenate(plain, 0)
        if plain
        else np.zeros((0, gt.GLUE_MODELS[model_name][2]))
    )
    return {
        "sub": sub,
        "model_name": model_name,
        "model": model,
        "ids": ids,
        "tt": tt,
        "am": am,
        "labels": labels,
        "indices": idx,
        "plain_logits_raw": plain,
        "token_digest_ok": tok_ok,
    }


TRUNC_AUDIT = {"calls": 0, "elements": 0, "bad": 0}


def install_trunc_audit(mode):
    """Wrap CrypTen's 2PC local truncation (debug: reconstructs values)."""
    import crypten.communicator as comm
    from crypten.mpc.primitives import arithmetic as arith
    import torch

    orig = arith.ArithmeticSharedTensor.div_

    def div_(self, y):
        if isinstance(y, float) and int(y) == y:
            y = int(y)
        if not isinstance(y, int) or comm.get().get_world_size() != 2:
            return orig(self, y)
        before = self.get_plain_text()
        orig(self, y)
        after = self.get_plain_text()
        want = before / y
        ulp = 1.0 / self.encoder.scale
        bad = (after - want).abs() > 2 * ulp
        TRUNC_AUDIT["calls"] += 1
        TRUNC_AUDIT["elements"] += int(want.numel())
        TRUNC_AUDIT["bad"] += int(bad.sum())
        if mode == "exact":
            enc = self.encoder.encode(want)
            self.share = enc if self.rank == 0 else torch.zeros_like(enc)
        return self

    arith.ArithmeticSharedTensor.div_ = div_


def party_main(args):
    """Run in every party (rank 0 = model owner, rank 1 = input owner)."""
    import crypten as ct
    import crypten.communicator as comm
    import numpy as np
    import torch

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    rank = comm.get().get_rank() if args.mode == "mpc" else 0
    if args.trunc_audit != "off":
        if args.mode != "mpc":
            raise SystemExit("--trunc-audit needs --mode mpc")
        install_trunc_audit(args.trunc_audit)
    data = prepare(args)
    model = data["model"]
    ids, tt, am = (
        torch.from_numpy(x) for x in (data["ids"], data["tt"], data["am"])
    )
    n, L = ids.shape
    src_in = 1 if args.mode == "mpc" else 0

    t0 = time.perf_counter()
    # as upstream (shape-agnostic export)
    dummy = torch.zeros_like(model.dummy_inputs["input_ids"])
    private_model = ct.nn.from_pytorch(model, (dummy, dummy, dummy)).encrypt(
        src=0
    )
    t_setup = time.perf_counter() - t0

    logits, times, stats_first, lengths = [], [], None, []
    for i in range(n):
        if args.mode == "mpc":
            ct.reset_communication_stats()
        t1 = time.perf_counter()
        li = int(am[i].sum()) if args.padding == "dynamic" else L
        x = ct.cryptensor(ids[i : i + 1, :li], src=src_in)
        m = ct.cryptensor(am[i : i + 1, :li], src=src_in)
        y = ct.cryptensor(tt[i : i + 1, :li], src=src_in)
        lengths.append(li)
        with ct.no_grad():
            out_enc = private_model(x, m, y)
        out = out_enc.get_plain_text().cpu().numpy().astype(np.float64)
        times.append(time.perf_counter() - t1)
        logits.append(out.reshape(-1))
        if args.mode == "mpc" and i == 0:
            # crypten.nn.Graph.forward resets the communicator per node and
            # accumulates into graph-level counters; add the input-sharing /
            # output-opening traffic logged after it.
            tail = dict(ct.get_communication_stats())
            g = private_model
            stats_first = {
                "rounds": int(g.total_comm_rounds + tail["rounds"]),
                "bytes": float(g.total_comm_bytes + tail["bytes"]),
                "breakdown_bytes": {
                    k: float(getattr(g, f"{k}_comm_bytes", 0))
                    for k in (
                        "embedding",
                        "matmul",
                        "softmax",
                        "gelu",
                        "layernorm",
                        "tanh",
                        "other",
                    )
                },
                "breakdown_rounds": {
                    k: int(getattr(g, f"{k}_comm_rounds", 0))
                    for k in (
                        "embedding",
                        "matmul",
                        "softmax",
                        "gelu",
                        "layernorm",
                        "tanh",
                        "other",
                    )
                },
            }
        if rank == 0:
            print(
                f"[shaft] example {i + 1}/{n} idx={data['indices'][i]} "
                f"{times[-1]:.1f}s logits={out.reshape(-1)}",
                flush=True,
            )

    if rank != 0:
        return None
    if args.checkpoint:
        mpc, plain = np.stack(logits), data["plain_logits_raw"]
    else:
        mpc = gt.apply_label_perm(np.stack(logits), data["model_name"])
        plain = gt.apply_label_perm(
            data["plain_logits_raw"], data["model_name"]
        )
    system = args.system_name or (
        f"shaft_{args.provider.lower()}_{args.mode}"
        + ("" if args.trunc_audit == "off" else f"_trunc_{args.trunc_audit}")
    )
    res = gt.compute_result(
        mpc,
        plain,
        data["labels"],
        indices=data["indices"],
        total_time_s=float(sum(times)),
        per_example_time_s=times,
        batch_size=1,
        rounds_per_batch=None if stats_first is None else stats_first["rounds"],
        online_bytes_1p_batch=None
        if stats_first is None
        else stats_first["bytes"],
        plaintext_rel_err=0.0,
        extra={
            "system": "SHAFT",
            "commit": _git_rev(SHAFT_DIR),
            "tree_clean": artifact.tree_is_clean(SHAFT_DIR),
            # model.bert.get_extended_attention_mask is replaced under
            # --padding max_length, and --cfg changes settings
            "overrides": {
                **(
                    {"padding.max_length": True}
                    if args.padding == "max_length"
                    else {}
                ),
                **{kv.split("=", 1)[0]: kv.split("=", 1)[1] for kv in args.cfg},
            },
            "mode": args.mode,
            "checkpoint": args.checkpoint,
            "trunc_audit": (
                None
                if args.trunc_audit == "off"
                else {"mode": args.trunc_audit, **TRUNC_AUDIT}
            ),
            "provider": args.provider,
            "threat_model": (
                "2PC semi-honest + trusted third-party dealer (CrypTen TTP)"
                if args.provider == "TTP"
                else (
                    "2PC, rank 0 generates correlated randomness "
                    "(CrypTen TFP; cost model only, not secure vs rank 0)"
                )
            )
            if args.mode == "mpc"
            else (
                "plaintext simulation of SHAFT's fixed-point protocol "
                "(single process, no communication)"
            ),
            "ring": "Z_2^64",
            "frac_bits": int(
                __import__(
                    "crypten.config", fromlist=["cfg"]
                ).cfg.encoder.precision_bits
            ),
            "seq_len": int(L),
            "padding": args.padding,
            "mask_bias": args.mask_bias
            if args.padding == "max_length"
            else None,
            "token_lengths": lengths,
            "cfg_overrides": args.cfg,
            "setup_time_s": float(t_setup),
            "threads_per_party": args.threads or torch.get_num_threads(),
            "comm_stats_first_example_rank0": stats_first,
            "token_digest_ok": bool(data["token_digest_ok"]),
            "embedding": (
                "private (secret-shared input_ids, SHAFT one-hot lookup)"
            ),
            "torch": torch.__version__,
            "notes": (
                "rounds/bytes are rank 0's own log "
                "(CrypTen counts sends+recvs of one party)."
            ),
        },
    )
    tag = gt.write_result(
        args.out,
        data["model_name"],
        data["sub"],
        L,
        system,
        res,
        meta={"shaft_commit": res["commit"]},
    )
    print(
        f"[shaft] {tag}/{system}: acc={res['task_acc']:.4f} "
        f"plain_acc={res['plaintext_acc']:.4f} "
        f"agree={res['agreement']:.4f} logit_mae={res['logit_mae']:.4g} "
        f"time/ex={res['time_per_sample_s']:.1f}s -> {args.out}",
        flush=True,
    )
    return res


def _apply_cfg_overrides(cfg, items):
    for kv in items or []:
        k, v = kv.split("=", 1)
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = getattr(node, p)
        setattr(node, last, json.loads(v))


def _run_process(rank, world_size, env, args_json):
    """Run one spawned party or dealer process.

    Mirrors upstream examples/text-classification/multiprocess_launcher.py, but
    sets cfg.mpc.provider *before* crypten.init() (spawned children re-read
    SHAFT's default config, TFP).
    """
    import logging

    for k, v in env.items():
        os.environ[k] = v
    os.environ["RANK"] = str(rank)
    args = argparse.Namespace(**json.loads(args_json))
    import crypten as ct
    from crypten.config import cfg

    cfg.mpc.provider = args.provider
    cfg.cost.estimate_cost = False
    _apply_cfg_overrides(cfg, args.cfg)
    if args.threads > 0:
        import torch

        torch.set_num_threads(args.threads)
    logging.getLogger().setLevel(logging.INFO)
    ct.init()
    logging.getLogger().setLevel(logging.WARNING)
    if rank == world_size:  # dealer
        ct.mpc.provider.TTPServer()
    else:
        party_main(args)


def main(argv=None):
    """Parse CLI arguments and launch SHAFT in acc or mpc mode."""
    args = parse_args(argv)
    if args.mode == "acc":
        import uuid

        import crypten as ct
        from crypten.config import cfg

        # single process (world size 1): no dealer process exists, so use TFP
        args.provider = "TFP"
        os.environ.update(
            {
                "WORLD_SIZE": "1",
                "RANK": "0",
                "DISTRIBUTED_BACKEND": "gloo",
                "RENDEZVOUS": f"file:///tmp/crypten-rendezvous-{uuid.uuid1()}",
            }
        )
        cfg.mpc.provider = args.provider
        _apply_cfg_overrides(cfg, args.cfg)
        # SHAFT's rank-0 per-forward cost printing
        cfg.cost.estimate_cost = False
        ct.init()
        party_main(args)
        return

    import multiprocessing
    import uuid

    env = os.environ.copy()
    env["WORLD_SIZE"] = "2"
    env["RENDEZVOUS"] = f"file:///tmp/crypten-rendezvous-{uuid.uuid1()}"
    ctx = multiprocessing.get_context("spawn")
    n_proc = 3 if args.provider == "TTP" else 2
    aj = json.dumps(vars(args))
    procs = [
        ctx.Process(
            target=_run_process,
            name=f"party{r}" if r < 2 else "TTP",
            args=(r, 2, env, aj),
        )
        for r in range(n_proc)
    ]
    for p in procs:
        p.start()
    rc = 0
    for p in procs[:2]:
        p.join()
        rc |= p.exitcode != 0
    for p in procs[2:]:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    if rc:
        codes = [p.exitcode for p in procs]
        sys.exit(f"[shaft] a party exited with non-zero code: {codes}")


if __name__ == "__main__":
    main()

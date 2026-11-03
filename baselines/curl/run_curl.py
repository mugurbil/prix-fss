#!/usr/bin/env python3
"""Official Curl and Fission (jimouris/curl) on the shared op workload.

Also runs Curl's own model classes. One run is one config that Curl ships,
unmodified, on the pinned clone:

    default.yaml         Curl's wavelet LUTs
    approximations.yaml  the CrypTen-style approximations as this fork ships
                         them (this is Curl's code, not
                         facebookresearch/CrypTen, and is labelled so)
    fission.yaml         Fission, with Curl's own evaluator process

The only setting we may change is ``mpc.provider``; it is written into a
temporary copy of the YAML, never the clone. Whatever fails or returns wrong
values is recorded as found.  With communication logging on, upstream's
counter wrapper crashes under TTP (``'int' object has no attribute
'nelement'``) and the peer then hangs, so TTP runs record time only (rounds
and bytes = null) and TFP runs supply the counts.  A run saves after every
item, and a watchdog ends it if a party hangs, so the file then holds what
finished with ``incomplete: true``.  Llama is left out because upstream
hard-codes ``self.embed_dim, self.head_dim = 2048, 32`` and so ignores the
requested size.

    baselines/third_party/venvs/curl/bin/python baselines/curl/run_curl.py \
        --config default.yaml --provider TTP
"""

import argparse
import multiprocessing
import os
import signal
import sys
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import artifact  # noqa: E402
import ops_task  # noqa: E402

CURL_DIR = os.path.join(BASELINES, "third_party", "curl")
CONFIGS = {  # shipped config -> (variant name, evaluators)
    "default.yaml": ("curl_luts", 0),
    "approximations.yaml": ("curl_crypten_style", 0),
    "fission.yaml": ("curl_fission", 1),
}
MODELS = {
    "BertTiny (2-Block, seq=16)": ("bert", (1, 16, 128)),
    "BertBase (1-Block, seq=16)": ("bert_base", (1, 16, 768)),
    "GPT2 (1-Block, seq=16)": ("gpt2", (1, 16, 768)),
    "ModernBert (1-Block, seq=16)": ("modern_bert", (1, 16, 768)),
}


def build_model(kind):
    """Return one of Curl's model classes, sized for the workload."""
    from examples.llms.models.bert import BertModel
    from examples.llms.models.bert import BertTiny
    from examples.llms.models.gpt2 import GPT
    from examples.llms.models.modern_bert import ModernBertModel

    if kind == "bert":
        return BertTiny(seq_len=16, full=False)
    if kind == "bert_base":
        return BertModel(
            vocab_size=30522,
            emb_size=768,
            seq_len=16,
            n_heads=12,
            n_layers=1,
            full=False,
        )
    if kind == "gpt2":
        return GPT(
            embed_dim=768,
            num_heads=12,
            num_blocks=1,
            vocab_size=50257,
            seq_len=16,
            full=False,
        )
    return ModernBertModel(
        vocab_size=50368,
        hidden_size=768,
        intermediate_size=1152,
        seq_len=16,
        n_heads=12,
        n_layers=1,
        full=False,
    )


def worker(a):
    """Run the ops and models in one Curl party process."""
    import curl
    import curl.communicator as comm
    import numpy as np
    import torch

    if a.threads:
        torch.set_num_threads(a.threads)
    rank = comm.get().get_rank()

    def log(msg):
        if rank == 0:
            print(
                f"[curl {a.config}/{a.provider}] {str(msg)[:240]}", flush=True
            )

    counters = None
    if a.provider == "TFP":  # see the module docstring
        type(comm.get()).set_verbosity(True)
        counters = (lambda: reset(), lambda: read())

    def reset():
        comm.get().reset_communication_stats()

    def read():
        return {
            "rounds": int(comm.get().comm_rounds),
            "bytes": int(comm.get().comm_bytes),
        }

    to_private = lambda v: curl.cryptensor(torch.from_numpy(v))  # noqa: E731
    to_plain = lambda y: y.get_plain_text().numpy()  # noqa: E731

    def save(ops, models, incomplete=True):
        if rank != 0:
            return
        meta = artifact.artifact_meta(
            "Curl",
            CURL_DIR,
            threat_model=a.threat_model,
            ring="Z_2^64",
            frac_bits=int(curl.config.cfg.encoder.precision_bits),
            provider=a.provider,
            overrides=a.overrides,
            notes=f"config {a.config} as shipped; rounds and bytes are rank "
            "0's. Curl's own code, not facebookresearch/CrypTen.",
        )
        meta.update(
            threads=a.threads or torch.get_num_threads(),
            torch=torch.__version__,
            config=a.config,
            incomplete=incomplete,
        )
        artifact.write_variant(
            a.out,
            f"{CONFIGS[a.config][0]}_{a.provider.lower()}",
            meta,
            ops,
            models,
        )

    with curl.no_grad():
        ops, models = {}, {}
        for name in ops_task.OPS:
            ops.update(
                ops_task.run_ops(
                    to_private,
                    to_plain,
                    a.warmup,
                    a.repeats,
                    comm=counters,
                    names=[name],
                    log=log,
                )
            )
            save(ops, models)
        for label, (kind, shape) in MODELS.items():
            if a.skip_models or (a.models and kind not in a.models.split(",")):
                continue
            x_np = (
                np.random.RandomState(123)
                .uniform(-1.0, 1.0, size=shape)
                .astype(np.float32)
            )

            def run_model(kind=kind, x_np=x_np):
                m = build_model(kind).encrypt(src=0)
                m.eval()
                x = to_private(x_np)
                return lambda: m(x)

            try:
                fn = run_model()
            except Exception as e:  # noqa: BLE001  an upstream failure is the measurement
                models[label] = {
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                }
            else:
                models[label] = ops_task.measure(
                    fn, a.model_warmup, a.model_repeats, comm=counters
                )
            log(f"{label}: {models[label]}")
            save(ops, models)
    save(ops, models, incomplete=False)
    log(f"wrote {a.out}")


def threat_model(config, provider):
    """Return the threat-model label of a run."""
    if provider == "TFP":
        return (
            "2PC, rank 0 generates correlated randomness (TFP): cost model, "
            "not secure against rank 0"
        )
    base = "2PC semi-honest + trusted third-party dealer (TTP)"
    return (
        base + " + non-colluding plaintext evaluator"
        if config == "fission.yaml"
        else base
    )


def main(argv=None):
    """Run one Curl config and write its results."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", choices=sorted(CONFIGS), default="default.yaml")
    ap.add_argument("--provider", choices=("TTP", "TFP"), default="TTP")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--model-warmup", type=int, default=1)
    ap.add_argument("--model-repeats", type=int, default=3)
    ap.add_argument(
        "--models",
        default=None,
        help="comma-separated subset of "
        + ",".join(k for k, _ in MODELS.values()),
    )
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-load", type=float, default=0.0)
    ap.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="end the run after this many seconds (a party hung)",
    )
    ap.add_argument(
        "--out", default=os.path.join(BASELINES, "results", "curl_cpu.json")
    )
    args = ap.parse_args(argv)
    artifact.check_load(args.max_load)

    sys.path.insert(0, CURL_DIR)
    import curl
    from examples.multiprocess_launcher import MultiProcessLauncher
    import yaml

    with open(os.path.join(CURL_DIR, "configs", args.config)) as f:
        conf = yaml.safe_load(f)
    args.overrides = (
        {}
        if conf["mpc"]["provider"] == args.provider
        else {"mpc.provider": args.provider}
    )
    conf["mpc"]["provider"] = args.provider
    args.threat_model = threat_model(args.config, args.provider)
    args.out = os.path.abspath(args.out)
    # upstream's launcher looks at these
    args.device, args.multi_gpu, args.world_size = "cpu", False, 2
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(conf, f)

    def on_timeout(*_):
        print(
            f"[curl] no finish after {args.timeout}s: ending the run",
            flush=True,
        )
        for child in multiprocessing.active_children():
            child.kill()
        os.unlink(f.name)
        os._exit(3)

    signal.signal(signal.SIGALRM, on_timeout)
    signal.alarm(args.timeout)
    try:
        curl.cfg.load_config(
            f.name
        )  # the parent decides whether to start a dealer from this
        launcher = MultiProcessLauncher(
            2, CONFIGS[args.config][1], worker, args, cfg_file=f.name
        )
        launcher.start()
        launcher.join()
        launcher.terminate()
    finally:
        os.unlink(f.name)


if __name__ == "__main__":
    main()

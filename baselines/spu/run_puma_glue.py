#!/usr/bin/env python3
r"""Private BERT-base GLUE inference with SecretFlow SPU running PUMA.

PUMA (Dong et al., 2023) = SPU's ABY3 3PC protocol over Z_2^64 (``FM64``) +
PUMA's activation replacements.  The official PUMA artifact is
AntCPLab/puma_benchmarks ``bench_bert/bench_bert.py``; this driver reproduces
it for PriX's task:

* runtime config = puma_benchmarks/bench_bert/3pc.json: ``protocol=ABY3,
  field=FM64, fxp_exp_mode=0 (Taylor), fxp_exp_iters=5``, SPU's default
  ``fxp_fraction_bits`` (18 for FM64); compiler option
  ``enable_optimize_denominator_with_broadcast=True``;
* PUMA's ``hack_gelu`` (piecewise polynomial, segments at -4, -1.95, 3) and
  ``hack_softmax`` (max-subtracted exp with ``x > -14`` clipping), loaded at
  run time from the pinned clone's bench_bert.py (not copied here).  NOTE:
  in the upstream script both context managers default to
  ``enabled=False`` and are used without
  ``enabled=True``, and Flax BERT binds ``ACT2FN['gelu']`` at module setup, so
  upstream as written runs SPU's *generic* GELU/softmax.  ``--approx puma``
  (default) applies PUMA's replacements as the paper describes; ``--approx
  spu`` reproduces the script as written;
* visibility as upstream: ``input_ids`` secret (from the input owner), Flax
  parameters secret (from the model owner), ``attention_mask`` /
  ``token_type_ids`` public;
* checkpoints ``textattack/bert-base-uncased-*`` loaded with ``from_pt=True``;
  PriX's subset, tokenization (``padding=max_length``) and seq_len.

Pitfall fixed here: jax caches traces per Python function object.  Tracing
``bert_logits`` for the plaintext reference *before* entering the PUMA patches
made SPU's compile reuse that trace, i.e. silently run exact GELU (erf) instead
of PUMA's — on BERT-base that collapses the logits.  Plaintext and SPU
therefore use distinct function objects.

Modes:
  sim      (default) 3 SPU parties as threads in one process over SPU's
           in-memory link (``libspu.link.create_mem``), program compiled once
           and reused for every example.  Numerically identical to a networked
           run; timing excludes network latency/bandwidth.
  nodectl  real 3PC over localhost gRPC/brpc links via SPU's
           examples/python/utils/distributed.py (start the nodes first:
           ``baselines/spu/nodectl.sh up``).

Usage (SPU venv, see baselines/spu/setup.sh):
  baselines/third_party/venvs/spu/bin/python baselines/spu/run_puma_glue.py \
      --subset sst2_head_n4 --seq-len 64
"""

import argparse
from contextlib import contextmanager
from contextlib import nullcontext as _nullcontext
import json
import os
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASELINES, "common"))

import glue_task as gt  # noqa: E402
import numpy as np  # noqa: E402

SPU_SRC = os.path.join(BASELINES, "third_party", "spu")


# ----------------------------------------------------------------------------
# PUMA approximations and runtime config, loaded from the pinned upstream clone
# (AntCPLab/puma_benchmarks, Apache-2.0; see setup.sh) instead of being copied.
# ----------------------------------------------------------------------------
PUMA_BENCH = os.path.join(
    BASELINES, "third_party", "puma_benchmarks", "bench_bert"
)
_PUMA_FNS = {}


def _need_upstream(path):
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} not found: run `bash baselines/spu/setup.sh` first"
        )


def puma_functions():
    """Return upstream's ``(hack_softmax, hack_gelu)`` from bench_bert.py.

    Only the two function definitions are taken from the source (the script
    itself is never imported or run); type annotations are dropped so they
    need nothing beyond ``jax.numpy``.
    """
    if not _PUMA_FNS:
        import ast

        import jax.numpy as jnp

        src = os.path.join(PUMA_BENCH, "bench_bert.py")
        _need_upstream(src)
        with open(src) as f:
            tree = ast.parse(f.read(), src)
        wanted = ("hack_softmax", "hack_gelu")
        defs = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in wanted
        ]
        if sorted(d.name for d in defs) != sorted(wanted):
            raise RuntimeError(f"{src} does not define {wanted}")
        for d in defs:
            d.decorator_list = []
            d.returns = None
            for a in d.args.args + d.args.kwonlyargs:
                a.annotation = None
        ns = {"jnp": jnp}
        mod = ast.fix_missing_locations(ast.Module(body=defs, type_ignores=[]))
        exec(compile(mod, src, "exec"), ns)  # noqa: S102 (pinned upstream)
        _PUMA_FNS.update((k, ns[k]) for k in wanted)
    return _PUMA_FNS["hack_softmax"], _PUMA_FNS["hack_gelu"]


def puma_config():
    """Upstream bench_bert/3pc.json with the changes PriX's runs need.

    Changes: distinct ``spu_internal_addrs`` (upstream lists 127.0.0.1:8930
    three times), no ``experimental_data_folder``, profiling and tracing off
    (``enable_pphlo_trace`` slows execution a lot). The runtime_config
    numerics are unchanged: ABY3, FM64, fxp_exp_mode 0, fxp_exp_iters 5,
    SPU's default fxp_fraction_bits.
    """
    path = os.path.join(PUMA_BENCH, "3pc.json")
    _need_upstream(path)
    with open(path) as f:
        conf = json.load(f)
    spu_cfg = conf["devices"]["SPU"]["config"]
    spu_cfg["spu_internal_addrs"] = [
        f"127.0.0.1:{8930 + i}" for i in range(len(spu_cfg["node_ids"]))
    ]
    spu_cfg.pop("experimental_data_folder", None)
    rc = spu_cfg["runtime_config"]
    rc["enable_pphlo_profile"] = False
    rc["enable_hal_profile"] = False
    rc.pop("enable_pphlo_trace", None)
    return conf


@contextmanager
def puma_approximations(enabled: bool):
    """Patch jax.nn.softmax and Flax BERT's ACT2FN['gelu'] when enabled."""
    if not enabled:
        yield
        return
    import jax.nn as jnn
    import transformers.modeling_flax_utils as mfu
    import transformers.models.bert.modeling_flax_bert as mfb

    hack_softmax, hack_gelu = puma_functions()
    raw_softmax, raw_gelu = jnn.softmax, mfu.ACT2FN["gelu"]
    jnn.softmax = hack_softmax
    mfu.ACT2FN["gelu"] = hack_gelu
    if getattr(mfb, "ACT2FN", None) is not mfu.ACT2FN:
        mfb.ACT2FN["gelu"] = hack_gelu
    try:
        yield
    finally:
        jnn.softmax = raw_softmax
        mfu.ACT2FN["gelu"] = raw_gelu
        if getattr(mfb, "ACT2FN", None) is not mfu.ACT2FN:
            mfb.ACT2FN["gelu"] = raw_gelu


@contextmanager
def fixed_point_safe_mask(bias: float):
    """Replace Flax BERT's additive padding-mask bias by ``bias``.

    Only patches ``modeling_flax_bert``. Not needed in practice (SPU's encoding
    of the public -3.4e38 constant plus PUMA's clipped softmax gives correct
    results; verified on SST-2 head-4, seq 64); kept for experiments with other
    softmax implementations.
    """
    import types

    import jax.numpy as jnp
    import transformers.models.bert.modeling_flax_bert as mfb

    class _Finfo:
        def __init__(self, dt):
            self._fi = jnp.finfo(dt)
            self.min = bias

        def __getattr__(self, k):
            return getattr(self._fi, k)

    shim = types.ModuleType("jnp_fixed_point_mask_shim")
    shim.__dict__.update(
        {k: getattr(jnp, k) for k in dir(jnp) if not k.startswith("__")}
    )
    shim.finfo = _Finfo
    raw = mfb.jnp
    mfb.jnp = shim
    try:
        yield
    finally:
        mfb.jnp = raw


# ----------------------------------------------------------------------------
def parse_args(argv=None):
    """Parse CLI arguments for the SPU/PUMA GLUE driver."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--subset", help="subset file (required unless --write-config)"
    )
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--mode", choices=("sim", "nodectl"), default="sim")
    ap.add_argument(
        "--config",
        default=None,
        help=(
            "SPU 3pc.json (runtime_config + nodes for nodectl); default: "
            "upstream bench_bert/3pc.json with puma_config()'s changes"
        ),
    )
    ap.add_argument(
        "--write-config",
        metavar="PATH",
        help="write the default config to PATH (for nodectl) and exit",
    )
    ap.add_argument("--approx", choices=("puma", "spu"), default="puma")
    ap.add_argument(
        "--protocol",
        choices=("ABY3", "CHEETAH", "SEMI2K"),
        default=None,
        help=(
            "SPU protocol; default = the config's (ABY3, PUMA). CHEETAH: 2PC "
            "with no dealer. SEMI2K: 2PC with SPU's default beaver source. "
            "Non-ABY3 protocols are SPU's, not PUMA's: with --approx puma the "
            "row is 'PUMA's approximations on <protocol>'"
        ),
    )
    ap.add_argument(
        "--mask-bias",
        type=float,
        default=0.0,
        help=(
            "replace Flax's additive attention-mask bias "
            "(finfo(float32).min) by this value inside MPC; "
            "0 (default) keeps Flax's value, as upstream"
        ),
    )
    ap.add_argument(
        "--rt",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help=(
            "override a runtime_config field, e.g. --rt fxp_exp_iters=8 "
            "(repeatable)"
        ),
    )
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--system-name",
        default=None,
        help="variant key (default puma_<approx>_<mode>)",
    )
    ap.add_argument(
        "--out", default=os.path.join(gt.RESULTS_DIR, "puma_glue_cpu.json")
    )
    ap.add_argument("--no-token-check", action="store_true")
    return ap.parse_args(argv)


def runtime_config(conf):
    """Build an SPU RuntimeConfig from a parsed JSON configuration dict."""
    import spu.libspu as libspu

    rc = conf["devices"]["SPU"]["config"]["runtime_config"]
    cfg = libspu.RuntimeConfig()
    cfg.protocol = getattr(libspu.ProtocolKind, rc.get("protocol", "ABY3"))
    cfg.field = getattr(libspu.FieldType, rc.get("field", "FM64"))
    for k, v in rc.items():
        if k in ("protocol", "field"):
            continue
        if k == "fxp_exp_mode":
            v = (
                libspu.RuntimeConfig.ExpMode(v)
                if hasattr(libspu.RuntimeConfig, "ExpMode")
                else v
            )
        try:
            setattr(cfg, k, v)
        except Exception as e:  # noqa: BLE001
            print(f"[puma] cannot set runtime_config.{k}={v!r}: {e}")
    return cfg


def compiler_options():
    """Return SPU CompilerOptions matching PUMA's bench_bert.py."""
    import spu.libspu as libspu

    co = libspu.CompilerOptions()
    co.enable_pretty_print = False
    co.enable_optimize_denominator_with_broadcast = True  # as in bench_bert.py
    return co


THREAT_MODELS = {
    "ABY3": (
        "3PC honest-majority semi-honest (ABY3 replicated secret sharing), "
        "no dealer"
    ),
    "CHEETAH": "2PC semi-honest (Cheetah: OT and HE), no dealer",
    "SEMI2K": (
        "2PC semi-honest, correlated randomness from SPU's default beaver "
        "source (see beaver_type)"
    ),
}


class SimRunner:
    """Compile once, run many: SPU parties over the in-memory link.

    3 parties for ABY3, otherwise 2.
    """

    @staticmethod
    def libspu_aby3():
        """Return libspu's ABY3 protocol kind."""
        import spu.libspu as libspu

        return libspu.ProtocolKind.ABY3

    def __init__(self, rt_config, fn, example_args, visibilities, copts):
        import jax
        import spu.api as spu_api
        import spu.libspu as libspu
        import spu.utils.frontend as spu_fe

        self.libspu, self.spu_api = libspu, spu_api
        self.rt_config = rt_config
        self.wsize = 3 if rt_config.protocol == self.libspu_aby3() else 2
        self.io = spu_api.Io(self.wsize, rt_config)
        flat, _ = jax.tree_util.tree_flatten(example_args)
        self.vis = []
        for _leaf, v in zip(
            flat,
            jax.tree_util.tree_flatten(
                visibilities, is_leaf=lambda x: isinstance(x, str)
            )[0],
            strict=True,
        ):
            self.vis.append(
                libspu.Visibility.VIS_SECRET
                if v == "secret"
                else libspu.Visibility.VIS_PUBLIC
            )
        in_names = [f"in{i}" for i in range(len(flat))]
        t0 = time.perf_counter()
        self.executable, self.out_tree = spu_fe.compile(
            spu_fe.Kind.JAX,
            fn,
            example_args,
            {},
            in_names,
            self.vis,
            lambda outs: [f"out{i}" for i in range(len(outs))],
            copts=copts,
        )
        self.compile_s = time.perf_counter() - t0
        self.n_flat = len(flat)

    def share(self, args):
        """Secret-share all flattened leaves of ``args``."""
        import jax

        flat, _ = jax.tree_util.tree_flatten(args)
        return [
            self.io.make_shares(np.asarray(x), v)
            for x, v in zip(flat, self.vis, strict=True)
        ]

    def reshare_leaves(self, shares, updates):
        """Return a copy of ``shares`` with ``updates`` leaves re-shared.

        Inputs change per example while secret-shared parameters are dealt
        once, as with PUMA's ``ppd.device('P2')`` placement.
        """
        out = list(shares)
        for i, x in updates.items():
            out[i] = self.io.make_shares(np.asarray(x), self.vis[i])
        return out

    def run(self, shares):
        """Execute the compiled SPU program across 3 simulated party threads."""
        libspu, spu_api = self.libspu, self.spu_api
        desc = libspu.link.Desc()
        for r in range(self.wsize):
            desc.add_party(f"id_{r}", f"thread_{r}")
        results, errs, stats = (
            [None] * self.wsize,
            [None] * self.wsize,
            [None] * self.wsize,
        )

        def work(rank):
            try:
                lctx = libspu.link.create_mem(desc, rank)
                rt = spu_api.Runtime(lctx, libspu.RuntimeConfig(self.rt_config))
                for i, p in enumerate(shares):
                    rt.set_var(self.executable.input_names[i], p[rank])
                rt.run(self.executable)
                results[rank] = [
                    rt.get_var(n) for n in self.executable.output_names
                ]
                try:
                    st = lctx.get_stats()
                    stats[rank] = {
                        "sent_bytes": int(st.sent_bytes),
                        "sent_actions": int(st.sent_actions),
                        "recv_bytes": int(st.recv_bytes),
                        "recv_actions": int(st.recv_actions),
                    }
                except Exception:  # noqa: BLE001
                    stats[rank] = None
            except BaseException as e:  # noqa: BLE001
                errs[rank] = e

        th = [
            threading.Thread(target=work, args=(r,)) for r in range(self.wsize)
        ]
        [t.start() for t in th]
        [t.join() for t in th]
        for e in errs:
            if e is not None:
                raise e
        outs = [
            self.io.reconstruct(list(o)) for o in zip(*results, strict=True)
        ]
        return outs, stats


def main(argv=None):
    """Parse CLI arguments and run SPU/PUMA GLUE evaluation."""
    args = parse_args(argv)
    import jax
    import jax.numpy as jnp
    from transformers import AutoTokenizer
    from transformers import BertConfig
    from transformers import FlaxBertForSequenceClassification

    if args.write_config:
        with open(args.write_config, "w") as f:
            json.dump(puma_config(), f, indent=4)
        return
    if not args.subset:
        raise SystemExit("--subset is required")
    if args.config:
        with open(args.config) as f:
            conf = json.load(f)
    else:
        conf = puma_config()
    for kv in args.rt:
        k, v = kv.split("=", 1)
        conf["devices"]["SPU"]["config"]["runtime_config"][k] = json.loads(v)

    rt = conf["devices"]["SPU"]["config"]["runtime_config"]
    if args.protocol:
        rt["protocol"] = args.protocol
    protocol = rt.get("protocol", "ABY3")
    if protocol != "ABY3" and args.mode != "sim":
        raise SystemExit(
            "--protocol other than ABY3 is only wired up for --mode sim"
        )

    sub = gt.load_subset(args.subset)
    model_name = sub["model"]
    repo = gt.GLUE_MODELS[model_name][0]
    mdir = gt.resolve_model_dir(repo)
    tok = AutoTokenizer.from_pretrained(mdir)
    a, b, labels = gt.subset_texts(sub)
    ids, tt, am = gt.tokenize(tok, a, b, args.seq_len)
    tok_ok = gt.check_token_digest(
        sub, args.seq_len, ids, tt, am, strict=not args.no_token_check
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
    ids, tt, am = ids.astype(np.int32), tt.astype(np.int32), am.astype(np.int32)

    config = BertConfig.from_pretrained(mdir)
    model = FlaxBertForSequenceClassification.from_pretrained(
        mdir, from_pt=True, dtype=jnp.float32
    )
    params = model.params

    def bert_logits(input_ids, params, attention_mask, token_type_ids):
        m = FlaxBertForSequenceClassification(config=config, _do_init=False)
        return m(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            params=params,
            train=False,
        )[0]

    # Plaintext reference (fp32 Flax, exact GELU/softmax == the HF checkpoint).
    # NOTE: jax caches traces per function object; the plaintext reference must
    # use its *own* function object, otherwise SPU's compile (jax tracing)
    # reuses the trace made here, outside the PUMA/mask patches, and silently
    # runs exact GELU (erf) and the finfo.min mask bias.
    plain_fn = jax.jit(lambda *a: bert_logits(*a))
    plain = np.concatenate(
        [
            np.asarray(
                plain_fn(
                    ids[i : i + 16], params, am[i : i + 16], tt[i : i + 16]
                )
            )
            for i in range(0, len(ids), 16)
        ],
        0,
    )

    bs = args.batch_size
    n = len(ids)
    logits, times, stats_first = [], [], None
    t_setup0 = time.perf_counter()
    with (
        puma_approximations(args.approx == "puma"),
        (
            fixed_point_safe_mask(args.mask_bias)
            if args.mask_bias
            else _nullcontext()
        ),
    ):
        if args.mode == "sim":
            rt_cfg = runtime_config(conf)
            ex = (ids[:bs], params, am[:bs], tt[:bs])
            vis = (
                "secret",
                jax.tree_util.tree_map(lambda _: "secret", params),
                "public",
                "public",
            )
            runner = SimRunner(
                rt_cfg, lambda *a: bert_logits(*a), ex, vis, compiler_options()
            )
            print(f"[puma] compiled in {runner.compile_s:.1f}s", flush=True)
            t_sh = time.perf_counter()
            base_shares = runner.share(ex)  # parameters shared once
            share_params_s = time.perf_counter() - t_sh
            nf = runner.n_flat
            for s in range(0, n, bs):
                e = min(s + bs, n)
                pad = bs - (e - s)
                xb = [
                    np.concatenate([x[s:e], np.repeat(x[e - 1 : e], pad, 0)], 0)
                    if pad
                    else x[s:e]
                    for x in (ids, am, tt)
                ]
                t1 = time.perf_counter()
                shares = runner.reshare_leaves(
                    base_shares, {0: xb[0], nf - 2: xb[1], nf - 1: xb[2]}
                )
                out, st = runner.run(shares)
                dt = time.perf_counter() - t1
                times += [dt / (e - s)] * (e - s)
                logits.append(np.asarray(out[0], dtype=np.float64)[: e - s])
                if stats_first is None:
                    stats_first = st
                print(
                    f"[puma] examples {s + 1}-{e}/{n} {dt:.1f}s "
                    f"logits={logits[-1].tolist()}",
                    flush=True,
                )
            setup_s = runner.compile_s + share_params_s
        else:
            sys.path.insert(0, SPU_SRC)
            import examples.python.utils.distributed as ppd  # noqa: E402

            ppd.init(conf["nodes"], conf["devices"])
            copts = compiler_options()
            params_s = ppd.device("P2")(lambda x: x)(params)

            # Fresh function object; see plain_fn note above.
            def spu_fn(*a):
                return bert_logits(*a)

            setup_s = time.perf_counter() - t_setup0
            for s in range(0, n, bs):
                e = min(s + bs, n)
                t1 = time.perf_counter()
                x_s = ppd.device("P1")(lambda x: x)(ids[s:e])
                out = ppd.device("SPU")(spu_fn, copts=copts)(
                    x_s, params_s, am[s:e], tt[s:e]
                )
                lg = np.asarray(ppd.get(out), dtype=np.float64)
                dt = time.perf_counter() - t1
                times += [dt / (e - s)] * (e - s)
                logits.append(lg)
                print(
                    f"[puma] examples {s + 1}-{e}/{n} {dt:.1f}s "
                    f"logits={lg.tolist()}",
                    flush=True,
                )

    rc = conf["devices"]["SPU"]["config"]["runtime_config"]
    import spu

    mpc = gt.apply_label_perm(np.concatenate(logits, 0), model_name)
    plain_p = gt.apply_label_perm(plain, model_name)
    bytes_first = None
    if stats_first and stats_first[0]:
        bytes_first = (
            stats_first[0]["sent_bytes"] + stats_first[0]["recv_bytes"]
        )
    system = args.system_name or (
        f"puma_{args.approx}_{args.mode}"
        if protocol == "ABY3"
        else f"spu_{protocol.lower()}_{args.approx}_{args.mode}"
    )
    res = gt.compute_result(
        mpc,
        plain_p,
        labels,
        indices=idx,
        total_time_s=float(sum(times)),
        per_example_time_s=times,
        batch_size=bs,
        rounds_per_batch=None
        if not (stats_first and stats_first[0])
        else stats_first[0]["sent_actions"],
        online_bytes_1p_batch=bytes_first,
        plaintext_rel_err=0.0,
        extra={
            "system": "SPU/PUMA" if protocol == "ABY3" else f"SPU {protocol}",
            "commit": spu.__version__,
            "tree_clean": True,  # a wheel; nothing to dirty
            "provider": "none (no dealer)"
            if protocol != "SEMI2K"
            else "SPU beaver default",
            # --approx puma swaps jnn.softmax and ACT2FN at run time because
            # upstream's script never enables its own hacks, so that row is
            # "paper's approximations enabled", not the script as written
            "overrides": {"approx.puma": True} if args.approx == "puma" else {},
            "spu_version": spu.__version__,
            "mode": args.mode,
            "approx": args.approx,
            "mask_bias": args.mask_bias or "flax default (finfo.min)",
            "threat_model": THREAT_MODELS[protocol],
            "ring": "Z_2^64"
            if rc.get("field", "FM64") == "FM64"
            else rc.get("field"),
            "frac_bits": int(rc.get("fxp_fraction_bits", 0)) or 18,
            "runtime_config": rc,
            "seq_len": int(args.seq_len),
            "setup_time_s": float(setup_s),
            "link_stats_first_batch": stats_first,
            "token_digest_ok": bool(tok_ok),
            "embedding": (
                "private (secret input_ids, SPU secret-index gather)"
            ),
            "jax": jax.__version__,
            "notes": (
                "sim mode: in-memory links, no network cost. SPU's Python link "
                "binding exposes no byte/round counters; for communication "
                "run with --rt enable_pphlo_profile=true "
                "--rt enable_hal_profile=true and read the per-party "
                "'Link details' lines in the log."
                if args.mode == "sim"
                else "nodectl mode: localhost links"
            ),
        },
    )
    tag = gt.write_result(
        args.out,
        model_name,
        sub,
        args.seq_len,
        system,
        res,
        meta={"spu_version": spu.__version__},
    )
    print(
        f"[puma] {tag}/{system}: acc={res['task_acc']:.4f} "
        f"plain_acc={res['plaintext_acc']:.4f} "
        f"agree={res['agreement']:.4f} logit_mae={res['logit_mae']:.4g} "
        f"time/ex={res['time_per_sample_s']:.1f}s -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()

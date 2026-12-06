#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Whole-model fidelity of private decoder LMs against plaintext.

Runs every decoder layer, the final RMSNorm and the LM head of a released
checkpoint (``benchmarks/model_registry.py: load_decoder_lm``) under each
PriX preset, on disjoint windows of WikiText-2 test tokens, and compares with
Hugging Face `transformers` in fp32:

  * per layer l: MAE, normalized MAE (MAE / mean |h_l|), max error, mean
    signed error and the systematic share of the squared error (per-channel
    mean error over positions) of the hidden state h_l. The intermediate
    states are opened for measurement only (an evaluation probe, not part of
    the protocol);
  * next-token prediction: top-1 agreement with the plaintext model, mean
    KL(p_plain || p_mpc) per position, and perplexity of the private and the
    plaintext model on the window's own next tokens.

Before any MPC run the plaintext PriX stack must reproduce the `transformers`
logits (relative error < 1e-4), which validates the loader. The LayerNorm /
RMSNorm prescale (public) is calibrated on separate data
(`hf_weights.CALIB_TEXT`). Data owner input: the embedding output (PriX's
convention; the embedding lookup is plaintext at the data owner).

Usage (from the repository root; needs torch and transformers):
    JAX_PLATFORMS=cpu python benchmarks/llm_fidelity.py \
        --models smollm2_135m --variants spline,sigma --n-seq 8 --seq 128
Writes benchmarks/results/llm_fidelity_cpu_<cpu>.json (merged into existing).
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from benchmark_fss_modes import apply_variant  # noqa: E402
import model_registry as hf_weights  # noqa: E402
import provenance  # noqa: E402

import prix  # noqa: E402

DEFAULT_MODELS = ("smollm2_135m", "qwen3_06b")
DEFAULT_VARIANTS = (
    "spline",
    "fusefss",
    "sigma",
    "wave",
    "grotto",
    "step",
    "curl",
    "shaft",
    "poly",
    "crypten",
    # controls: SIGMA with midpoint and with 8x tables; spline on TruncPr
    "sigma_mid",
    "sigma_big",
    "spline_prob",
)


def build_lm(name, layers, head):
    """Return a plaintext PriX decoder LM (blocks, final norm, LM head)."""
    import jax.numpy as jnp

    import prix.nn as nn

    class DecoderLM(nn.Module):
        """Decoder blocks, final RMSNorm and LM head; returns all states."""

        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    hf_weights.set_weights(
                        hf_weights.build_block(name, meta), w
                    )
                    for w, meta in layers
                ]
            )
            dim, vocab = (
                head["lm_head.weight"].shape[1],
                head["lm_head.weight"].shape[0],
            )
            self.norm = nn.RMSNorm(dim, head["norm_eps"])
            self.norm.weight = jnp.asarray(head["norm.weight"])
            self.lm_head = nn.Linear(dim, vocab, bias=False)
            self.lm_head.weight = jnp.asarray(head["lm_head.weight"])

        def forward(self, x):
            """Return ([h_1, ..., h_n], logits)."""
            hidden = []
            for blk in self.blocks:
                x = blk(x)
                hidden.append(x)
            return hidden, self.lm_head(self.norm(x))

    return DecoderLM()


def _log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def token_metrics(logits, ref_logits, ids):
    """Return next-token agreement, KL and NLL of `logits` vs `ref_logits`.

    `logits`, `ref_logits`: (T, V); `ids`: (T,) window token ids. NLL is the
    mean negative log-likelihood of ids[1:] given positions [:-1].
    """
    lp, lq = _log_softmax(ref_logits), _log_softmax(logits)
    finite = bool(np.all(np.isfinite(lq)))
    kl = np.sum(np.exp(lp) * (lp - lq), -1)
    nxt = np.asarray(ids[1:], np.int64)
    pos = np.arange(len(nxt))
    return {
        "top1_agree": float(
            np.mean(np.argmax(logits, -1) == np.argmax(ref_logits, -1))
        ),
        "kl_mean": float(np.mean(kl)) if finite else float("inf"),
        "kl_max": float(np.max(kl)) if finite else float("inf"),
        "nll_mpc": float(-np.mean(lq[pos, nxt])) if finite else float("inf"),
        "nll_plain": float(-np.mean(lp[pos, nxt])),
        "finite": finite,
        "n_positions": int(len(ref_logits)),
    }


def layer_metrics(got, ref):
    """Return error size and its systematic share for one hidden state.

    `got`, `ref`: (T, d). MAE, normalized MAE, max error and mean signed
    error, plus a split of the mean squared error into a systematic part
    (the per-channel mean error over the T positions, squared) and the rest:
    `bias_share` = systematic / total. Independent zero-mean errors give a
    share near 1 / T; a bias that repeats at every position gives a share
    near 1.
    """
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    err = got - ref
    with np.errstate(invalid="ignore", over="ignore"):
        mse = float((err**2).mean())
        sys_mse = float((err.mean(0) ** 2).mean())
        return {
            "mae": float(np.abs(err).mean()),
            "nmae": float(np.abs(err).mean() / np.abs(ref).mean()),
            "max_err": float(np.abs(err).max()),
            "bias": float(err.mean()),
            "rmse": float(np.sqrt(mse)),
            "bias_share": sys_mse / mse if mse > 0 else 0.0,
        }


def summarize(windows):
    """Aggregate per-window metrics: layer medians, pooled token metrics."""
    n_layers = len(windows[0]["layers"])
    out = {"n_windows": len(windows), "layers": []}
    for i in range(n_layers):
        rows = [w["layers"][i] for w in windows]
        out["layers"].append(
            {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        )
    tok = [w["tokens"] for w in windows]
    out["top1_agree"] = float(np.mean([t["top1_agree"] for t in tok]))
    out["kl_mean"] = float(np.mean([t["kl_mean"] for t in tok]))
    out["ppl_mpc"] = float(np.exp(np.mean([t["nll_mpc"] for t in tok])))
    out["ppl_plain"] = float(np.exp(np.mean([t["nll_plain"] for t in tok])))
    out["finite_frac"] = float(np.mean([t["finite"] for t in tok]))
    out["n_positions"] = int(sum(t["n_positions"] for t in tok))
    return out


def worker(args):
    """Run one model under one variant in a party process."""
    name, variant, layers, head, refs, cal, opts = args
    apply_variant(variant, fss_prg=opts.get("fss_prg"), prng=opts.get("prng"))
    env = provenance.variant_env(
        extra={"variant": variant, "model": name, "probe": "hidden states"}
    )
    lm = build_lm(name, layers, head)
    # Plaintext reference & calibration on CPU so TPU BF16 / GPU TF32 never
    # trigger false loader mismatches.
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        _, plain_logits = lm(refs[0]["x"])
    ref = refs[0]["logits"][0]
    plain_rel = float(
        np.abs(np.asarray(plain_logits, np.float64)[0] - ref).max()
        / np.abs(ref).max()
    )
    if plain_rel > 1e-4:
        return {
            "error": f"loader mismatch: plaintext relative error {plain_rel}",
            "_env": env,
        }
    import prix.nn as nn

    with jax.default_device(jax.devices("cpu")[0]):
        prescale = {
            k: v[1]
            for k, v in nn.calibrate_norm_prescale(lm, cal).items()
            if v[1]
        }
    lm.make_private()
    c = prix.comm.get()
    c.set_verbosity(True)
    windows = []
    for r in refs:
        r0, b0 = c.comm_rounds, c.comm_bytes
        try:
            hidden, logits = lm(prix.array(r["x"], src=0))
            rounds, nbytes = c.comm_rounds - r0, c.comm_bytes - b0
            got = [np.asarray(h.reconstruct())[0] for h in hidden]
            lg = np.asarray(logits.reconstruct())[0]
        except Exception as e:  # noqa: BLE001
            return {
                "error": f"{type(e).__name__}: {e}"[:300],
                "_env": env,
                "plaintext_rel_err": plain_rel,
            }
        windows.append(
            {
                "layers": [
                    layer_metrics(g, h[0])
                    for g, h in zip(got, r["hidden"], strict=True)
                ],
                "tokens": token_metrics(lg, r["logits"][0], r["ids"]),
                "rounds": int(rounds),
                "online_bytes_1p": float(nbytes),
            }
        )
    res = summarize(windows)
    res.update(
        {
            "windows": windows,
            "plaintext_rel_err": plain_rel,
            "norm_prescale_bits": prescale,
            "rounds": windows[0]["rounds"],
            "_env": env,
        }
    )
    return res


def main(argv=None):
    """Run the whole-model decoder fidelity CLI."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--n-seq", type=int, default=8, help="evaluation windows")
    p.add_argument(
        "--source",
        default="wikitext",
        choices=["wikitext", "builtin"],
        help="token source (builtin: the repeated hf_weights.TEXT passage)",
    )
    p.add_argument(
        "--layers",
        type=int,
        default=0,
        help="keep only the first N decoder layers (0: all; for smoke runs)",
    )
    p.add_argument(
        "--fss-prg", default=None, choices=["chacha", "aes128", "auto"]
    )
    p.add_argument(
        "--prng",
        default=None,
        choices=["auto", "aes128", "chacha12", "siphash24"],
    )
    p.add_argument(
        "--out",
        default=None,
        help="default: benchmarks/results/llm_fidelity_cpu_<cpu>.json",
    )
    a = p.parse_args(argv)
    # Accuracy study: the simulated dealer's online computation equals a real
    # dealer's, and no timings are reported.
    provenance.use_simulated_dealer()
    out_path = a.out or os.path.join(
        HERE, "results", f"llm_fidelity_cpu_{provenance.cpu_slug()}.json"
    )
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    opts = {"fss_prg": a.fss_prg, "prng": a.prng}
    for name in [m for m in a.models.split(",") if m]:
        layers, head, refs, cal = hf_weights.load_decoder_lm(
            name, a.seq, a.n_seq, a.source
        )
        if a.layers:
            layers = layers[: a.layers]
            for r in refs:  # reference logits of the truncated stack
                r["hidden"] = r["hidden"][: a.layers]
            refs = _truncated_refs(name, layers, head, refs)
        entry = res.setdefault(name, {})
        entry.update(
            {
                "repo": head["repo"],
                "n_layers": len(layers),
                "seq": a.seq,
                "n_seq": a.n_seq,
                "source": a.source,
                "variants": entry.get("variants", {}),
            }
        )
        for v in [v for v in a.variants.split(",") if v]:
            r = prix.run(
                worker,
                (name, v, layers, head, refs, cal, opts),
                world_size=2,
                timeout=6 * 3600,
            )
            entry["variants"][v] = r
            msg = r.get("error") or (
                f"top-1 {r['top1_agree']:.3f}  KL {r['kl_mean']:.2e}  "
                f"ppl {r['ppl_mpc']:.2f} (plain {r['ppl_plain']:.2f})  "
                f"last-layer nMAE {r['layers'][-1]['nmae']:.1e}"
            )
            print(f"    {name:14s} {v:10s} {msg}", flush=True)
            res["_env"] = {
                **provenance.host_info(),
                "git": provenance.git_info(),
                "argv": sys.argv[1:] if argv is None else argv,
                "transformers": __import__("transformers").__version__,
            }
            json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


def _truncated_refs(name, layers, head, refs):
    """Recompute reference logits for a stack cut to `len(layers)` layers."""
    lm = build_lm(name, layers, head)
    for r in refs:
        _, logits = lm(r["x"])
        r["logits"] = np.asarray(logits, np.float32)
    return refs


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Load Hugging Face checkpoints into PriX models and compute reference states.

Loads one layer of a released Hugging Face checkpoint into the matching
`modern.py` block and returns that layer's real input / output hidden states,
computed by `transformers` on real data (a fixed English passage, or a COCO
image for ViT). Requires `torch`, `transformers` and, for the gated Gemma
checkpoints, a Hugging Face login with the license accepted.

    from examples.llms.models.hf_weights import load_layer
    weights, x, y_ref, meta = load_layer("qwen3_06b", layer=6, seq_len=128)
    blk = build_block("qwen3_06b", meta); set_weights(blk, weights)
"""

import dataclasses

import numpy as np

from examples.llms.models import modern

REPOS = {
    "gemma3_270m": "google/gemma-3-270m",
    "gemma2_2b": "google/gemma-2-2b",
    "qwen3_06b": "Qwen/Qwen3-0.6B",
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "vit_b16": "google/vit-base-patch16-224",
}
BASE_CONFIGS = {
    "gemma3_270m": modern.GEMMA3_270M,
    "gemma2_2b": modern.GEMMA2_2B,
    "qwen3_06b": modern.QWEN3_06B,
    "smollm2_135m": modern.SMOLLM2_135M,
}
GEMMA = ("gemma3_270m", "gemma2_2b")

TEXT = (
    "Secure multi-party computation lets several parties compute a function "
    "of their private inputs without revealing those inputs to each other. In "
    "private inference, one party holds the weights of a neural network and "
    "another holds the input, such as a medical record or a confidential "
    "document. Transformers are hard to evaluate this way because of their "
    "nonlinear layers: softmax, layer normalization and activation functions "
    "such as GELU and SiLU. Researchers have proposed polynomial "
    "approximations, Fourier series, wavelet look-up tables and function "
    "secret sharing to make these layers cheaper, each with a different "
    "balance of rounds, communication and accuracy. The river ran past the "
    "old mill, and the children counted the boats until the sun went down "
    "behind the hills."
)
# Two cats; the standard HF docs example.
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

# Calibration inputs. The norm prescale is a PUBLIC
# parameter, so it must be derived from data disjoint from the private
# evaluation input: a different English passage (no sentence shared with TEXT)
# and a different COCO val2017 image (a bear in the grass instead of two cats).
CALIB_TEXT = (
    "The committee met on a rainy Tuesday morning to review the annual "
    "budget of the public library. Several members argued that the reading "
    "rooms needed new lighting and that the children's section should stay "
    "open later in the evening. Others pointed out that the roof had leaked "
    "twice during the winter and that repairs would have to come first. After "
    "a long discussion about priorities, costs and volunteers, they agreed to "
    "ask the city council for a small increase and to hold a book sale in "
    "the spring. A cold wind blew through the market square while the baker "
    "arranged fresh loaves in the window, and a dog slept in the doorway of "
    "the closed bicycle shop across the street."
)
# A brown bear; disjoint from IMAGE_URL.
CALIB_IMAGE_URL = "http://images.cocodataset.org/val2017/000000000285.jpg"


def _np(t):
    return t.detach().to("cpu").float().numpy()


def _dtype_kw(dt):
    """Return ``from_pretrained`` dtype kwarg for transformers 4.x and >= 5."""
    import transformers

    key = (
        "dtype"
        if int(transformers.__version__.split(".")[0]) >= 5
        else "torch_dtype"
    )
    return {key: dt}


def _decoder_inputs(tok, seq_len, text=None):
    ids = tok(
        TEXT if text is None else text, return_tensors="pt", verbose=False
    )["input_ids"]
    while (
        ids.shape[1] < seq_len
    ):  # repeat the passage if it is shorter than seq_len
        import torch

        ids = torch.cat([ids, ids[:, 1:]], dim=1)
    return ids[:, :seq_len]


def _text_tag(text):
    if text is None or text == TEXT:
        return "TEXT"
    if text == CALIB_TEXT:
        return "CALIB_TEXT"
    import hashlib

    return "text:sha256:" + hashlib.sha256(text.encode()).hexdigest()[:12]


def load_image(url):
    """Return ``(PIL image, source)``; a smooth synthetic image offline."""
    from PIL import Image

    try:
        import io
        import urllib.request

        img = Image.open(
            io.BytesIO(urllib.request.urlopen(url, timeout=30).read())
        ).convert("RGB")
        return img, url
    except Exception:  # noqa: BLE001
        yy, xx = np.mgrid[0:224, 0:224]
        img = Image.fromarray(
            (
                127
                + 120
                * np.stack(
                    [
                        np.sin(xx / 17),
                        np.cos(yy / 23),
                        np.sin((xx + yy) / 31),
                    ],
                    -1,
                )
            ).astype(np.uint8)
        )
        return img, "synthetic"


def _decoder_layer(model, hc, name, layer, text):
    """Return ``(weights, meta)`` of decoder layer ``layer`` of HF ``model``.

    ``weights`` maps ``modern.DecoderBlock`` paths to torch tensors; ``hc``
    is the text config and ``text`` the input tag recorded in ``meta``.
    """
    repo = REPOS[name]
    lay = model.model.layers[layer]
    off = 1.0 if name in GEMMA else 0.0  # Gemma RMSNorm scales by (1 + w)
    a, m = lay.self_attn, lay.mlp
    w = {
        "attn_norm.weight": lay.input_layernorm.weight + off,
        "attn.wq.weight": a.q_proj.weight,
        "attn.wk.weight": a.k_proj.weight,
        "attn.wv.weight": a.v_proj.weight,
        "attn.wo.weight": a.o_proj.weight,
        "mlp.gate.weight": m.gate_proj.weight,
        "mlp.up.weight": m.up_proj.weight,
        "mlp.down.weight": m.down_proj.weight,
    }
    if hasattr(a, "q_norm"):
        w["attn.q_norm.weight"] = a.q_norm.weight + off
        w["attn.k_norm.weight"] = a.k_norm.weight + off
    if name in GEMMA:
        w["attn_post_norm.weight"] = lay.post_attention_layernorm.weight + off
        w["mlp_norm.weight"] = lay.pre_feedforward_layernorm.weight + off
        w["mlp_post_norm.weight"] = lay.post_feedforward_layernorm.weight + off
    else:
        w["mlp_norm.weight"] = lay.post_attention_layernorm.weight
    layer_types = getattr(hc, "layer_types", None) or None
    ltype = layer_types[layer] if layer_types else "full_attention"
    rp = getattr(hc, "rope_parameters", None)  # transformers >= 5
    if isinstance(rp, dict) and ltype in rp and isinstance(rp[ltype], dict):
        rope = float(rp[ltype]["rope_theta"])  # per-layer-type (Gemma 3)
    elif isinstance(rp, dict) and "rope_theta" in rp:
        rope = float(rp["rope_theta"])
    elif getattr(hc, "rope_theta", None) is not None:  # transformers 4.x
        rope = float(hc.rope_theta)
        if name == "gemma3_270m" and ltype == "sliding_attention":
            rope = float(getattr(hc, "rope_local_base_freq", 10000.0))
    else:
        raise ValueError(f"{repo}: cannot find rope_theta in the config")
    meta = {
        "repo": repo,
        "layer": layer,
        "input": _text_tag(text),
        "rope_theta": rope,
        "norm_eps": float(getattr(hc, "rms_norm_eps", 1e-6)),
        "layer_type": ltype,
        "sliding_window": getattr(hc, "sliding_window", None),
    }
    return w, meta


def load_layer(name, layer, seq_len=128, text=None, image_url=None):
    """Return ``(weights, x, y_ref, meta)`` for one layer of ``name``.

    ``text`` (decoders) / ``image_url`` (ViT) replace the default evaluation
    input ``TEXT`` / ``IMAGE_URL``, e.g. ``CALIB_TEXT`` / ``CALIB_IMAGE_URL``
    to compute calibration activations disjoint from the evaluated ones.
    ``meta["input"]`` records which input was used.
    """
    import torch

    repo = REPOS[name]
    with torch.no_grad():
        if name == "vit_b16":
            from transformers import ViTImageProcessor
            from transformers import ViTModel

            model = ViTModel.from_pretrained(
                repo, attn_implementation="eager", **_dtype_kw(torch.float32)
            ).eval()
            proc = ViTImageProcessor.from_pretrained(repo)
            url = IMAGE_URL if image_url is None else image_url
            img, source = load_image(url)
            hs = model(
                **proc(images=img, return_tensors="pt"),
                output_hidden_states=True,
            ).hidden_states
            if hasattr(model, "layers"):  # transformers >= 5
                lay = model.layers[layer]
                at, fc1, fc2 = lay.attention, lay.mlp.fc1, lay.mlp.fc2
                q, k, v, o = at.q_proj, at.k_proj, at.v_proj, at.o_proj
            else:  # transformers 4.x
                lay = model.encoder.layer[layer]
                at = lay.attention
                q, k, v, o = (
                    at.attention.query,
                    at.attention.key,
                    at.attention.value,
                    at.output.dense,
                )
                fc1, fc2 = lay.intermediate.dense, lay.output.dense
            w = {
                "ln1.weight": lay.layernorm_before.weight,
                "ln1.bias": lay.layernorm_before.bias,
                "attn.q_proj.weight": q.weight,
                "attn.q_proj.bias": q.bias,
                "attn.k_proj.weight": k.weight,
                "attn.k_proj.bias": k.bias,
                "attn.v_proj.weight": v.weight,
                "attn.v_proj.bias": v.bias,
                "attn.out_proj.weight": o.weight,
                "attn.out_proj.bias": o.bias,
                "ln2.weight": lay.layernorm_after.weight,
                "ln2.bias": lay.layernorm_after.bias,
                "fc1.weight": fc1.weight,
                "fc1.bias": fc1.bias,
                "fc2.weight": fc2.weight,
                "fc2.bias": fc2.bias,
            }
            meta = {
                "repo": repo,
                "layer": layer,
                "input": source,
                "eps": float(model.config.layer_norm_eps),
            }
        else:
            from transformers import AutoModelForCausalLM
            from transformers import AutoTokenizer

            model = AutoModelForCausalLM.from_pretrained(
                repo, attn_implementation="eager", **_dtype_kw(torch.float32)
            ).eval()
            tok = AutoTokenizer.from_pretrained(repo)
            ids = _decoder_inputs(tok, seq_len, text)
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
            hc = (
                model.config.get_text_config()
                if hasattr(model.config, "get_text_config")
                else model.config
            )
            w, meta = _decoder_layer(model, hc, name, layer, text)
        weights = {k: _np(v) for k, v in w.items()}
        x, y = _np(hs[layer]), _np(hs[layer + 1])
    meta["n_layers_model"] = len(hs) - 1
    del model
    return weights, x, y, meta


WIKITEXT = (
    "Salesforce/wikitext",
    "wikitext-2-raw-v1/test-00000-of-00001.parquet",
)


def eval_token_windows(tok, seq_len, n_seq, source="wikitext"):
    """Return ``n_seq`` disjoint windows of ``seq_len`` token ids.

    ``source="wikitext"`` chunks the WikiText-2 test split (downloaded with
    ``hf_hub_download`` on first use), the standard perplexity input;
    ``source="builtin"`` repeats ``TEXT`` (no download, for smoke runs).
    """
    import torch

    if source == "builtin":
        ids = _decoder_inputs(tok, seq_len * n_seq)[0]
    elif source == "wikitext":
        from huggingface_hub import hf_hub_download
        import pandas as pd

        path = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type="dataset")
        text = "\n\n".join(pd.read_parquet(path)["text"])
        ids = tok(text, return_tensors="pt", verbose=False)["input_ids"][0]
    else:
        raise ValueError(f"unknown token source {source!r}")
    if ids.shape[0] < seq_len * n_seq:
        raise ValueError(
            f"{source}: {ids.shape[0]} tokens < {n_seq} x {seq_len}"
        )
    return [
        torch.as_tensor(ids[i * seq_len : (i + 1) * seq_len]).reshape(1, -1)
        for i in range(n_seq)
    ]


def load_decoder_lm(name, seq_len=128, n_seq=1, source="wikitext"):
    """Return every layer of decoder LM ``name`` and plaintext references.

    One model load. Returns ``(layers, head, refs, cal)``:
      layers: ``[(weights, meta)]`` per decoder layer (numpy, as
              ``load_layer``), for ``build_block`` / ``set_weights``;
      head:   ``{"norm.weight", "lm_head.weight", "norm_eps", "repo"}``;
      refs:   per evaluation window ``{"ids", "x", "hidden", "logits"}``,
              ``x`` the embedding output, ``hidden[l]`` layer l's output and
              ``logits`` the model's fp32 logits;
      cal:    the embedding output of ``CALIB_TEXT`` (``seq_len`` tokens),
              disjoint calibration data for the public norm prescale.
    Gemma models are not supported (final logit softcapping, embedding
    scaling and (1 + w) norms in the head).
    """
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer

    if name in GEMMA or name not in BASE_CONFIGS:
        raise ValueError(f"load_decoder_lm supports {_LM_NAMES}, not {name!r}")
    repo = REPOS[name]
    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(
            repo, attn_implementation="eager", **_dtype_kw(torch.float32)
        ).eval()
        tok = AutoTokenizer.from_pretrained(repo)
        hc = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        n_layers = len(model.model.layers)
        layers = []
        for i in range(n_layers):
            w, meta = _decoder_layer(model, hc, name, i, None)
            meta["input"] = source
            layers.append(({k: _np(v) for k, v in w.items()}, meta))
        head = {
            "norm.weight": _np(model.model.norm.weight),
            "lm_head.weight": _np(model.lm_head.weight),
            "norm_eps": float(getattr(hc, "rms_norm_eps", 1e-6)),
            "repo": repo,
        }
        outs = []

        def hook(_mod, _inp, out):
            outs.append(_np(out[0] if isinstance(out, tuple) else out))

        handles = [
            lay.register_forward_hook(hook) for lay in model.model.layers
        ]
        refs = []
        for ids in eval_token_windows(tok, seq_len, n_seq, source):
            outs.clear()
            res = model(input_ids=ids, output_hidden_states=True)
            refs.append(
                {
                    "ids": ids[0].numpy(),
                    "x": _np(res.hidden_states[0]),
                    "hidden": list(outs),
                    "logits": _np(res.logits),
                }
            )
        for h in handles:
            h.remove()
        cal_ids = _decoder_inputs(tok, seq_len, CALIB_TEXT)
        cal = _np(
            model(input_ids=cal_ids, output_hidden_states=True).hidden_states[0]
        )
    del model
    return layers, head, refs, cal


_LM_NAMES = ("qwen3_06b", "smollm2_135m")


def build_block(name, meta):
    """Build the ``modern.py`` block for ``name`` from ``meta`` settings."""
    if name == "vit_b16":
        return modern.ViTBlock(eps=meta["eps"])
    c = dataclasses.replace(
        BASE_CONFIGS[name],
        rope_theta=meta["rope_theta"],
        norm_eps=meta["norm_eps"],
    )
    return modern.DecoderBlock(c)


def set_weights(block, weights):
    """Copy ``weights`` (dotted path -> array) into ``block``."""
    import jax.numpy as jnp

    for path, arr in weights.items():
        *mods, pname = path.split(".")
        mod = block
        for m in mods:
            mod = mod[int(m)] if m.isdigit() else getattr(mod, m)
        old = mod._parameters[pname]
        if tuple(old.shape) != tuple(arr.shape):
            raise ValueError(
                f"{path}: checkpoint shape {arr.shape} != "
                f"block shape {tuple(old.shape)}"
            )
        mod.set_parameter(pname, jnp.asarray(arr, dtype=jnp.float32))
    return block


# ---------------------------------------------------------------------------
# Full-Model GLUE & ViT Classifiers
# ---------------------------------------------------------------------------
GLUE_MODELS = {
    "bert_tiny_sst2": ("M-FAC/bert-tiny-finetuned-sst2", "sst2", 2, None),
    "bert_base_sst2": ("textattack/bert-base-uncased-SST-2", "sst2", 2, None),
    "bert_base_mrpc": ("textattack/bert-base-uncased-MRPC", "mrpc", 2, None),
    "bert_base_rte": ("textattack/bert-base-uncased-RTE", "rte", 2, None),
    "bert_base_mnli": (
        "textattack/bert-base-uncased-MNLI",
        "mnli",
        3,
        (1, 2, 0),
    ),
}

GLUE_DATASETS = {
    "sst2": ("SetFit/sst2", "dev.jsonl", ("text",)),
    "mrpc": ("SetFit/mrpc", "validation.jsonl", ("text1", "text2")),
    "rte": ("SetFit/rte", "validation.jsonl", ("text1", "text2")),
    "mnli": ("SetFit/mnli", "validation_matched.jsonl", ("text1", "text2")),
}
# Same SetFit repos; used for norm-prescale calibration.
GLUE_TRAIN_FILE = "train.jsonl"
SAMPLE_MODES = ("head", "random", "stratified")


def _stratified_counts(label_counts, n):
    """Compute exact-n proportional allocation by largest remainder."""
    total = sum(label_counts.values())
    quotas = {k: n * c / total for k, c in label_counts.items()}
    counts = {k: min(int(q), label_counts[k]) for k, q in quotas.items()}
    rest = n - sum(counts.values())
    order = sorted(
        label_counts, key=lambda k: (-(quotas[k] - int(quotas[k])), str(k))
    )
    while rest > 0:
        progressed = False
        for k in order:
            if rest > 0 and counts[k] < label_counts[k]:
                counts[k] += 1
                rest -= 1
                progressed = True
        if not progressed:
            break
    return counts


def sample_frame(
    df, max_samples=None, sample="head", seed=0, label_col="label"
):
    """Select a deterministic subset of ``df``.

    Adds a ``row`` column with the original row index (so shards and variants
    can be paired example by example):
      head        first ``max_samples`` rows (NOT
                  representative)
      random      ``df.sample(max_samples, random_state=seed)``
      stratified  per-label proportional sample of ``max_samples`` rows, each
                  label drawn with ``random_state=seed`` (largest-remainder
                  rounding)

    Random and stratified subsets are returned in original row order.
    ``max_samples`` None, 0, or >= ``len(df)`` returns the whole split.
    """
    if sample not in SAMPLE_MODES:
        raise ValueError(
            f"sample must be one of {SAMPLE_MODES}, got {sample!r}"
        )
    df = df.reset_index(drop=True)
    df.insert(0, "row", np.arange(len(df), dtype=np.int64))
    if not max_samples or max_samples >= len(df):
        return df
    n = int(max_samples)
    if sample == "head":
        out = df.iloc[:n]
    elif sample == "random":
        out = df.sample(n=n, random_state=seed).sort_values("row")
    else:
        counts = _stratified_counts(df[label_col].value_counts().to_dict(), n)
        parts = [
            g.sample(n=counts[k], random_state=seed)
            for k, g in df.groupby(label_col, sort=True)
            if counts.get(k)
        ]
        out = (
            parts[0].iloc[:0]
            if not parts
            else __import__("pandas").concat(parts).sort_values("row")
        )
    return out.reset_index(drop=True)


def sample_tag(n_total, max_samples=None, sample="head", seed=0):
    """Return short tag for file names / cache keys (e.g. 'n1000strat0')."""
    if not max_samples or max_samples >= n_total:
        return "full"
    return (
        f"n{int(max_samples)}"
        + {
            "head": "head",
            "random": f"rand{seed}",
            "stratified": f"strat{seed}",
        }[sample]
    )


def load_glue_dataset(
    task, max_samples=None, sample="head", seed=0, split="validation"
):
    """Load a GLUE split for ``task`` (a key of ``GLUE_DATASETS``) from SetFit.

    Downloads via ``hf_hub_download`` + ``pandas`` on first use. ``split`` is
    "validation" (SST-2 dev, MRPC validation, MNLI validation_matched) or
    "train". The subset is chosen by ``sample_frame`` (``sample`` = head |
    random | stratified, ``seed``). Returns ``(df, text_cols)`` where ``df``
    has a ``row`` column with the index in the full split.
    """
    from huggingface_hub import hf_hub_download
    import pandas as pd

    if task not in GLUE_DATASETS:
        raise ValueError(
            f"Unknown GLUE task {task!r}. Choose from {list(GLUE_DATASETS)}"
        )
    if split not in ("validation", "train"):
        raise ValueError(
            f"split must be 'validation' or 'train', got {split!r}"
        )
    ds_repo, fname, text_cols = GLUE_DATASETS[task]
    path = hf_hub_download(
        ds_repo,
        fname if split == "validation" else GLUE_TRAIN_FILE,
        repo_type="dataset",
    )
    df = pd.read_json(path, lines=True)
    return sample_frame(df, max_samples, sample=sample, seed=seed), text_cols


def load_bert_classifier(name_or_repo):
    """Load a fine-tuned HF ``BertForSequenceClassification`` into PriX.

    Returns ``(prix_model, tokenizer, hf_model, meta)``.
    """
    import torch
    from transformers import AutoModelForSequenceClassification
    from transformers import AutoTokenizer

    from examples.llms.models.bert import BertForSequenceClassification

    if name_or_repo in GLUE_MODELS:
        repo, task, num_labels, label_perm = GLUE_MODELS[name_or_repo]
    else:
        repo, task, num_labels, label_perm = name_or_repo, None, None, None

    tok = AutoTokenizer.from_pretrained(repo)
    hf_model = AutoModelForSequenceClassification.from_pretrained(
        repo, **_dtype_kw(torch.float32)
    ).eval()
    cfg = hf_model.config
    n_labels = int(num_labels if num_labels is not None else cfg.num_labels)
    prix_model = BertForSequenceClassification(
        vocab_size=int(cfg.vocab_size),
        emb_size=int(cfg.hidden_size),
        seq_len=int(cfg.max_position_embeddings),
        n_heads=int(cfg.num_attention_heads),
        n_layers=int(cfg.num_hidden_layers),
        num_labels=n_labels,
        eps=float(cfg.layer_norm_eps),
    )

    sd = hf_model.state_dict()
    weights = {}
    for k, v in sd.items():
        if k == "bert.embeddings.position_ids":
            continue
        arr = _np(v)
        if label_perm is not None and k in (
            "classifier.weight",
            "classifier.bias",
        ):
            arr = arr[list(label_perm)]
        weights[k] = arr

    set_weights(prix_model, weights)
    meta = {
        "name": name_or_repo,
        "repo": repo,
        "task": task,
        "num_labels": n_labels,
        "n_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "n_heads": int(cfg.num_attention_heads),
        "eps": float(cfg.layer_norm_eps),
        "label_perm": label_perm,
    }
    return prix_model, tok, hf_model, meta


def load_vit_classifier(
    repo="google/vit-base-patch16-224", n_images=16, image_url=None
):
    """Load 12-layer HF ``ViTForImageClassification`` into ``ViTClassifier``.

    Returns ``(prix_model, x_embeddings, ref_logits, ref_hidden_states, meta)``.
    The ``n_images`` inputs are deterministic flips/crops of one COCO image
    (``image_url``, default ``IMAGE_URL``; pass ``CALIB_IMAGE_URL`` for disjoint
    calibration images). There are NO ground-truth labels: any "accuracy"
    against ``argmax(ref_logits)`` is MPC-vs-plaintext agreement.
    """
    from PIL import Image
    import torch
    from transformers import ViTForImageClassification
    from transformers import ViTImageProcessor

    hf_model = ViTForImageClassification.from_pretrained(
        repo, attn_implementation="eager", **_dtype_kw(torch.float32)
    ).eval()
    proc = ViTImageProcessor.from_pretrained(repo)
    eps = float(hf_model.config.layer_norm_eps)
    n_layers = int(hf_model.config.num_hidden_layers)
    prix_model = modern.ViTClassifier(
        dim=int(hf_model.config.hidden_size),
        n_heads=int(hf_model.config.num_attention_heads),
        ffn_dim=int(hf_model.config.intermediate_size),
        n_layers=n_layers,
        num_labels=int(hf_model.config.num_labels),
        eps=eps,
    )

    vit = hf_model.vit
    w = {}
    for i in range(n_layers):
        if hasattr(vit, "layers"):
            lay = vit.layers[i]
            at, fc1, fc2 = lay.attention, lay.mlp.fc1, lay.mlp.fc2
            q, k, v, o = at.q_proj, at.k_proj, at.v_proj, at.o_proj
        else:
            lay = vit.encoder.layer[i]
            at = lay.attention
            q, k, v, o = (
                at.attention.query,
                at.attention.key,
                at.attention.value,
                at.output.dense,
            )
            fc1, fc2 = lay.intermediate.dense, lay.output.dense
        p = f"layers.{i}."
        w.update(
            {
                p + "ln1.weight": _np(lay.layernorm_before.weight),
                p + "ln1.bias": _np(lay.layernorm_before.bias),
                p + "attn.q_proj.weight": _np(q.weight),
                p + "attn.q_proj.bias": _np(q.bias),
                p + "attn.k_proj.weight": _np(k.weight),
                p + "attn.k_proj.bias": _np(k.bias),
                p + "attn.v_proj.weight": _np(v.weight),
                p + "attn.v_proj.bias": _np(v.bias),
                p + "attn.out_proj.weight": _np(o.weight),
                p + "attn.out_proj.bias": _np(o.bias),
                p + "ln2.weight": _np(lay.layernorm_after.weight),
                p + "ln2.bias": _np(lay.layernorm_after.bias),
                p + "fc1.weight": _np(fc1.weight),
                p + "fc1.bias": _np(fc1.bias),
                p + "fc2.weight": _np(fc2.weight),
                p + "fc2.bias": _np(fc2.bias),
            }
        )
    w["layernorm.weight"] = _np(vit.layernorm.weight)
    w["layernorm.bias"] = _np(vit.layernorm.bias)
    w["classifier.weight"] = _np(hf_model.classifier.weight)
    w["classifier.bias"] = _np(hf_model.classifier.bias)
    set_weights(prix_model, w)

    try:
        import io
        import urllib.request

        url = IMAGE_URL if image_url is None else image_url
        base_img = Image.open(
            io.BytesIO(urllib.request.urlopen(url, timeout=15).read())
        ).convert("RGB")
        source = url
    except Exception:  # noqa: BLE001
        yy, xx = np.mgrid[0:224, 0:224]
        if image_url is None or image_url == IMAGE_URL:
            base_img = Image.fromarray(
                (
                    127
                    + 120
                    * np.stack(
                        [
                            np.sin(xx / 17),
                            np.cos(yy / 23),
                            np.sin((xx + yy) / 31),
                        ],
                        -1,
                    )
                ).astype(np.uint8)
            )
            source = "synthetic"
        # Different synthetic pattern so calibration images stay disjoint.
        else:
            base_img = Image.fromarray(
                (
                    127
                    + 120
                    * np.stack(
                        [
                            np.cos(xx / 13),
                            np.sin(yy / 29),
                            np.cos((xx - yy) / 19),
                        ],
                        -1,
                    )
                ).astype(np.uint8)
            )
            source = "synthetic_calib"

    imgs = []
    w_img, h_img = base_img.size
    for idx in range(n_images):
        if idx == 0:
            imgs.append(base_img)
        elif idx == 1:
            imgs.append(base_img.transpose(Image.FLIP_LEFT_RIGHT))
        else:
            frac = 0.65 + 0.30 * ((idx % 7) / 6.0)
            cw, ch = int(w_img * frac), int(h_img * frac)
            ox = int((w_img - cw) * ((idx * 37) % 11) / 10.0)
            oy = int((h_img - ch) * ((idx * 53) % 11) / 10.0)
            crop = base_img.crop((ox, oy, ox + cw, oy + ch)).resize((224, 224))
            if idx % 2 == 1:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
            imgs.append(crop)

    with torch.no_grad():
        px = proc(images=imgs, return_tensors="pt")["pixel_values"]
        out = hf_model(pixel_values=px, output_hidden_states=True)
        hs = out.hidden_states
        x_emb = _np(hs[0])
        ref_logits = _np(out.logits)
        ref_hs = [_np(hs[i + 1]) for i in range(n_layers)]

    meta = {
        "repo": repo,
        "source": source,
        "n_images": n_images,
        "n_layers": n_layers,
        "eps": eps,
    }
    del hf_model
    return prix_model, x_emb, ref_logits, ref_hs, meta


# ---------------------------------------------------------------------------
# MoE (DeepSeek-V3 family)
# ---------------------------------------------------------------------------
MOE_REPOS = {
    "moonlight_16b": "moonshotai/Moonlight-16B-A3B-Instruct",
    "kimi_k2": "moonshotai/Kimi-K2-Instruct",
}


def _moe_cfg(name):
    from examples.llms.models import moe

    return {"moonlight_16b": moe.MOONLIGHT_16B, "kimi_k2": moe.KIMI_K2}[name]


def _read_tensors(repo, keys, weight_map):
    """Read ``keys`` from checkpoint shards, dequantizing FP8 blocks."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    import torch

    out, by_file = {}, {}
    for k in keys:
        by_file.setdefault(weight_map[k], []).append(k)
    for fname, ks in sorted(by_file.items()):
        with safe_open(hf_hub_download(repo, fname), framework="pt") as f:
            names = set(f.keys())
            for k in ks:
                t = f.get_tensor(k)
                sk = k[: -len("weight")] + "weight_scale_inv"
                if (
                    t.dtype == torch.float8_e4m3fn and sk in names
                ):  # 128x128 block scales (Kimi K2)
                    s = f.get_tensor(sk).float()
                    s = s.repeat_interleave(128, 0)[
                        : t.shape[0]
                    ].repeat_interleave(128, 1)[:, : t.shape[1]]
                    t = t.float() * s
                out[k] = t.float()
    return out


def _hf_layer(hc, layer, sd, prefix):
    """Build a ``DeepseekV3DecoderLayer`` from per-expert checkpoint tensors."""
    import torch
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3DecoderLayer,
    )

    L = DeepseekV3DecoderLayer(hc, layer).eval()
    own = {}
    E = hc.n_routed_experts
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        name = k[len(prefix) :]
        if ".experts." in name:
            continue
        own[name] = v
    if layer >= hc.first_k_dense_replace:
        gate = [
            sd[f"{prefix}mlp.experts.{e}.gate_proj.weight"] for e in range(E)
        ]
        up = [sd[f"{prefix}mlp.experts.{e}.up_proj.weight"] for e in range(E)]
        down = [
            sd[f"{prefix}mlp.experts.{e}.down_proj.weight"] for e in range(E)
        ]
        own["mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([g, u], 0) for g, u in zip(gate, up, strict=True)]
        )
        own["mlp.experts.down_proj"] = torch.stack(down)
    own = {
        k: v for k, v in own.items() if not k.endswith("rotary_emb.inv_freq")
    }
    missing, unexpected = L.load_state_dict(own, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing or unexpected:
        raise ValueError(
            f"layer {layer}: missing {missing}, unexpected {unexpected}"
        )
    L._experts_implementation = "eager"
    return L


def load_moe_layer(name, layer, seq_len=32, text=None):
    """Load one DeepSeek-V3-family MoE layer and compute reference states.

    Returns ``(weights, x, y_ref, meta)`` for ``layer`` of ``name`` (Moonlight,
    Kimi K2). Only the shards with the embeddings and layers ``0..layer`` are
    downloaded; the input hidden state is computed by running the embeddings
    and earlier layers with transformers' ``DeepseekV3DecoderLayer`` on the
    same English passage as the other models (or on ``text``, e.g.
    ``CALIB_TEXT``). ``meta`` records the model depth: ``n_layers_total``
    (checkpoint ``num_hidden_layers``, e.g. 27 for Moonlight),
    ``n_dense_layers`` (``first_k_dense_replace``), and ``n_moe_layers``
    (``total - dense`` for ``moe_layer_freq == 1``, e.g. 26 for Moonlight).
    """
    import json

    from huggingface_hub import hf_hub_download
    import torch
    from transformers import AutoTokenizer
    from transformers import DeepseekV3Config
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        DeepseekV3RotaryEmbedding,
    )

    from examples.llms.models import moe

    repo = MOE_REPOS[name]
    c = _moe_cfg(name)
    raw = json.load(open(hf_hub_download(repo, "config.json")))
    raw = {
        k: v
        for k, v in raw.items()
        if k not in ("auto_map", "architectures", "quantization_config")
    }
    try:
        hc = DeepseekV3Config(**raw)
    except TypeError:
        hc = moe.hf_config(c)
    hc._attn_implementation = "eager"
    hc._experts_implementation = "eager"
    wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))[
        "weight_map"
    ]
    keys = ["model.embed_tokens.weight"] + [
        k
        for k in wm
        if any(k.startswith(f"model.layers.{i}.") for i in range(layer + 1))
        and not k.endswith("weight_scale_inv")
    ]
    sd = _read_tensors(repo, keys, wm)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    ids = _decoder_inputs(tok, seq_len, text)
    with torch.no_grad():
        h = torch.nn.functional.embedding(ids, sd["model.embed_tokens.weight"])
        pos = torch.arange(ids.shape[1])[None]
        cos, sin = DeepseekV3RotaryEmbedding(hc)(h, pos)
        t = ids.shape[1]
        mask = torch.full((t, t), float("-inf")).triu(1)[None, None]
        for i in range(layer + 1):
            L = _hf_layer(hc, i, sd, f"model.layers.{i}.")
            x = h
            h = L(
                h,
                attention_mask=mask,
                position_embeddings=(cos, sin),
                position_ids=pos,
            )
            h = h[0] if isinstance(h, tuple) else h
            if i < layer:
                del L
    prefix = f"model.layers.{layer}."
    lsd = {
        k[len(prefix) :]: v.numpy()
        for k, v in sd.items()
        if k.startswith(prefix)
    }
    weights = moe.hf_layer_weights(lsd, c)
    n_total = int(
        raw.get(
            "num_hidden_layers", getattr(hc, "num_hidden_layers", c.n_layers)
        )
    )
    n_dense = int(
        raw.get(
            "first_k_dense_replace",
            getattr(hc, "first_k_dense_replace", c.first_k_dense),
        )
    )
    freq = int(raw.get("moe_layer_freq", 1) or 1)
    n_moe = sum(1 for i in range(n_dense, n_total) if i % freq == 0)
    meta = {
        "repo": repo,
        "layer": layer,
        "input": _text_tag(text),
        "seq_len": int(ids.shape[1]),
        "dense": layer < c.first_k_dense,
        "n_layers_total": n_total,
        "n_dense_layers": n_dense,
        "n_moe_layers": n_moe,
    }
    return weights, _np(x), _np(h), meta


# ---------------------------------------------------------------------------
# Inkling 2 Mini (`inkling2_loop`, NVFP4 / MXFP8 single-file checkpoint)
# ---------------------------------------------------------------------------
INKLING_REPOS = {
    "inkling2_mini": "thinkingmachines/Inkling-2-Mini",
}


def _inkling_cfg(name):
    from examples.llms.models import inkling

    return {"inkling2_mini": inkling.INKLING2_MINI}[name]


def _safetensors_dtype(code):
    import torch

    return {
        "F32": (torch.float32, 4),
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "U8": (torch.uint8, 1),
        "I8": (torch.int8, 1),
        "F8_E4M3": (torch.float8_e4m3fn, 1),
    }[code]


def _range_get(url, start, end, token=None):
    """Fetch inclusive byte range `[start, end]` from `url`."""
    import urllib.request

    hdrs = {"Range": f"bytes={start}-{end}"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def _safetensors_header(repo, filename, cache_dir, token=None):
    """Return `(data_base_offset, header_dict)` cached under `cache_dir`."""
    import json
    import os
    import struct

    from huggingface_hub import hf_hub_url

    os.makedirs(cache_dir, exist_ok=True)
    hdr_path = os.path.join(cache_dir, f"{filename}.header.json")
    if os.path.exists(hdr_path):
        d = json.load(open(hdr_path))
        return int(d["base"]), d["meta"]
    url = hf_hub_url(repo, filename)
    hdr_len = struct.unpack("<Q", _range_get(url, 0, 7, token=token))[0]
    meta = json.loads(_range_get(url, 8, 8 + hdr_len - 1, token=token))
    base = 8 + hdr_len
    with open(hdr_path, "w") as f:
        json.dump({"base": base, "meta": meta}, f)
    return base, meta


def _fetch_safetensors_slices(
    repo, filename, keys, embed_rows=None, cache_dir=None, return_files=False
):
    """Stream selected tensors (and optional embed rows) via HTTP Range.

    Avoids downloading the full 19.5 GB single-file checkpoint when loading
    one layer. Fetched layer tensors are cached in `cache_dir` (default
    `~/.cache/prix/hf_slices/<repo>/`) so repeat calls are local. When
    `return_files=True`, returns `(tensors, file_descriptors)`.
    """
    import os

    from huggingface_hub import get_token
    from huggingface_hub import hf_hub_url
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open
    import torch

    local = try_to_load_from_cache(repo, filename)
    if isinstance(local, str) and os.path.exists(local):
        out, files = {}, {}
        with safe_open(local, framework="pt") as f:
            for k in keys:
                t = f.get_tensor(k)
                out[k] = t
                files[k] = {
                    "safetensors": True,
                    "path": local,
                    "key": k,
                    "shape": list(t.shape),
                }
            if embed_rows is not None:
                ek, rows = embed_rows
                out[ek] = f.get_slice(ek)[rows]
        return (out, files) if return_files else out

    if cache_dir is None:
        slug = repo.replace("/", "__")
        cache_dir = os.path.expanduser(f"~/.cache/prix/hf_slices/{slug}")
    token = get_token()
    base, meta = _safetensors_header(repo, filename, cache_dir, token=token)
    url = hf_hub_url(repo, filename)
    out, files = {}, {}

    for k in keys:
        info = meta[k]
        dt, _ = _safetensors_dtype(info["dtype"])
        start, end = info["data_offsets"]
        safe_name = k.replace("/", "_") + ".bin"
        cpath = os.path.join(cache_dir, safe_name)
        if os.path.exists(cpath) and os.path.getsize(cpath) == (end - start):
            raw = open(cpath, "rb").read()
        else:
            raw = _range_get(url, base + start, base + end - 1, token=token)
            tmp = cpath + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, cpath)
        files[k] = {
            "safetensors": False,
            "path": cpath,
            "shape": list(info["shape"]),
            "dtype": info["dtype"],
        }
        out[k] = (
            torch.frombuffer(bytearray(raw), dtype=dt)
            .reshape(info["shape"])
            .clone()
        )

    if embed_rows is not None:
        ek, rows = embed_rows
        info = meta[ek]
        dt, itemsize = _safetensors_dtype(info["dtype"])
        row_bytes = int(info["shape"][1]) * itemsize
        start0 = base + info["data_offsets"][0]
        uniq = sorted({int(r) for r in rows})
        row_map = {}
        for r in uniq:
            r0 = start0 + r * row_bytes
            raw = _range_get(url, r0, r0 + row_bytes - 1, token=token)
            row_map[r] = (
                torch.frombuffer(bytearray(raw), dtype=dt)
                .reshape(info["shape"][1])
                .clone()
            )
        out[ek] = torch.stack([row_map[int(r)] for r in rows], dim=0)

    return (out, files) if return_files else out


def load_inkling_layer(name, layer, seq_len=16, text=None, lazy_experts=False):
    """Load one layer of `thinkingmachines/Inkling-2-Mini` via range slicing.

    Streams only the needed embedding rows and layers `0..layer` from the
    single-file checkpoint (`~628 MB` per layer instead of `19.5 GB`), runs
    layers `0..layer` in `transformers.models.inkling2_loop` (fp32) to
    compute exact reference `(x, block_states, y_ref)`, and returns
    `(weights, x, y_ref, meta)` with `meta["block_states"]` (numpy array or
    `None`). When `lazy_experts=True`, the 4 GB expert matrices are omitted
    from `weights` and `meta["expert_files"]` points to the cached raw
    NVFP4/MXFP8 slice files for `inkling.DiskExpertLoader`.
    """
    import gc
    import json

    from huggingface_hub import hf_hub_download
    import torch
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopFullDecoderLayer,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopRMSNorm,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopSlidingDecoderLayer,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        get_relative_distance,
    )

    from examples.llms.models import inkling

    repo = INKLING_REPOS[name]
    c = _inkling_cfg(name)
    if not (0 <= layer < c.loop_start):
        raise ValueError(
            f"load_inkling_layer currently supports prelude layers "
            f"0..{c.loop_start - 1} (got {layer})"
        )

    hc = inkling.hf_config(c)
    hc._attn_implementation = "eager"
    hc._experts_implementation = "eager"

    wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))[
        "weight_map"
    ]
    shard = wm["model.llm.embed.weight"]
    tok = AutoTokenizer.from_pretrained(repo)
    ids = _decoder_inputs(tok, seq_len, text)
    row_list = ids[0].tolist()

    # Fetch embed rows + embed_norm (tiny: ~150 KB).
    emb_sd = _fetch_safetensors_slices(
        repo,
        shard,
        ["model.llm.embed_norm.weight"],
        embed_rows=("model.llm.embed.weight", row_list),
    )
    with torch.no_grad():
        emb_norm = Inkling2LoopRMSNorm(c.dim, eps=c.norm_eps).eval()
        emb_norm.weight.copy_(emb_sd["model.llm.embed_norm.weight"].float())
        h = emb_norm(emb_sd["model.llm.embed.weight"].float().unsqueeze(0))
        del emb_sd, emb_norm

        t = ids.shape[1]
        pos = torch.arange(t)[None]
        rel_dist = get_relative_distance(h, None, is_sliding=False)
        dist_mat = pos[0][:, None] - pos[0][None, :]
        full_mask = torch.where(dist_mat >= 0, 0.0, float("-inf"))[None, None]
        swa_mask = torch.where(
            (dist_mat >= 0) & (dist_mat < c.sliding_window),
            0.0,
            float("-inf"),
        )[None, None]

        block_states = h.new_zeros(1, t, 0, c.dim)
        target_hf_sd = None
        expert_files = None
        for i in range(layer + 1):
            lkeys = [k for k in wm if k.startswith(f"model.llm.layers.{i}.")]
            lkeys.append(f"model.llm.attn_res.mlp_queries.{i}")
            if i > 0:
                lkeys.append(f"model.llm.attn_res.attn_queries.{i - 1}")
            raw_sd, raw_files = _fetch_safetensors_slices(
                repo, shard, lkeys, return_files=True
            )
            hf_sd = inkling.checkpoint_layer_to_hf(raw_sd, c, i)
            del raw_sd

            is_sliding = c.resolved_layer_types()[i] == "hybrid_sliding"
            cls = (
                Inkling2LoopSlidingDecoderLayer
                if is_sliding
                else Inkling2LoopFullDecoderLayer
            )
            mod = cls(hc, i).eval()
            missing, unexpected = mod.load_state_dict(hf_sd, strict=True)
            if missing or unexpected:
                raise ValueError(
                    f"layer {i}: missing={missing}, unexpected={unexpected}"
                )
            x = h
            bs_in = block_states
            h = mod(
                h,
                block_states,
                attention_mask=swa_mask if is_sliding else full_mask,
                relative_distance=rel_dist,
                position_ids=pos,
            )
            if mod.is_block_boundary:
                block_states = torch.cat(
                    [block_states, x.unsqueeze(-2)], dim=-2
                )
            if i == layer:
                ep = f"model.llm.layers.{i}.mlp.experts."
                expert_files = {
                    k[len(ep) :]: v
                    for k, v in raw_files.items()
                    if k.startswith(ep)
                }
                if lazy_experts:
                    target_hf_sd = {
                        k: v.numpy()
                        for k, v in hf_sd.items()
                        if not k.startswith("mlp.experts.")
                    }
                else:
                    target_hf_sd = {k: v.numpy() for k, v in hf_sd.items()}
            del mod, hf_sd
            gc.collect()

    weights = inkling.hf_layer_weights(target_hf_sd, c, layer)
    del target_hf_sd
    gc.collect()
    meta = {
        "repo": repo,
        "layer": layer,
        "input": _text_tag(text),
        "seq_len": int(ids.shape[1]),
        "is_sliding": c.resolved_layer_types()[layer] == "hybrid_sliding",
        "block_states": _np(bs_in) if bs_in.shape[-2] > 0 else None,
        "expert_files": expert_files if lazy_experts else None,
        "n_layers_physical": c.n_layers,
        "n_layers_logical": c.total_n_layers,
        "n_layers_total": c.total_n_layers,
        "n_moe_layers": c.total_n_layers,
    }
    return weights, _np(x), _np(h), meta

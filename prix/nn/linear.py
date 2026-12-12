#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Linear, MatMul, Embedding, and coalesced linear projections for PriX."""

import math

import jax
import jax.numpy as jnp

import prix
from prix.autograd import is_grad_enabled
from prix.dealer import cat_wview
from prix.nn.base import Module
from prix.nn.base import _next_init_key


def _is_private(x):
    return isinstance(x, prix.Array)


class Linear(Module):
    """Applies a linear transformation: y = x @ weight.T + bias."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(max(1, in_features))
        w = jax.random.uniform(
            _next_init_key(),
            (out_features, in_features),
            dtype=jnp.float32,
            minval=-bound,
            maxval=bound,
        )
        self.register_parameter("weight", w)
        if bias:
            b = jax.random.uniform(
                _next_init_key(),
                (out_features,),
                dtype=jnp.float32,
                minval=-bound,
                maxval=bound,
            )
            self.register_parameter("bias", b)

    def forward(self, x):
        """Applies the linear transformation to `x`."""
        from prix.array import Array
        from prix.config import cfg

        if cfg.mpc.get("he_linear", False):
            if isinstance(x, Array):
                from prix.he.linear import evaluate_he_linear_layer

                # The model's actual (current) weights; only the server (rank
                # 1, src of .make_private(src=1)) reads their plaintext
                # encoding inside the HE protocol.
                b = (
                    self.bias
                    if ("bias" in self._parameters and self.bias is not None)
                    else None
                )
                return evaluate_he_linear_layer(x, self.weight, b)
        bias = (
            self.bias
            if ("bias" in self._parameters and self.bias is not None)
            else None
        )
        if (
            isinstance(x, list)
            and x
            and isinstance(x[0], Array)
            and isinstance(self.weight, Array)
        ):
            from prix.distributed.pipeline import PipelinedLinearExecutor

            return PipelinedLinearExecutor.execute(x, self.weight, bias)
        if isinstance(x, Array) and isinstance(self.weight, Array):
            from prix.distributed.pipeline import execute_with_pipeline
            from prix.distributed.pipeline import get_active_pipeline
            from prix.distributed.pipeline import in_staggered_lane

            if not in_staggered_lane():
                pipe = get_active_pipeline()
                if (
                    pipe is not None
                    and pipe.num_microbatches > 1
                    and x.ndim > 0
                ):
                    d = pipe.active_dim % x.ndim
                    if x.shape[d] >= pipe.num_microbatches:
                        return execute_with_pipeline(pipe, x, self.weight, bias)
        w_t = (
            self.weight.t()
            if hasattr(self.weight, "t")
            else jnp.swapaxes(self.weight, -1, -2)
        )
        if isinstance(w_t, Array):
            from prix.distributed.pipeline import in_staggered_lane

            if in_staggered_lane():
                w_t._shared_weight_id = id(self.weight)
        output = x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)
        if bias is not None:
            output = (
                output.add(bias) if hasattr(output, "add") else (output + bias)
            )
        return output


class MatMul(Module):
    """Matrix multiplication module."""

    def __init__(self, weight=None):
        super().__init__()
        if weight is not None:
            self.register_parameter("weight", weight)

    def forward(self, x):
        """Computes matrix multiplication of `x` and `weight` (or pair `x`)."""
        if "weight" in self._parameters:
            return x.matmul(self.weight)
        assert isinstance(x, (list, tuple)) and len(x) == 2
        return x[0].matmul(x[1])


class Embedding(Module):
    """Embedding table supporting 2-party FSS DPF, F_2, and arithmetic lookups.

    Supports both public (`emb = nn.Embedding(V, D)`, 1 online round in
    `"fss"` / `"arithmetic"`, 2–3 in `"f2"`) and secret-shared
    (`emb.make_private()`, 2 online rounds with static-weight linear
    correlations or 3–4 in `"f2"`) embedding tables.
    """

    _MAX_CACHED_PUBLIC_ELEMS = 1 << 26  # cache int64 table up to 512 MiB

    def __init__(self, vocab_size, embed_dim, method=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.method = method
        object.__setattr__(self, "_enc_cache", None)
        object.__setattr__(self, "_enc_k_cache", None)
        w = (
            jax.random.normal(
                _next_init_key(), (vocab_size, embed_dim), dtype=jnp.float32
            )
            * 0.02
        )
        self.register_parameter("weight", w)

    def _encoded_public_weight(self, x_device):
        w = self.weight
        if (
            not isinstance(w, jax.Array)
            or isinstance(w, jax.core.Tracer)
            or w.size > self._MAX_CACHED_PUBLIC_ELEMS
        ):
            return None
        prec = int(prix.cfg.encoder.precision_bits)
        rep_dev = prix.encoder.replicated_device(x_device)
        cache = self.__dict__.get("_enc_cache")
        if (
            cache is not None
            and cache[0] is w
            and cache[1] == prec
            and cache[2] == rep_dev
        ):
            return cache[3]
        enc = prix.encoder.encode(w, precision=prec, device=rep_dev)
        object.__setattr__(self, "_enc_cache", (w, prec, rep_dev, enc))
        return enc

    def _encoded_public_kbits(self, x_device, enc_w):
        if enc_w is None:
            return None
        from prix.step.embedding import embed_k_bits
        from prix.step.embedding import encode_embed_kbits

        prec = int(prix.cfg.encoder.precision_bits)
        k_bits = embed_k_bits(prec)
        rep_dev = prix.encoder.replicated_device(x_device)
        w = self.weight
        cache = self.__dict__.get("_enc_k_cache")
        if (
            cache is not None
            and cache[0] is w
            and cache[1] == prec
            and cache[2] == k_bits
            and cache[3] == rep_dev
        ):
            return cache[4]
        k_enc = encode_embed_kbits(enc_w, k_bits)
        object.__setattr__(
            self, "_enc_k_cache", (w, prec, k_bits, rep_dev, k_enc)
        )
        return k_enc

    def forward(self, x):
        """Looks up embeddings for indices `x`."""
        if isinstance(x, prix.Array):
            from prix.diagnostics.cost_model import is_symbolic_mode
            from prix.protocols import _resolve_embed_method

            if isinstance(self.weight, prix.Array) or is_symbolic_mode():
                return x.evaluate_embed(self.weight, method=self.method)
            enc_w = self._encoded_public_weight(x.device)
            enc_k = (
                self._encoded_public_kbits(x.device, enc_w)
                if _resolve_embed_method(self.method) == "f2"
                else None
            )
            return x.evaluate_embed(
                self.weight,
                method=self.method,
                _encoded_table=enc_w,
                _encoded_kbits=enc_k,
            )
        return self.weight[jnp.asarray(x, dtype=jnp.int64)]


def coalesced_linear(x, layers):
    """Evaluates parallel `nn.Linear` layers sharing the same input `x`.

    Fuses weights of `[L_1, ..., L_m]` (each taking `(..., in_features)`) along
    `out_features`. In MPC, this opens `x - a` once instead of `m` times.

    Preserves static masked-weight (`_wview`) metadata so that the online and
    offline dealers reuse the registered per-layer weight masks without opening
    the concatenated weights or falling back to general Beaver triples.
    """
    layers = list(layers)
    if len(layers) == 0:
        return ()
    if len(layers) == 1:
        return (layers[0](x),)
    import prix.diagnostics.ringprobe as ringprobe
    from prix.distributed.pipeline import get_active_pipeline

    pipe = get_active_pipeline()
    if (
        isinstance(x, list)
        or any(not isinstance(layer, Linear) for layer in layers)
        or prix.cfg.mpc.get("he_linear", False)
        or ringprobe.enabled()
    ):
        return tuple(layer(x) for layer in layers)

    sizes = [int(layer.out_features) for layer in layers]
    weights = [layer.weight for layer in layers]
    biases = [
        layer.bias
        if ("bias" in layer._parameters and layer.bias is not None)
        else None
        for layer in layers
    ]
    if is_grad_enabled() and (
        getattr(x, "requires_grad", False)
        or any(getattr(w, "requires_grad", False) for w in weights)
        or any(
            b is not None and getattr(b, "requires_grad", False) for b in biases
        )
    ):
        return tuple(layer(x) for layer in layers)
    if isinstance(
        getattr(x, "device", None), jax.sharding.NamedSharding
    ) or any(
        isinstance(getattr(w, "device", None), jax.sharding.NamedSharding)
        for w in weights
    ):
        return tuple(layer(x) for layer in layers)

    if any(_is_private(w) for w in weights):
        if not all(_is_private(w) for w in weights):
            return tuple(layer(x) for layer in layers)
        w_cat = prix.cat(weights, dim=0)
        srcs = {getattr(w, "_w_src", 0) for w in weights}
        if (
            all(getattr(w, "_is_parameter", False) for w in weights)
            and len(srcs) == 1
        ):
            w_cat._is_parameter = True
            w_cat._w_src = srcs.pop()
            wviews = [getattr(w, "_wview", None) for w in weights]
            if all(wv is not None for wv in wviews):
                w_cat._wview = cat_wview(wviews, axis=0)
            if all(
                getattr(w, "_plain_encoded", None) is not None for w in weights
            ):
                from prix.diagnostics.cost_model import _MetaShare

                if isinstance(weights[0]._plain_encoded, _MetaShare):
                    w_cat._plain_encoded = _MetaShare(w_cat.shape, jnp.int64)
                else:
                    w_cat._plain_encoded = jnp.concatenate(
                        [w._plain_encoded for w in weights], axis=0
                    )
        from prix.distributed.pipeline import in_staggered_lane

        if (
            pipe is not None
            and pipe.num_microbatches > 1
            and not in_staggered_lane()
            and _is_private(x)
            and x.ndim > 0
            and x.shape[pipe.active_dim % x.ndim] >= pipe.num_microbatches
        ):
            from prix.distributed.pipeline import execute_with_pipeline

            y_all = execute_with_pipeline(pipe, x, w_cat, None)
        else:
            w_t = w_cat.t()
            if in_staggered_lane():
                w_t._shared_weight_id = tuple(id(w) for w in weights)
            y_all = (
                x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)
            )
    else:
        w_cat = jnp.concatenate([jnp.asarray(w) for w in weights], axis=0)
        w_t = jnp.swapaxes(w_cat, -1, -2)
        y_all = x.matmul(w_t) if hasattr(x, "matmul") else jnp.matmul(x, w_t)

    outs = []
    offset = 0
    for layer, sz in zip(layers, sizes, strict=True):
        part = y_all[..., offset : offset + sz]
        if "bias" in layer._parameters and layer.bias is not None:
            part = part + layer.bias
        outs.append(part)
        offset += sz
    return tuple(outs)

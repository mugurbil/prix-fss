#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unified 1-file plugin registry for custom correlated-randomness primitives.

Register a correlation generator once with `@prix.dealer.register_correlation`
and it automatically works across all four dealer modes (`online`, `offline`,
`files`, `simulated`), bundle tracing/replay, and preprocessing size accounting.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.dealer.base import BUILTIN_RANDOMNESS_METHODS
from prix.dealer.base import RANDOMNESS_METHODS
from prix.dealer.base import ReplayDealer
from prix.dealer.base import _acct_preproc
from prix.dealer.base import _make_forbidden
from prix.dealer.base import _seed
from prix.dealer.base import _seed_shape
from prix.encoder import DATATYPE
from prix.encoder import adapt_sharding
from prix.encoder import resolve_device
from prix.encoder import to_jax
from prix.random import generate_kbit_random_tensor
from prix.random import generate_random_ring_element

_WIRE_ARRAY_TAG = b"PRIX_CUSTOM_ARR\x01"
_CORRELATION_REGISTRY = {}
_CORRELATION_MODULES = set()


@dataclasses.dataclass(frozen=True)
class CorrelationSpec:
    """Metadata for a user-registered correlated-randomness primitive."""

    name: str
    fn: object
    key_bits: object = None
    two_party_only: bool = False
    module: str | None = None


class DealerRNG:
    """Uniform RNG and secret-sharing helper passed to registered correlations.

    Wraps the dealer's cryptographic PRG (`OnlineDealerServer._local_gen` in
    online mode, fresh OS-entropy dealer seeds in offline bundle generation, or
    the shared global generator in opted-in simulated mode).
    """

    def __init__(self, generator, world_size):
        self._gen = generator
        self.world_size = int(world_size)

    def ring(self, shape):
        """Sample a uniform `int64` tensor over `Z_{2^64}`."""
        return generate_random_ring_element(tuple(shape), generator=self._gen)

    def bits(self, shape, bitlength=1):
        """Sample a uniform `bitlength`-bit `int64` tensor."""
        return generate_kbit_random_tensor(
            tuple(shape), bitlength=int(bitlength), generator=self._gen
        )

    def seed(self, n):
        """Sample `n` 128-bit FSS root seeds."""
        raw = generate_random_ring_element(
            _seed_shape(int(n)), generator=self._gen
        )
        return _seed(raw)

    def share_additive(self, value):
        """Split `value` into `world_size` additive int64 shares."""
        val = jnp.asarray(value, dtype=DATATYPE)
        if self.world_size == 1:
            return [val]
        others = [self.ring(val.shape) for _ in range(self.world_size - 1)]
        s0 = val - functools.reduce(lambda a, b: a + b, others)
        return [s0, *others]

    def share_binary(self, value, bitlength=64):
        """Split `value` into `world_size` XOR shares of width `bitlength`."""
        val = jnp.asarray(value, dtype=DATATYPE)
        if self.world_size == 1:
            return [val]
        others = [
            self.bits(val.shape, bitlength=bitlength)
            for _ in range(self.world_size - 1)
        ]
        s0 = val ^ functools.reduce(lambda a, b: a ^ b, others)
        return [s0, *others]

    def share_bundle(self, *items):
        """Split a sequence of `(tensor, kind[, extra])` specs per party.

        Each item is:
          - `(tensor, "arithmetic")` or `(tensor, "arithmetic", precision)`
          - `(tensor, "binary")` or `(tensor, "binary", bitlength)`
          - `(tensor, "public")` (replicated unchanged to every party)

        Returns a list of length `world_size` where entry `r` is the tuple of
        `prix.Array` / `jnp.ndarray` objects for party `r`.
        """
        from prix.array import SENTINEL
        from prix.array import Array
        from prix.array import Ptype

        per_party = [[] for _ in range(self.world_size)]
        for item in items:
            tensor, kind = item[0], item[1]
            extra = item[2] if len(item) > 2 else None
            if kind == "arithmetic":
                prec = 0 if extra is None else int(extra)
                shares = self.share_additive(tensor)
                for r in range(self.world_size):
                    arr = Array(
                        src=SENTINEL, precision=prec, ptype=Ptype.arithmetic
                    )
                    arr.share = shares[r]
                    per_party[r].append(arr)
            elif kind == "binary":
                bl = 64 if extra is None else int(extra)
                shares = self.share_binary(tensor, bitlength=bl)
                for r in range(self.world_size):
                    arr = Array(src=SENTINEL, precision=0, ptype=Ptype.binary)
                    arr.share = shares[r]
                    per_party[r].append(arr)
            elif kind == "public":
                arr = jnp.asarray(tensor)
                for r in range(self.world_size):
                    per_party[r].append(arr)
            else:
                raise ValueError(
                    f"Unknown share_bundle kind {kind!r}; expected "
                    "'arithmetic', 'binary', or 'public'"
                )
        return [tuple(p) for p in per_party]


def _wire_encode(obj):
    """Convert `prix.Array` objects inside `obj` into pickle-free tuples."""
    from prix.array import Array

    if isinstance(obj, Array):
        return (
            _WIRE_ARRAY_TAG,
            obj.ptype.value,
            int(obj.precision),
            np.asarray(obj.share),
        )
    if isinstance(obj, tuple):
        return tuple(_wire_encode(x) for x in obj)
    if isinstance(obj, list):
        return [_wire_encode(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _wire_encode(v) for k, v in obj.items()}
    if hasattr(obj, "__jax_array__") or isinstance(obj, jnp.ndarray):
        return np.asarray(obj)
    return obj


def _wire_decode(obj, device=None):
    """Reconstruct `prix.Array` objects from `_wire_encode` output."""
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    if (
        isinstance(obj, tuple)
        and len(obj) == 4
        and isinstance(obj[0], bytes)
        and obj[0] == _WIRE_ARRAY_TAG
    ):
        _, ptype_val, prec, raw = obj
        arr = Array(
            src=SENTINEL,
            precision=int(prec),
            device=device,
            ptype=Ptype(ptype_val),
        )
        arr.share = to_jax(raw, device=device, dtype=DATATYPE)
        return arr
    if isinstance(obj, tuple):
        return tuple(_wire_decode(x, device=device) for x in obj)
    if isinstance(obj, list):
        return [_wire_decode(x, device=device) for x in obj]
    if isinstance(obj, dict):
        return {k: _wire_decode(v, device=device) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        dev = resolve_device(device)
        if dev is not None:
            return jax.device_put(obj, adapt_sharding(dev, obj.shape))
        return jnp.asarray(obj)
    return obj


def _place_payload(obj, device=None):
    """Move JAX arrays and `prix.Array` shares inside `obj` onto `device`."""
    if device is None:
        return obj
    from prix.array import Array

    if isinstance(obj, Array):
        obj.share = to_jax(obj.share, device=device, dtype=DATATYPE)
        obj.device = device
        return obj
    if isinstance(obj, tuple):
        return tuple(_place_payload(x, device=device) for x in obj)
    if isinstance(obj, list):
        return [_place_payload(x, device=device) for x in obj]
    if isinstance(obj, dict):
        return {k: _place_payload(v, device=device) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return to_jax(obj, device=device, dtype=obj.dtype)
    return obj


def _payload_bits(obj):
    """Estimate preprocessing size in bits from one party's payload."""
    from prix.array import Array

    if isinstance(obj, Array):
        return int(np.asarray(obj.share).nbytes) * 8
    if isinstance(obj, (np.ndarray, jnp.ndarray)):
        return int(obj.size) * int(np.dtype(obj.dtype).itemsize) * 8
    if isinstance(obj, (tuple, list)):
        return sum(_payload_bits(x) for x in obj)
    if isinstance(obj, dict):
        return sum(_payload_bits(v) for v in obj.values())
    return 0


def _account_correlation(spec, world_size, out, args, kwargs):
    if spec.key_bits is not None:
        res = spec.key_bits(world_size, *args, **kwargs)
        if isinstance(res, tuple):
            _acct_preproc(res[0], res[1])
        else:
            _acct_preproc(res, res)
    else:
        bits = _payload_bits(out)
        _acct_preproc(bits, bits)


def _make_sim_method(spec):
    def _method(self, *args, device=None, **kwargs):
        import prix

        ws = comm.get().get_world_size()
        if spec.two_party_only and ws != 2:
            raise ValueError(
                f"Correlation {spec.name!r} is 2-party only (world_size={ws})"
            )
        if device is None:
            device = self.device
        rng = DealerRNG(prix.generators["global"], ws)
        all_parties = spec.fn(ws, rng, *args, **kwargs)
        if len(all_parties) != ws:
            raise ValueError(
                f"Correlation {spec.name!r} returned {len(all_parties)} party "
                f"payloads, expected world_size={ws}"
            )
        out = _place_payload(all_parties[self.rank], device=device)
        _account_correlation(spec, ws, out, args, kwargs)
        return out

    _method.__name__ = spec.name
    _method.__doc__ = f"SimulatedDealer handler for registered `{spec.name}`."
    return _method


def _make_online_method(spec):
    def _method(self, *args, device=None, **kwargs):
        from prix.dealer.online_client import OnlineDealerClient

        ws = comm.get().get_world_size()
        if spec.two_party_only and ws != 2:
            raise ValueError(
                f"Correlation {spec.name!r} is 2-party only (world_size={ws})"
            )
        if device is None:
            device = self.device
        rank = comm.get().get_rank()
        if rank == 0:
            raw = OnlineDealerClient.get().request(
                "custom", None, spec.name, args, kwargs
            )
        else:
            dealer_rank = comm.get().get_dealer_rank()
            old_v = comm.get().is_verbose()
            comm.get().set_verbosity(False)
            try:
                raw = comm.get().recv(src=dealer_rank)
            finally:
                comm.get().set_verbosity(old_v)
        out = _wire_decode(raw, device=device)
        _account_correlation(spec, ws, out, args, kwargs)
        return out

    _method.__name__ = spec.name
    _method.__doc__ = f"OnlineDealer handler for registered `{spec.name}`."
    return _method


def execute_server_custom(server, name, args, kwargs):
    """Run a registered correlation on `OnlineDealerServer` and ship shares."""
    spec = _CORRELATION_REGISTRY.get(name)
    if spec is None:
        raise ValueError(
            f"Unknown custom dealer correlation {name!r}; register it via "
            "@prix.dealer.register_correlation in both party and dealer "
            "processes"
        )
    ws = comm.get().get_world_size()
    if spec.two_party_only and ws != 2:
        raise ValueError(
            f"Correlation {name!r} is 2-party only (world_size={ws})"
        )
    rng = DealerRNG(server._local_gen, ws)
    all_parties = spec.fn(ws, rng, *args, **kwargs)
    if len(all_parties) != ws:
        raise ValueError(
            f"Correlation {name!r} returned {len(all_parties)} party "
            f"payloads, expected world_size={ws}"
        )
    encoded = [_wire_encode(p) for p in all_parties]
    for r in range(1, ws):
        comm.get().send(encoded[r], r)
    return encoded[0]


def register_correlation(
    name,
    fn=None,
    *,
    key_bits=None,
    two_party_only=False,
    overwrite=False,
):
    """Register a custom correlated-randomness primitive across dealer modes.

    Example:
        @prix.dealer.register_correlation("generate_cube_triple")
        def _cube_triple(world_size, rng, shape):
            a = rng.ring(shape)
            return rng.share_bundle(
                (a, "arithmetic"),
                (a * a, "arithmetic"),
                (a * a * a, "arithmetic"),
            )

    Once registered, `prix.get_dealer().generate_cube_triple(shape)` works
    automatically in `online`, `offline`, `files` (`trace`/`generate`/`replay`),
    and opted-in `simulated` dealer modes.
    """
    from prix.dealer.online_client import OnlineDealer
    from prix.dealer.simulated import SimulatedDealer

    key = str(name).strip()
    if not key or not key.isidentifier():
        raise ValueError(
            f"Correlation name must be a valid identifier: {name!r}"
        )

    def _register(gen_fn):
        if not callable(gen_fn):
            raise TypeError(
                "Correlation generator must be callable, "
                f"got {type(gen_fn).__name__}"
            )
        if key in BUILTIN_RANDOMNESS_METHODS:
            raise ValueError(
                f"Cannot overwrite built-in dealer correlation {key!r}"
            )
        if not overwrite and (
            key in _CORRELATION_REGISTRY or key in RANDOMNESS_METHODS
        ):
            raise ValueError(
                f"Correlation {key!r} is already registered; pass "
                "overwrite=True to replace it"
            )
        mod = getattr(gen_fn, "__module__", None)
        spec = CorrelationSpec(
            name=key,
            fn=gen_fn,
            key_bits=key_bits,
            two_party_only=bool(two_party_only),
            module=mod,
        )
        _CORRELATION_REGISTRY[key] = spec
        RANDOMNESS_METHODS.add(key)
        setattr(SimulatedDealer, key, _make_sim_method(spec))
        setattr(OnlineDealer, key, _make_online_method(spec))
        setattr(ReplayDealer, key, _make_forbidden(key))
        if mod and mod != "__main__" and not mod.startswith("prix."):
            _CORRELATION_MODULES.add(mod)
        return gen_fn

    if fn is not None:
        return _register(fn)
    return _register


def unregister_correlation(name):
    """Remove a previously registered custom correlation."""
    from prix.dealer.online_client import OnlineDealer
    from prix.dealer.simulated import SimulatedDealer

    key = str(name).strip()
    if key not in _CORRELATION_REGISTRY:
        return False
    del _CORRELATION_REGISTRY[key]
    RANDOMNESS_METHODS.discard(key)
    for cls in (SimulatedDealer, OnlineDealer, ReplayDealer):
        if hasattr(cls, key):
            delattr(cls, key)
    return True


def list_correlations():
    """Return sorted names of registered custom dealer correlations."""
    return sorted(_CORRELATION_REGISTRY)


def get_correlation(name):
    """Return `CorrelationSpec` for `name`, or `None`."""
    return _CORRELATION_REGISTRY.get(name)


def registered_correlation_modules():
    """Return sorted non-`__main__` modules holding custom correlations."""
    return sorted(_CORRELATION_MODULES)

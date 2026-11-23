#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Saving and loading without pickle.

    prix.save(weights, "w.npz", src=0)         # party 0 saves plaintext
    w = prix.load("w.npz", src=0)              # party 0 loads; all get shares
    prix.save_shares(model_state, "ckpt.npz")  # each party saves ITS shares
    state = prix.load_shares("ckpt.npz")       # ... and loads them back

Files are NumPy `.npz` archives plus a JSON description of the nesting (dicts
with string keys, lists, tuples, arrays, numbers, strings, None); nothing is
unpickled on load (`allow_pickle=False`).
"""

import json
import os
import tempfile

import numpy as np

__all__ = ["save", "load", "save_shares", "load_shares"]

_MAX_UNFLATTEN_DEPTH = 64
_MAX_NPZ_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB zip-bomb cap


def _flatten(obj, leaves, encode_leaf):
    if isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise TypeError("prix.save supports dicts with string keys only")
        return {
            "t": "dict",
            "v": {k: _flatten(v, leaves, encode_leaf) for k, v in obj.items()},
        }
    if isinstance(obj, (list, tuple)):
        return {
            "t": type(obj).__name__,
            "v": [_flatten(v, leaves, encode_leaf) for v in obj],
        }
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return {"t": "py", "v": obj}
    leaf = encode_leaf(obj)
    arr = np.asarray(leaf.pop("data"))
    if arr.dtype.kind not in "biufc":
        raise TypeError(
            f"prix.save supports numeric/boolean arrays only, got dtype "
            f"{arr.dtype}"
        )
    leaves.append(arr)
    leaf.update(t="leaf", i=len(leaves) - 1)
    return leaf


def _unflatten(desc, decode_leaf, _depth=0):
    if _depth > _MAX_UNFLATTEN_DEPTH:
        raise ValueError("Serialized structure exceeds maximum nesting depth")
    t = desc["t"]
    if t == "dict":
        return {
            k: _unflatten(v, decode_leaf, _depth + 1)
            for k, v in desc["v"].items()
        }
    if t in ("list", "tuple"):
        items = [_unflatten(v, decode_leaf, _depth + 1) for v in desc["v"]]
        return items if t == "list" else tuple(items)
    if t == "py":
        return desc["v"]
    return decode_leaf(desc)


def _write(f, desc, leaves, mode=None):
    arrays = {f"leaf_{i}": np.asarray(a) for i, a in enumerate(leaves)}
    arrays["__prix_meta__"] = np.frombuffer(
        json.dumps(desc).encode("utf-8"), dtype=np.uint8
    )
    if isinstance(f, (str, os.PathLike)):
        path = os.fspath(f)
        parent = os.path.dirname(os.path.abspath(path)) or "."
        fd, tmp = tempfile.mkstemp(
            prefix=".prix_io-", suffix=".tmp", dir=parent
        )
        fd_owned = True
        try:
            if mode is not None:
                os.fchmod(fd, mode)
            fd_owned = False
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp, path)
        except Exception:
            if fd_owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    else:
        np.savez(f, **arrays)


def _read(f):
    with np.load(f, allow_pickle=False) as z:
        zf = getattr(z, "zip", None)
        if zf is not None:
            total = sum(info.file_size for info in zf.infolist())
            if total > _MAX_NPZ_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"Archive uncompressed size ({total} B) exceeds safety cap"
                )
        desc = json.loads(bytes(z["__prix_meta__"]).decode("utf-8"))
        leaves = {k: z[k] for k in z.files if k.startswith("leaf_")}
    return desc, leaves


def _plain_obj(obj):
    import prix

    if isinstance(obj, prix.nn.Module):
        if obj.private:
            raise TypeError(
                "prix.save expects plaintext; call make_public() or use "
                "prix.save_shares"
            )
        return {k: v for k, v in obj.state_dict().items()}
    return obj


def save(obj, f, src=0):
    """Party `src` saves plaintext `obj` (arrays, dicts, lists, or state)."""
    import prix
    from prix import communicator as comm

    if comm.get().get_rank() != src:
        return

    def enc(leaf):
        if isinstance(leaf, prix.Array):
            raise TypeError(
                "prix.save expects plaintext; use prix.save_shares for "
                "secret-shared Arrays"
            )
        a = np.asarray(leaf)
        return {"data": a, "shape": list(a.shape), "dtype": str(a.dtype)}

    leaves = []
    desc = _flatten(_plain_obj(obj), leaves, enc)
    _write(f, desc, leaves)


def load(f=None, src=0, private=True, preloaded=None, device=None):
    """Collectively load `f` (or `preloaded`) from party `src`.

    With `private=True` every party returns the same nesting with
    secret-shared `prix.Array` leaves; otherwise `src` returns the plaintext
    and the other parties return None.
    """
    import prix
    from prix import communicator as comm

    c = comm.get()
    rank = c.get_rank()
    if rank == src:
        if preloaded is not None:
            leaves = []
            desc = _flatten(
                _plain_obj(preloaded),
                leaves,
                lambda a: {
                    "data": np.asarray(a),
                    "shape": list(np.shape(a)),
                    "dtype": str(np.asarray(a).dtype),
                },
            )
            data = {f"leaf_{i}": a for i, a in enumerate(leaves)}
        else:
            desc, data = _read(f)
    else:
        desc, data = None, None
    if not private:
        if rank != src:
            return None
        return _unflatten(desc, lambda d: data[f"leaf_{d['i']}"])
    desc = c.broadcast_obj(desc, src)

    def dec(d):
        arr = data[f"leaf_{d['i']}"] if rank == src else None
        return prix.array(
            arr.astype(np.float64) if arr is not None else None,
            src=src,
            size=tuple(d["shape"]),
            device=device,
        )

    return _unflatten(desc, dec)


def _party_path(f, rank):
    f = os.fspath(f)
    if "{rank}" in f:
        return f.replace("{rank}", str(rank))
    root, ext = os.path.splitext(f)
    return f"{root}.party{rank}{ext or '.npz'}"


def save_shares(obj, f):
    """Save this party's shares of `obj` (Arrays in dicts/lists) to a file."""
    import prix
    from prix import communicator as comm

    rank = comm.get().get_rank()

    def enc(leaf):
        if isinstance(leaf, prix.Array):
            return {
                "data": np.asarray(leaf.share),
                "kind": "share",
                "precision": int(leaf.precision),
                "ptype": str(leaf.ptype.value),
            }
        a = np.asarray(leaf)
        return {"data": a, "kind": "plain"}

    leaves = []
    if isinstance(obj, prix.nn.Module):
        obj = dict(obj.state_dict())
    desc = _flatten(obj, leaves, enc)
    desc = {
        "rank": rank,
        "world_size": comm.get().get_world_size(),
        "tree": desc,
    }
    _write(_party_path(f, rank), desc, leaves, mode=0o600)


def load_shares(f, device=None):
    """Load this party's shares saved by `save_shares`."""
    import prix
    from prix import communicator as comm
    from prix.array import Ptype

    c = comm.get()
    meta, data = _read(_party_path(f, c.get_rank()))
    if meta["rank"] != c.get_rank() or meta["world_size"] != c.get_world_size():
        raise ValueError(
            f"share file is for rank {meta['rank']} of {meta['world_size']} "
            "parties"
        )

    def dec(d):
        a = data[f"leaf_{d['i']}"]
        if d["kind"] == "share":
            return prix.Array.from_shares(
                a,
                precision=d["precision"],
                device=device,
                ptype=Ptype(d["ptype"]),
            )
        return a

    return _unflatten(meta["tree"], dec)

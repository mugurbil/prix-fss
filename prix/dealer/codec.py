#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pickle-free `.prixpre` serialization and deserialization for bundles."""

import base64
import io
import json

import numpy as np

from prix.dealer.bundle_replay import FORMAT_VERSION
from prix.dealer.bundle_replay import Bundle
from prix.dealer.staging import _SPILL_MIN_BYTES
from prix.dealer.staging import _bundle_ram_limit_bytes
from prix.dealer.staging import _host_stage_only
from prix.dealer.staging import _nbytes
from prix.dealer.staging import _StagedArray


def _is_bit_array(arr):
    """Return True if `arr` is an int64/uint64 0/1 array worth bit-packing."""
    if arr.dtype not in (np.int64, np.uint64) or arr.size < 8:
        return False
    return bool(np.all((arr == 0) | (arr == 1)))


def _enc(v, arrays, compress=False):
    """Build a JSON-friendly skeleton of a signature or payload."""
    from prix.array import Array

    if isinstance(v, Array):
        share = v.share.data if isinstance(v.share, _StagedArray) else v.share
        arr = np.asarray(share)
        if compress and _is_bit_array(arr):
            arrays.append(np.packbits(arr.astype(np.uint8).reshape(-1)))
            return {
                "A": len(arrays) - 1,
                "pt": str(v.ptype.value),
                "p": int(v.precision),
                "bits": list(arr.shape),
            }
        arrays.append(arr)
        return {
            "A": len(arrays) - 1,
            "pt": str(v.ptype.value),
            "p": int(v.precision),
        }
    if isinstance(v, _StagedArray):
        v = v.data
    if (
        hasattr(v, "shape")
        and hasattr(v, "dtype")
        and not isinstance(v, (np.generic,))
    ):
        arr = np.asarray(v)
        if compress and _is_bit_array(arr):
            arrays.append(np.packbits(arr.astype(np.uint8).reshape(-1)))
            return {
                "a": len(arrays) - 1,
                "bits": list(arr.shape),
                "dt": str(arr.dtype),
            }
        arrays.append(arr)
        return {"a": len(arrays) - 1}
    if isinstance(v, tuple):
        return {"t": [_enc(e, arrays, compress=compress) for e in v]}
    if isinstance(v, list):
        return {"l": [_enc(e, arrays, compress=compress) for e in v]}
    if isinstance(v, dict):
        return {
            "d": [
                [
                    _enc(k, arrays, compress=compress),
                    _enc(val, arrays, compress=compress),
                ]
                for k, val in v.items()
            ]
        }
    if isinstance(v, (bytes, bytearray)):
        return {"B": base64.b64encode(bytes(v)).decode("ascii")}
    if isinstance(v, (bool, np.bool_)):
        return {"b": bool(v)}
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if hasattr(v, "platform") or "Device" in type(v).__name__:
        return str(v)
    if v is None or isinstance(v, (int, float, str)):
        return v
    raise TypeError(f"cannot serialize {type(v).__name__} in a Bundle")


def _dec(v, arrays, device=None, stage=False, ram_budget=None):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype
    from prix.encoder import DATATYPE
    from prix.encoder import to_jax

    if isinstance(v, dict):
        if "A" in v:
            res = Array(
                src=SENTINEL,
                precision=v["p"],
                device=device,
                ptype=Ptype(v["pt"]),
            )
            raw = arrays[v["A"]]
            if "bits" in v:
                shape = tuple(v["bits"])
                cnt = int(np.prod(shape)) if shape else 1
                raw = (
                    np.unpackbits(raw, count=cnt)
                    .reshape(shape)
                    .astype(np.int64)
                )
            if stage and device is None:
                arr = np.asarray(raw, dtype=DATATYPE)
                spill = (
                    ram_budget is not None
                    and arr.nbytes >= _SPILL_MIN_BYTES
                    and arr.nbytes > ram_budget[0]
                )
                res.share = _StagedArray(arr, spill=spill)
                if ram_budget is not None and res.share._file is None:
                    ram_budget[0] = max(0, ram_budget[0] - res.share.nbytes)
            else:
                res.share = to_jax(raw, device=device)
            return res
        if "a" in v:
            a = arrays[v["a"]]
            if "bits" in v:
                shape = tuple(v["bits"])
                cnt = int(np.prod(shape)) if shape else 1
                dt = np.dtype(v.get("dt", "int64"))
                a = np.unpackbits(a, count=cnt).reshape(shape).astype(dt)
            if stage and device is None:
                spill = (
                    ram_budget is not None
                    and a.nbytes >= _SPILL_MIN_BYTES
                    and a.nbytes > ram_budget[0]
                )
                staged = _StagedArray(a, spill=spill)
                if ram_budget is not None and staged._file is None:
                    ram_budget[0] = max(0, ram_budget[0] - staged.nbytes)
                return staged
            return to_jax(
                a, device=device, dtype=a.dtype
            )  # keep uint64 FSS seeds
        if "t" in v:
            return tuple(
                _dec(e, arrays, device, stage=stage, ram_budget=ram_budget)
                for e in v["t"]
            )
        if "l" in v:
            return [
                _dec(e, arrays, device, stage=stage, ram_budget=ram_budget)
                for e in v["l"]
            ]
        if "d" in v:
            return {
                _dec(
                    k, arrays, device, stage=stage, ram_budget=ram_budget
                ): _dec(val, arrays, device, stage=stage, ram_budget=ram_budget)
                for k, val in v["d"]
            }
        if "B" in v:
            return base64.b64decode(v["B"].encode("ascii"))
        if "b" in v:
            return bool(v["b"])
    return v


def dumps(bundle, meta=None, compress=False):
    """Serialize a bundle to `.npz` bytes without pickle.

    When `compress=True`, 0/1 bit shares are bit-packed (64x reduction over
    int64) and the `.npz` archive uses DEFLATE compression. `loads()` reads both
    compressed and uncompressed bundles transparently.
    """
    arrays = []
    items = [
        [
            _enc(sig, arrays, compress=False),
            fp if isinstance(fp, (str, type(None))) else int(fp),
            _enc(payload, arrays, compress=compress),
        ]
        for sig, fp, payload in bundle.items
    ]
    manifest = dict(meta or getattr(bundle, "meta", None) or {})
    manifest.update(
        version=FORMAT_VERSION, n_requests=bundle.n_requests, items=items
    )
    bundle._persisted = True  # serialized copy exists: enforce ledger on replay
    buf = io.BytesIO()
    save_fn = np.savez_compressed if compress else np.savez
    save_fn(
        buf,
        __manifest__=np.frombuffer(
            json.dumps(manifest).encode(), dtype=np.uint8
        ),
        **{f"a{i}": a for i, a in enumerate(arrays)},
    )
    return buf.getvalue()


def loads(data, device=None):
    """Inverse of `dumps`."""
    with np.load(io.BytesIO(bytes(data)), allow_pickle=False) as z:
        manifest = json.loads(z["__manifest__"].tobytes().decode())
        if manifest.get("version") != FORMAT_VERSION:
            ver = manifest.get("version")
            raise ValueError(f"unsupported bundle version {ver!r}")
        n = sum(1 for k in z.files if k != "__manifest__")
        arrays = [z[f"a{i}"] for i in range(n)]
    stage = _host_stage_only() and device is None
    ram_budget = [_bundle_ram_limit_bytes()] if stage else None
    bundle = Bundle()
    for sig, fp, payload in manifest.pop("items"):
        bundle.items.append(
            (
                _dec(sig, arrays),
                fp,
                _dec(
                    payload,
                    arrays,
                    device,
                    stage=stage,
                    ram_budget=ram_budget,
                ),
            )
        )
    bundle.n_requests = manifest.pop("n_requests")
    bundle.nbytes = sum(_nbytes(p[1]) for _, _, p in bundle.items)
    bundle.meta = manifest
    bundle._persisted = True  # replay records it in the consumed-bundle ledger
    return bundle


def save(bundle, path, meta=None, compress=False):
    """Write serialized `bundle` to `path`."""
    with open(path, "wb") as f:
        f.write(dumps(bundle, meta, compress=compress))


def load(path, device=None):
    """Read a serialized `Bundle` from `path`."""
    with open(path, "rb") as f:
        return loads(f.read(), device=device)

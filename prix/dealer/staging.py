#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Host RAM and disk staging for offline preprocessing bundles."""

import contextlib
import copy
import functools
import hashlib
import os
import shutil
import stat
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


def _snapshot(v):
    """Copy containers and mutable wrappers of a dealer output."""
    from prix.array import Array

    if isinstance(v, Array):
        return copy.copy(v)
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_snapshot(e) for e in v)
    if isinstance(v, list):
        return [_snapshot(e) for e in v]
    if isinstance(v, dict):
        return {k: _snapshot(e) for k, e in v.items()}
    return v


def _nbytes(v):
    from prix.array import Array

    if isinstance(v, Array):
        return _nbytes(v.share)
    if isinstance(v, _StagedArray):
        return v.nbytes
    if hasattr(v, "nbytes") and hasattr(v, "shape"):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return sum(_nbytes(e) for e in v)
    if isinstance(v, dict):
        return sum(_nbytes(e) for e in v.values())
    return 0


_HOST_STAGE_TRUE = ("1", "true", "yes", "on")
_SPILL_MIN_BYTES = 4096
_SPILL_CHUNK_BYTES = 16 << 20


def _host_stage_only():
    return (
        os.environ.get("PRIX_BUNDLE_HOST", "0").strip().lower()
        in _HOST_STAGE_TRUE
    )


def _default_bundle_ram_mb() -> int:
    """Scale host RAM staging limit to ~25% of MemAvailable (0.5..32 GiB)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                    avail_mb = avail_kb // 1024
                    return max(512, min(32768, avail_mb // 4))
    except (OSError, ValueError, IndexError):
        pass
    return 512


def _bundle_ram_limit_bytes():
    """Return host RAM cap in bytes before spilling staged arrays to disk."""
    raw = os.environ.get("PRIX_BUNDLE_RAM_MB")
    if raw is None or not raw.strip():
        return _default_bundle_ram_mb() * 1024 * 1024
    try:
        mb = int(raw.strip())
    except ValueError:
        mb = 512
    return max(0, mb) * 1024 * 1024


@functools.cache
def _default_spill_dir():
    """Pick a disk-backed temporary directory (avoiding tmpfs/ramfs)."""
    mounts = []
    try:
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    mounts.append((parts[1], parts[2]))
    except OSError:
        pass

    def _is_ram_fs(path):
        real = os.path.realpath(path)
        best = None
        for mp, fstype in mounts:
            if real == mp or real.startswith(mp.rstrip("/") + "/") or mp == "/":
                if best is None or len(mp) > len(best[0]):
                    best = (mp, fstype)
        return best is not None and best[1] in ("tmpfs", "ramfs")

    candidates = []
    for d in ("/var/tmp", tempfile.gettempdir()):
        if d not in candidates:
            candidates.append(d)

    fallback = None
    for d in candidates:
        if not (os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK)):
            continue
        if _is_ram_fs(d):
            continue
        if fallback is None:
            fallback = d
        try:
            if shutil.disk_usage(d).free >= (1 << 30):
                return d
        except OSError:
            pass
    return fallback or tempfile.gettempdir()


def _spill_dir():
    d = os.environ.get("PRIX_SPILL_DIR", "").strip()
    return d or _default_spill_dir()


def _drop_page_cache(fd, length):
    if (
        length > 0
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_DONTNEED")
    ):
        try:
            os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _ram_nbytes(v):
    """Return bytes held in host RAM (excluding disk-spilled arrays)."""
    from prix.array import Array

    if isinstance(v, Array):
        return _ram_nbytes(v.share)
    if isinstance(v, _StagedArray):
        return 0 if v._file is not None else v.nbytes
    if hasattr(v, "nbytes") and hasattr(v, "shape"):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return sum(_ram_nbytes(e) for e in v)
    if isinstance(v, dict):
        return sum(_ram_nbytes(e) for e in v.values())
    return 0


_SPILL_FD_RAISED = False


def _ensure_spill_fd_limit(target: int = 8192) -> None:
    """Raise soft RLIMIT_NOFILE on low-default hosts (e.g. macOS 256)."""
    global _SPILL_FD_RAISED
    if _SPILL_FD_RAISED:
        return
    _SPILL_FD_RAISED = True
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft >= target:
            return
        if hard == resource.RLIM_INFINITY:
            new_soft = target
        else:
            new_soft = min(target, hard)
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except Exception:  # noqa: BLE001
        pass


class _StagedArray:
    """Host-buffered tensor staged off-device until replay unstages it."""

    __slots__ = ("_data", "_dtype", "_file", "_shape", "sharding")

    def __init__(self, data, sharding=None, spill=False):
        self._file = None
        self._data = None
        self.sharding = sharding
        arr = np.asarray(data)
        self._shape = tuple(arr.shape)
        self._dtype = np.dtype(arr.dtype)
        nbytes = int(arr.nbytes)
        if spill and nbytes >= _SPILL_MIN_BYTES and arr.ndim >= 1:
            _ensure_spill_fd_limit()
            f = None
            try:
                f = tempfile.TemporaryFile(dir=_spill_dir(), prefix="prix_pre_")
                if arr.flags.c_contiguous:
                    mv = memoryview(arr).cast("B")
                    for off in range(0, nbytes, _SPILL_CHUNK_BYTES):
                        f.write(mv[off : off + _SPILL_CHUNK_BYTES])
                    del mv
                else:
                    flat = arr.reshape(-1)
                    step = max(
                        1, _SPILL_CHUNK_BYTES // max(1, self._dtype.itemsize)
                    )
                    for off in range(0, flat.size, step):
                        f.write(
                            np.ascontiguousarray(
                                flat[off : off + step]
                            ).tobytes()
                        )
                f.flush()
                _drop_page_cache(f.fileno(), nbytes)
                self._file = f
                return
            except OSError:
                if f is not None:
                    try:
                        f.close()
                    except OSError:
                        pass
        self._data = arr.copy() if isinstance(data, np.memmap) else arr

    def __del__(self):
        f = getattr(self, "_file", None)
        if f is not None:
            self._file = None
            try:
                if not f.closed:
                    f.close()
            except OSError:
                pass

    @property
    def data(self):
        """Return host array contents, reading back from disk if spilled."""
        if self._data is not None:
            return self._data
        self._file.seek(0)
        cnt = int(np.prod(self._shape)) if self._shape else 1
        arr = np.fromfile(self._file, dtype=self._dtype, count=cnt).reshape(
            self._shape
        )
        _drop_page_cache(self._file.fileno(), arr.nbytes)
        return arr

    @property
    def nbytes(self):
        cnt = int(np.prod(self._shape)) if self._shape else 1
        return cnt * int(self._dtype.itemsize)

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype


def _stage_host(v, spill=False):
    """Copy JAX arrays in `v` to host buffers so VRAM is freed."""
    from prix.array import Array

    if isinstance(v, _StagedArray):
        if (
            spill
            and v._file is None
            and v.nbytes >= _SPILL_MIN_BYTES
            and len(v.shape) >= 1
        ):
            return _StagedArray(v.data, sharding=v.sharding, spill=True)
        return v
    if isinstance(v, Array):
        res = copy.copy(v)
        res.share = _stage_host(v.share, spill=spill)
        return res
    if isinstance(v, jax.Array):
        return _StagedArray(
            np.asarray(v), sharding=getattr(v, "sharding", None), spill=spill
        )
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, tuple):
        return tuple(_stage_host(e, spill=spill) for e in v)
    if isinstance(v, list):
        return [_stage_host(e, spill=spill) for e in v]
    if isinstance(v, dict):
        return {k: _stage_host(e, spill=spill) for k, e in v.items()}
    return v


def _unstage_device(v):
    """Move any `_StagedArray` values in `v` back onto their JAX device."""
    from prix.array import Array

    if isinstance(v, _StagedArray):
        arr = v.data
        if v.sharding is not None:
            out = jax.device_put(arr, v.sharding)
        else:
            out = jnp.asarray(arr)
        if v._file is not None and hasattr(out, "block_until_ready"):
            out.block_until_ready()
        del arr
        return out
    if isinstance(v, Array):
        if isinstance(v.share, _StagedArray):
            res = copy.copy(v)
            res.share = _unstage_device(v.share)
            return res
        return v
    if isinstance(v, tuple):
        elems = [_unstage_device(e) for e in v]
        if any(a is not b for a, b in zip(v, elems, strict=True)):
            return tuple(elems)
        return v
    if isinstance(v, list):
        elems = [_unstage_device(e) for e in v]
        if any(a is not b for a, b in zip(v, elems, strict=True)):
            return elems
        return v
    if isinstance(v, dict):
        items = {k: _unstage_device(e) for k, e in v.items()}
        if any(items[k] is not v[k] for k in v):
            return items
        return v
    return v


# ----------------------------------------------------------------------------
# Fused kernels: store input-independent part, recompute pre-step in replay


@contextlib.contextmanager
def _gpu_restage_lock():
    """Serialize restaging across local processes sharing the same GPU.

    Uses a per-GPU OS file lock instead of cross-party `comm.barrier()`, so
    heterogeneous sessions (e.g. `device=["cuda:0", "cpu"]`) never deadlock and
    dedicated multi-GPU / multi-host parties restage concurrently.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return

    vis = (
        os.environ.get("CUDA_VISIBLE_DEVICES")
        or os.environ.get("ROCR_VISIBLE_DEVICES")
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or "default"
    )
    try:
        devs = jax.devices("gpu")
        dev_key = ",".join(
            f"{d.id}:{getattr(d, 'device_kind', '')}" for d in devs
        )
    except Exception:  # noqa: BLE001
        dev_key = ""
    digest = hashlib.sha256(f"{vis}|{dev_key}".encode()).hexdigest()[:16]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    lock_dir = (
        os.path.join(runtime_dir, "prix")
        if runtime_dir
        else os.path.join(tempfile.gettempdir(), f"prix_lock_{uid}")
    )
    lock_path = os.path.join(lock_dir, f"gpu_restage_{digest}.lock")
    fd = None
    try:
        os.makedirs(lock_dir, mode=0o700, exist_ok=True)
        st = os.lstat(lock_dir)
        if (
            stat.S_ISDIR(st.st_mode)
            and not stat.S_ISLNK(st.st_mode)
            and st.st_uid == uid
        ):
            os.chmod(lock_dir, 0o700)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            cand = os.open(lock_path, flags | nofollow, 0o600)
            fst = os.fstat(cand)
            if stat.S_ISREG(fst.st_mode) and fst.st_uid == uid:
                fd = cand
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                os.close(cand)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
    try:
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


def _restage_to_device(pre):
    """Move host-staged bundle payloads back onto device after `step()`."""
    from prix.communicator.communicator import _block_until_ready

    if not pre.items:
        return
    if jax.default_backend() == "gpu":
        with _gpu_restage_lock():
            _restage_to_device_local(pre, _block_until_ready)
        return
    _restage_to_device_local(pre, _block_until_ready)


def _restage_to_device_local(pre, _block_until_ready):
    promoted = []
    max_item = max(_nbytes(p) for _, _, (_, p) in pre.items)
    current = None
    try:
        while pre.items:
            current = pre.items.popleft()
            sig, fp, (kind, payload) = current
            dev_payload = _unstage_device(payload)
            _block_until_ready(dev_payload)
            current = None
            del payload
            promoted.append((sig, fp, (kind, dev_payload)))
        if promoted and jax.default_backend() != "cpu":
            # Ensure replay kernels still have VRAM headroom alongside staged
            # device payloads before declaring restaging successful.
            headroom = min(2 << 30, max(512 << 20, 2 * max_item))
            guard = jnp.zeros((max(1, headroom // 8),), dtype=jnp.int64)
            _block_until_ready(guard)
            del guard
    except RuntimeError:
        # Bundle exceeds remaining VRAM alongside live state: roll promoted
        # items back to host so `_Replayer.call` unstages one entry at a time.
        if current is not None:
            pre.items.appendleft(current)
            current = None
        ram_limit = _bundle_ram_limit_bytes()
        held = sum(_ram_nbytes(p) for _, _, (_, p) in pre.items)
        while promoted:
            sig, fp, (kind, p) = promoted.pop()
            nb = _nbytes(p)
            spill = held + nb > ram_limit
            staged = _stage_host(p, spill=spill)
            del p
            pre.items.appendleft((sig, fp, (kind, staged)))
            held += _ram_nbytes(staged)
        return
    pre.items.extend(promoted)

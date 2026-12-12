#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline tracing and correlated-randomness bundle generation."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import glob
import os
import secrets
import time

import jax.numpy as jnp
import numpy as np

import prix.communicator as comm
from prix.config import cfg
from prix.dealer.base import FUSED_RANDOMNESS_METHODS
from prix.dealer.base import _przs_np
from prix.dealer.base import _share_batch
from prix.dealer.base import _weight_registry
from prix.dealer.base import check_prg_security
from prix.dealer.base import get_preproc_stats
from prix.dealer.base import reset_preproc_stats
from prix.dealer.base import resolve_wview
from prix.dealer.bundle_replay import Bundle
from prix.dealer.bundle_replay import Trace
from prix.dealer.bundle_replay import _describe
from prix.dealer.bundle_replay import _fused_store
from prix.dealer.bundle_replay import _record
from prix.dealer.bundle_replay import _signature
from prix.dealer.bundle_replay import bind_setup
from prix.dealer.bundle_replay import config_hash
from prix.dealer.bundle_replay import prepare
from prix.dealer.bundle_replay import trace_of
from prix.dealer.codec import load
from prix.dealer.codec import save
from prix.dealer.simulated import SimulatedDealer
from prix.dealer.staging import _nbytes
from prix.dealer.staging import _snapshot


def _trace_party(step):
    from prix.fss import fss_prg_tag
    from prix.random import prng_tag

    pre = _record(
        step, (), {}, store=False
    )  # signatures only: nothing is stored
    weights = {
        wid: tuple(ent["base"].share.shape)
        for wid, ent in _weight_registry().items()
    }
    mine = Trace(
        trace_of(pre),
        weights,
        comm.get().get_world_size(),
        config_hash(),
        prng=prng_tag(),
        fss_prg=fss_prg_tag(),
    ).to_json()
    if comm.get().broadcast_obj(mine, 0) != mine:
        raise RuntimeError(
            "parties produced different traces; the program is not "
            "data-oblivious"
        )
    return mine


@contextlib.contextmanager
def _adopt_trace_prgs(tr):
    """Adopt a trace's resolved PRGs when the dealer leaves them on `'auto'`.

    Mirrors `OnlineDealerServer._prg_handshake` so a CPU dealer process
    (`OfflineDealerServer` or offline `generate`/`generate_to_dir`) can
    generate matching bundles for GPU/TPU traces where `'auto'` resolved to
    `'chacha12'`, while still refusing explicit mismatches, non-cryptographic
    PRGs, or AES tags without AES-NI.
    """
    from prix import random as _rnd
    from prix.runtime.jit import sync_prng_mode

    saved = dict(_rnd._AGREED)
    adopted = False
    try:
        for kind, tag, raw in (
            ("prng", tr.prng, getattr(cfg.mpc, "prng", "auto")),
            ("fss_prg", tr.fss_prg, getattr(cfg.mpc, "fss_prg", "auto")),
        ):
            if (
                tag is not None
                and str(raw).strip().lower() == "auto"
                and kind not in _rnd._AGREED
            ):
                if tag == "aes128-ni" and not _rnd.aes_available():
                    from prix.runtime import csrc_loader

                    raise RuntimeError(
                        f"trace requires cfg.mpc.{kind}='aes128-ni' but the "
                        "AES-NI library is unavailable "
                        f"({csrc_loader._AES_ERROR or 'unknown reason'})"
                    )
                _rnd.set_agreed_tag(kind, tag)
                adopted = True
        yield
    finally:
        _rnd._AGREED.clear()
        _rnd._AGREED.update(saved)
        if adopted:
            sync_prng_mode()


def trace(step, world_size=2, mode=None, **run_kwargs):
    """Run `step()` once in a local session and return its `Trace`.

    `step` builds and secret-shares the model and runs one inference on dummy
    inputs, e.g. `lambda: model_fn().make_private()(x_dummy).reconstruct()`.
    The tracing session uses the simulated dealer (whose request sequence the
    offline dealer replays), which offers no privacy: never trace on real
    inputs.
    """
    import prix

    saved = copy.deepcopy(cfg.config)
    try:
        cfg_file = run_kwargs.pop("cfg_file", None)
        if mode is not None or cfg_file is not None:
            cfg.load_config(mode if mode is not None else cfg_file)
        cfg.mpc.dealer = "simulated"
        cfg.mpc.simulated_dealer = True  # public dummy inputs only (see above)
        return Trace.from_json(
            prix.run(_trace_party, step, world_size=world_size, **run_kwargs)
        )
    finally:
        cfg.set_config(saved)


class _VirtualComm:
    """Stand-in communicator while the dealer plays party `rank`."""

    def __init__(self, rank, world_size):
        self._rank, self._ws = rank, world_size

    def get_rank(self):
        return self._rank

    def get_world_size(self):
        return self._ws

    def is_verbose(self):
        return False

    def set_verbosity(self, v):
        pass

    def __getattr__(self, name):
        raise RuntimeError(
            f"dealer generation tried to communicate ({name}); this request "
            "type is not supported by the offline dealer"
        )


@contextlib.contextmanager
def _as_party(rank, world_size, seeds):
    import prix
    from prix.random import PRNGGenerator

    fake = _VirtualComm(rank, world_size)
    prev_override = getattr(comm._TRANSPORT_TLS, "override", None)
    old_gens = dict(prix.generators)
    comm._TRANSPORT_TLS.override = fake
    prix.generators.clear()
    prix.generators.update(
        prev=PRNGGenerator(seed=seeds["pair"][(rank - 1) % world_size]),
        next=PRNGGenerator(seed=seeds["pair"][rank]),
        local=PRNGGenerator(seed=seeds["local"][rank]),
        **{"global": PRNGGenerator(seed=seeds["global"])},
    )
    try:
        yield
    finally:
        comm._TRANSPORT_TLS.override = prev_override
        prix.generators.clear()
        prix.generators.update(old_gens)


def _rebuild(v):
    from prix.array import SENTINEL
    from prix.array import Array
    from prix.array import Ptype

    if (
        isinstance(v, tuple)
        and len(v) == 5
        and v[0] == "Array"
        and isinstance(v[1], tuple)
    ):
        res = Array(src=SENTINEL, precision=v[4], ptype=Ptype(v[3]))
        res.share = jnp.zeros(v[1], dtype=v[2])
        return res
    if (
        isinstance(v, tuple)
        and len(v) == 3
        and v[0] == "array"
        and isinstance(v[1], tuple)
    ):
        return jnp.zeros(v[1], dtype=v[2])
    if isinstance(v, tuple):
        return tuple(_rebuild(e) for e in v)
    return v


def _base_wids_from_wview(wview):
    """Return all base weight IDs referenced by `_wview` (including cat)."""
    wid, chain = wview
    if wid == "__cat__":
        _, subviews = chain[0][1]
        out = []
        for sv in subviews:
            out.extend(_base_wids_from_wview(sv))
        return out
    return [wid]


def _collect_mask_specs(tr):
    """Return `(arith_wids, xor_specs)` required by trace `tr`."""
    arith_wids = set()
    xor_specs = set()
    for name, args, kw_pairs in tr.items:
        kw = dict(kw_pairs)
        wview = kw.get("_wview")
        if wview is None:
            continue
        if name in ("generate_linear_triple", "generate_square_and_linear_mul"):
            arith_wids.update(_base_wids_from_wview(wview))
        elif name == "generate_f2_embed_private":
            k_bits = int(args[3] if len(args) > 3 else kw["k_bits"])
            for w_id in _base_wids_from_wview(wview):
                xor_specs.add((w_id, k_bits))
    xor_wids = {w for w, _ in xor_specs}
    keep_arith = [
        wid for wid in tr.weights if wid in arith_wids or wid not in xor_wids
    ]
    return keep_arith, sorted(xor_specs)


def _init_masks(tr, gmask):
    """Sample plaintext weight masks `masks` and F2 `xor_masks` on dealer."""
    from prix.random import generate_kbit_random_tensor_np
    from prix.random import generate_random_ring_element

    keep_arith, xor_specs = _collect_mask_specs(tr)
    masks = {
        wid: generate_random_ring_element(
            tuple(tr.weights[wid]), generator=gmask
        )
        for wid in keep_arith
    }
    xor_masks = {}
    for wid, k_bits in xor_specs:
        shape = tuple(tr.weights[wid])
        raw = generate_kbit_random_tensor_np(
            shape, bitlength=k_bits, generator=gmask
        ).view(np.uint64)
        xor_masks[(wid, k_bits)] = (
            raw.astype(np.uint32) if k_bits <= 32 else raw
        )
    return keep_arith, xor_specs, masks, xor_masks


def _build_setup_bundle(
    tr, r, keep_arith, xor_specs, masks, xor_masks, meta, setup_id
):
    """Build party `r`'s setup bundle (arithmetic and F2 XOR weight masks)."""
    s = Bundle()
    for wid in keep_arith:
        shape = tuple(tr.weights[wid])
        (b,) = _share_batch(
            [masks[wid] if r == 0 else None],
            (shape,),
            ("arithmetic",),
        )
        s.items.append((("weight_mask", wid, shape), None, ("plain", b)))
        s.nbytes += _nbytes(b)
    for wid, k_bits in xor_specs:
        shape = tuple(tr.weights[wid])
        raw_xor = _przs_np(shape, ptype="binary").view(np.uint64)
        if k_bits < 64:
            raw_xor = raw_xor & np.uint64((1 << k_bits) - 1)
        if r == 0:
            raw_xor = raw_xor ^ np.asarray(
                xor_masks[(wid, k_bits)], dtype=np.uint64
            )
        b_xor = raw_xor.astype(np.uint32) if k_bits <= 32 else raw_xor
        s.items.append(
            (("weight_xor_mask", wid, shape, k_bits), None, ("plain", b_xor))
        )
        s.nbytes += _nbytes(b_xor)
    s.n_requests = len(s.items)
    s.meta = dict(meta, rank=r, kind="setup", bundle_id=setup_id)
    return s


def _gen_items(dealer, tr, rank, masks, xor_masks):
    pre = Bundle()
    for sig in tr.items:
        name, args, kw = sig
        args = list(_rebuild(args))
        kw = {k: _rebuild(v) for k, v in kw}
        if name in ("generate_linear_triple", "generate_square_and_linear_mul"):
            wid, chain = kw["_wview"]
            w = resolve_wview(wid, chain, lambda w_id: masks[w_id])
            # The masks play the weight; `_w_src` (default 0) plays its holder.
            holder = int(dict(kw).get("_w_src", 0) or 0)
            out = getattr(dealer, name)(
                *args, _w_plain=w if rank == holder else None, **kw
            )
            item = ("masked", _snapshot(out))
            fp = "masked"
        elif name == "generate_f2_embed_private":
            wid, chain = kw["_wview"]
            k_bits = int(args[3] if len(args) > 3 else kw["k_bits"])
            w = resolve_wview(
                wid, chain, lambda w_id, _k=k_bits: xor_masks[(w_id, _k)]
            )
            holder = int(dict(kw).get("_w_src", 0) or 0)
            out = dealer.generate_f2_embed_private(
                *args, _w_plain=w if rank == holder else None, **kw
            )
            item = ("masked_f2", _snapshot(out))
            fp = "masked_f2"
        else:
            out = getattr(dealer, name)(*args, **kw)
            if name in FUSED_RANDOMNESS_METHODS:
                item = ("fused", _fused_store(name, tuple(args), kw, out))
            else:
                item = ("plain", _snapshot(out))
            fp = None
        got = _signature(name, tuple(args), kw)
        if got != sig:
            raise RuntimeError(
                f"dealer rebuilt {_describe(got)} for trace item "
                f"{_describe(sig)}"
            )
        pre.items.append((sig, fp, item))
        pre.nbytes += _nbytes(item[1])
        pre.n_requests += 1
    return pre


def generate(tr, n=1):
    """Generate `(setup, bundles)` for `tr`.

    `setup[r]` holds party r's shares of the weight masks (once per model),
    and `bundles[i][r]` holds party r's correlated randomness for inference i.
    """
    from prix.communicator.communicator import _block_until_ready
    from prix.random import SEED_BITS
    from prix.random import PRNGGenerator
    from prix.random import fresh_seed
    from prix.runtime.jit import sync_prng_mode

    if isinstance(tr, str):
        tr = Trace.from_json(tr)
    with _adopt_trace_prgs(tr):
        if tr.config_hash != config_hash():
            raise ValueError(
                "the trace was made with a different configuration than the "
                "dealer's"
            )
        prng_eff, fss_eff = check_prg_security()
        sync_prng_mode()
        ws = tr.world_size
        # 128-bit seeds from OS entropy that never leave the dealer.
        seeds = dict(
            pair=[fresh_seed() for _ in range(ws)],
            local=[fresh_seed() for _ in range(ws)],
            **{"global": fresh_seed()},
        )
        gmask = PRNGGenerator(seed=fresh_seed())
        keep_arith, xor_specs, masks, xor_masks = _init_masks(tr, gmask)
        meta = dict(
            world_size=ws,
            config_hash=tr.config_hash,
            prng=prng_eff,
            fss_prg=fss_eff,
            seed_bits=SEED_BITS,
        )
        setup_id = secrets.token_hex(16)
        bundle_ids = [
            secrets.token_hex(16) for _ in range(n)
        ]  # one per inference, shared by all parties
        setup, bundles = [], [[None] * ws for _ in range(n)]

        t0 = time.perf_counter()
        # Per inference, summed over parties (the first includes compilation).
        gen_times = [0.0] * n
        for r in range(ws):
            with _as_party(r, ws, seeds):
                sim = SimulatedDealer()
                setup.append(
                    _build_setup_bundle(
                        tr,
                        r,
                        keep_arith,
                        xor_specs,
                        masks,
                        xor_masks,
                        meta,
                        setup_id,
                    )
                )
                for i in range(n):
                    reset_preproc_stats()
                    ti = time.perf_counter()
                    pre = _gen_items(sim, tr, r, masks, xor_masks)
                    _block_until_ready([p for _, _, (_, p) in pre.items])
                    gen_times[i] += time.perf_counter() - ti
                    ks = get_preproc_stats()
                    pre.meta = dict(
                        meta,
                        rank=r,
                        kind="inference",
                        index=i,
                        bundle_id=bundle_ids[i],
                        key_bytes_1p=ks["bytes"],
                        key_bytes_1p_l128=ks["bytes_l128"],
                    )
                    bundles[i][r] = pre
        elapsed = time.perf_counter() - t0
        for b in bundles:
            for pre in b:
                pre.offline_ms = 1e3 * elapsed / max(n, 1)
                pre.meta["gen_s"] = gen_times[pre.meta["index"]]
        return setup, bundles


def write_bundles(setup, bundles, out_dir, compress=False):
    """Write `setup_party{r}.prixpre` and `party{r}_{i:05d}.prixpre` files."""
    os.makedirs(out_dir, exist_ok=True)
    for r, s in enumerate(setup):
        save(
            s,
            os.path.join(out_dir, f"setup_party{r}.prixpre"),
            s.meta,
            compress=compress,
        )
    for i, b in enumerate(bundles):
        for r, pre in enumerate(b):
            save(
                pre,
                os.path.join(out_dir, f"party{r}_{i:05d}.prixpre"),
                pre.meta,
                compress=compress,
            )


def generate_to_dir(tr, out_dir, n=1, compress=False):
    """Generate setup and `n` inference bundles directly to `out_dir`.

    Unlike `generate()` + `write_bundles()`, this writes each bundle to disk as
    soon as it is generated and discards it from memory, keeping peak RAM usage
    at O(1) in `n`. Returns a summary dictionary.
    """
    from prix.communicator.communicator import _block_until_ready
    from prix.random import SEED_BITS
    from prix.random import PRNGGenerator
    from prix.random import fresh_seed
    from prix.runtime.jit import sync_prng_mode

    if isinstance(tr, str):
        tr = Trace.from_json(tr)
    with _adopt_trace_prgs(tr):
        if tr.config_hash != config_hash():
            raise ValueError(
                "the trace was made with a different configuration than the "
                "dealer's"
            )
        prng_eff, fss_eff = check_prg_security()
        sync_prng_mode()
        os.makedirs(out_dir, exist_ok=True)
        ws = tr.world_size
        seeds = dict(
            pair=[fresh_seed() for _ in range(ws)],
            local=[fresh_seed() for _ in range(ws)],
            **{"global": fresh_seed()},
        )
        gmask = PRNGGenerator(seed=fresh_seed())
        keep_arith, xor_specs, masks, xor_masks = _init_masks(tr, gmask)
        meta = dict(
            world_size=ws,
            config_hash=tr.config_hash,
            prng=prng_eff,
            fss_prg=fss_eff,
            seed_bits=SEED_BITS,
        )
        setup_id = secrets.token_hex(16)
        bundle_ids = [secrets.token_hex(16) for _ in range(n)]
        t0 = time.perf_counter()
        for r in range(ws):
            with _as_party(r, ws, seeds):
                sim = SimulatedDealer()
                s = _build_setup_bundle(
                    tr,
                    r,
                    keep_arith,
                    xor_specs,
                    masks,
                    xor_masks,
                    meta,
                    setup_id,
                )
                save(
                    s,
                    os.path.join(out_dir, f"setup_party{r}.prixpre"),
                    s.meta,
                    compress=compress,
                )
                del s
                for i in range(n):
                    reset_preproc_stats()
                    ti = time.perf_counter()
                    pre = _gen_items(sim, tr, r, masks, xor_masks)
                    _block_until_ready([p for _, _, (_, p) in pre.items])
                    dt = time.perf_counter() - ti
                    ks = get_preproc_stats()
                    pre.offline_ms = 1e3 * dt
                    pre.meta = dict(
                        meta,
                        rank=r,
                        kind="inference",
                        index=i,
                        bundle_id=bundle_ids[i],
                        key_bytes_1p=ks["bytes"],
                        key_bytes_1p_l128=ks["bytes_l128"],
                        gen_s=dt,
                    )
                    save(
                        pre,
                        os.path.join(out_dir, f"party{r}_{i:05d}.prixpre"),
                        pre.meta,
                        compress=compress,
                    )
                    del pre
        elapsed = time.perf_counter() - t0
        return dict(
            out_dir=out_dir,
            world_size=ws,
            n=int(n),
            setup_id=setup_id,
            bundle_ids=bundle_ids,
            elapsed_s=elapsed,
        )


def iter_bundles(
    out_dir,
    rank=None,
    n=None,
    device=None,
    prepare_bundles=True,
    bind=True,
    prefetch=False,
):
    """Lazily yield prepared inference bundles from `out_dir` in O(1) memory.

    Args:
        out_dir: Directory written by `write_bundles` or `generate_to_dir`.
        rank: Party rank (defaults to `prix.comm.get().get_rank()`).
        n: Number of inference bundles to yield (defaults to all `party{r}_*`
            files in `out_dir`, sorted by index).
        device: Optional target JAX device for loaded arrays.
        prepare_bundles: If True (default), call `prepare(bundle)` before
            yielding.
        bind: If True (default), load `setup_party{r}.prixpre` and call
            `bind_setup(setup)` before yielding the first inference bundle.
        prefetch: If True, load and decompress the next bundle file in a
            background thread while the caller replays the current bundle.
    """
    if rank is None:
        rank = comm.get().get_rank()
    rank = int(rank)
    if bind:
        setup_path = os.path.join(out_dir, f"setup_party{rank}.prixpre")
        setup = load(setup_path, device=device)
        bind_setup(setup)
        del setup

    if n is not None:
        paths = [
            os.path.join(out_dir, f"party{rank}_{i:05d}.prixpre")
            for i in range(int(n))
        ]
    else:
        paths = sorted(
            glob.glob(os.path.join(out_dir, f"party{rank}_*.prixpre"))
        )

    if not paths:
        return

    if not prefetch or len(paths) == 1:
        for p in paths:
            pre = load(p, device=device)
            if prepare_bundles:
                prepare(pre)
            yield pre
        return

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(load, paths[0], device=device)
        for next_path in paths[1:]:
            pre = fut.result()
            fut = pool.submit(load, next_path, device=device)
            if prepare_bundles:
                prepare(pre)
            yield pre
        pre = fut.result()
        if prepare_bundles:
            prepare(pre)
        yield pre

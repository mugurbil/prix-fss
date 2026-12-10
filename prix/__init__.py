#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""PriX: private machine learning in JAX/XLA using secure MPC."""

__version__ = "0.4.0"

import builtins
import contextlib
import copy
import glob
import logging
import os
from types import SimpleNamespace

logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)


def _vfio_tpu_chip_count():
    """Return the count of local TPU v5p/v6e chips exposed via `/dev/vfio`."""
    vfio = [
        p for p in glob.glob("/dev/vfio/*") if os.path.basename(p).isdigit()
    ]
    if not vfio:
        return 0
    if os.path.isdir("/sys/kernel/iommu_groups"):
        count = 0
        for p in vfio:
            grp = os.path.basename(p)
            vendors = glob.glob(
                f"/sys/kernel/iommu_groups/{grp}/devices/*/vendor"
            )
            for vpath in vendors:
                try:
                    with open(vpath) as f:
                        if f.read().strip().lower() == "0x1ae0":
                            count += 1
                            break
                except OSError:
                    continue
        return count
    if glob.glob("/dev/nvidia[0-9]*") or os.path.exists("/dev/kfd"):
        return 0
    return len(vfio)


def _default_xla_allocator(device=None):
    """Return a backend-safe default for `XLA_PYTHON_CLIENT_ALLOCATOR`.

    `cuda_async` avoids 75% VRAM preallocation and cross-process OOM on NVIDIA
    CUDA but is CUDA-only; AMD ROCm uses XLA's `"default"` BFC allocator with
    `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or `"platform"` if requested).
    """
    dev_specs = (
        [str(d).lower() for d in device]
        if isinstance(device, (list, tuple))
        else ([str(device).lower()] if device is not None else [])
    )
    if any(
        s in ("rocm", "tpu") or s.startswith(("rocm:", "tpu:"))
        for s in dev_specs
    ):
        return "default"
    platforms = [
        p.strip().lower()
        for p in os.environ.get("JAX_PLATFORMS", "").split(",")
        if p.strip()
    ]
    if ("rocm" in platforms or "tpu" in platforms) and "cuda" not in platforms:
        return "default"
    if (
        os.environ.get("PRIX_ROCM_DEVICES")
        or int(os.environ.get("PRIX_TPU_CHIPS", "0") or "0") > 0
    ) and not os.environ.get("PRIX_CUDA_DEVICES"):
        return "default"
    if (
        (
            os.path.exists("/dev/kfd")
            or glob.glob("/dev/accel[0-9]*")
            or _vfio_tpu_chip_count() > 0
        )
        and not glob.glob("/dev/nvidia[0-9]*")
        and not os.environ.get("PRIX_CUDA_DEVICES")
    ):
        return "default"
    return "cuda_async"


# Without these, importing JAX/XLA in a GPU parent or notebook preallocates
# 75% of VRAM before spawned MPC parties ever start, leaving parties OOM.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", _default_xla_allocator())
_AUTO_HIDDEN_CUDA = False
_AUTO_HIDDEN_ROCM = False
if os.environ.get("JAX_PLATFORMS") == "cpu":
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _AUTO_HIDDEN_CUDA = True
    if "ROCR_VISIBLE_DEVICES" not in os.environ:
        os.environ["ROCR_VISIBLE_DEVICES"] = ""
        _AUTO_HIDDEN_ROCM = True

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)


def _enable_compilation_cache():
    """Persist compiled XLA kernels across runs (`~/.cache/prix/jax`).

    FSS kernels take minutes to compile on a GPU, and every party process
    compiles the same kernels. JAX keys each entry on the program, backend
    and flags. PriX's static jit arguments are shapes, flags and bit widths,
    and jitted closures capture only public tables, so no secret is a
    compile-time constant written to the cache. `JAX_COMPILATION_CACHE_DIR`
    chooses another directory; `PRIX_COMPILATION_CACHE=0` turns it off.
    """
    if os.environ.get("PRIX_COMPILATION_CACHE", "1") == "0":
        return
    if not (
        os.environ.get("JAX_COMPILATION_CACHE_DIR")
        or getattr(jax.config, "jax_compilation_cache_dir", None)
    ):
        base = os.environ.get("PRIX_CACHE_DIR") or os.path.join(
            os.path.expanduser("~"), ".cache", "prix"
        )
        path = os.path.join(base, "jax")
        try:
            if os.path.islink(base) or os.path.islink(path):
                raise OSError("refusing symlinked compilation cache directory")
            os.makedirs(path, mode=0o700, exist_ok=True)
            if os.path.islink(base) or os.path.islink(path):
                raise OSError("refusing symlinked compilation cache directory")
            os.chmod(base, 0o700)
            os.chmod(path, 0o700)
        except OSError as e:
            logging.info(f"PriX: no compilation cache ({e})")
            return
        jax.config.update("jax_compilation_cache_dir", path)
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        # Most kernels compile in under JAX's 1 s default but add up: caching
        # all of them makes a warm two-party run about 3x faster on CPU.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


_enable_compilation_cache()

from prix import autograd as _autograd  # noqa: E402
from prix import dealer  # noqa: E402
from prix.approximations import LookupTables  # noqa: E402
from prix.approximations import list_approximations  # noqa: E402
from prix.approximations import randn  # noqa: E402
from prix.approximations import register_approximation  # noqa: E402
from prix.approximations import unregister_approximation  # noqa: E402
from prix.array import Array  # noqa: E402
from prix.array import IgnoreEncodings  # noqa: E402
from prix.array import Ptype  # noqa: E402
from prix.autograd import enable_grad  # noqa: E402
from prix.autograd import grad  # noqa: E402
from prix.autograd import is_grad_enabled  # noqa: E402
from prix.autograd import no_grad  # noqa: E402
from prix.autograd import set_grad_enabled  # noqa: E402
from prix.autograd import value_and_grad  # noqa: E402
import prix.communicator as comm  # noqa: E402
from prix.config import cfg  # noqa: E402
from prix.config import config as _config_module  # noqa: E402
from prix.dealer import OfflineDealerServer  # noqa: E402
from prix.dealer import OnlineDealer  # noqa: E402
from prix.dealer import OnlineDealerClient  # noqa: E402
from prix.dealer import OnlineDealerServer  # noqa: E402
from prix.dealer import ReplayDealer  # noqa: E402
from prix.dealer import SimulatedDealer  # noqa: E402
from prix.dealer import get_dealer  # noqa: E402
from prix.dealer import set_dealer  # noqa: E402
from prix.random import PRNGGenerator  # noqa: E402
from prix.random import generate_kbit_random_tensor  # noqa: E402
from prix.random import set_session_device as _rnd_set_session_device  # noqa: E402

_autograd.install()
from prix import diagnostics  # noqa: E402
from prix import distributed  # noqa: E402
from prix import optim  # noqa: E402
from prix import runtime  # noqa: E402
from prix import testing  # noqa: E402
from prix.batching import batch_ltz  # noqa: E402
from prix.batching import batch_open  # noqa: E402
from prix.batching import batch_relu  # noqa: E402
from prix.batching import batch_trunc  # noqa: E402
from prix.batching import open_all  # noqa: E402
from prix.communicator import AsyncCommHandle  # noqa: E402
from prix.communicator import RankDesyncError  # noqa: E402
from prix.config.config import list_presets  # noqa: E402
from prix.config.config import register_preset  # noqa: E402
from prix.config.config import unregister_preset  # noqa: E402
from prix.protocol_registry import list_comparisons  # noqa: E402
from prix.protocol_registry import list_truncations  # noqa: E402
from prix.protocol_registry import register_comparison  # noqa: E402
from prix.protocol_registry import register_truncation  # noqa: E402
from prix.protocol_registry import unregister_comparison  # noqa: E402
from prix.protocol_registry import unregister_truncation  # noqa: E402
from prix.runtime.io import load  # noqa: E402
from prix.runtime.io import load_shares  # noqa: E402
from prix.runtime.io import save  # noqa: E402
from prix.runtime.io import save_shares  # noqa: E402
from prix.runtime.tls import ThreadLocalDict  # noqa: E402

generators = ThreadLocalDict()


def _xor_bytes(a, b):
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def _agree_prgs(communicator, rank, world_size):
    """Exchange resolved PRG tags with every other party.

    'auto' resolutions that differ (e.g. one party lacks AES-NI or runs on an
    accelerator) fall back to ChaCha on all parties; explicit settings that
    differ, or that resolve differently, raise.
    """
    from prix import random as _rnd
    from prix.fss import _cfg_chacha_rounds
    from prix.fss import resolve_fss_prg_tag

    mine = {
        "prng": _rnd.resolve_prng_tag(agreed=False),
        "fss_prg": resolve_fss_prg_tag(agreed=False),
        "raw_prng": _rnd.normalize_prng_name(getattr(cfg.mpc, "prng", "auto")),
        "raw_fss_prg": str(getattr(cfg.mpc, "fss_prg", "auto")).strip().lower(),
        "fss_prg_rounds": int(_cfg_chacha_rounds()),
    }
    for dst in range(world_size):
        if dst != rank:
            communicator.send_obj(mine, dst)
    profiles = [
        mine if src == rank else communicator.recv_obj(src)
        for src in range(world_size)
    ]
    fallback = {"prng": "chacha12", "fss_prg": f"chacha{_cfg_chacha_rounds()}"}
    for kind in ("prng", "fss_prg"):
        tags = {p[kind] for p in profiles}
        if len(tags) == 1:
            continue
        if all(p["raw_" + kind] == "auto" for p in profiles):
            if kind == "fss_prg":
                rounds_set = {p.get("fss_prg_rounds", 12) for p in profiles}
                if len(rounds_set) > 1:
                    raise RuntimeError(
                        "parties have different cfg.mpc.fss_prg_rounds "
                        f"{sorted(rounds_set)} while resolving "
                        "cfg.mpc.fss_prg='auto'; set the same fss_prg_rounds "
                        "on every party"
                    )
            _rnd.set_agreed_tag(kind, fallback[kind])
            logging.info(
                f"PriX: parties resolved cfg.mpc.{kind}='auto' differently "
                f"({sorted(tags)}); using {fallback[kind]!r}"
            )
        else:
            raise RuntimeError(
                f"parties resolved cfg.mpc.{kind} to different PRGs "
                f"{sorted(tags)}; set the same explicit value on every party "
                "(e.g. 'chacha12')"
            )


def _setup_prng():
    """Generate shared random seeds across parties.

    Used to generate pseudo-random sharings of zero (PRZS) without
    communication.
    """
    global generators
    communicator = comm.get()
    rank = communicator.get_rank()
    world_size = communicator.get_world_size()

    # All seeds are 128 bits of OS entropy (never hard-coded): a party's "local"
    # seed is private to it, pairwise PRZS seeds are known only to the two
    # adjacent parties, and the "global" seed is known only to the MPC parties
    # (not to the dealer).
    from prix.random import clear_agreed_tags
    from prix.random import fresh_seed

    clear_agreed_tags()
    if world_size >= 2:
        prev_rank = (rank - 1) % world_size
        next_rank = (rank + 1) % world_size

        # Each party picks the seed it shares with `next_rank` and sends it
        # there; it receives the seed it shares with `prev_rank`. Sends are
        # non-blocking.
        seed_next = fresh_seed()
        communicator.send_obj(seed_next, next_rank)
        seed_prev = bytes(communicator.recv_obj(prev_rank))

        # Global seed: XOR of every party's contribution (exchanged directly
        # between parties, not through a single dealer).
        my_global = fresh_seed()
        for dst in range(world_size):
            if dst != rank:
                communicator.send_obj(my_global, dst)
        seed_global = my_global
        for src in range(world_size):
            if src != rank:
                seed_global = _xor_bytes(
                    seed_global, bytes(communicator.recv_obj(src))
                )
        _agree_prgs(communicator, rank, world_size)
    else:
        seed_prev = seed_next = fresh_seed()
        seed_global = fresh_seed()

    generators["prev"] = PRNGGenerator(seed=seed_prev)
    generators["next"] = PRNGGenerator(seed=seed_next)
    generators["local"] = PRNGGenerator(seed=fresh_seed())
    generators["global"] = PRNGGenerator(seed=seed_global)
    # Static weight ids restart per session (prix.dealer.register_weight).
    dealer.reset_weight_registry()
    if world_size >= 2:
        dealer.check_prg_security()
    from prix.runtime.jit import sync_prng_mode

    sync_prng_mode()


def security_profile():
    """Return the security-relevant settings of this session as a plain dict.

    For benchmarks to store with their results:
      dealer            "online" | "offline" | "files" | "simulated"
      simulated_dealer  True if the insecure simulated dealer
                        (`cfg.mpc.dealer = "simulated"`) provides randomness
      secure            False if any component is insecure (simulated dealer
                        or plaintext TCP between hosts)
      plaintext_transport  True if TCP runs between hosts without TLS
                        (`tls=False`)
      prng              the requested cfg.mpc.prng; prng_effective: resolved tag
      fss_prg           the requested cfg.mpc.fss_prg; fss_prg_effective:
                        resolved tag
      seed_bits         key size of every PRG seed (128)
      aes               AES-NI library info (OpenMP, threads) when available
      runtime           prix.runtime.launcher.runtime_env(): pinning, pools,
                        pools, transport, network emulation of this process
    """
    from prix import random as _rnd
    from prix.diagnostics import ringprobe as _rp
    from prix.fss import fss_prg_tag

    ws = comm.get().get_world_size() if comm.is_initialized() else None
    sim = dealer.simulated_dealer_active(ws)
    prng_eff, fss_eff = _rnd.prng_tag(), fss_prg_tag()
    c_inst = comm.get() if comm.is_initialized() else None
    plain = bool(
        c_inst is not None and getattr(c_inst, "plaintext_multi_host", False)
    )
    tls_verify_rank = (
        bool(getattr(c_inst, "_tls_verify_rank", True))
        if c_inst is not None
        else True
    )
    he_linear = bool(getattr(cfg.mpc, "he_linear", False))
    he_insecure_toy = bool(
        he_linear and getattr(cfg.mpc, "he_allow_insecure_toy", False)
    )
    ring_probe_on = bool(_rp.enabled())
    range_probe_on = bool(_rp.range_enabled())
    from prix.communicator.desync import trace_comm_enabled

    debug_mode = bool(getattr(cfg.debug, "debug_mode", False))
    trace_comm = bool(trace_comm_enabled())
    inproc = bool(c_inst is not None and getattr(c_inst, "inproc", False))
    det_seed = bool(_rnd.deterministic_seed_active())
    plaintext_diff = False
    try:
        from prix.diagnostics import diff as _diff_mod

        plaintext_diff = bool(_diff_mod.is_active())
    except ImportError:
        pass
    return {
        "dealer": dealer.canonical_dealer_mode(),
        "simulated_dealer": bool(sim),
        "plaintext_transport": plain,
        "inproc_transport": inproc,
        "deterministic_seed": det_seed,
        "tls_verify_rank": tls_verify_rank,
        "he_linear": he_linear,
        "he_insecure_toy": he_insecure_toy,
        "ring_probe": ring_probe_on,
        "range_probe": range_probe_on,
        "plaintext_diff": plaintext_diff,
        "debug_mode": debug_mode,
        "trace_comm": trace_comm,
        "secure": not (
            sim
            or plain
            or inproc
            or det_seed
            or not tls_verify_rank
            or he_insecure_toy
            or ring_probe_on
            or range_probe_on
            or plaintext_diff
            or debug_mode
        ),
        "prng": str(getattr(cfg.mpc, "prng", "auto")),
        "prng_effective": prng_eff,
        "fss_prg": str(getattr(cfg.mpc, "fss_prg", "auto")),
        "fss_prg_effective": fss_eff,
        "fss_prg_rounds": int(getattr(cfg.mpc, "fss_prg_rounds", 12))
        if fss_eff.startswith("chacha")
        else None,
        "seed_bits": _rnd.SEED_BITS,
        "world_size": ws,
        "aes": runtime.aes_info(),
        "metal": runtime.metal_info(),
        "runtime": _runtime_env(),
    }


def _runtime_env():
    """Return `prix.runtime.launcher.runtime_env()` process metadata."""
    try:
        from prix.runtime.launcher import runtime_env

        return runtime_env()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _apply_overrides(overrides):
    if not overrides:
        return
    cfg.check_known_keys(overrides)
    for k, v in overrides.items():
        setattr(cfg, k, v)


def _load_config_keeping_opt_ins(cfg_file, overrides=None):
    """Loads `cfg_file`, keeping the caller's explicit opt-ins.

    Presets do not choose the dealer, so loading one must not undo the
    simulated-dealer opt-in (`mpc.simulated_dealer` with `mpc.dealer:
    "simulated"`, as `provenance.use_simulated_dealer()` sets them) made before
    it. Keys named in `overrides` win.
    """
    overrides = overrides or {}
    prev_sim = bool(getattr(cfg.mpc, "simulated_dealer", False))
    prev_dealer = cfg.mpc.get("dealer", None)
    cfg.load_config(cfg_file)
    if prev_sim and "mpc.simulated_dealer" not in overrides:
        cfg.mpc.simulated_dealer = True
        if prev_dealer == "simulated" and "mpc.dealer" not in overrides:
            cfg.mpc.dealer = "simulated"


# Interactive ways to reduce a secret LUT input to its bin index. Anything
# else (in particular a party shifting its own share) is rejected.
LUT_INDEXING_METHODS = _config_module.LUT_INDEXING_MODES
TRUNCATION_METHODS = _config_module.TRUNCATION_MODES


def _check_insecure_settings():
    """Refuse unknown truncation and LUT-indexing settings."""
    from prix.protocol_registry import get_truncation
    from prix.protocol_registry import list_truncations

    truncation = cfg.encoder.get("truncation", None)
    if truncation not in TRUNCATION_METHODS and (
        not isinstance(truncation, str) or get_truncation(truncation) is None
    ):
        valid = (*TRUNCATION_METHODS, *list_truncations())
        raise ValueError(
            f"Unknown encoder.truncation {truncation!r}; expected one of "
            f"{', '.join(valid)}."
        )
    lut_indexing = cfg.encoder.get("lut_indexing", None)
    if lut_indexing not in LUT_INDEXING_METHODS:
        raise ValueError(
            f"Unknown encoder.lut_indexing {lut_indexing!r}; expected one "
            f"of {', '.join(LUT_INDEXING_METHODS)}."
        )


def _check_fss_world_size(world_size):
    """Refuse 2-party-only configurations when world_size exceeds 2 parties."""
    if int(world_size) <= 2:
        return
    from prix.approximations.registry import is_two_party_approximation
    from prix.protocol_registry import is_two_party_comparison
    from prix.protocol_registry import is_two_party_truncation

    uses = []
    if cfg.mpc.get("protocol", "beaver") == "fss":
        uses.append('mpc.protocol: "fss"')
    cmp_name = cfg.mpc.get("cmp", None)
    if cmp_name and is_two_party_comparison(cmp_name):
        uses.append(f'mpc.cmp: "{cmp_name}"')
    if cfg.encoder.get("lut_indexing", None) in ("wave", "sigma"):
        uses.append(f'encoder.lut_indexing: "{cfg.encoder.lut_indexing}"')
    trunc_name = cfg.encoder.get("truncation", None)
    if trunc_name in _config_module.SIGMA_ARS_MODES or (
        trunc_name and is_two_party_truncation(trunc_name)
    ):
        uses.append(f'encoder.truncation: "{trunc_name}"')

    for fn_name, fcfg in cfg.functions.items():
        if isinstance(fcfg, dict) and (
            fcfg.get("method") in ("spline", "fusefss", "bior-wave")
            or is_two_party_approximation(fn_name, fcfg.get("method"))
        ):
            uses.append(f'functions.{fn_name}.method: "{fcfg.get("method")}"')
    if uses:
        raise ValueError(
            "These protocols are 2-party only, but this configuration uses "
            f"them ({', '.join(uses)}) with world_size={int(world_size)}. Use "
            "world_size=2, or choose a mode that supports >2 parties, such as "
            'mode="curl", "crypten", "shaft" or "poly".'
        )


def set_mode(mode, device=None, overrides=None):
    """Switch PriX's MPC approximation backend in one line.

    Supported modes:
      - 'spline': the mode used when none is given; 2-party FSS with 1-round
        full-precision single-DCF degree-1 spline gates for GeLU, SiLU, erf,
        sigmoid, tanh and softmax exp, 2-round exact-grid spline gates for
        reciprocal and inv_sqrt, Wave-indexed first-order spline LUTs for
        the other nonlinearities, 48-bit DPF/DCF comparisons and SIGMA's ARS
        product truncation
      - 'sigma': SIGMA Function Secret Sharing (DPF/DCF comparisons,
        bit-packed B2A, static-weight correlations, 0th-order Haar FSS
        LUTs), f=16 and 64-bit comparisons (published f=12 and 50-bit
        comparisons available via variant 'sigma_paper')
      - 'fusefss': FuseFSS (ICML 2026) DMPF piecewise-polynomial gates for GeLU,
        SiLU, erf, sigmoid, tanh, exp, reciprocal and inv_sqrt on top of 'sigma'
      - 'wave': Wave (PoPETs 2025) 2-round FSS Wavelet Look-Up Tables
        (PyWavelets bior2.2 + deterministic DPF/DCF indexing + Beaver 8-tuple,
        SIGMA's ARS product truncation)
        with PriX's range-extended LayerNorm
      - 'grotto': Grotto (CCS 2023) spline gates: one DPF with prefix parities
        selects the piece over 64-bit inputs, then a sign-corrected product
        (3 rounds per activation, SIGMA's ARS truncation)
      - 'step': PriX's N-party non-FSS preset: continuous bior(5,3) one-hot
        LUTs with exact tails, 2-round Step comparisons,
        Step-ARS truncation and exact LUT indexing
      - 'curl': Curl Wavelet Look-Up Tables (pre-expanded one-hot), 2-round
        Step comparisons (or GMW via `mpc.cmp="gmw"`), Step-ARS truncation
        and exact LUT indexing (variant 'curl_prob': TruncPr)
      - 'poly': PUMA / BOLT / Nimbus-style piecewise low-degree polynomials
        (no LUTs) with 2-round Step comparisons and Step-ARS truncation
        (variant 'poly_prob': TruncPr; PUMA's own approximations are the
        'puma' variant in benchmarks/variants_ablation.py)
      - 'shaft': SHAFT 1-round Fourier activations + constant-round ODE Softmax
        with 2-round Step comparisons and Step-ARS truncation (variant
        'shaft_prob': TruncPr)
      - 'crypten': CrypTen polynomial / Newton-Raphson / limit approximations
        with 2-round Step comparisons, Step-ARS truncation and PriX's softmax
        (variant 'crypten_prob': TruncPr)

    HE linear layers are not a mode: set `mpc.he_linear: True` (through
    `overrides`) on a 2-party preset.

    Inside a running session the correlated-randomness source chosen at
    `prix.init` (dealer mode and simulated-dealer opt-in) cannot change: those
    keys keep their session values.
    """
    in_session = (
        comm.is_initialized()
        and comm.get().get_rank() < comm.get().get_world_size()
    )
    session_keys = (
        "dealer",
        "simulated_dealer",
        "prng",
        "fss_prg",
        "fss_prg_rounds",
    )
    kept = (
        {k: cfg.mpc.get(k, None) for k in session_keys} if in_session else None
    )
    previous = copy.deepcopy(cfg.config)
    try:
        cfg.set_mode(mode)
        _apply_overrides(overrides)
        if in_session:
            for k, v in kept.items():
                if cfg.mpc.get(k, None) != v:
                    logging.info(
                        f"PriX: set_mode({mode!r}) keeps the session's "
                        f"mpc.{k}={v!r}"
                    )
                    setattr(cfg.mpc, k, v)
        _check_insecure_settings()
        if in_session:
            _check_fss_world_size(comm.get().get_world_size())
    except Exception:
        cfg.set_config(previous)
        raise
    if in_session:
        LookupTables(device=device)
    return cfg


@contextlib.contextmanager
def override_mode(mode=None, *, overrides=None, device=None):
    """Temporarily switch MPC preset and/or config overrides in a `with` block.

    Preserves the active session's dealer/PRG settings (matching `set_mode`),
    validates security and world-size invariants, and restores the prior
    configuration on exit. Works cleanly in `prix.run`, `prix.simulate`,
    `prix.diagnostics.breakdown`, and `prix.diagnostics.estimate_cost` for
    mixed-protocol models.
    """
    from prix.diagnostics.cost_model import is_symbolic_mode

    previous = copy.deepcopy(cfg.config)
    in_session = (
        not is_symbolic_mode()
        and comm.is_initialized()
        and comm.get().get_rank() < comm.get().get_world_size()
    )
    session_keys = (
        "dealer",
        "simulated_dealer",
        "prng",
        "fss_prg",
        "fss_prg_rounds",
    )
    kept = (
        {k: cfg.mpc.get(k, None) for k in session_keys} if in_session else None
    )
    try:
        if mode is not None:
            cfg.set_mode(mode)
        if overrides:
            _apply_overrides(overrides)
        if in_session:
            for k, v in kept.items():
                if cfg.mpc.get(k, None) != v:
                    setattr(cfg.mpc, k, v)
        _check_insecure_settings()
        if comm.is_initialized():
            _check_fss_world_size(comm.get().get_world_size())
        if in_session:
            LookupTables(device=device)
        yield cfg
    finally:
        cfg.set_config(previous)
        if in_session:
            LookupTables(device=device)


def init(
    rank=0,
    world_size=1,
    mailbox=None,
    barrier=None,
    device=None,
    cfg_file=None,
    mode=None,
    overrides=None,
    transport=None,
    peers=None,
    tls=None,
    session=None,
    network=None,
    timeout=None,
    cluster=None,
):
    """Initialize PriX runtime and communication backends.

    Loads config, initializes communicator, PRNG generators, Wavelet
    LookupTables, and OnlineDealerClient (if configured).

    Multi-host runs use `transport="tcp"` with `peers`, one "host:port" per
    process in rank order (MPC parties, then the dealer if
    `cfg.mpc.dealer in ("online", "offline")`), and optionally
    `tls={"certfile": ..., "keyfile": ..., "cafile": ...}` for mutually
    authenticated, encrypted channels. The dealer process (`rank == world_size`)
    calls `prix.serve(...)` instead. `network` ("lan", "wan" or
    (latency_ms, bandwidth_mbps)) emulates a network on this process's TCP
    connections (pass it on every process).
    """
    jax.config.update("jax_enable_x64", True)
    if comm.is_initialized():
        have = (comm.get().get_rank(), comm.get().get_world_size())
        if have != (int(rank), int(world_size)):
            raise RuntimeError(
                f"PriX is already initialized as rank {have[0]} of {have[1]} "
                "in this process; call prix.uninit() before initializing rank "
                f"{rank} of {world_size}"
            )
        logging.info(f"Comm is already initialized for rank {rank}")
        return

    if network is not None:
        from prix.communicator.tcp_communicator import network_env

        os.environ.update(network_env(network))

    if mode is not None and cfg_file is None:
        cfg_file = mode

    if cfg_file is not None:
        _load_config_keeping_opt_ins(cfg_file, overrides)
    _apply_overrides(overrides)

    _check_insecure_settings()
    _check_fss_world_size(world_size)
    dealer.set_single_party_session(int(world_size) == 1)
    mode_name = dealer.canonical_dealer_mode(world_size=world_size)
    init_dealer = int(world_size) > 1 and dealer.uses_dealer_process(
        world_size=world_size
    )
    comm._init(
        rank=rank,
        world_size=world_size,
        mailbox=mailbox,
        barrier=barrier,
        init_dealer=init_dealer,
        transport=transport,
        peers=peers,
        tls=tls,
        session=session,
        timeout=timeout,
        cluster=cluster,
    )
    if cfg.communicator.get("verbose", False):
        comm.get().set_verbosity(True)

    rank = comm.get().get_rank()
    if rank < comm.get().get_world_size():
        if device is None and os.environ.get("PRIX_DEVICE"):
            device = os.environ["PRIX_DEVICE"]
        dealer.check_dealer_security(comm.get().get_world_size())
        try:
            _rnd_set_session_device(device)
            from prix.random import _backend_is_cpu
            from prix.runtime.csrc_loader import configure_cpu_malloc

            if _backend_is_cpu():
                configure_cpu_malloc()
            _setup_prng()
            LookupTables(device=device)
            if mode_name == "online" and comm.get().get_world_size() > 1:
                OnlineDealerClient._init(device=device)
        except Exception:
            uninit()
            raise
    else:
        from prix.runtime.csrc_loader import configure_cpu_malloc

        if jax.default_backend() == "cpu":
            configure_cpu_malloc()


def uninit():
    """Tear down the PriX session and reset communicator and PRNG state."""
    from prix.random import clear_agreed_tags

    if comm.is_initialized():
        if comm.get().get_rank() < comm.get().get_world_size():
            OnlineDealerClient.uninit()
            if (
                dealer.canonical_dealer_mode() == "offline"
                and comm.get().dealer_initialized
                and comm.get().get_rank() == 0
            ):
                try:  # releases the offline dealer server
                    comm.get().send_obj(
                        "terminate", comm.get().get_dealer_rank()
                    )
                except Exception:
                    pass
        comm.uninit()
    dealer._DEALER_INSTANCES.clear()
    dealer.reset_dealer_session()
    dealer.reset_weight_registry()
    clear_agreed_tags()
    _rnd_set_session_device(None)
    from prix.he.linear import clear_he_cache

    clear_he_cache()
    distributed.sharding.reset_mesh()
    _autograd.reset_grad_state()


def is_initialized():
    """Return True if the PriX communicator is initialized."""
    return comm.is_initialized()


def serve(
    rank,
    world_size,
    cfg_file=None,
    mode=None,
    dealer=None,
    **comm_kwargs,
):
    """Run the dealer helper process for multi-host deployments.

    Serves the dealer (`rank == world_size` when `cfg.mpc.dealer` is `"online"`
    or `"offline"`). Takes the same transport arguments as `prix.init` (e.g.
    `transport="tcp", peers=[...], tls={...}`) and returns when the MPC parties
    shut down. With `dealer=prix.dealer.Job(...)`, `rank == world_size` is the
    offline dealer instead (`cfg.mpc.dealer = "offline"` on every process).
    """
    import prix.dealer as _dealer_mod

    if int(rank) != int(world_size):
        raise ValueError(
            "prix.serve is for the dealer rank (rank == world_size); "
            "MPC parties call prix.init"
        )
    overrides = comm_kwargs.pop("overrides", None)
    if cfg_file is not None or mode is not None:
        _load_config_keeping_opt_ins(
            cfg_file if cfg_file is not None else mode, overrides
        )
        cfg_file = mode = None
    _apply_overrides(overrides)
    if dealer is not None:
        cfg.mpc.dealer = "offline"
    elif _dealer_mod.canonical_dealer_mode(world_size=world_size) == "offline":
        raise ValueError(
            "cfg.mpc.dealer = 'offline' requires passing "
            "dealer=prix.dealer.Job(...) to prix.serve()"
        )
    dealer_mode = _dealer_mod.canonical_dealer_mode(world_size=world_size)
    if dealer_mode not in ("online", "offline"):
        raise ValueError(
            "prix.serve requires cfg.mpc.dealer in ('online', 'offline'), "
            f"got {dealer_mode!r}"
        )
    init(
        rank,
        world_size,
        cfg_file=None,
        mode=None,
        **comm_kwargs,
    )
    try:
        if dealer is not None:
            OfflineDealerServer(dealer)
        else:
            OnlineDealerServer()
    finally:
        comm.uninit()


def array(*args, **kwargs):
    """Construct a private (secret-shared) `Array`."""
    return Array(*args, **kwargs)


def is_private_array(obj):
    """Return True if `obj` is a PriX `Array`."""
    return isinstance(obj, Array)


def cat(tensors, dim=0, axis=None):
    """Concatenate private arrays along the given dimension."""
    return Array.cat(tensors, dim=dim, axis=axis)


def stack(tensors, dim=0, axis=None):
    """Stack private arrays along a new dimension."""
    return Array.stack(tensors, dim=dim, axis=axis)


def where(condition, input_tensor, other):
    """Select elements from `input_tensor` or `other` based on `condition`."""
    if is_private_array(input_tensor):
        return input_tensor.where(condition, other)
    elif is_private_array(other):
        return other.where(1 - condition, input_tensor)
    elif is_private_array(condition):
        return condition * input_tensor + (1 - condition) * other
    return jnp.where(condition, input_tensor, other)


def rand(*sizes, device=None, ptype=Ptype.arithmetic):
    """Sample a uniformly random private array in [0, 1)."""
    return Array.rand(*sizes, device=device, ptype=ptype)


def zeros(*sizes, device=None, ptype=Ptype.arithmetic):
    """Create a private array filled with zeros."""
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = tuple(sizes[0])
    return Array(
        jnp.zeros(sizes, dtype=jnp.float32), src=0, device=device, ptype=ptype
    )


def ones(*sizes, device=None, ptype=Ptype.arithmetic):
    """Create a private array filled with ones."""
    if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
        sizes = tuple(sizes[0])
    return Array(
        jnp.ones(sizes, dtype=jnp.float32), src=0, device=device, ptype=ptype
    )


def full(size, fill_value, device=None, ptype=Ptype.arithmetic):
    """Create a private array filled with `fill_value`."""
    if isinstance(size, int):
        size = (size,)
    return Array(
        jnp.full(tuple(size), fill_value, dtype=jnp.float32),
        src=0,
        device=device,
        ptype=ptype,
    )


def arange(*args, device=None, ptype=Ptype.arithmetic):
    """Create a 1-D private array of evenly spaced values."""
    return Array(
        jnp.arange(*args, dtype=jnp.float32), src=0, device=device, ptype=ptype
    )


def eye(n, m=None, device=None, ptype=Ptype.arithmetic):
    """Create a 2-D private identity matrix."""
    return Array(
        jnp.eye(n, M=m, dtype=jnp.float32), src=0, device=device, ptype=ptype
    )


def print(*args, in_order=False, dst=0, **kwargs):
    """Print from rank `dst` (default 0) or across all parties in rank order."""
    if not comm.is_initialized():
        builtins.print(*args, **kwargs)
        return
    if in_order:
        for i in range(comm.get().get_world_size()):
            if comm.get().get_rank() == i:
                builtins.print(*args, **kwargs)
            comm.get().barrier()
    elif comm.get().get_rank() == dst:
        builtins.print(*args, **kwargs)


def log(*args, in_order=False, dst=0, level=logging.INFO):
    """Log from rank `dst` (default 0) or across all parties in rank order."""
    if not comm.is_initialized():
        logging.log(level, *args)
        return
    if in_order:
        for i in range(comm.get().get_world_size()):
            if comm.get().get_rank() == i:
                logging.log(level, *args)
            comm.get().barrier()
    elif comm.get().get_rank() == dst:
        logging.log(level, *args)


import prix.models as models  # noqa: E402
import prix.nn as nn  # noqa: E402
from prix.runtime.launcher import InProcLauncher  # noqa: E402
from prix.runtime.launcher import MultiProcessLauncher  # noqa: E402
from prix.runtime.launcher import run  # noqa: E402
from prix.runtime.launcher import run_multiprocess  # noqa: E402
from prix.runtime.launcher import simulate  # noqa: E402

mpc = SimpleNamespace(
    get_dealer=get_dealer,
    set_dealer=set_dealer,
    SimulatedDealer=SimulatedDealer,
    OnlineDealer=OnlineDealer,
    ReplayDealer=ReplayDealer,
    OnlineDealerClient=OnlineDealerClient,
    OnlineDealerServer=OnlineDealerServer,
    OfflineDealerServer=OfflineDealerServer,
    binary=Ptype.binary,
    arithmetic=Ptype.arithmetic,
    run_multiprocess=run_multiprocess,
)

__all__ = [
    "Array",
    "AsyncCommHandle",
    "IgnoreEncodings",
    "InProcLauncher",
    "LookupTables",
    "MultiProcessLauncher",
    "Ptype",
    "RankDesyncError",
    "arange",
    "array",
    "batch_ltz",
    "batch_open",
    "batch_relu",
    "batch_trunc",
    "cat",
    "cfg",
    "comm",
    "dealer",
    "diagnostics",
    "distributed",
    "enable_grad",
    "eye",
    "full",
    "generate_kbit_random_tensor",
    "generators",
    "get_dealer",
    "grad",
    "init",
    "is_private_array",
    "is_grad_enabled",
    "is_initialized",
    "list_approximations",
    "list_comparisons",
    "list_presets",
    "list_truncations",
    "load",
    "load_shares",
    "log",
    "models",
    "mpc",
    "nn",
    "no_grad",
    "ones",
    "open_all",
    "optim",
    "override_mode",
    "print",
    "rand",
    "randn",
    "register_approximation",
    "register_comparison",
    "register_preset",
    "register_truncation",
    "run",
    "run_multiprocess",
    "runtime",
    "save",
    "save_shares",
    "security_profile",
    "set_dealer",
    "set_grad_enabled",
    "set_mode",
    "simulate",
    "stack",
    "testing",
    "uninit",
    "unregister_approximation",
    "unregister_comparison",
    "unregister_preset",
    "unregister_truncation",
    "value_and_grad",
    "where",
    "zeros",
]

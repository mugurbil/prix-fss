#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Provenance for every benchmark result (audit 2027, finding #4/#5/#6/#9/#16).

Every driver stores `variant_env()` inside EACH variant result (not once per
file), computed inside the party process after the preset and all overrides
have been applied, so the record reflects the configuration that actually ran:

  git               `git describe --always --dirty`, full HEAD sha, sha256 of
                    `git diff HEAD`
  cfg / cfg_hash    the fully resolved configuration dict and its sha256
                    (first 16 hex digits)
  prg               effective PRG(s): `prix.security_profile()` when
                    available, else the configured `cfg.mpc.prng` /
                    `cfg.mpc.fss_prg` plus the tag the FSS kernels actually use
                    (`prix.fss._fss_prg_tag()`), marked `verified: False`
  simulated_dealer  True when correlated randomness is expanded locally by both
                    parties from a shared seed (TFP; no key transfer): a cost
                    measurement, NOT a secure execution. Drivers opt in
                    explicitly with `use_simulated_dealer()` (parent process).
  security_profile  `prix.security_profile()` (provider, PRG tags, seed bits,
                    runtime_env)
  runtime_env       `prix.launcher.runtime_env()` (core pinning, thread pools,
                    transport, network)
  host              CPU model (/proc/cpuinfo), nproc, loadavg, core affinity,
                    PRIX_PIN_CORES, XLA_FLAGS, timestamp (UTC), JAX
                    backend/version

`check_load()` aborts a timing run when the 1-minute load average exceeds a
threshold. `assert_consistent()` / `is_secure_prg()` are used by make_tables.py.
"""

import datetime
import functools
import hashlib
import json
import os
import platform
import re
import subprocess
import time

REPO = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

# Effective PRG tags considered cryptographic for the 128-bit target.
# Includes prix's resolved tags (aes128-ni, chacha12, ...) and legacy names.
SECURE_FSS_PRGS = (
    "aes128-ni",
    "chacha12",
    "chacha20",
    "aes128",
    "chacha_12",
    "chacha_20",
)
SECURE_PRNGS = ("aes128-ni", "chacha12", "chacha20", "siphash24", "aes128")

# Cost benchmarks run the SIMULATED dealer on purpose: its online rounds,
# bytes and computation equal a real dealer's (tests/test_security.py checks
# this), preprocessing is reported separately, and it needs no dealer process.
# It provides NO privacy, so it is an explicit opt-in (prix refuses TFP with
# 2+ parties otherwise) and every result records it.
SIMULATED_DEALER_OVERRIDES = {
    "mpc.provider": "TFP",
    "mpc.simulated_dealer": True,
}


# Variant keys renamed since results were committed: old -> new.
LEGACY_VARIANT_KEYS = {"wave_det": "wave"}


def rename_legacy_variants(d):
    """`json.load` object_hook: rename old variant keys in a results file.

    Renames keys of `d` (and entries of a `variants` list) found in
    `LEGACY_VARIANT_KEYS`, keeping their order. A key whose new name is
    already present is left alone.
    """
    if any(k in d for k in LEGACY_VARIANT_KEYS):
        d = {
            (
                LEGACY_VARIANT_KEYS[k]
                if k in LEGACY_VARIANT_KEYS and LEGACY_VARIANT_KEYS[k] not in d
                else k
            ): v
            for k, v in d.items()
        }
    if isinstance(d.get("variants"), list):
        d["variants"] = [
            LEGACY_VARIANT_KEYS.get(v, v) if isinstance(v, str) else v
            for v in d["variants"]
        ]
    return d


def use_simulated_dealer(enable=True):
    """Explicit opt-in to the simulated dealer for a cost benchmark.

    Call in the PARENT process before `prix.run` (the parties are initialised
    from the parent's config and environment; `prix.set_mode` inside a party
    keeps the session's provider). Returns the overrides applied.
    """
    from prix.config import cfg

    if not enable:
        os.environ.pop("PRIX_SIMULATED_DEALER", None)
        return {}
    os.environ["PRIX_SIMULATED_DEALER"] = "1"
    for k, v in SIMULATED_DEALER_OVERRIDES.items():
        cfg[k] = v
    return dict(SIMULATED_DEALER_OVERRIDES)


def _git(*args):
    try:
        return subprocess.run(
            ["git", "-C", REPO, *args],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except Exception:  # noqa: BLE001
        return ""


@functools.lru_cache(maxsize=1)
def git_info():
    """Return `git describe --dirty`, HEAD sha, and uncommitted diff hash."""
    describe = (
        _git("describe", "--always", "--dirty", "--abbrev=12").strip() or None
    )
    head = _git("rev-parse", "HEAD").strip() or None
    diff = _git("diff", "HEAD", "--", ".", ":(exclude)benchmarks/results")
    untracked = [
        p
        for p in _git("ls-files", "--others", "--exclude-standard").splitlines()
        if p.endswith(".py") and not p.startswith("benchmarks/results")
    ]
    return {
        "describe": describe,
        "commit": head,
        "dirty": bool(describe and describe.endswith("-dirty"))
        or bool(diff.strip()),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16]
        if diff.strip()
        else None,
        "untracked_py": untracked[:50],
    }


def code_id(env):
    """Return a string identifying the code version (commit + diff hash)."""
    g = (env or {}).get("git") or {}
    if not g:  # legacy result files
        return str(
            (env or {}).get("git_commit") or (env or {}).get("git") or "unknown"
        )
    rev = g.get("commit") or g.get("describe")
    diff = g.get("diff_sha256") or "clean"
    return f"{rev}+{diff}"


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:  # noqa: BLE001
        pass
    return str(obj)


def resolved_cfg(cfg_obj=None):
    """The fully resolved PriX configuration as a JSON-able dict."""
    if cfg_obj is None:
        from prix.config import cfg as cfg_obj
    return _plain(dict(object.__getattribute__(cfg_obj, "config")))


def cfg_hash(cfg_dict=None, exclude=()):
    """Return 16-hex sha256 of resolved config, dropping `exclude` keys."""
    d = json.loads(
        json.dumps(cfg_dict if cfg_dict is not None else resolved_cfg())
    )
    for key in exclude:
        node, parts = d, key.split(".")
        for p in parts[:-1]:
            node = node.get(p, {}) if isinstance(node, dict) else {}
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[
        :16
    ]


def _effective_prng_tag(prng_name):
    name = str(prng_name).lower()
    if name in ("aes128", "aes_ni", "aes"):
        try:
            from prix.random import _get_aes_lib

            return "aes128" if _get_aes_lib() else "siphash24(aes-unavailable)"
        except Exception:  # noqa: BLE001
            return "unknown"
    if name in ("siphash24", "siphash", "crypto"):
        return "siphash24"
    return name


def prg_info():
    """Return effective PRG metadata from security_profile or cfg."""
    import prix
    from prix.config import cfg

    err = None
    sp = getattr(prix, "security_profile", None)
    if callable(sp):
        try:
            prof = _plain(sp())
            out = {
                "source": "prix.security_profile",
                "verified": True,
                "profile": prof,
            }
            if isinstance(prof, dict):
                out["fss_prg_effective"] = prof.get(
                    "fss_prg_effective", prof.get("fss_prg")
                )
                out["prng_effective"] = prof.get(
                    "prng_effective", prof.get("prng")
                )
                # Whole session: also False under the simulated dealer.
                if "secure" in prof:
                    out["session_secure"] = bool(prof["secure"])
            # `secure` here = the PRGs are cryptographic (what the table guard
            # checks); the simulated dealer is recorded separately
            # (`simulated_dealer`, `session_secure`).
            out["secure"] = _tags_secure(
                out.get("fss_prg_effective"),
                out.get("prng_effective"),
                (prof or {}).get("seed_bits", 128)
                if isinstance(prof, dict)
                else 128,
            )
            return out
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
    mpc = cfg.mpc
    fss_cfg = str(mpc.get("fss_prg", "splitmix64"))
    prng_cfg = str(mpc.get("prng", "splitmix64"))
    try:
        from prix.fss import _fss_prg_tag

        fss_eff = _fss_prg_tag()
    except Exception:  # noqa: BLE001
        fss_eff = fss_cfg.lower() if fss_cfg else "unknown"
    prng_eff = _effective_prng_tag(prng_cfg)
    out = {
        "source": "cfg",
        "verified": False,
        "note": "unverified: prix.security_profile() not available",
        "prng": prng_cfg,
        "fss_prg": fss_cfg,
        "fss_prg_rounds": int(mpc.get("fss_prg_rounds", 12)),
        "fss_prg_effective": fss_eff,
        "prng_effective": prng_eff,
        "secure": fss_eff in SECURE_FSS_PRGS and prng_eff in SECURE_PRNGS,
    }
    if err:
        out["security_profile_error"] = err
    return out


def simulated_dealer():
    """Return True when parties expand correlated randomness locally."""
    import prix
    from prix.config import cfg

    try:
        if prix.comm.is_initialized():
            return bool(prix.security_profile()["simulated_dealer"])
    except Exception:  # noqa: BLE001
        pass
    mpc = cfg.mpc
    return str(mpc.get("provider")).upper() in (
        "TFP",
        "TFP_INSECURE_SIMULATION",
    ) and not bool(mpc.get("dealer", False))


def security_profile():
    """Return `prix.security_profile()` of the session, or None."""
    import prix

    try:
        return (
            _plain(prix.security_profile())
            if prix.comm.is_initialized()
            else None
        )
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def runtime_env():
    """Return the launcher runtime environment metadata."""
    try:
        from prix.launcher import runtime_env as _re

        return _plain(_re())
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def cpu_model():
    """Return the host CPU model name if available."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or None


def cpu_slug():
    """Filesystem-safe CPU name for result file names (finding #5)."""
    s = re.sub(
        r"\(r\)|\(tm\)|cpu|@.*$|processor", "", (cpu_model() or "cpu").lower()
    )
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "cpu"


def host_info():
    """Collect host, CPU, load, environment, and version metadata."""
    try:
        aff = sorted(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        aff = None
    try:
        la = list(os.getloadavg())
    except Exception:  # noqa: BLE001
        la = None
    out = {
        "host": platform.node(),
        "cpu": cpu_model(),
        "nproc": os.cpu_count(),
        "loadavg": la,
        "affinity": aff,
        "n_affinity": len(aff) if aff else None,
        "PRIX_PIN_CORES": os.environ.get("PRIX_PIN_CORES"),
        "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
        "network": {
            k: os.environ[k] for k in os.environ if k.startswith("PRIX_NET")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    try:
        import jax

        out.update({"jax": jax.__version__, "backend": jax.default_backend()})
    except Exception:  # noqa: BLE001
        pass
    try:
        import prix

        out["prix_version"] = getattr(prix, "__version__", None)
    except Exception:  # noqa: BLE001
        pass
    return out


def variant_env(extra=None, include_cfg=True):
    """Build full provenance record inside a party after applying overrides."""
    c = resolved_cfg()
    env = {
        "git": git_info(),
        "cfg_hash": cfg_hash(c),
        "cfg_hash_noprg": cfg_hash(
            c, exclude=("mpc.prng", "mpc.fss_prg", "mpc.fss_prg_rounds")
        ),
        "prg": prg_info(),
        "simulated_dealer": simulated_dealer(),
        "security_profile": security_profile(),
        "runtime_env": runtime_env(),
        **host_info(),
    }
    if include_cfg:
        env["cfg"] = c
    if extra:
        env.update(_plain(extra))
    return env


def check_load(max_load=2.0, ignore=False, what="timing run", wait_s=None):
    """Abort when 1-minute load average exceeds `max_load` (finding #6).

    Waits up to `wait_s` seconds (default: env `PRIX_LOAD_WAIT_S`, else 0)
    for the load to fall first, polling every 15 s, so a run that directly
    follows another (whose load lingers in the 1-minute average) is not
    aborted by it. Nothing is ever measured above `max_load`.
    """
    if wait_s is None:
        wait_s = float(os.environ.get("PRIX_LOAD_WAIT_S", "0") or 0)
    try:
        la = os.getloadavg()[0]
    except Exception:  # noqa: BLE001
        return None
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while la > max_load and not ignore and time.monotonic() < deadline:
        time.sleep(15)
        la = os.getloadavg()[0]
    if la > max_load:
        msg = (
            f"loadavg_1m = {la:.1f} > {max_load} at the start of the {what}; "
            f"timings would be contaminated. Wait, or pass --ignore-load "
            f"(recorded in the result)."
        )
        if not ignore:
            raise SystemExit(msg)
        print("WARNING: " + msg, flush=True)
    return la


# ---------------------------------------------------------------------------
# Checks used by make_tables.py
# ---------------------------------------------------------------------------
def _tags_secure(fss_eff, prng_eff, seed_bits=128):
    return (
        fss_eff in SECURE_FSS_PRGS
        and prng_eff in SECURE_PRNGS
        and int(seed_bits or 0) >= 128
    )


def env_prg_secure(env):
    """Return (secure, effective_tag) from a variant or file env."""
    env = env or {}
    prg = env.get("prg")
    if isinstance(prg, dict):
        prof = prg.get("profile")
        # prix.security_profile(): PRG tags only
        if isinstance(prof, dict) and prof.get("fss_prg_effective"):
            return (
                _tags_secure(
                    prof.get("fss_prg_effective"),
                    prof.get("prng_effective"),
                    prof.get("seed_bits", 128),
                ),
                str(prof.get("fss_prg_effective")),
            )
        return bool(prg.get("secure")), str(prg.get("fss_prg_effective"))
    # Legacy files: only configured FSS PRG was recorded (never Beaver PRNG).
    tag = (
        env.get("fss_prg_effective")
        or env.get("fss_prg")
        or (env.get("config") or {}).get("fss_prg")
        or "splitmix64"
    )
    return False, f"{tag}(legacy,unverified)"


class ProvenanceError(RuntimeError):
    """Raised when benchmark result provenance checks fail."""


def assert_consistent(
    entries, table, allow_insecure_prg=False, allow_mixed=False
):
    """Assert provenance consistency across `(row_key, env)` entries.

    Verifies that the whole table comes from ONE code version (commit + diff
    hash), that every row_key has ONE cfg hash, and (unless
    allow_insecure_prg) that every result used a cryptographic PRG.
    """
    entries = list(entries)
    codes = {code_id(e) for _, e in entries}
    problems = []
    if len(codes) > 1 and not allow_mixed:
        problems.append(f"mixed code versions {sorted(codes)}")
    per_key = {}
    for k, e in entries:
        h = (e or {}).get("cfg_hash")
        per_key.setdefault(k, set()).add(h)
    for k, hs in per_key.items():
        if len(hs) > 1 and not allow_mixed:
            problems.append(
                f"{k}: {len(hs)} different config hashes {sorted(map(str, hs))}"
            )
        if None in hs and not allow_mixed:
            problems.append(
                f"{k}: result without a config hash (legacy file; rerun)"
            )
    if not allow_insecure_prg:
        bad = sorted(
            {
                f"{k}={t}"
                for k, e in entries
                for s, t in [env_prg_secure(e)]
                if not s
            }
        )
        if bad:
            problems.append(
                "insecure/unverified PRG "
                "(pass --allow-insecure-prg to render anyway): "
                + ", ".join(bad[:8])
            )
    if problems:
        raise ProvenanceError(f"[{table}] " + "; ".join(problems))
    return {
        "code": sorted(codes),
        "cfg_hashes": {str(k): sorted(map(str, v)) for k, v in per_key.items()},
    }

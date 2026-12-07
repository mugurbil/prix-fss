#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Provenance for every benchmark result.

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
                    (`prix.fss.fss_prg_tag()`), marked `verified: False`
  simulated_dealer  True when correlated randomness is expanded locally by both
                    parties from a shared seed (`cfg.mpc.dealer = "simulated"`;
                    no key transfer): a cost measurement, NOT a secure
                    execution. Drivers opt in explicitly with
                    `use_simulated_dealer()` (parent process).
  security_profile  `prix.security_profile()` (dealer mode, PRG tags, seed
                    bits, runtime_env)
  runtime_env       `prix.runtime.launcher.runtime_env()` (pinning, pools,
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
# Includes prix's resolved tags (aes128-ni, chacha12, ...) and the benchmark
# drivers' names (aes128, chacha_12, ...).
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
# It provides NO privacy, so it is an explicit opt-in (prix refuses simulated
# dealer with 2+ parties otherwise) and every result records it.
SIMULATED_DEALER_OVERRIDES = {
    "mpc.dealer": "simulated",
    "mpc.simulated_dealer": True,
}


def use_simulated_dealer(enable=True):
    """Explicit opt-in to the simulated dealer for a cost benchmark.

    Call in the PARENT process before `prix.run` (the parties are initialised
    from the parent's config and environment; `prix.set_mode` inside a party
    keeps the session's dealer mode). Returns the overrides applied.
    """
    from prix.config import cfg

    if not enable:
        os.environ.pop("PRIX_SIMULATED_DEALER", None)
        return {}
    os.environ["PRIX_SIMULATED_DEALER"] = "1"
    for k, v in SIMULATED_DEALER_OVERRIDES.items():
        cfg[k] = v
    return dict(SIMULATED_DEALER_OVERRIDES)


# Paths that never affect benchmark execution (manuscripts, docs, outputs).
NON_CODE_PATHS = (
    "benchmarks/results",
    "paper",
    "docs",
    "README.md",
)
_NON_CODE_EXCLUDES = tuple(f":(exclude){p}" for p in NON_CODE_PATHS)


def _is_non_code_path(path):
    return any(path == p or path.startswith(p + "/") for p in NON_CODE_PATHS)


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
    diff = _git("diff", "HEAD", "--", ".", *_NON_CODE_EXCLUDES)
    untracked = [
        p
        for p in _git("ls-files", "--others", "--exclude-standard").splitlines()
        if p.endswith(".py") and not _is_non_code_path(p)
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
    if not isinstance(g, dict) or not g:
        return "unknown"
    rev = g.get("commit") or g.get("describe")
    diff = g.get("diff_sha256") or "clean"
    return f"{rev}+{diff}"


@functools.lru_cache(maxsize=128)
def _code_tree_hash(commit):
    """Return 16-hex sha256 of `commit`'s tree excluding NON_CODE_PATHS."""
    if not commit:
        return None
    try:
        res = subprocess.run(
            ["git", "-C", REPO, "ls-tree", "-r", commit],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:  # noqa: BLE001
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    lines = [
        line
        for line in res.stdout.splitlines()
        if "\t" in line and not _is_non_code_path(line.split("\t", 1)[1])
    ]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


@functools.lru_cache(maxsize=128)
def _diff_is_non_code_only(commit, diff_sha256):
    """Return True if `(commit, diff_sha256)` matches a non-code commit."""
    base_tree = _code_tree_hash(commit)
    if not base_tree or not diff_sha256:
        return False
    try:
        res = subprocess.run(
            [
                "git",
                "-C",
                REPO,
                "rev-list",
                "--reverse",
                "--ancestry-path",
                f"{commit}..HEAD",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:  # noqa: BLE001
        return False
    if res.returncode != 0:
        return False
    for desc in res.stdout.splitlines()[:50]:
        desc = desc.strip()
        if not desc or _code_tree_hash(desc) != base_tree:
            continue
        diff_out = _git(
            "diff",
            commit,
            desc,
            "--",
            ".",
            ":(exclude)benchmarks/results",
        )
        if (
            diff_out.strip()
            and hashlib.sha256(diff_out.encode()).hexdigest()[:16]
            == diff_sha256
        ):
            return True
    return False


def _canonical_code_id(env):
    """Return canonical tree ID if commit/diff touch only NON_CODE_PATHS."""
    raw = code_id(env)
    g = (env or {}).get("git") or {}
    if not isinstance(g, dict) or not g:
        return raw
    commit = g.get("commit")
    diff = g.get("diff_sha256")
    tree = _code_tree_hash(commit)
    if not tree:
        return raw
    if not diff or _diff_is_non_code_only(commit, diff):
        return f"tree:{tree}"
    return raw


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
    return _plain(dict(cfg_obj._active_config()))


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
    if name in ("aes128", "aes128-ni", "aes"):
        try:
            from prix.runtime.csrc_loader import _get_aes_lib

            return "aes128" if _get_aes_lib() else "siphash24(aes-unavailable)"
        except Exception:  # noqa: BLE001
            return "unknown"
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
    fss_cfg = str(mpc.get("fss_prg", "auto"))
    prng_cfg = str(mpc.get("prng", "auto"))
    try:
        from prix.fss import fss_prg_tag

        fss_eff = fss_prg_tag()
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
    return str(mpc.get("dealer", "online")).strip().lower() == "simulated"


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
        from prix.runtime.launcher import runtime_env as _re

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
    if platform.system() == "Darwin":
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            if brand:
                return brand
        except Exception:  # noqa: BLE001
            pass
    return platform.processor() or None


def cpu_slug():
    """Filesystem-safe CPU name for result file names."""
    s = re.sub(
        r"\(r\)|\(tm\)|cpu|@.*$|processor", "", (cpu_model() or "cpu").lower()
    )
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "cpu"


def _rocm_gpu_model():
    """Return the first visible AMD ROCm GPU product name, or None."""
    try:
        raw = subprocess.run(
            ["amd-smi", "static", "--asic", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if raw.returncode == 0 and raw.stdout.strip():
            data = json.loads(raw.stdout)
            items = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(items, list):
                for entry in items:
                    asic = entry.get("asic") if isinstance(entry, dict) else {}
                    if not isinstance(asic, dict):
                        continue
                    for key in ("market_name", "name", "asic_name"):
                        val = str(asic.get(key) or "").strip()
                        if val and val.lower() not in ("n/a", "unknown"):
                            return val
    except Exception:  # noqa: BLE001
        pass
    try:
        raw = subprocess.run(
            ["rocm-smi", "--showproductname", "--csv"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if raw.returncode == 0 and raw.stdout.strip():
            import csv

            rows = [
                row
                for row in csv.reader(raw.stdout.splitlines())
                if any(cell.strip() for cell in row)
            ]
            if len(rows) >= 2:
                headers = [h.strip().lower() for h in rows[0]]
                cols = [c.strip() for c in rows[1]]
                for want in ("card series", "card model", "market name"):
                    if want in headers:
                        idx = headers.index(want)
                        if idx < len(cols) and cols[idx]:
                            val = cols[idx].strip().strip('"')
                            if val and val.lower() not in ("n/a", "unknown"):
                                return val
                if len(cols) >= 2 and cols[1]:
                    val = cols[1].strip().strip('"')
                    if val and val.lower() not in ("n/a", "unknown"):
                        return val
    except Exception:  # noqa: BLE001
        pass
    return None


def _cuda_gpu_model():
    """Return the first visible NVIDIA CUDA GPU name, or None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def gpu_model(prefer=None):
    """Return the first visible NVIDIA CUDA or AMD ROCm GPU name, or None."""
    pref = (str(prefer).lower().split(":", 1)[0]) if prefer else None
    if pref == "rocm":
        name = _rocm_gpu_model()
        if name:
            return name
    elif pref == "cuda":
        name = _cuda_gpu_model()
        if name:
            return name
    else:
        name = _cuda_gpu_model() or _rocm_gpu_model()
        if name:
            return name
    return None


def gpu_slug(prefer=None):
    """Filesystem-safe GPU name for result file names."""
    name = gpu_model(prefer=prefer)
    if not name:
        pref = (str(prefer).lower().split(":", 1)[0]) if prefer else None
        return pref if pref in ("cuda", "rocm") else "gpu"
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "gpu"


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

        backend = jax.default_backend()
        devs = jax.devices()
        out.update({"jax": jax.__version__, "backend": backend})
        if backend != "cpu" and devs:
            out["device_kind"] = str(getattr(devs[0], "device_kind", backend))
            out["n_devices"] = len(devs)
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
    """Abort when 1-minute load average exceeds `max_load`.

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
    return False, "unrecorded"


class ProvenanceError(RuntimeError):
    """Raised when benchmark result provenance checks fail."""


def assert_consistent(entries, table):
    """Assert provenance consistency across `(row_key, env)` entries.

    Verifies that the whole table comes from ONE code version (commit + diff
    hash), that every row_key has ONE cfg hash, and that every result used a
    cryptographic PRG.
    """
    entries = list(entries)
    codes = {code_id(e) for _, e in entries}
    problems = []
    if len(codes) > 1:
        canonical = {_canonical_code_id(e) for _, e in entries}
        if len(canonical) > 1:
            problems.append(f"mixed code versions {sorted(codes)}")
    per_key = {}
    for k, e in entries:
        h = (e or {}).get("cfg_hash")
        per_key.setdefault(k, set()).add(h)
    for k, hs in per_key.items():
        if len(hs) > 1:
            problems.append(
                f"{k}: {len(hs)} different config hashes {sorted(map(str, hs))}"
            )
        if None in hs:
            problems.append(f"{k}: result without a config hash (rerun)")
    bad = sorted(
        {
            f"{k}={t}"
            for k, e in entries
            for s, t in [env_prg_secure(e)]
            if not s
        }
    )
    if bad:
        problems.append("insecure/unverified PRG: " + ", ".join(bad[:8]))
    if problems:
        raise ProvenanceError(f"[{table}] " + "; ".join(problems))
    return {
        "code": sorted(codes),
        "cfg_hashes": {str(k): sorted(map(str, v)) for k, v in per_key.items()},
    }

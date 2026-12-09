"""Provenance and result files for official third-party baselines.

Stdlib only: every baseline venv imports it.

A number labelled with another system's name must come from that system's own
code at a pinned commit, unmodified.  ``artifact_meta`` records what is needed
to check that, and ``official_problems`` is the rule that
``benchmarks/tables_baselines.py`` applies before a result can reach a table.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time

REQUIRED_META = (
    "system",
    "commit",
    "tree_clean",
    "lock_sha256",
    "threat_model",
    "ring",
    "frac_bits",
    "provider",
    "host_cpu",
    "timestamp_utc",
)


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", path, *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def tree_is_clean(path, paths=()):
    """Return whether a clone is unmodified with no stray source files.

    ``paths`` limits the check when an upstream build legitimately writes
    elsewhere in its own tree (SCI's CMake does).
    """
    return (
        _git(path, "status", "--porcelain", *(["--", *paths] if paths else []))
        == ""
    )


def lock_sha256():
    """Hash of the exact package versions of the running venv."""
    pkgs = sorted(
        f"{d.metadata['Name'].lower()}=={d.version}"
        for d in importlib.metadata.distributions()
    )
    return hashlib.sha256("\n".join(pkgs).encode()).hexdigest()


def host_cpu():
    """Return the host CPU model name."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def artifact_meta(
    system,
    clone,
    threat_model,
    ring,
    frac_bits,
    provider,
    clean_paths=(),
    overrides=None,
    notes=None,
    commit=None,
):
    """Return the metadata for one run.

    ``clone`` is the upstream checkout; for a wheel pass ``clone=None`` and
    ``commit`` (the wheel's version), since an installed wheel has no working
    tree to dirty.
    """
    return {
        "system": system,
        "commit": _git(clone, "rev-parse", "HEAD") if clone else commit,
        "tree_clean": tree_is_clean(clone, clean_paths) if clone else True,
        "lock_sha256": lock_sha256(),
        "threat_model": threat_model,
        "ring": ring,
        "frac_bits": frac_bits,
        "provider": provider,
        "overrides": overrides or {},
        "host_cpu": host_cpu(),
        "cores": os.cpu_count(),
        "python": platform.python_version(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": notes,
    }


def official_problems(meta, allowed_overrides=("mpc.provider",)):
    """Return why a result may not be shown as ``meta['system']`` itself.

    An empty list means it may.
    """
    problems = [
        f"missing {k}" for k in REQUIRED_META if meta.get(k) in (None, "")
    ]
    if meta.get("tree_clean") is not True:
        problems.append("upstream tree was modified")
    extra = sorted(set(meta.get("overrides") or {}) - set(allowed_overrides))
    if extra:
        problems.append(f"settings changed from upstream: {', '.join(extra)}")
    return problems


def check_load(max_load, wait_s=None):
    """Abort on a loaded host, waiting up to ``wait_s`` seconds first."""
    if not max_load or max_load <= 0:
        return None
    if wait_s is None:
        wait_s = float(os.environ.get("PRIX_LOAD_WAIT_S", "0") or 0)
    try:
        la = os.getloadavg()[0]
    except Exception:  # noqa: BLE001
        return None
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while la > max_load and time.monotonic() < deadline:
        time.sleep(15)
        la = os.getloadavg()[0]
    if la > max_load:
        raise SystemExit(
            f"load average {la:.1f} is above --max-load {max_load}"
        )
    return la


_TRUE = ("1", "true", "yes", "on")


def plan_cpu_sets(
    n_procs, pin_cores=None, cores_per_process=None, available=None
):
    """Return disjoint CPU sets for ``n_procs`` local processes, or None."""
    if pin_cores is None:
        pin_cores = os.environ.get("PRIX_PIN_CORES", "")
    if isinstance(pin_cores, str):
        requested = pin_cores.strip().lower() in _TRUE
    else:
        requested = bool(pin_cores)
    if not requested:
        return None
    if available is None:
        if not hasattr(os, "sched_getaffinity"):
            return None
        available = os.sched_getaffinity(0)
    cpus = sorted(available)
    if len(cpus) < n_procs:
        raise ValueError(
            f"core pinning: {len(cpus)} CPUs available for {n_procs} processes"
        )
    per = len(cpus) // n_procs
    cap = cores_per_process or int(
        os.environ.get("PRIX_PIN_CORES_PER_PROCESS", "0") or 0
    )
    if cap > 0:
        per = min(per, int(cap))
    return [cpus[i * per : (i + 1) * per] for i in range(n_procs)]


def write_variant(path, variant, meta, ops=None, models=None):
    """Merge one variant into a cost result file.

    The file holds ``{"variants": {variant: {"meta", "ops", "models"}}}``.
    """
    data = {"variants": {}}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data["variants"][variant] = {
        "meta": meta,
        "ops": ops or {},
        "models": models or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return data

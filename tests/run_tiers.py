#!/usr/bin/env python3
"""Tiered test runner. Each test file runs in its own pytest process.

    changed   ALWAYS + files relevant to the diff against --base, slow off
    quick     every file, slow tests off
    full      every file, slow tests on

The selection is fail-safe: a path no rule knows, or a base git cannot diff
against, selects every file. A file that exceeds --timeout is killed and
reported as failed, with stacks, instead of hanging the run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import glob
import os
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = "*"

# Pin security and validity invariants and the runner itself on every change.
ALWAYS = {"benchmarks", "numerics", "security", "tiers"}

# What a change to the protocol stack can break anywhere. test_dealer, test_moe,
# and the model tests are left out on purpose (the slowest files): the narrower
# rules below pull them in.
CORE = {
    "autograd",
    "fss_opt",
    "encoder",
    "fused",
    "integration",
    "mode_ranges",
    "numerics",
    "onehot",
    "bundles",
    "prix",
    "process",
    "properties",
    "regressions",
    "runtime",
    "security",
    "spline",
}
MODELS = {
    "autograd",
    "feature_matrix",
    "from_jax",
    "glue_models",
    "inkling",
    "interop",
    "moe",
    "roadmap_features",
    "sharded",
    "training",
}

# Paths that cannot change behaviour under test.
IGNORED = [
    "docs/*",
    "paper/*",
    "*.md",
    "LICENSE",
    "prix.png",
    ".gitignore",
    "Dockerfile",
    ".dockerignore",
]

# (glob, test files). Every matching rule contributes; unmatched selects all.
RULES = [
    ("prix/__init__.py", CORE | {"metal"}),
    ("prix/array.py", CORE),
    ("prix/approximations/*", CORE),
    ("prix/circuit.py", CORE),
    ("prix/comparisons.py", CORE | {"onehot"}),
    ("prix/onehot/*", CORE | {"onehot"}),
    ("prix/encoder.py", CORE | {"metal"}),
    ("prix/fss/*", CORE | {"grotto", "metal"}),
    ("prix/protocols.py", CORE),
    ("prix/random.py", CORE | {"metal"}),
    ("prix/tensor_ops.py", CORE),
    ("prix/csrc/*", CORE | {"metal"}),
    ("prix/config/*", CORE),
    ("prix/runtime/*", CORE | {"async_comm", "devices", "metal"}),
    ("prix/ring.py", CORE | {"matmul", "dealer", "metal"}),
    (
        "prix/dealer/*",
        CORE
        | {
            "dealer",
            "grotto",
            "matmul",
            "profiling",
            "feature_matrix",
            "training",
        },
    ),
    # FSS comparisons, Wave gates, OneHot and the GMW B2A all reveal bits here.
    ("prix/communicator/bits.py", CORE | {"grotto", "metal", "onehot"}),
    (
        "prix/communicator/*",
        {
            "async_comm",
            "chunking_network",
            "integration",
            "onehot",
            "process",
            "runtime",
            "tcp",
        },
    ),
    ("prix/he/*", {"he"}),
    (
        "prix/models/*",
        {
            "baselines",
            "fss_opt",
            "glue_models",
            "inkling",
            "moe",
            "prix",
            "regressions",
        },
    ),
    ("prix/nn/*", CORE | MODELS),
    ("prix/nn/experimental/*", {"pipeline", "regressions", "roadmap_features"}),
    ("prix/optim/*", {"autograd", "training"}),
    ("prix/autograd/*", {"autograd", "training", "feature_matrix"}),
    ("prix/distributed/*", {"devices", "pipeline", "runtime", "sharded"}),
    ("prix/diagnostics/*", {"bundles", "integration", "profiling", "runtime"}),
    (
        "benchmarks/variants_ablation.py",
        {"spline", "grotto", "numerics", "onehot"},
    ),
    ("benchmarks/*", {"process", "baselines", "inkling", "regressions"}),
    ("baselines/*", {"baselines"}),
    ("examples/*", set()),
    (".github/*", set()),
    ("Makefile", set()),
    ("tests/conftest.py", set()),
    ("tests/run_tiers.py", set()),
]


def all_tests():
    paths = glob.glob(os.path.join(ROOT, "tests", "test_*.py"))
    return {os.path.basename(p)[len("test_") : -len(".py")] for p in paths}


def select(changed):
    """Test names to run for changed repo-relative paths: ALWAYS + rules."""
    known = all_tests()
    selected = set(ALWAYS)
    for path in changed:
        if any(fnmatch.fnmatch(path, g) for g in IGNORED):
            continue
        if fnmatch.fnmatch(path, "tests/test_*.py"):
            selected.add(
                os.path.basename(path)[len("test_") : -len(".py")]
            )  # a deleted one is dropped below
            continue
        rules = [
            tests for pattern, tests in RULES if fnmatch.fnmatch(path, pattern)
        ]
        if not rules:
            print(f"run_tiers: no rule for {path}: selecting every test file")
            return known
        selected.update(*rules)
    return selected & known


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def changed_files(base):
    """Paths changed since `base` (default: fork point from origin/main),
    including the working tree and untracked files. Returns None when git
    cannot tell, which the caller treats as 'everything changed'."""
    try:
        if not base:
            try:
                base = _git("merge-base", "HEAD", "origin/main").strip()
            except subprocess.CalledProcessError:
                base = "HEAD"
        diff = _git("diff", "--name-only", "--no-renames", base)
        untracked = _git("ls-files", "--others", "--exclude-standard")
    except (subprocess.CalledProcessError, OSError) as e:
        print(
            f"run_tiers: cannot diff against {base!r} ({e}): "
            "selecting every test file"
        )
        return None
    return sorted(set(diff.split("\n") + untracked.split("\n")) - {""})


def run_file(name, timeout, env):
    """Run one test file in its own session so a timeout kills its children."""
    path = os.path.join("tests", f"test_{name}.py")
    # Dump stacks shortly before the kill, so a hang reports where it hung.
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        path,
        "-q",
        "-o",
        f"faulthandler_timeout={max(1, int(timeout * 0.9))}",
    ]
    start = time.time()
    with tempfile.TemporaryFile("w+") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = "timeout"
        finally:
            try:
                os.killpg(
                    proc.pid, signal.SIGKILL
                )  # also reaps leftovers after a normal exit
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        log.seek(0)
        return name, code, time.time() - start, log.read()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("tier", choices=["changed", "quick", "full"])
    parser.add_argument(
        "--base",
        help="git ref to diff against (changed tier); default: origin/main",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the selection and exit"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, (os.cpu_count() or 1) // 4),
        help="test files run at once",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="seconds allowed per test file",
    )
    args = parser.parse_args(argv)

    if args.tier == "changed":
        changed = changed_files(args.base)
        names = all_tests() if changed is None else select(changed)
    else:
        names = all_tests()
    names = sorted(names)
    if args.list:
        print("\n".join(f"tests/test_{n}.py" for n in names))
        return 0

    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    if env.get("JAX_PLATFORMS") == "cpu":
        env.setdefault("CUDA_VISIBLE_DEVICES", "")
    # `import prix` caches compiled kernels in ~/.cache/prix/jax.
    env.setdefault("PRIX_SLOW_TESTS", "1" if args.tier == "full" else "0")

    print(
        f"run_tiers: {args.tier}: {len(names)} files, {args.jobs} at a time, "
        f"slow tests {env['PRIX_SLOW_TESTS']}"
    )
    start, failed = time.time(), []
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_file, n, args.timeout, env) for n in names]
        for future in futures:
            name, code, seconds, output = future.result()
            print(
                f"{'ok  ' if code == 0 else 'FAIL'} test_{name} {seconds:.0f}s",
                flush=True,
            )
            if code != 0:
                failed.append(name)
                print(output)
    minutes = (time.time() - start) / 60
    print(
        f"run_tiers: {len(names) - len(failed)}/{len(names)} files passed "
        f"in {minutes:.1f} min"
    )
    if failed:
        print("failed: " + " ".join(f"tests/test_{n}.py" for n in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

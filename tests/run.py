#!/usr/bin/env python3
"""Test runner. Each test file runs in its own pytest process.

A file that exceeds --timeout is killed and reported as failed, with stacks,
instead of hanging the run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def all_tests():
    paths = glob.glob(os.path.join(ROOT, "tests", "test_*.py"))
    return sorted(
        os.path.basename(p)[len("test_") : -len(".py")] for p in paths
    )


def _resolve_names(files):
    if not files:
        return all_tests()
    names = []
    for f in files:
        base = os.path.basename(f)
        if base.startswith("test_") and base.endswith(".py"):
            base = base[len("test_") : -len(".py")]
        names.append(base)
    return names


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
    parser.add_argument(
        "files",
        nargs="*",
        help="specific test files or names to run (default: every test file)",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the test files and exit"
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

    names = _resolve_names(args.files)
    if args.list:
        print("\n".join(f"tests/test_{n}.py" for n in names))
        return 0

    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    if env.get("JAX_PLATFORMS") == "cpu":
        env.setdefault("CUDA_VISIBLE_DEVICES", "")
        env.setdefault("ROCR_VISIBLE_DEVICES", "")

    print(f"tests/run.py: {len(names)} files, {args.jobs} at a time")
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
        f"tests/run.py: {len(names) - len(failed)}/{len(names)} files passed "
        f"in {minutes:.1f} min"
    )
    if failed:
        print("failed: " + " ".join(f"tests/test_{n}.py" for n in failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

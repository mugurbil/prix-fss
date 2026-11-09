#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Colab GPU setup for the benchmark notebooks.

Installs PriX and a JAX whose CUDA plugin matches the driver, and optionally
the CrypTen baseline:

    !git clone -q https://github.com/mugurbil/prix.git /content/prix
    !python /content/prix/examples/colab_setup.py [--crypten] [--shaft]

Colab preinstalls JAX with one CUDA plugin; a plugin whose version differs from
jaxlib's is silently ignored and leaves JAX on the CPU, so all JAX CUDA plugins
are removed and the one for the driver's CUDA major version is installed.
``--crypten`` clones jimouris/curl, the PyTorch Curl / CrypTen baseline, and
installs its dependencies; ``--shaft`` additionally clones andeskyl/SHAFT.
"""

import glob
import re
import shutil
import site
import subprocess
import sys


def sh(cmd):
    """Echo and run a shell command with check=True."""
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def _gpu_ok():
    check = "import jax; assert jax.default_backend() == 'gpu'"
    return (
        subprocess.run(
            [sys.executable, "-c", check], capture_output=True
        ).returncode
        == 0
    )


def _numpy_pin():
    # jax>=0.12 requires numpy>=2.2 while Colab's preinstalled numba requires
    # numpy<2.3; pinning numpy>=2.2,<2.3 satisfies both.
    check = (
        "import numpy as np; "
        "v = tuple(int(x) for x in np.__version__.split('.')[:2]); "
        "assert v < (2, 3)"
    )
    return (
        ""
        if subprocess.run(
            [sys.executable, "-c", check], capture_output=True
        ).returncode
        == 0
        else ' "numpy>=2.2,<2.3"'
    )


def main():
    """Install PriX, matching JAX CUDA plugins, and optional CrypTen deps."""
    crypten = "--crypten" in sys.argv
    shaft = "--shaft" in sys.argv
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    m = re.search(r"CUDA Version: (\d+)", out)
    extra = f"cuda{m.group(1)}" if m and int(m.group(1)) >= 13 else "cuda12"
    print(f"driver CUDA {m.group(1) if m else '?'} -> jax[{extra}]")
    if crypten:
        sh(
            "if [ -d /content/curl ]; then git -C /content/curl pull -q; "
            "else git clone -q https://github.com/jimouris/curl.git "
            "/content/curl; fi"
        )
        if shaft:
            sh(
                "if [ -d /content/prix/baselines/third_party/shaft ]; then "
                "git -C /content/prix/baselines/third_party/shaft pull -q; "
                "else git clone -q https://github.com/andeskyl/SHAFT.git "
                "/content/prix/baselines/third_party/shaft; fi"
            )
        sh(
            f"pip install -q{_numpy_pin()} onnx onnxruntime omegaconf "
            "pandas scikit-learn future"
        )
    sh(f"pip install -q{_numpy_pin()} -e /content/prix")
    if not _gpu_ok():
        for p in (
            "jax-cuda12-plugin",
            "jax-cuda12-pjrt",
            "jax-cuda13-plugin",
            "jax-cuda13-pjrt",
        ):
            subprocess.run(
                f"pip uninstall -q -y {p}", shell=True, capture_output=True
            )
        unused = "xla_cuda13" if extra == "cuda12" else "xla_cuda12"
        for sp in set(site.getsitepackages() + [site.getusersitepackages()]):
            for d in glob.glob(f"{sp}/jax_plugins/{unused}") + glob.glob(
                f"{sp}/jax_{unused.replace('xla_', '')}_p*"
            ):
                shutil.rmtree(d, ignore_errors=True)  # not pip-managed on Colab
        sh(f'pip install -q -U "jax[{extra}]" "numpy>=2.2,<2.3"')
    check = (
        'import jax; print("JAX", jax.__version__, jax.devices()); '
        'assert jax.default_backend() == "gpu"'
    )
    sh(f"{sys.executable} -c '{check}'")


if __name__ == "__main__":
    main()

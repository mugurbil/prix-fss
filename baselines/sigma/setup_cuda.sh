#!/usr/bin/env bash
# Build SIGMA (GPU-MPC/experiments/sigma, PoPETs'24) on a CUDA host.  CANNOT run on the PriX CPU host.
#
#   CUDA_VERSION=11.7 GPU_ARCH=86 bash baselines/sigma/setup_cuda.sh [--correctness]
#
# GPU-MPC now lives inside mpc-msri/EzPC (github.com/mpc-msri/GPU-MPC returns 404).  This script
#  1. sparse-clones EzPC at a pinned commit (GPU-MPC/ only) into baselines/third_party/ezpc,
#  2. initialises the GPU-MPC submodules (CUTLASS, SEAL for sytorch's SCI dependency),
#  3. builds CUTLASS + sytorch exactly as GPU-MPC/setup.sh does, but without sudo / apt, without the
#     Orca CIFAR download, and without the pip install of matplotlib,
#  4. runs `make sigma` (or `make sigma_correctness` with --correctness, which adds the embedding
#     LayerNorm used by the weight export and is needed for real-weight runs).
# Upstream tested: Ubuntu 20.04, CUDA 11.7, CMake 3.27.2, g++-9, CUTLASS 2.11.
# System packages it needs (install yourself): g++-9 cmake>=3.17 make libssl-dev libgmp-dev libmpfr-dev
# libeigen3-dev, NVIDIA driver + CUDA toolkit at /usr/local/cuda-$CUDA_VERSION.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

EZPC_COMMIT="${EZPC_COMMIT:-f24bf3e022dde3493cf0ffe3ebd92dd73936b734}"
TARGET=sigma
[[ "${1:-}" == "--correctness" ]] && TARGET=sigma_correctness

if [[ -n "${NVCC_PATH:-}" && -x "$NVCC_PATH" ]]; then
  :
elif [[ -n "${CUDA_VERSION:-}" && -x "/usr/local/cuda-$CUDA_VERSION/bin/nvcc" ]]; then
  NVCC_PATH="/usr/local/cuda-$CUDA_VERSION/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_PATH="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_PATH="/usr/local/cuda/bin/nvcc"
else
  echo "[sigma] ERROR: nvcc not found; install CUDA Toolkit (or run bash baselines/sigma/setup_cpu.sh on CPU-only hosts)" >&2
  exit 1
fi
export NVCC_PATH

if [[ -z "${CUDA_VERSION:-}" ]]; then
  CUDA_VERSION="$("$NVCC_PATH" --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
fi
: "${CUDA_VERSION:?could not detect CUDA_VERSION from $NVCC_PATH; set CUDA_VERSION explicitly}"

if [[ -z "${GPU_ARCH:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.[:space:]')"
fi
: "${GPU_ARCH:?set GPU_ARCH, e.g. 75 (T4), 80 (A100), 86 (A10/A40/RTX30), 89 (L4), 90 (H100)}"
command -v nvidia-smi >/dev/null || echo "WARNING: nvidia-smi not found; SIGMA needs an NVIDIA GPU at run time" >&2

need_cmake=1
if command -v cmake >/dev/null 2>&1; then
  if python3 -c '
import re, subprocess, sys
out = subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0]
m = re.search(r"(\d+)\.(\d+)", out)
sys.exit(0 if m and (int(m.group(1)), int(m.group(2))) >= (3, 24) else 1)
'; then
    need_cmake=0
  fi
fi
if [[ "$need_cmake" == "1" ]]; then
  ensure_uv
  CMAKE_VENV="$TP/cmake-venv"
  if [[ ! -x "$CMAKE_VENV/bin/cmake" ]]; then
    "$UV" venv "$CMAKE_VENV"
    "$UV" pip install --python "$CMAKE_VENV/bin/python" "cmake>=3.27"
  fi
  export PATH="$CMAKE_VENV/bin:$PATH"
fi

if [[ ! -f /usr/include/eigen3/Eigen/Dense ]]; then
  EIGEN_ROOT="$TP/sigma-deps/root"
  if [[ ! -d "$EIGEN_ROOT/usr/include/eigen3/Eigen" ]]; then
    echo "[sigma] fetching rootless libeigen3-dev into $EIGEN_ROOT"
    mkdir -p "$TP/sigma-deps/debs" "$EIGEN_ROOT"
    (cd "$TP/sigma-deps/debs" && apt-get download libeigen3-dev >/dev/null && dpkg-deb -x libeigen3-dev*.deb "$EIGEN_ROOT")
  fi
  export CPATH="$EIGEN_ROOT/usr/include/eigen3:$EIGEN_ROOT/usr/include:${CPATH:-}"
fi

clone_pinned https://github.com/mpc-msri/EzPC.git "$TP/ezpc" "$EZPC_COMMIT" GPU-MPC
cd "$TP/ezpc"
git submodule update --init --recursive -- GPU-MPC/ext/cutlass GPU-MPC/ext/sytorch/ext/sci/extern/SEAL
G="$TP/ezpc/GPU-MPC"
CUDA_TOOLKIT_ROOT="$(dirname "$(dirname "$NVCC_PATH")")"

echo "[sigma] building CUTLASS (arch $GPU_ARCH)"
mkdir -p "$G/ext/cutlass/build" && cd "$G/ext/cutlass/build"
cmake .. -DCUTLASS_NVCC_ARCHS="$GPU_ARCH" -DCMAKE_CUDA_COMPILER_WORKS=1 -DCMAKE_CUDA_COMPILER="$NVCC_PATH" \
  -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=OFF -DCUTLASS_ENABLE_PROFILER=OFF
make -j"$(nproc)"

echo "[sigma] building sytorch"
mkdir -p "$G/ext/sytorch/build" && cd "$G/ext/sytorch/build"
cmake -DCMAKE_INSTALL_PREFIX=./install -DCMAKE_BUILD_TYPE=Release ../ -DCUDAToolkit_ROOT="$CUDA_TOOLKIT_ROOT"
make sytorch -j"$(nproc)"

echo "[sigma] make $TARGET (NVCC=$NVCC_PATH, arch=$GPU_ARCH)"
cd "$G"
make "$TARGET" CXX="$NVCC_PATH" CUDA_VERSION="$CUDA_VERSION" GPU_ARCH="$GPU_ARCH"
mkdir -p "$G/experiments/sigma/output/P0" "$G/experiments/sigma/output/P1"
echo "[sigma] built $G/experiments/sigma/sigma ($TARGET).  Next: baselines/sigma/launch_sigma.sh"

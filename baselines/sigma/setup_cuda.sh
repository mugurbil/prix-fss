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
: "${CUDA_VERSION:?set CUDA_VERSION, e.g. 11.7}"
: "${GPU_ARCH:?set GPU_ARCH, e.g. 86 (A10/A40/RTX30), 80 (A100), 75 (T4), 89 (L4), 90 (H100)}"
TARGET=sigma
[[ "${1:-}" == "--correctness" ]] && TARGET=sigma_correctness

export NVCC_PATH="/usr/local/cuda-$CUDA_VERSION/bin/nvcc"
[[ -x "$NVCC_PATH" ]] || { echo "nvcc not found at $NVCC_PATH" >&2; exit 1; }
command -v nvidia-smi >/dev/null || echo "WARNING: nvidia-smi not found; SIGMA needs an NVIDIA GPU at run time" >&2

clone_pinned https://github.com/mpc-msri/EzPC.git "$TP/ezpc" "$EZPC_COMMIT" GPU-MPC
cd "$TP/ezpc"
git submodule update --init --recursive -- GPU-MPC/ext/cutlass GPU-MPC/ext/sytorch/ext/sci/extern/SEAL
G="$TP/ezpc/GPU-MPC"

echo "[sigma] building CUTLASS (arch $GPU_ARCH)"
mkdir -p "$G/ext/cutlass/build" && cd "$G/ext/cutlass/build"
cmake .. -DCUTLASS_NVCC_ARCHS="$GPU_ARCH" -DCMAKE_CUDA_COMPILER_WORKS=1 -DCMAKE_CUDA_COMPILER="$NVCC_PATH" \
  -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=OFF -DCUTLASS_ENABLE_PROFILER=OFF
make -j"$(nproc)"

echo "[sigma] building sytorch"
mkdir -p "$G/ext/sytorch/build" && cd "$G/ext/sytorch/build"
cmake -DCMAKE_INSTALL_PREFIX=./install -DCMAKE_BUILD_TYPE=Release ../ -DCUDAToolkit_ROOT="/usr/local/cuda-$CUDA_VERSION/bin/"
make sytorch -j"$(nproc)"

echo "[sigma] make $TARGET"
cd "$G"
make "$TARGET" CUDA_VERSION="$CUDA_VERSION" GPU_ARCH="$GPU_ARCH"
mkdir -p "$G/experiments/sigma/output/P0" "$G/experiments/sigma/output/P1"
echo "[sigma] built $G/experiments/sigma/sigma ($TARGET).  Next: baselines/sigma/launch_sigma.sh"

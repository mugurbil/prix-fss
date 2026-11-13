#!/usr/bin/env bash
# Build unmodified FuseFSS (ponyyuhan/FuseFSS @ 6f8dbbe) CUDA targets on a CUDA
# host (bench_fusefss_gpu, bench_fusefss_model, and paired SIGMA / FuseFSS
# end-to-end binaries). CANNOT run on CPU-only hosts.
#
#   bash baselines/fusefss/setup_cuda.sh [--variant all|sigma|fusefss]
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

FUSEFSS_URL="${FUSEFSS_URL:-https://github.com/ponyyuhan/FuseFSS.git}"
FUSEFSS_COMMIT="${FUSEFSS_COMMIT:-6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2}"
SRC="$TP/FuseFSS"
VARIANT="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "${NVCC_PATH:-}" && -x "$NVCC_PATH" ]]; then
  :
elif [[ -n "${CUDA_VERSION:-}" && -x "/usr/local/cuda-$CUDA_VERSION/bin/nvcc" ]]; then
  NVCC_PATH="/usr/local/cuda-$CUDA_VERSION/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_PATH="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  NVCC_PATH="/usr/local/cuda/bin/nvcc"
else
  echo "[fusefss-cuda] ERROR: nvcc not found; install CUDA Toolkit (or run bash baselines/fusefss/setup_cpu.sh on CPU-only hosts)" >&2
  exit 1
fi

if [[ -z "${CUDA_VERSION:-}" ]]; then
  CUDA_VERSION="$("$NVCC_PATH" --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n1)"
fi

if [[ -z "${GPU_ARCH:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.[:space:]')"
fi
: "${GPU_ARCH:?set GPU_ARCH, e.g. 75 (T4), 80 (A100), 86 (A10), 89 (L4), 90 (H100)}"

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
    echo "[fusefss-cuda] installing cmake>=3.27 via uv"
    "$UV" venv "$CMAKE_VENV"
    "$UV" pip install --python "$CMAKE_VENV/bin/python" "cmake>=3.27"
  fi
  export PATH="$CMAKE_VENV/bin:$PATH"
fi

if [[ ! -f /usr/include/eigen3/Eigen/Dense ]]; then
  EIGEN_ROOT="$TP/sigma-deps/root"
  if [[ ! -d "$EIGEN_ROOT/usr/include/eigen3/Eigen" ]]; then
    echo "[fusefss-cuda] fetching rootless libeigen3-dev into $EIGEN_ROOT"
    mkdir -p "$TP/sigma-deps/debs" "$EIGEN_ROOT"
    (cd "$TP/sigma-deps/debs" && apt-get download libeigen3-dev >/dev/null && dpkg-deb -x libeigen3-dev*.deb "$EIGEN_ROOT")
  fi
  export CPATH="$EIGEN_ROOT/usr/include/eigen3:$EIGEN_ROOT/usr/include:${CPATH:-}"
fi

clone_pinned "$FUSEFSS_URL" "$SRC" "$FUSEFSS_COMMIT"

echo "[fusefss-cuda] building CMake CUDA library + benches (arch=$GPU_ARCH)"
cmake -S "$SRC" -B "$SRC/build" \
  -DFUSEFSS_ENABLE_CUDA=ON \
  -DFUSEFSS_ENABLE_TESTS=ON \
  -DFUSEFSS_ENABLE_BENCH=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$NVCC_PATH" \
  -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH"
cmake --build "$SRC/build" -j"$(nproc)" \
  --target fusefss_cuda bench_fusefss_gpu bench_fusefss_model

if [[ -f "$SRC/scripts/build_sigma_pair.sh" ]]; then
  echo "[fusefss-cuda] building paired GPU-MPC binaries (variant=$VARIANT)"
  GPU_ARCH="$GPU_ARCH" NVCC="$NVCC_PATH" \
    bash "$SRC/scripts/build_sigma_pair.sh" --variant "$VARIANT"
fi

mkdir -p "$SRC/ezpc_upstream/GPU-MPC/experiments/sigma/output/P0" \
  "$SRC/ezpc_upstream/GPU-MPC/experiments/sigma/output/P1" \
  "$SRC/third_party/EzPC_vendor/GPU-MPC/experiments/sigma/output/P0" \
  "$SRC/third_party/EzPC_vendor/GPU-MPC/experiments/sigma/output/P1"

dirty="$(git -C "$SRC" status --porcelain)"
if [[ -n "$dirty" ]]; then
  echo "[fusefss-cuda] ERROR: upstream tree dirty after build:" >&2
  echo "$dirty" >&2
  exit 1
fi

echo "[fusefss-cuda] built binaries in $SRC/build (upstream tree clean)"

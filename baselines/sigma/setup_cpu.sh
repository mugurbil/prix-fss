#!/usr/bin/env bash
# Build SIGMA's CPU (sytorch/LLAMA) backend and benchmark binary, without root or CUDA.
#
#   bash baselines/sigma/setup_cpu.sh
#
# Creates (all untracked under baselines/third_party/):
#   baselines/third_party/ezpc                 pinned sparse clone of mpc-msri/EzPC (unmodified)
#   baselines/third_party/sigma-deps           Eigen3 headers (unpacked .deb if missing)
#   baselines/third_party/sigma-cpu-build      libsytorch_cpu.a, bench_sigma_cpu, mp_gelutest
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

EZPC_COMMIT="${EZPC_COMMIT:-f24bf3e022dde3493cf0ffe3ebd92dd73936b734}"
EZPC_DIR="$TP/ezpc"
MPC="$EZPC_DIR/GPU-MPC"
DEPS="$TP/sigma-deps"
BUILD="$TP/sigma-cpu-build"
OBJ="$BUILD/obj"
STUB="$BASELINES_DIR/sigma/cuda_stub"

SPARSE_PATHS=(GPU-MPC)

if [[ -d "$EZPC_DIR/.git" ]]; then
  git -C "$EZPC_DIR" sparse-checkout add "${SPARSE_PATHS[@]}"
  GIT_TERMINAL_PROMPT=0 git -C "$EZPC_DIR" fetch -q origin "$EZPC_COMMIT" 2>/dev/null || true
  git -C "$EZPC_DIR" -c advice.detachedHead=false checkout -q "$EZPC_COMMIT"
  echo "[sigma-cpu] $EZPC_DIR @ $(git -C "$EZPC_DIR" rev-parse HEAD)" >&2
else
  clone_pinned https://github.com/mpc-msri/EzPC.git "$EZPC_DIR" "$EZPC_COMMIT" "${SPARSE_PATHS[@]}"
fi

EIGEN_INCS=()
if echo '#include <eigen3/Eigen/Dense>' | g++ -E -x c++ - >/dev/null 2>&1; then
  :
elif echo '#include <Eigen/Dense>' | g++ -E -x c++ - >/dev/null 2>&1; then
  :
else
  if [[ ! -d "$DEPS/root/usr/include/eigen3/Eigen" ]]; then
    mkdir -p "$DEPS/debs" "$DEPS/root"
    (cd "$DEPS/debs" && apt-get download libeigen3-dev)
    for d in "$DEPS"/debs/*.deb; do dpkg -x "$d" "$DEPS/root"; done
  fi
  EIGEN_INCS=(-I"$DEPS/root/usr/include" -I"$DEPS/root/usr/include/eigen3")
fi

mkdir -p "$OBJ"

INCS=(
  -I"$STUB"
  "${EIGEN_INCS[@]}"
  -I"$MPC/ext/sytorch/include"
  -I"$MPC/ext/sytorch/ext/llama/include"
  -I"$MPC/ext/sytorch/ext/cryptoTools"
  -I"$MPC/ext/sytorch/ext/bitpack/include"
)
FLAGS=(-std=c++17 -O3 -fopenmp -msse4.1 -maes -mpclmul -Wno-ignored-attributes -Wno-deprecated-declarations)

SRCS=(
  "$MPC/ext/sytorch/src/sytorch/random.cpp"
  "$MPC/ext/sytorch/src/sytorch/backend/cleartext.cpp"
  "$MPC/ext/sytorch/ext/bitpack/src/bitpack/bitpack.cpp"
  "$MPC/ext/sytorch/ext/cryptoTools/cryptoTools/Common/Defines.cpp"
  "$MPC/ext/sytorch/ext/cryptoTools/cryptoTools/Crypto/AES.cpp"
  "$MPC/ext/sytorch/ext/cryptoTools/cryptoTools/Crypto/PRNG.cpp"
  "$MPC"/ext/sytorch/ext/llama/*.cpp
  "$MPC"/ext/sytorch/ext/llama/src/llama/*.cpp
)

JOBS="${SIGMA_JOBS:-$(nproc)}"
printf '%s\n' "${SRCS[@]}" | xargs -P "$JOBS" -I{} bash -c '
  src="$1"; obj="$2/$(basename "$src" .cpp)_$(echo "$src" | md5sum | cut -c1-6).o"
  if [[ ! -f "$obj" || "$src" -nt "$obj" ]]; then
    g++ '"${FLAGS[*]}"' '"${INCS[*]}"' -c "$src" -o "$obj"
  fi
' _ {} "$OBJ"

ar rcs "$BUILD/libsytorch_cpu.a" "$OBJ"/*.o

g++ "${FLAGS[@]}" "${INCS[@]}" \
  "$BASELINES_DIR/sigma/bench_sigma_cpu.cpp" \
  "$BUILD/libsytorch_cpu.a" \
  -o "$BUILD/bench_sigma_cpu"

g++ "${FLAGS[@]}" "${INCS[@]}" \
  "$MPC/ext/sytorch/tests/multi_party/gelu.cpp" \
  "$BUILD/libsytorch_cpu.a" \
  -o "$BUILD/mp_gelutest"

if [[ -n "$(git -C "$EZPC_DIR" status --porcelain -- GPU-MPC)" ]]; then
  echo "[sigma-cpu] ERROR: EzPC clone is dirty" >&2
  exit 1
fi

echo "[sigma-cpu] built $BUILD/bench_sigma_cpu and $BUILD/mp_gelutest"

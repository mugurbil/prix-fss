#!/usr/bin/env bash
# Build unmodified FuseFSS (ponyyuhan/FuseFSS @ 6f8dbbe) CPU library, upstream
# CPU CTest suite, and the FuseFSS 2PC CPU benchmark harness without root/CUDA.
#
#   bash baselines/fusefss/setup_cpu.sh
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

FUSEFSS_URL="${FUSEFSS_URL:-https://github.com/ponyyuhan/FuseFSS.git}"
FUSEFSS_COMMIT="${FUSEFSS_COMMIT:-6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2}"
SRC="$TP/FuseFSS"
BUILD="$TP/fusefss-cpu-build"

clone_pinned "$FUSEFSS_URL" "$SRC" "$FUSEFSS_COMMIT"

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
    echo "[fusefss-cpu] installing cmake>=3.27 into $CMAKE_VENV via uv"
    "$UV" venv "$CMAKE_VENV"
    "$UV" pip install --python "$CMAKE_VENV/bin/python" "cmake>=3.27"
  fi
  export PATH="$CMAKE_VENV/bin:$PATH"
fi

echo "[fusefss-cpu] configuring upstream CMake (FUSEFSS_ENABLE_CUDA=OFF) in $BUILD"
cmake -S "$SRC" -B "$BUILD" \
  -DFUSEFSS_ENABLE_CUDA=OFF \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release

echo "[fusefss-cpu] building upstream CPU library + tests"
cmake --build "$BUILD" -j"$(nproc)"

echo "[fusefss-cpu] running upstream CPU ctest"
ctest --test-dir "$BUILD" --output-on-failure

echo "[fusefss-cpu] compiling bench_fusefss_cpu"
g++ -std=c++17 -O3 -march=native -fopenmp \
  -I"$SRC/include" \
  "$BASELINES_DIR/fusefss/bench_fusefss_cpu.cpp" \
  "$SRC/src/masked_compile.cpp" \
  "$SRC/src/interval_lut.cpp" \
  "$SRC/src/dmpf.cpp" \
  -o "$BUILD/bench_fusefss_cpu"

dirty="$(git -C "$SRC" status --porcelain)"
if [[ -n "$dirty" ]]; then
  echo "[fusefss-cpu] ERROR: upstream checkout modified:" >&2
  echo "$dirty" >&2
  exit 1
fi

echo "[fusefss-cpu] built $BUILD/bench_fusefss_cpu (upstream tree clean)"

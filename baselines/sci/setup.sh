#!/usr/bin/env bash
# Build EzPC's SCI library (CrypTFlow2/SIRNN) and its test binaries, without root.
#
#   bash baselines/sci/setup.sh
#
# Creates (all untracked):
#   baselines/third_party/ezpc             pinned sparse clone of mpc-msri/EzPC (SCI only, never edited)
#   baselines/third_party/venvs/sci        venv holding cmake
#   baselines/third_party/sci-deps         libgmp/libmpfr/libssl headers (unpacked .debs, if missing)
#   baselines/third_party/sci-build        the out-of-tree CMake build
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

EZPC_COMMIT="${EZPC_COMMIT:-f24bf3e022dde3493cf0ffe3ebd92dd73936b734}"
VENV="$TP/venvs/sci"
DEPS="$TP/sci-deps"
BUILD="$TP/sci-build"

ensure_uv
clone_pinned https://github.com/mpc-msri/EzPC.git "$TP/ezpc" "$EZPC_COMMIT" SCI

[[ -x "$VENV/bin/python" ]] || "$UV" venv --python 3.11 "$VENV"
"$UV" pip install --python "$VENV/bin/python" "cmake==3.27.9"

if ! echo '#include <gmp.h>
#include <mpfr.h>
#include <openssl/ssl.h>' | g++ -E -x c++ - >/dev/null 2>&1; then
  mkdir -p "$DEPS/debs"
  (cd "$DEPS/debs" && apt-get download libgmp-dev libgmp10 libgmpxx4ldbl libmpfr-dev libmpfr6 libssl-dev libssl3t64)
  for d in "$DEPS"/debs/*.deb; do dpkg -x "$d" "$DEPS/root"; done
fi
ROOT="$DEPS/root/usr"
export CPATH="$ROOT/include:$ROOT/include/x86_64-linux-gnu${CPATH:+:$CPATH}"
export LIBRARY_PATH="$ROOT/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$ROOT/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# SEAL 3.3.2 (vendored) predates GCC 11's header cleanup.  Force-including the headers from the compiler
# command line builds it without editing any upstream file.
export CXXFLAGS="-include mutex -include cstdint -include limits ${CXXFLAGS:-}"

# src/utils/CMakeLists.txt hard-codes OPENSSL_ROOT_DIR, so give FindOpenSSL its results directly.
"$VENV/bin/cmake" -S "$TP/ezpc/SCI" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROOT" \
  -DOPENSSL_INCLUDE_DIR="$ROOT/include" -DOPENSSL_CRYPTO_LIBRARY="$ROOT/lib/x86_64-linux-gnu/libcrypto.so" \
  -DOPENSSL_SSL_LIBRARY="$ROOT/lib/x86_64-linux-gnu/libssl.so" \
  -DCMAKE_INSTALL_PREFIX="$BUILD/install" -DBUILD_TESTS=ON -DBUILD_NETWORKS=OFF
"$VENV/bin/cmake" --build "$BUILD" --parallel "${SCI_JOBS:-8}"
# Upstream's own build rewrites SCI/cmake/SCIConfig.cmake (configure_file) and applies cmake/seal.patch to
# the vendored SEAL, so "clean" here means the protocol sources and test programs are untouched.
if [[ -n "$(git -C "$TP/ezpc" status --porcelain -- SCI/src SCI/tests)" ]]; then
  echo "[baselines] ERROR: the EzPC clone is dirty" >&2
  exit 1
fi
ls "$BUILD/bin" | head -60
echo "[baselines] SCI ready: $BUILD/bin"

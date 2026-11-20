#!/usr/bin/env bash
# Build a benchmark of Grotto's piece selection on the authors' own code.
#
#   bash baselines/grotto/setup.sh
#
# The Grotto protocol repository named in the CCS'23 paper
# (github.com/DigitalLibertiesLab/grotto) is not public; its DPF library,
# DigitalLibertiesLab/libdpf, ships Grotto's prefix-parity evaluation
# (include/grotto/prefix_parity.hpp) and gadget definitions. This script clones
# libdpf and the headers it includes but does not vendor, all pinned, and
# builds baselines/grotto/bench_prefix_parity.cpp against them.
#
# Creates (untracked, under baselines/third_party/):
#   libdpf/                      DigitalLibertiesLab/libdpf (unmodified)
#   libdpf/thirdparty/hash-library, uint256_t   headers libdpf includes
#   grotto-build/bench_prefix_parity
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"
set -euo pipefail

LIBDPF_COMMIT="${LIBDPF_COMMIT:-92f5fe193aa14455199a6ece02c0acd9e7978ab4}"
D="$TP/libdpf"
B="$TP/grotto-build"
[[ -d "$D/.git" ]] || GIT_TERMINAL_PROMPT=0 git clone -q https://github.com/DigitalLibertiesLab/libdpf.git "$D"
git -C "$D" -c advice.detachedHead=false checkout -q "$LIBDPF_COMMIT"
git -C "$D" submodule update --init -q thirdparty/hedley thirdparty/portable-snippets thirdparty/simde
clone_pinned https://github.com/stbrumme/hash-library.git "$D/thirdparty/hash-library" d389d18112bcf7e4786ec5e8723f3658a7f433d7
clone_pinned https://github.com/calccrypto/uint256_t.git "$D/thirdparty/uint256_t" 432fa376af0874b9f0effba3df9a4a00a158bf2a
git -C "$D/thirdparty/uint256_t" submodule update --init -q
# libdpf includes "uint256_t/uint256_t.hpp"; calccrypto ships uint256_t.h.
printf '#pragma once\n#include "uint256_t.h"\n' > "$D/thirdparty/uint256_t/uint256_t.hpp"
mkdir -p "$B"
# libdpf's prg.hpp spells std::memory_order::memory_order_relaxed (C++17 only).
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp -w \
  -I"$D/include" -I"$D/thirdparty" -I"$D/thirdparty/uint256_t" -I"$D/thirdparty/uint256_t/uint128_t" -I"$D" \
  "$BASELINES_DIR/grotto/bench_prefix_parity.cpp" \
  "$D/thirdparty/uint256_t/uint256_t.cpp" "$D/thirdparty/uint256_t/uint128_t/uint128_t.cpp" \
  -o "$B/bench_prefix_parity"
echo "[grotto] built $B/bench_prefix_parity (libdpf @ $(git -C "$D" rev-parse HEAD))" >&2

// Copyright (c) Mehmet Ugurbil.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Times Grotto's piece selection, the compute that dominates a Grotto spline
// evaluation, with the authors' own code: libdpf's DPF key generation and
// grotto::prefix_parities (DigitalLibertiesLab/libdpf). For N elements, one
// party evaluates the 64-bit-input DPF at M cyclically shifted piece endpoints
// and derives the M segment parities. Elements run in parallel over
// OMP_NUM_THREADS threads (upstream's library is single-threaded per key).
//
//   OMP_NUM_THREADS=1 bench_prefix_parity <N> <repeats>   -> one JSON line per M

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <omp.h>

#include "dpf.hpp"
#include "grotto.hpp"

template <std::size_t M>
void run(std::size_t n, int repeats) {
  std::mt19937_64 rng(1);
  std::array<uint64_t, M> base;
  for (auto& b : base) b = rng();
  std::sort(base.begin(), base.end());
  using key_t = std::decay_t<decltype(std::get<0>(dpf::make_dpf(uint64_t{0})))>;
  std::vector<key_t> keys;
  std::vector<std::array<uint64_t, M>> pts(n);
  keys.reserve(n);
  auto g0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < n; ++i) {
    auto [k0, k1] = dpf::make_dpf(uint64_t(rng()));
    keys.push_back(std::move(k0));
  }
  double gen_s = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - g0)
                     .count();
  for (std::size_t i = 0; i < n; ++i) {
    uint64_t shift = rng();
    std::array<uint64_t, M> e;
    for (std::size_t j = 0; j < M; ++j) e[j] = base[j] - shift;
    std::rotate(e.begin(), std::min_element(e.begin(), e.end()), e.end());
    pts[i] = e;
  }
  std::vector<double> times;
  std::size_t sink = 0;
  for (int r = 0; r < repeats + 1; ++r) {
    auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for reduction(+ : sink) schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
      auto [pp, first] = grotto::prefix_parities(keys[i], pts[i]);
      auto seg = grotto::all_segment_parities_from_prefix_parities(
          keys[i], pp, first);
      sink += seg[0] + first;
    }
    double s = std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
    if (r > 0) times.push_back(s);
  }
  std::sort(times.begin(), times.end());
  std::printf(
      "{\"pieces\": %zu, \"n\": %zu, \"eval_s_median\": %.6f, "
      "\"eval_us_per_elem\": %.3f, \"keygen_s\": %.6f, "
      "\"key_bytes\": %zu, \"threads\": %d, \"sink\": %zu}\n",
      M, n, times[times.size() / 2], 1e6 * times[times.size() / 2] / n, gen_s,
      sizeof(key_t), omp_get_max_threads(), sink);
}

int main(int argc, char** argv) {
  std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 4096;
  int repeats = argc > 2 ? std::atoi(argv[2]) : 5;
  run<18>(n, repeats);   // PriX spline / grotto GeLU pieces
  run<98>(n, repeats);   // Grotto Table 1 sigmoid at 64 bits
  run<330>(n, repeats);  // Grotto Table 1 inverse sqrt at 64 bits
  run<391>(n, repeats);  // PriX inv_sqrt power gate
  return 0;
}

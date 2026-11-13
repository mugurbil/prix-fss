// Reproduces the cutpoint leaf-sign bug in ponyyuhan/FuseFSS @ 6f8dbbe
// (include/suf/crypto/dcf.hpp:149).
//
// In suf::keygen_dcf_lt:
// - Lines 129-140 track control bit `t1 = t1_keep ^ t_cw` in a local variable
//   without updating bit 0 of `s1.lo`.
// - Line 149 then checks `if ((s1.lo & 1ULL) == 1ULL)` instead of `if (t1 == 1)`
//   to choose the sign of leaf correction word `g`.
// - Both CPU (eval_dcf_lt_cpu) and CUDA (eval_dcf_lt_device) evaluators flip
//   `s_keep.lo ^= 1ULL` and read `seed_lsb(s)` at the leaf, so ~50% of keys
//   corrupt `eval_dcf_lt(x = alpha)` from 0 to ~2^63 when `x` hits the exact
//   boundary `alpha` (while `x < alpha` and `x > alpha` remain exact).
//
// Output: one JSON object on stdout; exits non-zero unless off-cutpoint
// evaluations have 0 errors, every tested width exhibits corrupt cutpoints, and
// negating `g` on the failing keys reduces errors at `alpha` to 0.

#include "suf/crypto/dcf.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace suf;

namespace {

u64 mask_bits(int bits) {
  return (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
}

struct WidthResult {
  int in_bits = 0;
  int trials = 0;
  int off_cutpoint_failures = 0;
  int cutpoint_corrupt = 0;
  int fixed_failures = 0;
};

}  // namespace

int main(int argc, char** argv) {
  int trials = 1000;
  u64 seed = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) {
      trials = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 0);
    } else {
      std::fprintf(stderr, "usage: %s [--trials N] [--seed S]\n", argv[0]);
      return 2;
    }
  }
  if (trials <= 0) {
    std::fprintf(stderr, "--trials must be > 0\n");
    return 2;
  }

  const int widths[] = {24, 32, 48, 64};
  std::vector<WidthResult> results;
  bool all_expected = true;

  for (int bits : widths) {
    std::mt19937_64 rng(seed ^ static_cast<u64>(bits));
    const u64 mask = mask_bits(bits);
    WidthResult wr;
    wr.in_bits = bits;
    wr.trials = trials;

    for (int t = 0; t < trials; ++t) {
      u64 alpha = rng() & mask;
      if (alpha == 0) alpha = 1;
      if (alpha == mask) alpha = mask - 1;

      DcfKeyPair kp = keygen_dcf_lt(bits, alpha, rng);

      const u64 below =
          eval_dcf_lt_cpu(0, kp.k0, alpha - 1) +
          eval_dcf_lt_cpu(1, kp.k1, alpha - 1);
      const u64 above =
          eval_dcf_lt_cpu(0, kp.k0, alpha + 1) +
          eval_dcf_lt_cpu(1, kp.k1, alpha + 1);
      if (below != 1ULL || above != 0ULL) {
        ++wr.off_cutpoint_failures;
      }

      const u64 at_cut =
          eval_dcf_lt_cpu(0, kp.k0, alpha) + eval_dcf_lt_cpu(1, kp.k1, alpha);
      if (at_cut != 0ULL) {
        ++wr.cutpoint_corrupt;
        kp.k0.g = 0ULL - kp.k0.g;
        kp.k1.g = kp.k0.g;
        const u64 at_cut_fixed = eval_dcf_lt_cpu(0, kp.k0, alpha) +
                                 eval_dcf_lt_cpu(1, kp.k1, alpha);
        if (at_cut_fixed != 0ULL) {
          ++wr.fixed_failures;
        }
      }
    }

    if (wr.off_cutpoint_failures != 0 || wr.fixed_failures != 0 ||
        wr.cutpoint_corrupt == 0) {
      all_expected = false;
    }
    results.push_back(wr);
  }

  std::printf(
      "{\"experiment\":\"fusefss_dcf_leaf_bug\",\"trials\":%d,\"seed\":%llu,"
      "\"bug_site\":\"include/suf/crypto/dcf.hpp:149\",\"results\":[",
      trials, static_cast<unsigned long long>(seed));
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    std::printf(
        "%s{\"in_bits\":%d,\"trials\":%d,\"off_cutpoint_failures\":%d,"
        "\"cutpoint_corrupt\":%d,\"fixed_failures\":%d}",
        (i ? "," : ""), r.in_bits, r.trials, r.off_cutpoint_failures,
        r.cutpoint_corrupt, r.fixed_failures);
  }
  std::printf("]}\n");

  return all_expected ? 0 : 1;
}

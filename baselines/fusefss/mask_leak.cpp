// Recovers the input mask r_in from ONE party's FuseFSS interval-LUT key.
//
// Target: ponyyuhan/FuseFSS @ 6f8dbbe (see run_mask_leak.sh). The harness calls
// the artifact's own key generation, exactly what
// GpuSecureSufProgram(spec, party, seed, {mask_aware = true}) runs on the host
// before uploading the key (src/secure_program.cpp):
//
//   compile_operator_spec(spec, {mask_aware, input_mask = r})
//     -> translate_payload_lookup  (include/suf/operator_spec.hpp:334)
//        payload of each masked interval = coefficients of P(x_hat + x_offset),
//        x_offset = plain - cut = -r (mod 2^in_bits)  (operator_spec.hpp:394)
//   gen_interval_lut_v2(cutpoints, payloads, in_bits, party, rng)
//     -> DCF branch (in_bits > SUF_DIRECT_LUT_BITS, default 16):
//        deltas[i] = payloads[i] - payloads[i+1]   (src/interval_lut.cpp:91)
//     -> gen_dmpf_key: key.deltas = deltas         (src/dmpf.cpp:38)
//        stored unshared in both parties' keys and used as plaintext
//        multipliers at evaluation (src/dmpf.cpp:78).
//
// The attacker sees only party 0's key.dmpf.deltas and the public spec. For a
// degree-2 piece, word 1 of a delta is dc1 + 2 dc2 (-r), which gives r up to
// v2(2 dc2) top bits; the remaining candidates are checked against every word
// of every delta. Output: one JSON object on stdout.
#include "suf/interval_lut.hpp"
#include "suf/operator_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace suf;

namespace {

constexpr int kFrac = 12;       // fractional bits of x
constexpr int kCoeffExtra = 16; // extra coefficient precision (scale 2^(2f+16-kf))

double gelu(double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); }

// Least-squares quadratic fit of gelu on [lo, hi).
std::vector<double> fit2(double lo, double hi) {
  double S[3][3] = {}, b[3] = {};
  for (int s = 0; s < 64; ++s) {
    const double x = lo + (hi - lo) * (s + 0.5) / 64, y = gelu(x);
    const double v[3] = {1, x, x * x};
    for (int r = 0; r < 3; ++r) {
      b[r] += v[r] * y;
      for (int c = 0; c < 3; ++c) S[r][c] += v[r] * v[c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    for (int r = c + 1; r < 3; ++r) {
      const double m = S[r][c] / S[c][c];
      for (int k = 0; k < 3; ++k) S[r][k] -= m * S[c][k];
      b[r] -= m * b[c];
    }
  }
  std::vector<double> a(3);
  for (int r = 2; r >= 0; --r) {
    double t = b[r];
    for (int k = r + 1; k < 3; ++k) t -= S[r][k] * a[k];
    a[r] = t / S[r][r];
  }
  return a;
}

// Public spec: degree-2 GeLU spline, 16 uniform pieces on [-4, 4), 0 below,
// x above; 18 pieces sorted by their start as unsigned ring values.
OperatorSpecification gelu_spec(int in_bits) {
  const u64 mod_mask = in_bits == 64 ? ~0ULL : ((1ULL << in_bits) - 1);
  struct Piece {
    u64 start;
    std::vector<double> a;
  };
  std::vector<Piece> pieces;
  pieces.push_back({1ULL << (in_bits - 1), {0, 0, 0}});  // x < -4
  for (int i = 0; i < 16; ++i) {
    const double lo = -4 + 0.5 * i;
    const u64 start =
        static_cast<u64>(std::llround(lo * (1 << kFrac))) & mod_mask;
    pieces.push_back({start, fit2(lo, lo + 0.5)});
  }
  pieces.push_back({static_cast<u64>(4) << kFrac, {0, 1, 0}});  // x >= 4
  std::sort(pieces.begin(), pieces.end(),
            [](const Piece& a, const Piece& b) { return a.start < b.start; });
  OperatorSpecification spec;
  spec.in_bits = in_bits;
  for (const auto& p : pieces) {
    std::vector<u64> c(3);
    for (int k = 0; k < 3; ++k) {
      const double scale = std::ldexp(1.0, 2 * kFrac + kCoeffExtra - k * kFrac);
      c[k] = static_cast<u64>(std::llround(p.a[k] * scale));
    }
    spec.boundaries.push_back(p.start);
    OperatorPiece op;
    op.polys = {Polynomial{c}};
    spec.pieces.push_back(op);
  }
  return spec;
}

int v2(u64 x) { return x ? __builtin_ctzll(x) : 64; }

u64 inv_odd(u64 a) {  // inverse of odd a mod 2^64 (Newton)
  u64 x = a;
  for (int i = 0; i < 6; ++i) x *= 2 - a * x;
  return x;
}

// Returns every r consistent with one party's deltas and the public spec.
std::vector<u64> attack(const OperatorSpecification& spec,
                        const std::vector<u64>& deltas) {
  const int k = spec.in_bits;
  const u64 K = k == 64 ? 0 : (1ULL << k);  // 2^k mod 2^64
  const std::size_t m = spec.pieces.size(), W = 3;
  const std::size_t rows = deltas.size() / W + 1;
  std::vector<u64> found;
  if (rows != m + 1) return found;  // padding case (masked start == 0), prob. ~m/2^k
  auto C = [&](std::size_t p, int j) { return spec.pieces[p].polys[0].coeffs[j]; };
  // Hypothesis q: -r lies in piece q, so the masked rows are pieces
  // q, q+1, ..., q-1, q. Rows up to the wrap carry offset o = 2^k - r, the
  // rest o - 2^k (equal when k = 64).
  for (std::size_t q = 0; q < m; ++q) {
    std::vector<std::size_t> piece(rows);
    std::vector<u64> e(rows);
    for (std::size_t i = 0; i < rows; ++i) {
      piece[i] = (q + i) % m;
      e[i] = (i <= m - 1 - q) ? 0 : (0 - K);
    }
    std::size_t best = 0;
    int bv = 65;
    for (std::size_t i = 0; i + 1 < rows; ++i) {
      const int v = v2(2 * (C(piece[i], 2) - C(piece[i + 1], 2)));
      if (v < bv) { bv = v; best = i; }
    }
    if (bv > 20) continue;
    const std::size_t a = piece[best], b = piece[best + 1];
    const u64 A = 2 * (C(a, 2) - C(b, 2));
    const u64 rhs = deltas[best * W + 1] - (C(a, 1) - C(b, 1)) -
                    2 * C(a, 2) * e[best] + 2 * C(b, 2) * e[best + 1];
    if (v2(rhs) < bv) continue;
    const u64 o_low = (rhs >> bv) * inv_odd(A >> bv);
    for (u64 hi = 0; hi < (1ULL << bv); ++hi) {
      const u64 o = bv == 0 ? o_low : ((o_low & (~0ULL >> bv)) | (hi << (64 - bv)));
      bool ok = true;
      for (std::size_t i = 0; ok && i + 1 < rows; ++i) {
        u64 row[2][3];
        for (int t = 0; t < 2; ++t) {
          const std::size_t p = piece[i + t];
          const u64 off = o + e[i + t];
          row[t][0] = C(p, 0) + C(p, 1) * off + C(p, 2) * off * off;
          row[t][1] = C(p, 1) + 2 * C(p, 2) * off;
          row[t][2] = C(p, 2);
        }
        for (std::size_t w = 0; w < W; ++w) ok &= (row[0][w] - row[1][w]) == deltas[i * W + w];
      }
      if (ok) found.push_back(k == 64 ? (0 - o) : ((K - o) & (K - 1)));
    }
  }
  return found;
}

}  // namespace

int main(int argc, char** argv) {
  int trials = 1000;
  u64 seed = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) trials = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 0);
    else { std::fprintf(stderr, "usage: %s [--trials N] [--seed S]\n", argv[0]); return 1; }
  }
  std::mt19937_64 rng(seed);  // drives the experiment, not the attacked keys' secrecy
  std::printf("{\"experiment\":\"fusefss_mask_leak\",\"trials\":%d,\"seed\":%llu,"
              "\"spec\":{\"fn\":\"gelu\",\"degree\":2,\"pieces\":18,\"frac_bits\":%d,"
              "\"coeff_scale_bits\":\"2f+%d-kf\"},\"results\":[",
              trials, static_cast<unsigned long long>(seed), kFrac, kCoeffExtra);
  bool first = true;
  int failures = 0;
  for (int in_bits : {64, 48, 32, 24, 16}) {
    const auto spec = gelu_spec(in_bits);
    const u64 mask = in_bits == 64 ? ~0ULL : ((1ULL << in_bits) - 1);
    int dcf_path = 0, identical = 0, recovered = 0, unique = 0;
    for (int t = 0; t < trials; ++t) {
      const u64 r = rng() & mask;
      std::vector<u64> d[2];
      bool direct = false;
      for (int party = 0; party < 2; ++party) {
        OperatorCompileOptions opts;
        opts.mask_aware = true;
        opts.input_mask = r;
        opts.party = party;
        opts.seed = rng();
        const auto compiled = compile_operator_spec(spec, opts);
        std::mt19937_64 key_rng(rng());
        const auto key = gen_interval_lut_v2(compiled.interval_lookup.cutpoints,
                                             compiled.interval_lookup.payloads,
                                             spec.in_bits, party, key_rng);
        direct = key.hdr.flags & kIntervalLutFlagDirectTable;
        d[party] = key.dmpf.deltas;
      }
      if (direct) continue;  // in_bits <= 16: the table is secret-shared
      ++dcf_path;
      identical += d[0] == d[1];
      const auto cands = attack(spec, d[0]);  // party 0's key only
      unique += cands.size() == 1;
      recovered += std::find(cands.begin(), cands.end(), r) != cands.end();
    }
    if (dcf_path > 0 && recovered != dcf_path) ++failures;
    std::printf("%s{\"in_bits\":%d,\"dcf_path\":%d,\"deltas_identical_in_both_keys\":%d,"
                "\"r_recovered\":%d,\"unique_candidate\":%d}",
                first ? "" : ",", in_bits, dcf_path, identical, recovered, unique);
    first = false;
  }
  std::printf("]}\n");
  return failures == 0 ? 0 : 3;
}

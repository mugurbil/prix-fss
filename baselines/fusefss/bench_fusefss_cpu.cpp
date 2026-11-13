// CPU benchmark harness for unmodified FuseFSS (ponyyuhan/FuseFSS @ 6f8dbbe).
// Links FuseFSS's CPU operator compiler, interval LUT, and DMPF/DCF evaluator
// over a real two-party TCP loopback connection + separate dealer process.
//
// Matches FuseFSS's GpuSecureSufProgram (src/secure_program.cpp) interface on
// CPU: scalar gate evaluation with compile_operator_spec + gen_interval_lut_v2
// + eval_interval_lut_v2_cpu across OpenMP threads. Note that in upstream
// ponyyuhan/FuseFSS, Transformer layers and GpuSecureSufProgram are gated
// behind #ifdef SUF_HAVE_CUDA, so CPU benchmarks cover scalar interval-LUT and
// polynomial DMPF gates only.

#include "suf/interval_lut.hpp"
#include "suf/operator_spec.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <omp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using suf::DcfKeyPacked;
using suf::IntervalLutHeaderV2;
using suf::IntervalLutKeyV2;
using suf::OperatorPiece;
using suf::OperatorSpecification;
using suf::Polynomial;
using suf::Seed;
using suf::i64;
using suf::u16;
using suf::u32;
using suf::u64;
using suf::u8;

u64 mask_bits(int bits) {
  return (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
}

int open_server_socket(const std::string& ip, int port) {
  const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
  if (srv < 0) throw std::runtime_error("socket() failed");
  int yes = 1;
  ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  if (::inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) <= 0) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  }
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    const int err = errno;
    ::close(srv);
    throw std::runtime_error("bind() failed on " + ip + ":" +
                             std::to_string(port) + ": " +
                             std::strerror(err));
  }
  if (::listen(srv, 4) < 0) {
    ::close(srv);
    throw std::runtime_error("listen() failed");
  }
  const int cli = ::accept(srv, nullptr, nullptr);
  ::close(srv);
  if (cli < 0) throw std::runtime_error("accept() failed");
  ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
  return cli;
}

int connect_client_socket(const std::string& ip, int port) {
  const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
  if (sock < 0) throw std::runtime_error("socket() failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) <= 0) {
    ::close(sock);
    throw std::runtime_error("invalid ip: " + ip);
  }
  for (int attempt = 0; attempt < 200; ++attempt) {
    if (::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      int yes = 1;
      ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
      return sock;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ::close(sock);
  throw std::runtime_error("connect() timed out to " + ip + ":" +
                           std::to_string(port));
}

void send_all(int fd, const void* buf, std::size_t bytes) {
  const auto* p = static_cast<const char*>(buf);
  std::size_t off = 0;
  while (off < bytes) {
    const ssize_t n = ::send(fd, p + off, bytes - off, 0);
    if (n <= 0) throw std::runtime_error("send() failed");
    off += static_cast<std::size_t>(n);
  }
}

void recv_all(int fd, void* buf, std::size_t bytes) {
  auto* p = static_cast<char*>(buf);
  std::size_t off = 0;
  while (off < bytes) {
    const ssize_t n = ::recv(fd, p + off, bytes - off, 0);
    if (n <= 0) throw std::runtime_error("recv() failed");
    off += static_cast<std::size_t>(n);
  }
}

void sync_barrier(int fd, int party) {
  u8 tx = static_cast<u8>(party + 1);
  u8 rx = 0;
  if (party == 0) {
    send_all(fd, &tx, 1);
    recv_all(fd, &rx, 1);
  } else {
    recv_all(fd, &rx, 1);
    send_all(fd, &tx, 1);
  }
}

template <typename T>
void write_pod(std::ofstream& f, const T& v) {
  f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
void read_pod(std::ifstream& f, T& v) {
  f.read(reinterpret_cast<char*>(&v), sizeof(T));
}

template <typename T>
void write_vec(std::ofstream& f, const std::vector<T>& v) {
  const u64 n = static_cast<u64>(v.size());
  write_pod(f, n);
  if (n > 0) {
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(n * sizeof(T)));
  }
}

template <typename T>
void read_vec(std::ifstream& f, std::vector<T>& v) {
  u64 n = 0;
  read_pod(f, n);
  v.resize(static_cast<std::size_t>(n));
  if (n > 0) {
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(n * sizeof(T)));
  }
}

struct PartyKeyFile {
  IntervalLutKeyV2 key;
  u64 r_share = 0;
  int in_scale = 12;
  int out_scale = 12;
  int degree = 0;
};

void save_party_key(const std::string& path, const PartyKeyFile& pkf) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open key for writing: " + path);
  write_pod(f, pkf.key.hdr);
  write_pod(f, pkf.r_share);
  write_pod(f, pkf.in_scale);
  write_pod(f, pkf.out_scale);
  write_pod(f, pkf.degree);
  write_vec(f, pkf.key.base_share);
  write_pod(f, pkf.key.dmpf.in_bits);
  write_pod(f, pkf.key.dmpf.points);
  write_pod(f, pkf.key.dmpf.out_words);
  write_vec(f, pkf.key.dmpf.deltas);
  write_pod(f, pkf.key.dmpf.dcf_batch.n_bits);
  write_vec(f, pkf.key.dmpf.dcf_batch.keys);
  write_vec(f, pkf.key.dmpf.dcf_batch.scw);
  write_vec(f, pkf.key.dmpf.dcf_batch.vcw);
  if (!f) throw std::runtime_error("failed writing key file: " + path);
}

PartyKeyFile load_party_key(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open key for reading: " + path);
  PartyKeyFile pkf;
  read_pod(f, pkf.key.hdr);
  read_pod(f, pkf.r_share);
  read_pod(f, pkf.in_scale);
  read_pod(f, pkf.out_scale);
  read_pod(f, pkf.degree);
  read_vec(f, pkf.key.base_share);
  read_pod(f, pkf.key.dmpf.in_bits);
  read_pod(f, pkf.key.dmpf.points);
  read_pod(f, pkf.key.dmpf.out_words);
  read_vec(f, pkf.key.dmpf.deltas);
  read_pod(f, pkf.key.dmpf.dcf_batch.n_bits);
  read_vec(f, pkf.key.dmpf.dcf_batch.keys);
  read_vec(f, pkf.key.dmpf.dcf_batch.scw);
  read_vec(f, pkf.key.dmpf.dcf_batch.vcw);
  if (!f) throw std::runtime_error("failed reading key file: " + path);
  return pkf;
}

u64 logical_key_bytes(const IntervalLutKeyV2& key) {
  return sizeof(IntervalLutHeaderV2) + sizeof(u64) +
         key.base_share.size() * sizeof(u64) +
         key.dmpf.deltas.size() * sizeof(u64) +
         key.dmpf.dcf_batch.keys.size() * sizeof(DcfKeyPacked) +
         key.dmpf.dcf_batch.scw.size() * sizeof(Seed) +
         key.dmpf.dcf_batch.vcw.size() * sizeof(u64);
}

double eval_gate_ref(const std::string& gate, double x) {
  if (gate == "gelu" || gate == "gelu_128x3072") {
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
  }
  if (gate == "silu") {
    return x / (1.0 + std::exp(-x));
  }
  if (gate == "exp") {
    const double xc = std::min(x, 8.0);
    return std::exp(xc);
  }
  if (gate == "reciprocal") {
    return 1.0 / std::max(x, 0.5);
  }
  if (gate == "inv_sqrt") {
    return 1.0 / std::sqrt(std::max(x, 0.0625));
  }
  throw std::runtime_error("unknown --gate: " + gate);
}

std::vector<double> fit2(const std::string& gate, double lo, double hi) {
  double S[3][3] = {};
  double b[3] = {};
  constexpr int kSamples = 64;
  for (int s = 0; s < kSamples; ++s) {
    const double x = lo + (hi - lo) * (s + 0.5) / kSamples;
    const double y = eval_gate_ref(gate, x);
    const double v[3] = {1.0, x, x * x};
    for (int r = 0; r < 3; ++r) {
      b[r] += v[r] * y;
      for (int c = 0; c < 3; ++c) {
        S[r][c] += v[r] * v[c];
      }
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

OperatorSpecification build_lut16_spec(const std::string& gate, int in_scale,
                                       int out_scale) {
  OperatorSpecification spec;
  spec.in_bits = 16;
  constexpr std::size_t kDomain = 1ULL << 16;
  spec.boundaries.reserve(kDomain);
  spec.pieces.reserve(kDomain);
  for (std::size_t u = 0; u < kDomain; ++u) {
    const int16_t s = static_cast<int16_t>(static_cast<uint16_t>(u));
    const double x = std::ldexp(static_cast<double>(s), -in_scale);
    const double y = eval_gate_ref(gate, x);
    const u64 q0 =
        static_cast<u64>(static_cast<i64>(std::llround(std::ldexp(y, out_scale))));
    spec.boundaries.push_back(static_cast<u64>(u));
    OperatorPiece op;
    op.polys = {Polynomial{{q0}}};
    spec.pieces.push_back(std::move(op));
  }
  return spec;
}

OperatorSpecification build_spline32_spec(const std::string& gate, int in_scale,
                                          int out_scale) {
  constexpr int kInBits = 32;
  const u64 mod_mask = mask_bits(kInBits);
  const u64 kTwo32 = 1ULL << 32;

  struct RawPiece {
    u64 start;
    std::vector<double> a;
  };
  std::vector<RawPiece> raw;

  auto encode_start = [&](double x_lo) -> u64 {
    return static_cast<u64>(std::llround(std::ldexp(x_lo, in_scale))) &
           mod_mask;
  };

  auto add_uniform_fits = [&](double lo, double hi, int count) {
    const double step = (hi - lo) / count;
    for (int i = 0; i < count; ++i) {
      const double a = lo + i * step;
      const double b = lo + (i + 1) * step;
      raw.push_back({encode_start(a), fit2(gate, a, b)});
    }
  };

  if (gate == "gelu" || gate == "gelu_128x3072") {
    raw.push_back({1ULL << (kInBits - 1), {0.0, 0.0, 0.0}});
    add_uniform_fits(-4.0, 4.0, 16);
    raw.push_back({encode_start(4.0), {0.0, 1.0, 0.0}});
  } else if (gate == "silu") {
    raw.push_back({1ULL << (kInBits - 1), {0.0, 0.0, 0.0}});
    add_uniform_fits(-8.0, 8.0, 32);
    raw.push_back({encode_start(8.0), {0.0, 1.0, 0.0}});
  } else if (gate == "exp") {
    raw.push_back({1ULL << (kInBits - 1), {0.0, 0.0, 0.0}});
    add_uniform_fits(-16.0, 0.0, 32);
    add_uniform_fits(0.0, 2.0, 4);
    raw.push_back({encode_start(2.0), {std::exp(2.0), 0.0, 0.0}});
  } else if (gate == "reciprocal") {
    raw.push_back({1ULL << (kInBits - 1), {0.0, 0.0, 0.0}});
    raw.push_back({0ULL, {2.0, 0.0, 0.0}});
    constexpr int kPieces = 36;
    for (int k = 0; k < kPieces; ++k) {
      const double a = 0.5 * std::pow(2.0, 6.0 * k / kPieces);
      const double b = 0.5 * std::pow(2.0, 6.0 * (k + 1) / kPieces);
      const u64 st = encode_start(a);
      if (!raw.empty() && raw.back().start == st) continue;
      raw.push_back({st, fit2(gate, a, b)});
    }
    raw.push_back({encode_start(32.0), {1.0 / 32.0, 0.0, 0.0}});
  } else if (gate == "inv_sqrt") {
    raw.push_back({1ULL << (kInBits - 1), {0.0, 0.0, 0.0}});
    raw.push_back({0ULL, {4.0, 0.0, 0.0}});
    constexpr int kPieces = 36;
    for (int k = 0; k < kPieces; ++k) {
      const double a = 0.0625 * std::pow(2.0, 8.0 * k / kPieces);
      const double b = 0.0625 * std::pow(2.0, 8.0 * (k + 1) / kPieces);
      const u64 st = encode_start(a);
      if (!raw.empty() && raw.back().start == st) continue;
      raw.push_back({st, fit2(gate, a, b)});
    }
    raw.push_back({encode_start(16.0), {0.25, 0.0, 0.0}});
  } else {
    throw std::runtime_error("unknown --gate: " + gate);
  }

  std::sort(raw.begin(), raw.end(),
            [](const RawPiece& x, const RawPiece& y) {
              return x.start < y.start;
            });

  OperatorSpecification spec;
  spec.in_bits = kInBits;
  for (const auto& p : raw) {
    u64 q[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
      const double scale = std::ldexp(1.0, out_scale - k * in_scale);
      q[k] = static_cast<u64>(static_cast<i64>(std::llround(p.a[k] * scale)));
    }
    std::vector<u64> c(3);
    if (p.start >= (1ULL << (kInBits - 1))) {
      // Shift X = u - 2^32 in Z_2^64 (note (2^32)^2 == 0 mod 2^64).
      c[0] = q[0] - q[1] * kTwo32;
      c[1] = q[1] - 2ULL * q[2] * kTwo32;
      c[2] = q[2];
    } else {
      c[0] = q[0];
      c[1] = q[1];
      c[2] = q[2];
    }
    spec.boundaries.push_back(p.start);
    OperatorPiece op;
    op.polys = {Polynomial{c}};
    spec.pieces.push_back(std::move(op));
  }
  return spec;
}

std::vector<float> read_f32_file(const std::string& path, std::size_t expected) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open float32 input: " + path);
  std::vector<float> buf(expected);
  if (expected > 0) {
    f.read(reinterpret_cast<char*>(buf.data()),
           static_cast<std::streamsize>(expected * sizeof(float)));
    if (!f) throw std::runtime_error("short read on float32 input: " + path);
  }
  return buf;
}

void write_i64_file(const std::string& path, const std::vector<u64>& vals) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open i64 output: " + path);
  std::vector<i64> out(vals.size());
  for (std::size_t i = 0; i < vals.size(); ++i) {
    out[i] = static_cast<i64>(vals[i]);
  }
  if (!out.empty()) {
    f.write(reinterpret_cast<const char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(i64)));
  }
}

struct Options {
  std::string gate = "gelu";
  std::string variant = "spline";
  std::string party;
  std::string ip = "127.0.0.1";
  int port = 43200;
  int threads = 4;
  std::size_t n = 65536;
  std::string key_dir;
  std::string in_file;
  std::string out_file;
  u64 seed = 0xC0FFEEULL;
  bool fix_dcf_leaf = false;
};

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--gate") && i + 1 < argc) opt.gate = argv[++i];
    else if (!std::strcmp(argv[i], "--variant") && i + 1 < argc)
      opt.variant = argv[++i];
    else if (!std::strcmp(argv[i], "--party") && i + 1 < argc)
      opt.party = argv[++i];
    else if (!std::strcmp(argv[i], "--ip") && i + 1 < argc)
      opt.ip = argv[++i];
    else if (!std::strcmp(argv[i], "--port") && i + 1 < argc)
      opt.port = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc)
      opt.threads = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--n") && i + 1 < argc)
      opt.n = std::stoull(argv[++i]);
    else if (!std::strcmp(argv[i], "--key-dir") && i + 1 < argc)
      opt.key_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--in-file") && i + 1 < argc)
      opt.in_file = argv[++i];
    else if (!std::strcmp(argv[i], "--out-file") && i + 1 < argc)
      opt.out_file = argv[++i];
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc)
      opt.seed = std::stoull(argv[++i]);
    else if (!std::strcmp(argv[i], "--fix-dcf-leaf"))
      opt.fix_dcf_leaf = true;
    else {
      std::cerr << "unknown arg: " << argv[i] << "\n";
      std::exit(2);
    }
  }
  if (opt.party.empty() || opt.key_dir.empty()) {
    std::cerr << "usage: bench_fusefss_cpu --party dealer|0|1 --key-dir DIR\n";
    std::exit(2);
  }
  if (opt.gate == "gelu_128x3072") {
    opt.n = 128ULL * 3072ULL;
  }
  if (opt.variant != "lut16" && opt.variant != "spline") {
    std::cerr << "invalid --variant: " << opt.variant << "\n";
    std::exit(2);
  }
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);
  omp_set_num_threads(std::max(1, opt.threads));
  std::filesystem::create_directories(opt.key_dir);

  if (opt.party == "dealer") {
    const auto t0 = std::chrono::steady_clock::now();
    const bool is_lut16 = (opt.variant == "lut16");
    const int in_bits = is_lut16 ? 16 : 32;
    const int in_scale =
        is_lut16
            ? ((opt.gate == "exp" || opt.gate == "reciprocal" ||
                opt.gate == "inv_sqrt")
                   ? 10
                   : 12)
            : 12;
    const int out_scale = is_lut16 ? 12 : (2 * 12 + 16);
    const int degree = is_lut16 ? 0 : 2;
    const u64 mask = mask_bits(in_bits);

    OperatorSpecification spec =
        is_lut16 ? build_lut16_spec(opt.gate, in_scale, out_scale)
                 : build_spline32_spec(opt.gate, in_scale, out_scale);

    std::mt19937_64 rng(opt.seed);
    const u64 r_in = rng() & mask;
    const u64 r0 = rng() & mask;
    const u64 r1 = (r_in - r0) & mask;

    suf::OperatorCompileOptions copts;
    copts.mask_aware = true;
    copts.input_mask = r_in;
    copts.party = 0;
    copts.seed = opt.seed ^ 0x9e3779b97f4a7c15ULL;
    const auto compiled = suf::compile_operator_spec(spec, copts);

    std::mt19937_64 rng0(opt.seed + 1);
    std::mt19937_64 rng1(opt.seed + 1);
    IntervalLutKeyV2 k0 = suf::gen_interval_lut_v2(
        compiled.interval_lookup.cutpoints, compiled.interval_lookup.payloads,
        in_bits, 0, rng0);
    IntervalLutKeyV2 k1 = suf::gen_interval_lut_v2(
        compiled.interval_lookup.cutpoints, compiled.interval_lookup.payloads,
        in_bits, 1, rng1);

    std::size_t dcf_leaf_flips = 0;
    if (opt.fix_dcf_leaf &&
        !(k0.hdr.flags & suf::kIntervalLutFlagDirectTable)) {
      // Workaround for upstream include/suf/crypto/dcf.hpp:149 checking
      // (s1.lo & 1ULL) instead of t1 at leaf correction g.
      const auto& cuts = compiled.interval_lookup.cutpoints;
      for (std::size_t b = 0; b < k0.dmpf.dcf_batch.keys.size(); ++b) {
        auto make_view = [](const suf::DcfKeyBatch& batch, std::size_t idx) {
          const auto& p = batch.keys[idx];
          suf::DcfKey view;
          view.n_bits = p.n_bits;
          view.root = p.root;
          view.scw.assign(batch.scw.begin() + p.scw_offset,
                          batch.scw.begin() + p.scw_offset + p.n_bits);
          view.vcw.assign(batch.vcw.begin() + p.vcw_offset,
                          batch.vcw.begin() + p.vcw_offset + p.n_bits);
          view.tcwL = p.tcwL;
          view.tcwR = p.tcwR;
          view.g = p.g;
          return view;
        };
        const u64 cut = cuts[b + 1];
        const auto v0 = make_view(k0.dmpf.dcf_batch, b);
        const auto v1 = make_view(k1.dmpf.dcf_batch, b);
        const u64 s =
            suf::eval_dcf_lt_cpu(0, v0, cut) + suf::eval_dcf_lt_cpu(1, v1, cut);
        if (s != 0) {
          k0.dmpf.dcf_batch.keys[b].g = 0ULL - k0.dmpf.dcf_batch.keys[b].g;
          k1.dmpf.dcf_batch.keys[b].g = 0ULL - k1.dmpf.dcf_batch.keys[b].g;
          ++dcf_leaf_flips;
        }
      }
    }

    save_party_key(opt.key_dir + "/p0.key",
                   PartyKeyFile{k0, r0, in_scale, out_scale, degree});
    save_party_key(opt.key_dir + "/p1.key",
                   PartyKeyFile{k1, r1, in_scale, out_scale, degree});

    const auto t1 = std::chrono::steady_clock::now();
    const double dealer_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const u64 single_key_bytes =
        std::max(logical_key_bytes(k0), logical_key_bytes(k1));
    std::cout << "{\"fusefss_cpu_result\":{"
              << "\"party\":\"dealer\","
              << "\"gate\":\"" << opt.gate << "\","
              << "\"variant\":\"" << opt.variant << "\","
              << "\"n\":" << opt.n << ","
              << "\"in_bits\":" << in_bits << ","
              << "\"in_scale\":" << in_scale << ","
              << "\"out_scale\":" << out_scale << ","
              << "\"intervals\":" << k0.hdr.intervals << ","
              << "\"fix_dcf_leaf\":" << (opt.fix_dcf_leaf ? "true" : "false")
              << ","
              << "\"dcf_leaf_flips\":" << dcf_leaf_flips << ","
              << "\"dealer_ms\":" << dealer_ms << ","
              << "\"single_gate_key_bytes\":" << single_key_bytes << ","
              << "\"key_bytes_1p\":" << single_key_bytes << "}}\n";
    return 0;
  }

  const int party = std::atoi(opt.party.c_str());
  if (party != 0 && party != 1) {
    std::cerr << "invalid --party: " << opt.party << "\n";
    return 2;
  }

  const PartyKeyFile pkf = load_party_key(
      opt.key_dir + (party == 0 ? "/p0.key" : "/p1.key"));
  const int in_bits = pkf.key.hdr.in_bits;
  const u64 mask = mask_bits(in_bits);
  const std::size_t n = opt.n;
  const std::size_t out_words = pkf.key.hdr.out_words;

  const int sock = (party == 0) ? open_server_socket(opt.ip, opt.port)
                                : connect_client_socket(opt.ip, opt.port);

  // Secret-share inputs ahead of the timed online phase, matching PriX and
  // SIGMA timing conventions (input sharing is excluded from online forward).
  std::vector<u64> x_share(n, 0);
  if (party == 0) {
    if (opt.in_file.empty()) {
      throw std::runtime_error("party 0 requires --in-file");
    }
    const auto floats = read_f32_file(opt.in_file, n);
    std::vector<u64> x1_share(n);
    std::mt19937_64 sh_rng(opt.seed + 77);
    for (std::size_t i = 0; i < n; ++i) {
      const u64 plain =
          static_cast<u64>(static_cast<i64>(
              std::llround(std::ldexp(static_cast<double>(floats[i]),
                                      pkf.in_scale)))) &
          mask;
      const u64 s1 = sh_rng() & mask;
      x1_share[i] = s1;
      x_share[i] = (plain - s1) & mask;
    }
    send_all(sock, x1_share.data(), n * sizeof(u64));
  } else {
    recv_all(sock, x_share.data(), n * sizeof(u64));
  }

  sync_barrier(sock, party);

  const auto t0 = std::chrono::steady_clock::now();

  // Round 1: open x_hat = (x + r) mod 2^in_bits using packed 2B (lut16) or 4B
  // (spline) ring elements.
  std::size_t bytes_sent_1p = 0;
  std::vector<u64> xhat(n, 0);
  if (in_bits <= 16) {
    std::vector<u16> tx(n), rx(n);
    for (std::size_t i = 0; i < n; ++i) {
      tx[i] = static_cast<u16>((x_share[i] + pkf.r_share) & mask);
    }
    const std::size_t msg_bytes = n * sizeof(u16);
    std::thread rx_thr([&]() { recv_all(sock, rx.data(), msg_bytes); });
    send_all(sock, tx.data(), msg_bytes);
    rx_thr.join();
    bytes_sent_1p = msg_bytes;
    for (std::size_t i = 0; i < n; ++i) {
      xhat[i] = static_cast<u64>(static_cast<u16>(tx[i] + rx[i])) & mask;
    }
  } else {
    std::vector<u32> tx(n), rx(n);
    for (std::size_t i = 0; i < n; ++i) {
      tx[i] = static_cast<u32>((x_share[i] + pkf.r_share) & mask);
    }
    const std::size_t msg_bytes = n * sizeof(u32);
    std::thread rx_thr([&]() { recv_all(sock, rx.data(), msg_bytes); });
    send_all(sock, tx.data(), msg_bytes);
    rx_thr.join();
    bytes_sent_1p = msg_bytes;
    for (std::size_t i = 0; i < n; ++i) {
      xhat[i] = static_cast<u64>(static_cast<u32>(tx[i] + rx[i])) & mask;
    }
  }

  // Evaluate FuseFSS IntervalLutKeyV2 across OpenMP threads.
  std::vector<u64> payload_out(n * out_words, 0);
  const int nthreads = std::max(1, opt.threads);
  if (nthreads == 1 || n < static_cast<std::size_t>(nthreads)) {
    suf::eval_interval_lut_v2_cpu(pkf.key, xhat, payload_out);
  } else {
#pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      const std::size_t begin = (n * static_cast<std::size_t>(tid)) /
                                static_cast<std::size_t>(nt);
      const std::size_t end = (n * static_cast<std::size_t>(tid + 1)) /
                              static_cast<std::size_t>(nt);
      if (end > begin) {
        std::vector<u64> chunk_in(xhat.begin() + static_cast<std::ptrdiff_t>(begin),
                                  xhat.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<u64> chunk_out;
        suf::eval_interval_lut_v2_cpu(pkf.key, chunk_in, chunk_out);
        std::copy(chunk_out.begin(), chunk_out.end(),
                  payload_out.begin() +
                      static_cast<std::ptrdiff_t>(begin * out_words));
      }
    }
  }

  // Evaluate masked degree-d Horner polynomial mod 2^64.
  std::vector<u64> y_share(n, 0);
#pragma omp parallel for schedule(static) if (n >= 1024)
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t base = i * out_words;
    if (pkf.degree == 0) {
      y_share[i] = payload_out[base];
    } else {
      const u64 u = xhat[i];
      u64 acc = payload_out[base + static_cast<std::size_t>(pkf.degree)];
      for (int k = pkf.degree - 1; k >= 0; --k) {
        acc = acc * u + payload_out[base + static_cast<std::size_t>(k)];
      }
      y_share[i] = acc;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double eval_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Reconstruct output on party 0 outside the online forward timer.
  if (party == 1) {
    send_all(sock, y_share.data(), n * sizeof(u64));
  } else {
    std::vector<u64> y1_share(n);
    recv_all(sock, y1_share.data(), n * sizeof(u64));
    for (std::size_t i = 0; i < n; ++i) {
      y_share[i] += y1_share[i];
    }
    if (!opt.out_file.empty()) {
      write_i64_file(opt.out_file, y_share);
    }
  }

  ::close(sock);

  const u64 single_key_bytes = logical_key_bytes(pkf.key);
  std::cout << "{\"fusefss_cpu_result\":{"
            << "\"party\":" << party << ","
            << "\"gate\":\"" << opt.gate << "\","
            << "\"variant\":\"" << opt.variant << "\","
            << "\"n\":" << n << ","
            << "\"threads\":" << opt.threads << ","
            << "\"in_bits\":" << in_bits << ","
            << "\"in_scale\":" << pkf.in_scale << ","
            << "\"out_scale\":" << pkf.out_scale << ","
            << "\"intervals\":" << pkf.key.hdr.intervals << ","
            << "\"rounds\":1,"
            << "\"bytes_sent_1p\":" << bytes_sent_1p << ","
            << "\"bytes_bidir\":" << (2ULL * bytes_sent_1p) << ","
            << "\"eval_ms\":" << eval_ms << ","
            << "\"single_gate_key_bytes\":" << single_key_bytes << ","
            << "\"key_bytes_1p\":" << single_key_bytes << "}}\n";
  return 0;
}

// Copyright (c) Mehmet Ugurbil.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Metal Shading Language (MSL) compute kernels for PriX on Apple Silicon:
//   - Bit-exact 64-bit ring (Z_{2^64}) matrix multiplication & im2col conv:
//     * 8-bit balanced signed radix-256 limb split + FP32 MPS matmul recombine
//       (exact for K_chunk <= 512 since 512 * 128^2 = 2^23 < 2^24 FP32 mantissa)
//     * Direct native uint64_t tiled GEMM & GEMV for small-M decode shapes
//   - Cryptographic ChaCha12 stream PRG ("PRXS"/"STRM"), bit-identical to
//     prix/random.py
//   - ChaCha12 / ChaCha20 FSS tree kernels (DPF, early-term DPF, arithmetic DCF,
//     leaf-folded vector DCF, fused spline gate, Grotto parities, one-hot DPF),
//     bit-identical to prix/fss/*

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. Bit-exact 64-bit ring matmul & im2col kernels
// ============================================================================

struct SplitParams {
    uint batch;
    uint rows;
    uint full_cols;
    uint k_start;
    uint k_len;
    uint transpose_slice;  // 0: slice cols [k_start, k_start+k_len), 1: slice rows [k_start, k_start+k_len)
};

// Splits a slice of int64/uint64 tensor into 8 balanced signed radix-256 float32
// digit planes in [-128, 127]: sum_d d_i * 256^d == x (mod 2^64).
// Plane layout: out[d * plane_elems + b * out_rows * out_cols + r * out_cols + c].
kernel void split_i64_to_8xf32(
    device const uint64_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SplitParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint out_rows = p.transpose_slice ? p.k_len : p.rows;
    uint out_cols = p.transpose_slice ? p.full_cols : p.k_len;
    uint plane_elems = p.batch * out_rows * out_cols;
    if (gid >= plane_elems) return;

    uint tmp = gid;
    uint c = tmp % out_cols;
    tmp /= out_cols;
    uint r = tmp % out_rows;
    uint b = tmp / out_rows;

    uint src_r = p.transpose_slice ? (p.k_start + r) : r;
    uint src_c = p.transpose_slice ? c : (p.k_start + c);
    uint64_t src_idx = (uint64_t(b) * uint64_t(p.rows) + uint64_t(src_r)) * uint64_t(p.full_cols) + uint64_t(src_c);

    uint64_t u = src[src_idx];
    int32_t carry = 0;
    for (uint d = 0; d < 8; ++d) {
        int32_t byte_val = int32_t((u >> (8u * d)) & 0xFFull) + carry;
        bool hi = byte_val >= 128;
        int32_t digit = hi ? (byte_val - 256) : byte_val;
        carry = hi ? 1 : 0;
        dst[uint64_t(d) * uint64_t(plane_elems) + uint64_t(gid)] = float(digit);
    }
}

struct RecombineParams {
    uint total_elems;
    uint n_terms;   // s + 1 pairs in [1, 8]
    uint shift_bits;  // 8 * s
    uint accumulate;  // 0: overwrite out, 1: add mod 2^64 to out
};

// Converts exact float32 pair products (bounded by 512 * 128^2 = 2^23 < 2^24)
// for diagonal s to uint64, shifts by 8*s, and accumulates mod 2^64.
kernel void accum_diag_f32_to_i64(
    device const float* prods [[buffer(0)]],
    device uint64_t* out [[buffer(1)]],
    constant RecombineParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    uint64_t diag_sum = 0;
    for (uint t = 0; t < p.n_terms; ++t) {
        float val = prods[uint64_t(t) * uint64_t(p.total_elems) + uint64_t(gid)];
        int64_t iv = int64_t(val);
        diag_sum += uint64_t(iv);
    }
    uint64_t term = diag_sum << p.shift_bits;
    if (p.accumulate) {
        out[gid] += term;
    } else {
        out[gid] = term;
    }
}

struct GemmU64Params {
    uint B;
    uint M;
    uint K;
    uint N;
    uint a_batch_stride;
    uint b_batch_stride;
};

// Direct native uint64_t GEMV/small-M matmul (mod 2^64), coalesced along N.
kernel void ring_gemv_u64(
    device const uint64_t* A [[buffer(0)]],
    device const uint64_t* B [[buffer(1)]],
    device uint64_t* C [[buffer(2)]],
    constant GemmU64Params& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    uint b = gid.z;
    if (n >= p.N || m >= p.M || b >= p.B) return;

    device const uint64_t* a_row = A + uint64_t(b) * uint64_t(p.a_batch_stride) + uint64_t(m) * uint64_t(p.K);
    device const uint64_t* b_mat = B + uint64_t(b) * uint64_t(p.b_batch_stride);

    uint64_t acc = 0;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        acc += a_row[k + 0] * b_mat[uint64_t(k + 0) * uint64_t(p.N) + n];
        acc += a_row[k + 1] * b_mat[uint64_t(k + 1) * uint64_t(p.N) + n];
        acc += a_row[k + 2] * b_mat[uint64_t(k + 2) * uint64_t(p.N) + n];
        acc += a_row[k + 3] * b_mat[uint64_t(k + 3) * uint64_t(p.N) + n];
    }
    for (; k < p.K; ++k) {
        acc += a_row[k] * b_mat[uint64_t(k) * uint64_t(p.N) + n];
    }
    C[(uint64_t(b) * uint64_t(p.M) + uint64_t(m)) * uint64_t(p.N) + n] = acc;
}

// 32x32 output tile, 8x8 threadgroup (4x4 register blocking) native uint64_t GEMM mod 2^64.
constant constexpr uint TILE_M_U64 = 32;
constant constexpr uint TILE_N_U64 = 32;
constant constexpr uint TILE_K_U64 = 16;

kernel void ring_gemm_tiled_u64(
    device const uint64_t* A [[buffer(0)]],
    device const uint64_t* B [[buffer(1)]],
    device uint64_t* C [[buffer(2)]],
    constant GemmU64Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint b = tgid.z;
    if (b >= p.B) return;

    uint n0 = tgid.x * TILE_N_U64;
    uint m0 = tgid.y * TILE_M_U64;
    uint flat = tid.y * 8u + tid.x;  // 0..63 across 8x8 threadgroup

    threadgroup uint64_t As[TILE_M_U64][TILE_K_U64 + 1];
    threadgroup uint64_t Bs[TILE_K_U64][TILE_N_U64 + 1];

    device const uint64_t* a_mat = A + uint64_t(b) * uint64_t(p.a_batch_stride);
    device const uint64_t* b_mat = B + uint64_t(b) * uint64_t(p.b_batch_stride);

    uint64_t acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = 0ull;
        }
    }

    uint r0 = tid.y * 4u;
    uint c0 = tid.x * 4u;
    for (uint k0 = 0; k0 < p.K; k0 += TILE_K_U64) {
        for (uint s = 0; s < 8; ++s) {
            uint a_idx = flat + s * 64u;
            uint ar = a_idx >> 4;
            uint ak = a_idx & 15u;
            uint gm = m0 + ar;
            uint gk = k0 + ak;
            As[ar][ak] = (gm < p.M && gk < p.K)
                ? a_mat[uint64_t(gm) * uint64_t(p.K) + gk]
                : 0ull;

            uint b_idx = flat + s * 64u;
            uint bk = b_idx >> 5;
            uint bc = b_idx & 31u;
            uint gb = k0 + bk;
            uint gn = n0 + bc;
            Bs[bk][bc] = (gb < p.K && gn < p.N)
                ? b_mat[uint64_t(gb) * uint64_t(p.N) + gn]
                : 0ull;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < TILE_K_U64; ++t) {
            uint64_t a_reg[4] = {As[r0 + 0][t], As[r0 + 1][t], As[r0 + 2][t], As[r0 + 3][t]};
            uint64_t b_reg[4] = {Bs[t][c0 + 0], Bs[t][c0 + 1], Bs[t][c0 + 2], Bs[t][c0 + 3]};
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t c_base = uint64_t(b) * uint64_t(p.M) * uint64_t(p.N);
    for (uint i = 0; i < 4; ++i) {
        uint gm = m0 + r0 + i;
        if (gm < p.M) {
            uint64_t row_off = c_base + uint64_t(gm) * uint64_t(p.N);
            for (uint j = 0; j < 4; ++j) {
                uint gn = n0 + c0 + j;
                if (gn < p.N) {
                    C[row_off + gn] = acc[i][j];
                }
            }
        }
    }
}

struct Im2Col2DParams {
    uint N;
    uint C_in;
    uint H_in;
    uint W_in;
    uint K_h;
    uint K_w;
    uint H_out;
    uint W_out;
    uint stride_h;
    uint stride_w;
    uint pad_h;
    uint pad_w;
    uint dil_h;
    uint dil_w;
    uint groups;
};

// Extracts NCHW int64 input into (groups, N * H_out * W_out, (C_in/groups) * K_h * K_w)
// so grouped/ungrouped conv1d (H=1) and conv2d execute as one batched ring matmul.
kernel void im2col_i64(
    device const uint64_t* x [[buffer(0)]],
    device uint64_t* col [[buffer(1)]],
    constant Im2Col2DParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint cin_g = p.C_in / p.groups;
    uint k_dim = cin_g * p.K_h * p.K_w;
    uint m_dim = p.N * p.H_out * p.W_out;
    uint total = p.groups * m_dim * k_dim;
    if (gid >= total) return;

    uint tmp = gid;
    uint k_idx = tmp % k_dim;
    tmp /= k_dim;
    uint m_idx = tmp % m_dim;
    uint g = tmp / m_dim;

    uint kw = k_idx % p.K_w;
    uint kt = k_idx / p.K_w;
    uint kh = kt % p.K_h;
    uint cg = kt / p.K_h;
    uint c = g * cin_g + cg;

    uint ow = m_idx % p.W_out;
    uint mt = m_idx / p.W_out;
    uint oh = mt % p.H_out;
    uint n = mt / p.H_out;

    int ih = int(oh * p.stride_h + kh * p.dil_h) - int(p.pad_h);
    int iw = int(ow * p.stride_w + kw * p.dil_w) - int(p.pad_w);

    uint64_t val = 0ull;
    if (ih >= 0 && ih < int(p.H_in) && iw >= 0 && iw < int(p.W_in)) {
        val = x[((n * p.C_in + c) * p.H_in + uint(ih)) * p.W_in + uint(iw)];
    }
    col[gid] = val;
}

struct Col2Out2DParams {
    uint N;
    uint C_out;
    uint H_out;
    uint W_out;
    uint groups;
};

// Reorders batched matmul output (groups, N * H_out * W_out, C_out/groups)
// into NCHW (N, C_out, H_out, W_out).
kernel void col2out_i64(
    device const uint64_t* mat [[buffer(0)]],
    device uint64_t* out [[buffer(1)]],
    constant Col2Out2DParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint hw = p.H_out * p.W_out;
    uint total = p.N * p.C_out * hw;
    if (gid >= total) return;

    uint tmp = gid;
    uint pos = tmp % hw;
    tmp /= hw;
    uint co = tmp % p.C_out;
    uint n = tmp / p.C_out;

    uint cout_g = p.C_out / p.groups;
    uint g = co / cout_g;
    uint cg = co % cout_g;
    uint m_dim = p.N * hw;
    uint m_idx = n * hw + pos;

    out[gid] = mat[(g * m_dim + m_idx) * cout_g + cg];
}

// ============================================================================
// 2. ChaCha Core (RFC 8439, 128-bit key)
// ============================================================================

inline void chacha_qr(thread uint32_t& a, thread uint32_t& b,
                      thread uint32_t& c, thread uint32_t& d) {
    a += b; d = rotate(d ^ a, 16u);
    c += d; b = rotate(b ^ c, 12u);
    a += b; d = rotate(d ^ a, 8u);
    c += d; b = rotate(b ^ c, 7u);
}

inline void chacha_core(thread uint32_t init[16], uint rounds, thread uint32_t out[16]) {
    uint32_t x[16];
    for (uint i = 0; i < 16; ++i) x[i] = init[i];
    uint half_rounds = rounds >> 1;
    for (uint r = 0; r < half_rounds; ++r) {
        chacha_qr(x[0], x[4], x[8],  x[12]);
        chacha_qr(x[1], x[5], x[9],  x[13]);
        chacha_qr(x[2], x[6], x[10], x[14]);
        chacha_qr(x[3], x[7], x[11], x[15]);
        chacha_qr(x[0], x[5], x[10], x[15]);
        chacha_qr(x[1], x[6], x[11], x[12]);
        chacha_qr(x[2], x[7], x[8],  x[13]);
        chacha_qr(x[3], x[4], x[9],  x[14]);
    }
    for (uint i = 0; i < 16; ++i) out[i] = x[i] + init[i];
}

inline void chacha_fss_block_u32(uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3,
                                 uint32_t nonce, uint rounds,
                                 thread uint32_t out[16]) {
    uint32_t k0m = k0 & 0xFFFFFFFCu;
    uint32_t init[16] = {
        0x61707865u, 0x3120646Eu, 0x79622D36u, 0x6B206574u,
        k0m, k1, k2, k3,
        k0m, k1, k2, k3,
        0u, nonce, 0u, 0u
    };
    chacha_core(init, rounds, out);
}

inline void chacha_fss_block(uint64_t seed_lo, uint64_t seed_hi,
                             uint32_t nonce, uint rounds,
                             thread uint32_t out[16]) {
    chacha_fss_block_u32(uint32_t(seed_lo), uint32_t(seed_lo >> 32),
                         uint32_t(seed_hi), uint32_t(seed_hi >> 32),
                         nonce, rounds, out);
}

inline uint64_t pack_u64(uint32_t lo, uint32_t hi) {
    return uint64_t(lo) | (uint64_t(hi) << 32);
}

inline uint64_t sel64(uint64_t bit, uint64_t if1, uint64_t if0) {
    uint64_t m = 0ull - bit;
    return (if1 & m) | (if0 & ~m);
}

// ============================================================================
// 3. ChaCha12 Stream PRG (bit-identical to prix/random.py)
// ============================================================================

struct ChaChaStreamParams {
    uint64_t k0;
    uint64_t k1;
    uint64_t offset;
    uint64_t n_u64;
};

kernel void chacha12_ctr_u64(
    device uint64_t* out [[buffer(0)]],
    constant ChaChaStreamParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t start = p.offset & 7ull;
    uint64_t total_blocks = (start + p.n_u64 + 7ull) >> 3;
    if (uint64_t(gid) >= total_blocks) return;

    uint64_t blk = (p.offset >> 3) + uint64_t(gid);
    uint32_t k0 = uint32_t(p.k0);
    uint32_t k1 = uint32_t(p.k0 >> 32);
    uint32_t k2 = uint32_t(p.k1);
    uint32_t k3 = uint32_t(p.k1 >> 32);
    uint32_t init[16] = {
        0x61707865u, 0x3120646Eu, 0x79622D36u, 0x6B206574u,
        k0, k1, k2, k3,
        k0, k1, k2, k3,
        uint32_t(blk), uint32_t(blk >> 32), 0x53585250u, 0x4D525453u
    };
    uint32_t w[16];
    chacha_core(init, 12u, w);

    uint64_t base_idx = uint64_t(gid) * 8ull;
    for (uint i = 0; i < 8; ++i) {
        uint64_t stream_pos = base_idx + uint64_t(i);
        if (stream_pos >= start) {
            uint64_t out_idx = stream_pos - start;
            if (out_idx < p.n_u64) {
                out[out_idx] = pack_u64(w[2 * i], w[2 * i + 1]);
            }
        }
    }
}

// ============================================================================
// 4. ChaCha12/20 FSS Kernels (DPF, DCF, vDCF, Spline, Grotto, One-Hot)
// ============================================================================

constant constexpr uint32_t NONCE_PRG4 = 0x50524734u;  // "PRG4"
constant constexpr uint32_t NONCE_LEAF = 0x4641454Cu;  // "LEAF"
constant constexpr uint32_t NONCE_DCFL = 0x4443464Cu;  // "DCFL"
constant constexpr uint32_t NONCE_VCF0 = 0x56434630u;  // "VCF0"
constant constexpr uint32_t NONCE_VCF_LEAF = 0x56434640u;  // "VCF@" (packed leaves)

struct DpfGenParams {
    uint n;
    uint nbits;
    uint early_term;
    uint rounds;
};

kernel void dpf_gen_chacha(
    device const uint64_t* alpha [[buffer(0)]],
    device const uint64_t* k0_in [[buffer(1)]],
    device const uint64_t* k1_in [[buffer(2)]],
    device uint64_t* cw_out [[buffer(3)]],
    constant DpfGenParams& p [[buffer(4)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n) return;
    uint64_t a = alpha[j];
    uint64_t s0_lo = k0_in[j] & ~3ull;
    uint64_t s0_hi = k0_in[p.n + j];
    uint64_t s1_lo = k1_in[j] & ~3ull;
    uint64_t s1_hi = k1_in[p.n + j];
    uint64_t t0 = 0ull;
    uint64_t t1 = 1ull;

    bool use_et = (p.early_term != 0u) && (p.nbits >= 8u);
    uint tree_steps = use_et ? (p.nbits - 7u) : p.nbits;

    uint32_t w0[16], w1[16];
    for (uint lvl = 0; lvl < tree_steps; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint64_t ai = (a >> shift) & 1ull;
        chacha_fss_block(s0_lo, s0_hi, NONCE_PRG4, p.rounds, w0);
        chacha_fss_block(s1_lo, s1_hi, NONCE_PRG4, p.rounds, w1);

        uint64_t s0L_lo = pack_u64(w0[0], w0[1]) & ~3ull;
        uint64_t s0L_hi = pack_u64(w0[2], w0[3]);
        uint64_t s0R_lo = pack_u64(w0[4], w0[5]) & ~3ull;
        uint64_t s0R_hi = pack_u64(w0[6], w0[7]);
        uint64_t t0L = uint64_t(w0[8] & 1u);
        uint64_t t0R = uint64_t(w0[9] & 1u);

        uint64_t s1L_lo = pack_u64(w1[0], w1[1]) & ~3ull;
        uint64_t s1L_hi = pack_u64(w1[2], w1[3]);
        uint64_t s1R_lo = pack_u64(w1[4], w1[5]) & ~3ull;
        uint64_t s1R_hi = pack_u64(w1[6], w1[7]);
        uint64_t t1L = uint64_t(w1[8] & 1u);
        uint64_t t1R = uint64_t(w1[9] & 1u);

        uint64_t s_cw_lo = sel64(ai, s0L_lo ^ s1L_lo, s0R_lo ^ s1R_lo) & ~3ull;
        uint64_t s_cw_hi = sel64(ai, s0L_hi ^ s1L_hi, s0R_hi ^ s1R_hi);
        uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ull;
        uint64_t t_cw_R = t0R ^ t1R ^ ai;

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n);
        cw_out[cw_off + j] = s_cw_lo | t_cw_L | (t_cw_R << 1);
        cw_out[cw_off + p.n + j] = s_cw_hi;

        uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
        uint64_t m0 = 0ull - t0;
        uint64_t m1 = 0ull - t1;
        s0_lo = sel64(ai, s0R_lo, s0L_lo) ^ (s_cw_lo & m0);
        s0_hi = sel64(ai, s0R_hi, s0L_hi) ^ (s_cw_hi & m0);
        s1_lo = sel64(ai, s1R_lo, s1L_lo) ^ (s_cw_lo & m1);
        s1_hi = sel64(ai, s1R_hi, s1L_hi) ^ (s_cw_hi & m1);
        t0 = sel64(ai, t0R, t0L) ^ (t0 & t_cw_keep);
        t1 = sel64(ai, t1R, t1L) ^ (t1 & t_cw_keep);
    }

    if (use_et) {
        chacha_fss_block(s0_lo, s0_hi, NONCE_LEAF, p.rounds, w0);
        chacha_fss_block(s1_lo, s1_hi, NONCE_LEAF, p.rounds, w1);
        uint64_t g0_lo = pack_u64(w0[0], w0[1]);
        uint64_t g0_hi = pack_u64(w0[2], w0[3]);
        uint64_t g1_lo = pack_u64(w1[0], w1[1]);
        uint64_t g1_hi = pack_u64(w1[2], w1[3]);
        uint64_t a_lo = a & 127ull;
        uint64_t cdf_lo = (a_lo == 0ull) ? 0ull : ((a_lo >= 64ull) ? ~0ull : ((1ull << a_lo) - 1ull));
        uint64_t cdf_hi = (a_lo <= 64ull) ? 0ull : ((1ull << (a_lo - 64ull)) - 1ull);
        uint64_t cw_off = uint64_t(tree_steps) * 2ull * uint64_t(p.n);
        cw_out[cw_off + j] = g0_lo ^ g1_lo ^ cdf_lo;
        cw_out[cw_off + p.n + j] = g0_hi ^ g1_hi ^ cdf_hi;
    }
}

struct DpfEvalParams {
    uint m_queries;
    uint n_elems;
    uint party_id;
    uint nbits;
    uint early_term;
    uint rounds;
};

kernel void dpf_eval_lt_chacha(
    device const uint64_t* x [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device uint64_t* out [[buffer(3)]],
    constant DpfEvalParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.m_queries * p.n_elems;
    if (gid >= total) return;
    uint j = gid % p.n_elems;
    uint64_t xv = x[gid];
    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[p.n_elems + j];
    uint64_t t = uint64_t(p.party_id & 1u);
    uint64_t acc = 0ull;

    bool use_et = (p.early_term != 0u) && (p.nbits >= 8u);
    uint tree_steps = use_et ? (p.nbits - 7u) : p.nbits;

    uint32_t w[16];
    for (uint lvl = 0; lvl < tree_steps; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint64_t xi = (xv >> shift) & 1ull;
        chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);

        uint64_t s_nr_lo = (xi ? pack_u64(w[4], w[5]) : pack_u64(w[0], w[1])) & ~3ull;
        uint64_t s_nr_hi = (xi ? pack_u64(w[6], w[7]) : pack_u64(w[2], w[3]));
        uint64_t t_nr = uint64_t((xi ? w[9] : w[8]) & 1u);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + p.n_elems + j];
        uint64_t t_cw = (cw_lo >> xi) & 1ull;
        uint64_t m = 0ull - t;

        s_lo = s_nr_lo ^ ((cw_lo & ~3ull) & m);
        s_hi = s_nr_hi ^ (cw_hi & m);
        uint64_t t_next = t_nr ^ (t & t_cw);
        acc ^= (1ull - xi) & (t ^ t_next);
        t = t_next;
    }

    if (use_et) {
        chacha_fss_block(s_lo, s_hi, NONCE_LEAF, p.rounds, w);
        uint64_t cw_off = uint64_t(tree_steps) * 2ull * uint64_t(p.n_elems);
        uint64_t m = 0ull - t;
        uint64_t u_lo = pack_u64(w[0], w[1]) ^ (cw_all[cw_off + j] & m);
        uint64_t u_hi = pack_u64(w[2], w[3]) ^ (cw_all[cw_off + p.n_elems + j] & m);
        uint64_t x_lo = xv & 127ull;
        uint64_t u_word = (x_lo >= 64ull) ? u_hi : u_lo;
        uint64_t leaf_bit = (u_word >> (x_lo & 63ull)) & 1ull;
        out[gid] = (acc ^ leaf_bit) & 1ull;
    } else {
        out[gid] = acc & 1ull;
    }
}

struct DcfParams {
    uint n;
    uint nbits;
    uint party_id;
    uint rounds;
    uint trunc_mode;
};

kernel void dcf_gen_arith_chacha(
    device const uint64_t* alpha [[buffer(0)]],
    device const uint64_t* k0_in [[buffer(1)]],
    device const uint64_t* k1_in [[buffer(2)]],
    device uint64_t* cw_out [[buffer(3)]],
    device int64_t* v_cw_out [[buffer(4)]],
    device int64_t* g_cw_out [[buffer(5)]],
    constant DcfParams& p [[buffer(6)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n) return;
    uint64_t a = alpha[j];
    uint64_t k0_lo = k0_in[j];
    uint64_t k0_hi = k0_in[p.n + j];
    uint64_t k1_lo = k1_in[j];
    uint64_t k1_hi = k1_in[p.n + j];
    uint32_t s0_0 = uint32_t(k0_lo) & 0xFFFFFFFCu;
    uint32_t s0_1 = uint32_t(k0_lo >> 32);
    uint32_t s0_2 = uint32_t(k0_hi);
    uint32_t s0_3 = uint32_t(k0_hi >> 32);
    uint32_t s1_0 = uint32_t(k1_lo) & 0xFFFFFFFCu;
    uint32_t s1_1 = uint32_t(k1_lo >> 32);
    uint32_t s1_2 = uint32_t(k1_hi);
    uint32_t s1_3 = uint32_t(k1_hi >> 32);
    uint32_t t0 = 0u;
    uint32_t t1 = 1u;
    uint64_t V = 0ull;

    uint cw_lvls = (p.nbits > 3u) ? (p.nbits - 3u) : 0u;
    uint leaf_bits = p.nbits - cw_lvls;
    uint64_t leaf_mask = (1ull << leaf_bits) - 1ull;

    uint32_t w0[16], w1[16];
    for (uint lvl = 0; lvl < cw_lvls; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint64_t ai = (a >> shift) & 1ull;
        bool go_r = (ai != 0ull);
        chacha_fss_block_u32(s0_0, s0_1, s0_2, s0_3, NONCE_PRG4, p.rounds, w0);
        chacha_fss_block_u32(s1_0, s1_1, s1_2, s1_3, NONCE_PRG4, p.rounds, w1);

        uint32_t s0L_0 = w0[0] & 0xFFFFFFFCu, s0L_1 = w0[1], s0L_2 = w0[2], s0L_3 = w0[3];
        uint32_t s0R_0 = w0[4] & 0xFFFFFFFCu, s0R_1 = w0[5], s0R_2 = w0[6], s0R_3 = w0[7];
        uint32_t t0L = w0[8] & 1u, t0R = w0[9] & 1u;
        uint64_t v0L = pack_u64(w0[10], w0[11]);
        uint64_t v0R = pack_u64(w0[12], w0[13]);

        uint32_t s1L_0 = w1[0] & 0xFFFFFFFCu, s1L_1 = w1[1], s1L_2 = w1[2], s1L_3 = w1[3];
        uint32_t s1R_0 = w1[4] & 0xFFFFFFFCu, s1R_1 = w1[5], s1R_2 = w1[6], s1R_3 = w1[7];
        uint32_t t1L = w1[8] & 1u, t1R = w1[9] & 1u;
        uint64_t v1L = pack_u64(w1[10], w1[11]);
        uint64_t v1R = pack_u64(w1[12], w1[13]);

        uint32_t s_cw0 = (go_r ? (s0L_0 ^ s1L_0) : (s0R_0 ^ s1R_0)) & 0xFFFFFFFCu;
        uint32_t s_cw1 = go_r ? (s0L_1 ^ s1L_1) : (s0R_1 ^ s1R_1);
        uint32_t s_cw2 = go_r ? (s0L_2 ^ s1L_2) : (s0R_2 ^ s1R_2);
        uint32_t s_cw3 = go_r ? (s0L_3 ^ s1L_3) : (s0R_3 ^ s1R_3);
        uint32_t t_cw_L = t0L ^ t1L ^ uint32_t(ai) ^ 1u;
        uint32_t t_cw_R = t0R ^ t1R ^ uint32_t(ai);

        uint64_t dL = v0L - v1L;
        uint64_t dR = v0R - v1R;
        uint64_t d_lose = sel64(ai, dL, dR);
        uint64_t d_keep = sel64(ai, dR, dL);
        uint64_t raw_vcw = ai - V - d_lose;
        uint64_t v_cw_u = sel64(uint64_t(t1), 0ull - raw_vcw, raw_vcw);
        V = V + d_keep + sel64(uint64_t(t1), 0ull - v_cw_u, v_cw_u);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n);
        cw_out[cw_off + j] = pack_u64(s_cw0 | t_cw_L | (t_cw_R << 1), s_cw1);
        cw_out[cw_off + p.n + j] = pack_u64(s_cw2, s_cw3);
        v_cw_out[uint64_t(lvl) * uint64_t(p.n) + j] = int64_t(v_cw_u);

        uint32_t t_cw_keep = go_r ? t_cw_R : t_cw_L;
        uint32_t m0 = 0u - t0;
        uint32_t m1 = 0u - t1;
        s0_0 = (go_r ? s0R_0 : s0L_0) ^ (s_cw0 & m0);
        s0_1 = (go_r ? s0R_1 : s0L_1) ^ (s_cw1 & m0);
        s0_2 = (go_r ? s0R_2 : s0L_2) ^ (s_cw2 & m0);
        s0_3 = (go_r ? s0R_3 : s0L_3) ^ (s_cw3 & m0);
        s1_0 = (go_r ? s1R_0 : s1L_0) ^ (s_cw0 & m1);
        s1_1 = (go_r ? s1R_1 : s1L_1) ^ (s_cw1 & m1);
        s1_2 = (go_r ? s1R_2 : s1L_2) ^ (s_cw2 & m1);
        s1_3 = (go_r ? s1R_3 : s1L_3) ^ (s_cw3 & m1);
        t0 = (go_r ? t0R : t0L) ^ (t0 & t_cw_keep);
        t1 = (go_r ? t1R : t1L) ^ (t1 & t_cw_keep);
    }
    // 3-bit early-terminated leaf: 1 ChaCha block yields all 8 int64 words.
    chacha_fss_block_u32(s0_0, s0_1, s0_2, s0_3, NONCE_DCFL, p.rounds, w0);
    chacha_fss_block_u32(s1_0, s1_1, s1_2, s1_3, NONCE_DCFL, p.rounds, w1);
    uint64_t a_lo = a & leaf_mask;
    uint64_t t1_u = uint64_t(t1);
    for (uint b = 0; b < 8u; ++b) {
        uint64_t d_b = pack_u64(w0[2 * b], w0[2 * b + 1]) - pack_u64(w1[2 * b], w1[2 * b + 1]);
        uint64_t raw_b = (uint64_t(b) < a_lo ? 1ull : 0ull) - V - d_b;
        g_cw_out[uint64_t(b) * uint64_t(p.n) + j] = int64_t(sel64(t1_u, 0ull - raw_b, raw_b));
    }
}

inline uint64_t dcf_eval_arith_u32_walk(
    uint64_t xv,
    device const uint64_t* s_init,
    device const uint64_t* cw_all,
    device const int64_t* v_cw_all,
    device const int64_t* g_cw,
    constant DcfParams& p,
    uint j
) {
    uint64_t s_lo0 = s_init[j];
    uint64_t s_hi0 = s_init[p.n + j];
    uint32_t s0 = uint32_t(s_lo0) & 0xFFFFFFFCu;
    uint32_t s1 = uint32_t(s_lo0 >> 32);
    uint32_t s2 = uint32_t(s_hi0);
    uint32_t s3 = uint32_t(s_hi0 >> 32);
    uint32_t t = p.party_id & 1u;
    uint64_t acc = 0ull;

    uint cw_lvls = (p.nbits > 3u) ? (p.nbits - 3u) : 0u;
    uint leaf_bits = p.nbits - cw_lvls;
    uint64_t leaf_mask = (1ull << leaf_bits) - 1ull;

    uint32_t w[16];
    for (uint lvl = 0; lvl < cw_lvls; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint32_t xi = uint32_t(xv >> shift) & 1u;
        bool go_r = (xi != 0u);
        chacha_fss_block_u32(s0, s1, s2, s3, NONCE_PRG4, p.rounds, w);

        uint32_t s_nr0 = (go_r ? w[4] : w[0]) & 0xFFFFFFFCu;
        uint32_t s_nr1 = go_r ? w[5] : w[1];
        uint32_t s_nr2 = go_r ? w[6] : w[2];
        uint32_t s_nr3 = go_r ? w[7] : w[3];
        uint32_t t_nr = (go_r ? w[9] : w[8]) & 1u;
        uint64_t v_raw = go_r ? pack_u64(w[12], w[13]) : pack_u64(w[10], w[11]);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + p.n + j];
        uint32_t t_cw = uint32_t(cw_lo >> xi) & 1u;
        uint64_t v_cw_u = uint64_t(v_cw_all[uint64_t(lvl) * uint64_t(p.n) + j]);
        uint32_t m32 = 0u - t;
        uint64_t m64 = 0ull - uint64_t(t);

        acc += v_raw + (v_cw_u & m64);
        s0 = s_nr0 ^ ((uint32_t(cw_lo) & 0xFFFFFFFCu) & m32);
        s1 = s_nr1 ^ (uint32_t(cw_lo >> 32) & m32);
        s2 = s_nr2 ^ (uint32_t(cw_hi) & m32);
        s3 = s_nr3 ^ (uint32_t(cw_hi >> 32) & m32);
        t = t_nr ^ (t & t_cw);
    }
    chacha_fss_block_u32(s0, s1, s2, s3, NONCE_DCFL, p.rounds, w);
    uint x_lo = uint(xv & leaf_mask);
    uint64_t v_leaf = pack_u64(w[2 * x_lo], w[2 * x_lo + 1]);
    acc += v_leaf + (uint64_t(g_cw[uint64_t(x_lo) * uint64_t(p.n) + j]) & (0ull - uint64_t(t)));
    return acc;
}

kernel void dcf_eval_arith_chacha(
    device const uint64_t* x [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device const int64_t* v_cw_all [[buffer(3)]],
    device const int64_t* g_cw [[buffer(4)]],
    device int64_t* out [[buffer(5)]],
    constant DcfParams& p [[buffer(6)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n) return;
    uint64_t acc = dcf_eval_arith_u32_walk(x[j], s_init, cw_all, v_cw_all, g_cw, p, j);
    out[j] = int64_t((p.party_id == 1u) ? (0ull - acc) : acc);
}

kernel void sigma_trunc_eval_chacha(
    device const uint64_t* x [[buffer(0)]],
    device const int64_t* r_hi [[buffer(1)]],
    device const int64_t* msb_r [[buffer(2)]],
    device const uint64_t* s_init [[buffer(3)]],
    device const uint64_t* cw_all [[buffer(4)]],
    device const int64_t* v_cw_all [[buffer(5)]],
    device const int64_t* g_cw [[buffer(6)]],
    device int64_t* out [[buffer(7)]],
    constant DcfParams& p [[buffer(8)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n) return;
    uint64_t xv = x[j];
    uint64_t acc = dcf_eval_arith_u32_walk(xv, s_init, cw_all, v_cw_all, g_cw, p, j);
    uint64_t carry_u = (p.party_id == 1u) ? (0ull - acc) : acc;
    uint64_t x_hi = (p.nbits >= 64u) ? 0ull : (xv >> p.nbits);
    uint64_t tr = ((p.party_id == 0u) ? x_hi : 0ull) - uint64_t(r_hi[j]) - carry_u;
    if (p.trunc_mode == 2u) {
        uint64_t not_msb_mask = (xv >> 63) - 1ull;
        if (p.nbits < 64u) {
            tr += (uint64_t(msb_r[j]) & not_msb_mask) << (64u - p.nbits);
        }
        if (p.party_id == 0u && p.nbits <= 62u) {
            tr -= (1ull << (62u - p.nbits));
        }
    }
    out[j] = int64_t(tr);
}

struct VdcfParams {
    uint m_queries;
    uint n_elems;
    uint p_width;
    uint party_id;
    uint nbits;
    uint leaf_bits;
    uint rounds;
};

kernel void vdcf_gen_chacha(
    device const uint64_t* alpha [[buffer(0)]],
    device const int64_t* beta [[buffer(1)]],
    device const uint64_t* k0_in [[buffer(2)]],
    device const uint64_t* k1_in [[buffer(3)]],
    device uint64_t* cw_out [[buffer(4)]],
    device int64_t* v_cw_out [[buffer(5)]],
    device int64_t* g_cw_out [[buffer(6)]],
    constant VdcfParams& p [[buffer(7)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n_elems) return;
    uint64_t a = alpha[j];
    uint64_t s0_lo = k0_in[j] & ~3ull;
    uint64_t s0_hi = k0_in[p.n_elems + j];
    uint64_t s1_lo = k1_in[j] & ~3ull;
    uint64_t s1_hi = k1_in[p.n_elems + j];
    uint64_t t0 = 0ull;
    uint64_t t1 = 1ull;
    uint64_t V[3] = {0ull, 0ull, 0ull};
    uint64_t b_u[3] = {0ull, 0ull, 0ull};
    for (uint c = 0; c < p.p_width; ++c) {
        b_u[c] = uint64_t(beta[uint64_t(j) * p.p_width + c]);
    }

    uint leaf_bits = p.leaf_bits;
    uint cw_lvls = p.nbits - leaf_bits;
    uint n_leaves = 1u << leaf_bits;
    uint64_t leaf_mask = uint64_t(n_leaves - 1u);

    uint32_t w0L[16], w0R[16], w1L[16], w1R[16];
    for (uint lvl = 0; lvl < cw_lvls; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint64_t ai = (a >> shift) & 1ull;

        chacha_fss_block(s0_lo, s0_hi, NONCE_VCF0 + 0u, p.rounds, w0L);
        chacha_fss_block(s0_lo, s0_hi, NONCE_VCF0 + 1u, p.rounds, w0R);
        chacha_fss_block(s1_lo, s1_hi, NONCE_VCF0 + 0u, p.rounds, w1L);
        chacha_fss_block(s1_lo, s1_hi, NONCE_VCF0 + 1u, p.rounds, w1R);

        uint64_t s0L_lo = pack_u64(w0L[0], w0L[1]) & ~3ull;
        uint64_t s0L_hi = pack_u64(w0L[2], w0L[3]);
        uint64_t s0R_lo = pack_u64(w0R[0], w0R[1]) & ~3ull;
        uint64_t s0R_hi = pack_u64(w0R[2], w0R[3]);
        uint64_t t0L = uint64_t(w0L[4] & 1u);
        uint64_t t0R = uint64_t(w0R[4] & 1u);

        uint64_t s1L_lo = pack_u64(w1L[0], w1L[1]) & ~3ull;
        uint64_t s1L_hi = pack_u64(w1L[2], w1L[3]);
        uint64_t s1R_lo = pack_u64(w1R[0], w1R[1]) & ~3ull;
        uint64_t s1R_hi = pack_u64(w1R[2], w1R[3]);
        uint64_t t1L = uint64_t(w1L[4] & 1u);
        uint64_t t1R = uint64_t(w1R[4] & 1u);

        uint64_t s_cw_lo = sel64(ai, s0L_lo ^ s1L_lo, s0R_lo ^ s1R_lo) & ~3ull;
        uint64_t s_cw_hi = sel64(ai, s0L_hi ^ s1L_hi, s0R_hi ^ s1R_hi);
        uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ull;
        uint64_t t_cw_R = t0R ^ t1R ^ ai;

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        cw_out[cw_off + j] = s_cw_lo | t_cw_L | (t_cw_R << 1);
        cw_out[cw_off + p.n_elems + j] = s_cw_hi;

        for (uint c = 0; c < p.p_width; ++c) {
            uint64_t v0L = pack_u64(w0L[6 + 2 * c], w0L[7 + 2 * c]);
            uint64_t v0R = pack_u64(w0R[6 + 2 * c], w0R[7 + 2 * c]);
            uint64_t v1L = pack_u64(w1L[6 + 2 * c], w1L[7 + 2 * c]);
            uint64_t v1R = pack_u64(w1R[6 + 2 * c], w1R[7 + 2 * c]);
            uint64_t dL = v0L - v1L;
            uint64_t dR = v0R - v1R;
            uint64_t d_lose = sel64(ai, dL, dR);
            uint64_t d_keep = sel64(ai, dR, dL);
            uint64_t target_lose = (0ull - ai) & b_u[c];
            uint64_t raw_vcw = target_lose - V[c] - d_lose;
            uint64_t v_cw_c = sel64(t1, 0ull - raw_vcw, raw_vcw);
            V[c] = V[c] + d_keep + sel64(t1, 0ull - v_cw_c, v_cw_c);
            v_cw_out[(uint64_t(lvl) * uint64_t(p.n_elems) + j) * p.p_width + c] = int64_t(v_cw_c);
        }

        uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
        uint64_t m0 = 0ull - t0;
        uint64_t m1 = 0ull - t1;
        s0_lo = sel64(ai, s0R_lo, s0L_lo) ^ (s_cw_lo & m0);
        s0_hi = sel64(ai, s0R_hi, s0L_hi) ^ (s_cw_hi & m0);
        s1_lo = sel64(ai, s1R_lo, s1L_lo) ^ (s_cw_lo & m1);
        s1_hi = sel64(ai, s1R_hi, s1L_hi) ^ (s_cw_hi & m1);
        t0 = sel64(ai, t0R, t0L) ^ (t0 & t_cw_keep);
        t1 = sel64(ai, t1R, t1L) ^ (t1 & t_cw_keep);
    }

    // Packed ChaCha leaf: 1 block yields 8/4/2 leaves for p=1/2/3.
    uint64_t a_lo = a & leaf_mask;
    uint64_t g_base = uint64_t(j) * uint64_t(n_leaves) * uint64_t(p.p_width);
    uint max_pb = (p.p_width == 1u) ? 3u : ((p.p_width == 2u) ? 2u : 1u);
    uint pack_bits = (leaf_bits < max_pb) ? leaf_bits : max_pb;
    uint per_blk = 1u << pack_bits;
    uint n_blks = n_leaves >> pack_bits;
    for (uint blk = 0; blk < n_blks; ++blk) {
        chacha_fss_block(s0_lo, s0_hi, NONCE_VCF_LEAF + blk, p.rounds, w0L);
        chacha_fss_block(s1_lo, s1_hi, NONCE_VCF_LEAF + blk, p.rounds, w1L);
        for (uint slot = 0; slot < per_blk; ++slot) {
            uint lb = (blk << pack_bits) | slot;
            uint64_t lt_mask = (uint64_t(lb) < a_lo) ? ~0ull : 0ull;
            uint w_off = 2u * slot * p.p_width;
            for (uint c = 0; c < p.p_width; ++c) {
                uint64_t d_lb = pack_u64(w0L[w_off + 2u * c], w0L[w_off + 2u * c + 1u]) -
                                pack_u64(w1L[w_off + 2u * c], w1L[w_off + 2u * c + 1u]);
                uint64_t raw = (lt_mask & b_u[c]) - V[c] - d_lb;
                g_cw_out[g_base + uint64_t(lb) * uint64_t(p.p_width) + c] =
                    int64_t(sel64(t1, 0ull - raw, raw));
            }
        }
    }
}

kernel void vdcf_eval_chacha(
    device const uint64_t* x [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device const int64_t* v_cw_all [[buffer(3)]],
    device const int64_t* g_cw [[buffer(4)]],
    device int64_t* out [[buffer(5)]],
    constant VdcfParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.m_queries * p.n_elems;
    if (gid >= total) return;
    uint j = gid % p.n_elems;
    uint64_t xv = x[gid];
    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[p.n_elems + j];
    uint64_t t = uint64_t(p.party_id & 1u);
    uint64_t acc[3] = {0ull, 0ull, 0ull};

    uint leaf_bits = p.leaf_bits;
    uint cw_lvls = p.nbits - leaf_bits;
    uint n_leaves = 1u << leaf_bits;

    uint32_t w[16];
    for (uint lvl = 0; lvl < cw_lvls; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint32_t bi = uint32_t((xv >> shift) & 1ull);
        chacha_fss_block(s_lo, s_hi, NONCE_VCF0 + bi, p.rounds, w);

        uint64_t s_ch_lo = pack_u64(w[0], w[1]) & ~3ull;
        uint64_t s_ch_hi = pack_u64(w[2], w[3]);
        uint64_t t_ch = uint64_t(w[4] & 1u);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + p.n_elems + j];
        uint64_t t_cw = (cw_lo >> bi) & 1ull;
        uint64_t m = 0ull - t;

        uint64_t vcw_off = (uint64_t(lvl) * uint64_t(p.n_elems) + j) * p.p_width;
        for (uint c = 0; c < p.p_width; ++c) {
            uint64_t v_raw = pack_u64(w[6 + 2 * c], w[7 + 2 * c]);
            uint64_t v_cw_u = uint64_t(v_cw_all[vcw_off + c]);
            acc[c] += v_raw + (v_cw_u & m);
        }
        s_lo = s_ch_lo ^ ((cw_lo & ~3ull) & m);
        s_hi = s_ch_hi ^ (cw_hi & m);
        t = t_ch ^ (t & t_cw);
    }

    uint32_t lb = uint32_t(xv & uint64_t(n_leaves - 1u));
    uint max_pb = (p.p_width == 1u) ? 3u : ((p.p_width == 2u) ? 2u : 1u);
    uint pack_bits = (leaf_bits < max_pb) ? leaf_bits : max_pb;
    uint32_t blk = lb >> pack_bits;
    uint32_t slot = lb & ((1u << pack_bits) - 1u);
    chacha_fss_block(s_lo, s_hi, NONCE_VCF_LEAF + blk, p.rounds, w);
    uint64_t m = 0ull - t;
    uint64_t g_off = (uint64_t(j) * uint64_t(n_leaves) + uint64_t(lb)) * uint64_t(p.p_width);
    uint64_t out_off = uint64_t(gid) * uint64_t(p.p_width);
    uint w_off = 2u * slot * p.p_width;
    for (uint c = 0; c < p.p_width; ++c) {
        uint64_t v_leaf = pack_u64(w[w_off + 2u * c], w[w_off + 2u * c + 1u]);
        uint64_t g_u = uint64_t(g_cw[g_off + c]);
        uint64_t val = acc[c] + (v_leaf + (g_u & m));
        out[out_off + c] = int64_t((p.party_id == 1u) ? (0ull - val) : val);
    }
}

struct SplineParams {
    uint m_starts;
    uint n_elems;
    uint tile_offset;
    uint tile_elems;
    uint p_width;
    uint party_id;
    uint nbits;
    uint leaf_bits;
    uint index_shift;
    uint poly_shift;
    uint poly_nbits;
    uint rounds;
};

inline uint64_t spline_xk(int64_t xh_s, constant SplineParams& p, thread uint64_t& xh_poly) {
    uint64_t mask = (p.nbits < 64u) ? ((1ull << p.nbits) - 1ull) : ~0ull;
    if (p.poly_shift > 0u) {
        uint64_t p_mask = (p.poly_nbits < 64u) ? ((1ull << p.poly_nbits) - 1ull) : ~0ull;
        uint64_t bias_u64 = 1ull << (p.poly_shift + p.poly_nbits - 1u);
        uint64_t zh_u = uint64_t(xh_s) + bias_u64;
        xh_poly = (zh_u >> p.poly_shift) & p_mask;
        return (zh_u >> p.index_shift) & mask;
    } else {
        uint64_t xh_u = uint64_t(xh_s);
        uint64_t xh_shifted = (p.index_shift == 0u)
            ? xh_u
            : ((xh_u >> p.index_shift) | (xh_s < 0 ? (~0ull << (64u - p.index_shift)) : 0ull));
        xh_poly = xh_u;
        return xh_shifted & mask;
    }
}

// Stage 1 of fused spline eval: evaluates vDCF at all (q, local_j) in parallel.
kernel void spline_vdcf_stage(
    device const int64_t* x_hat [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device const int64_t* v_cw_all [[buffer(3)]],
    device const int64_t* g_cw [[buffer(4)]],
    device const uint64_t* starts [[buffer(5)]],
    device int64_t* d_buf [[buffer(6)]],
    constant SplineParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.m_starts * p.tile_elems;
    if (gid >= total) return;
    uint q = gid / p.tile_elems;
    uint tj = gid % p.tile_elems;
    uint j = p.tile_offset + tj;

    uint64_t xh_poly = 0ull;
    uint64_t xk = spline_xk(x_hat[j], p, xh_poly);
    uint64_t mask = (p.nbits < 64u) ? ((1ull << p.nbits) - 1ull) : ~0ull;
    uint64_t xv = (xk - starts[q]) & mask;

    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[p.n_elems + j];
    uint64_t t = uint64_t(p.party_id & 1u);
    uint64_t acc[3] = {0ull, 0ull, 0ull};

    uint leaf_bits = p.leaf_bits;
    uint cw_lvls = p.nbits - leaf_bits;
    uint n_leaves = 1u << leaf_bits;

    uint32_t w[16];
    for (uint lvl = 0; lvl < cw_lvls; ++lvl) {
        uint shift = p.nbits - 1u - lvl;
        uint32_t bi = uint32_t((xv >> shift) & 1ull);
        chacha_fss_block(s_lo, s_hi, NONCE_VCF0 + bi, p.rounds, w);

        uint64_t s_ch_lo = pack_u64(w[0], w[1]) & ~3ull;
        uint64_t s_ch_hi = pack_u64(w[2], w[3]);
        uint64_t t_ch = uint64_t(w[4] & 1u);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + p.n_elems + j];
        uint64_t t_cw = (cw_lo >> bi) & 1ull;
        uint64_t m = 0ull - t;

        uint64_t vcw_off = (uint64_t(lvl) * uint64_t(p.n_elems) + j) * p.p_width;
        for (uint c = 0; c < p.p_width; ++c) {
            uint64_t v_raw = pack_u64(w[6 + 2 * c], w[7 + 2 * c]);
            uint64_t v_cw_u = uint64_t(v_cw_all[vcw_off + c]);
            acc[c] += v_raw + (v_cw_u & m);
        }
        s_lo = s_ch_lo ^ ((cw_lo & ~3ull) & m);
        s_hi = s_ch_hi ^ (cw_hi & m);
        t = t_ch ^ (t & t_cw);
    }

    uint32_t lb = uint32_t(xv & uint64_t(n_leaves - 1u));
    uint max_pb = (p.p_width == 1u) ? 3u : ((p.p_width == 2u) ? 2u : 1u);
    uint pack_bits = (leaf_bits < max_pb) ? leaf_bits : max_pb;
    uint32_t blk = lb >> pack_bits;
    uint32_t slot = lb & ((1u << pack_bits) - 1u);
    chacha_fss_block(s_lo, s_hi, NONCE_VCF_LEAF + blk, p.rounds, w);
    uint64_t m = 0ull - t;
    uint64_t g_off = (uint64_t(j) * uint64_t(n_leaves) + uint64_t(lb)) * uint64_t(p.p_width);
    uint64_t out_off = uint64_t(gid) * uint64_t(p.p_width);
    uint w_off = 2u * slot * p.p_width;
    for (uint c = 0; c < p.p_width; ++c) {
        uint64_t v_leaf = pack_u64(w[w_off + 2u * c], w[w_off + 2u * c + 1u]);
        uint64_t g_u = uint64_t(g_cw[g_off + c]);
        uint64_t val = acc[c] + (v_leaf + (g_u & m));
        d_buf[out_off + c] = int64_t((p.party_id == 1u) ? (0ull - val) : val);
    }
}

// Stage 2 of fused spline eval: combines cyclic telescoping tables + Horner.
kernel void spline_horner_stage(
    device const int64_t* x_hat [[buffer(0)]],
    device const int64_t* rho_sh [[buffer(1)]],
    device const uint64_t* starts [[buffer(2)]],
    device const int64_t* W [[buffer(3)]],
    device const int64_t* W_lo [[buffer(4)]],
    device const int64_t* W_hi [[buffer(5)]],
    device const int64_t* a_last [[buffer(6)]],
    device const int64_t* d_buf [[buffer(7)]],
    device int64_t* out_y [[buffer(8)]],
    constant SplineParams& p [[buffer(9)]],
    uint tj [[thread_position_in_grid]]
) {
    if (tj >= p.tile_elems) return;
    uint j = p.tile_offset + tj;
    uint pw = p.p_width;

    uint64_t xh_poly = 0ull;
    uint64_t xk = spline_xk(x_hat[j], p, xh_poly);

    uint64_t rho_j[3] = {0ull, 0ull, 0ull};
    for (uint s = 0; s < pw; ++s) {
        rho_j[s] = uint64_t(rho_sh[uint64_t(j) * pw + s]);
    }

    uint64_t e[3] = {0ull, 0ull, 0ull};
    for (uint d = 0; d < pw; ++d) {
        uint64_t sum_d = 0ull;
        for (uint s = 0; s < pw; ++s) {
            sum_d += uint64_t(a_last[d * pw + s]) * rho_j[s];
        }
        e[d] = sum_d;
    }

    for (uint q = 0; q < p.m_starts; ++q) {
        bool is_below = (xk < starts[q]);
        uint64_t below_mask = is_below ? ~0ull : 0ull;
        uint64_t w_base = uint64_t(q) * uint64_t(pw) * uint64_t(pw);
        uint64_t d_base = (uint64_t(q) * uint64_t(p.tile_elems) + uint64_t(tj)) * uint64_t(pw);
        device const int64_t* W_q = W + w_base;
        device const int64_t* Wd_q = (p.poly_shift > 0u) ? ((is_below ? W_hi : W_lo) + w_base) : W_q;
        for (uint d = 0; d < pw; ++d) {
            uint64_t sum_q = 0ull;
            for (uint s = 0; s < pw; ++s) {
                sum_q += uint64_t(Wd_q[d * pw + s]) * uint64_t(d_buf[d_base + s]) +
                         uint64_t(W_q[d * pw + s]) * (rho_j[s] & below_mask);
            }
            e[d] += sum_q;
        }
    }

    uint64_t y = e[pw - 1u];
    for (int d = int(pw) - 2; d >= 0; --d) {
        y = y * xh_poly + e[d];
    }
    out_y[j] = int64_t(y);
}

struct BfsStepParams {
    uint n_total;
    uint j_offset;
    uint n_chunk;
    uint cur_w;
    uint cw_level;
    uint rounds;
};

// Expand `cur_w` DPF parent nodes to `2 * cur_w` child nodes in one ChaCha call
// per parent node (eliminating redundant J*2^J root-to-leaf tree walks).
kernel void dpf_bfs_step_chacha(
    device const uint64_t* in_nodes [[buffer(0)]],
    device const uint64_t* cw_all [[buffer(1)]],
    device uint64_t* out_nodes [[buffer(2)]],
    constant BfsStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = uint64_t(p.cur_w) * uint64_t(p.n_chunk);
    if (uint64_t(gid) >= total) return;
    uint m = uint(uint64_t(gid) / uint64_t(p.n_chunk));
    uint jl = uint(uint64_t(gid) % uint64_t(p.n_chunk));
    uint j = p.j_offset + jl;
    uint64_t nc = uint64_t(p.n_chunk);

    uint64_t in_off = uint64_t(m) * 2ull * nc;
    uint64_t lo = in_nodes[in_off + jl];
    uint64_t s_lo = lo & ~3ull;
    uint64_t s_hi = in_nodes[in_off + nc + jl];
    uint64_t t = lo & 1ull;

    uint32_t w[16];
    chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);

    uint64_t cw_off = uint64_t(p.cw_level) * 2ull * uint64_t(p.n_total);
    uint64_t cw_lo = cw_all[cw_off + j];
    uint64_t cw_hi = cw_all[cw_off + uint64_t(p.n_total) + j];
    uint64_t cw_s_lo = cw_lo & ~3ull;
    uint64_t t_cw_l = cw_lo & 1ull;
    uint64_t t_cw_r = (cw_lo >> 1ull) & 1ull;
    uint64_t mask_t = 0ull - t;

    uint64_t sL_lo = (pack_u64(w[0], w[1]) & ~3ull) ^ (cw_s_lo & mask_t);
    uint64_t sL_hi = pack_u64(w[2], w[3]) ^ (cw_hi & mask_t);
    uint64_t tL = uint64_t(w[8] & 1u) ^ (t & t_cw_l);

    uint64_t sR_lo = (pack_u64(w[4], w[5]) & ~3ull) ^ (cw_s_lo & mask_t);
    uint64_t sR_hi = pack_u64(w[6], w[7]) ^ (cw_hi & mask_t);
    uint64_t tR = uint64_t(w[9] & 1u) ^ (t & t_cw_r);

    uint64_t out_off = uint64_t(m) * 4ull * nc;
    out_nodes[out_off + jl] = sL_lo | tL;
    out_nodes[out_off + nc + jl] = sL_hi;
    out_nodes[out_off + 2ull * nc + jl] = sR_lo | tR;
    out_nodes[out_off + 3ull * nc + jl] = sR_hi;
}

struct GrottoParams {
    uint n_total;
    uint j_offset;
    uint n_chunk;
    uint party_id;
    uint J;
    uint j_depth;
    uint out_is_u8;
    uint rounds;
};

// Stage 0: Load root seeds for chunk [j_offset, j_offset + n_chunk) with t packed in bit 0.
kernel void grotto_parities_init(
    device const uint64_t* s_init [[buffer(0)]],
    device uint64_t* nodes [[buffer(1)]],
    constant GrottoParams& p [[buffer(2)]],
    uint jl [[thread_position_in_grid]]
) {
    if (jl >= p.n_chunk) return;
    uint j = p.j_offset + jl;
    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[uint64_t(p.n_total) + j];
    uint64_t t = uint64_t(p.party_id & 1u);
    nodes[jl] = s_lo | t;
    nodes[uint64_t(p.n_chunk) + jl] = s_hi;
}

// Stage 1: Each thread (m, jl) starts from BFS-expanded leaf m and walks j_depth
// levels along z_lo[j_offset + jl]. Stores (t_top << 1) | beta into scratch[m * n_chunk + jl].
kernel void grotto_parities_walk(
    device const uint64_t* z_lo [[buffer(0)]],
    device const uint64_t* nodes [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device uint8_t* scratch [[buffer(3)]],
    constant GrottoParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t two_J = 1ull << p.J;
    uint64_t nc = uint64_t(p.n_chunk);
    uint64_t total = two_J * nc;
    if (uint64_t(gid) >= total) return;
    uint m = uint(uint64_t(gid) / nc);
    uint jl = uint(uint64_t(gid) % nc);
    uint j = p.j_offset + jl;

    uint64_t n_off = uint64_t(m) * 2ull * nc;
    uint64_t r_lo = nodes[n_off + jl];
    uint64_t s_lo = r_lo & ~3ull;
    uint64_t s_hi = nodes[n_off + nc + jl];
    uint64_t t = r_lo & 1ull;

    uint8_t t_top = uint8_t(t & 1ull);
    uint64_t beta = 0ull;
    uint64_t zv = z_lo[j];
    uint32_t w[16];
    for (uint k = 0; k < p.j_depth; ++k) {
        uint shift = p.j_depth - 1u - k;
        uint64_t zk = (zv >> shift) & 1ull;
        chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);
        uint64_t s_nr_lo = (zk ? pack_u64(w[4], w[5]) : pack_u64(w[0], w[1])) & ~3ull;
        uint64_t s_nr_hi = (zk ? pack_u64(w[6], w[7]) : pack_u64(w[2], w[3]));
        uint64_t t_nr = uint64_t((zk ? w[9] : w[8]) & 1u);

        uint64_t cw_off = uint64_t(p.J + k) * 2ull * uint64_t(p.n_total);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + uint64_t(p.n_total) + j];
        uint64_t t_cw = (cw_lo >> zk) & 1ull;
        uint64_t mask_t = 0ull - t;
        s_lo = s_nr_lo ^ ((cw_lo & ~3ull) & mask_t);
        s_hi = s_nr_hi ^ (cw_hi & mask_t);
        uint64_t t_next = t_nr ^ (t & t_cw);
        beta ^= (1ull - zk) & (t ^ t_next);
        t = t_next;
    }
    scratch[gid] = uint8_t((t_top << 1) | uint8_t(beta & 1ull));
}

// Stage 2: Combine q[m] = t_top[m] ^ beta[m] ^ beta[(m+1) & mask_J] and cyclic-shift by x_J[j].
kernel void grotto_parities_shift(
    device const uint64_t* x_J [[buffer(0)]],
    device const uint8_t* scratch [[buffer(1)]],
    device uint8_t* out_u8 [[buffer(2)]],
    device uint64_t* out_u64 [[buffer(3)]],
    constant GrottoParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint two_J = 1u << p.J;
    uint mask_J = two_J - 1u;
    uint64_t nc = uint64_t(p.n_chunk);
    uint64_t total = uint64_t(two_J) * nc;
    if (uint64_t(gid) >= total) return;
    uint i = uint(uint64_t(gid) / nc);
    uint jl = uint(uint64_t(gid) % nc);
    uint j = p.j_offset + jl;

    uint xj = uint(x_J[j]) & mask_J;
    uint m = (i + xj) & mask_J;
    uint8_t s_m = scratch[uint64_t(m) * nc + jl];
    uint8_t q_val;
    if (p.j_depth > 0u) {
        uint m_next = (m + 1u) & mask_J;
        uint8_t s_next = scratch[uint64_t(m_next) * nc + jl];
        q_val = ((s_m >> 1) ^ (s_m & 1u) ^ (s_next & 1u)) & 1u;
    } else {
        q_val = (s_m >> 1) & 1u;
    }
    uint64_t out_idx = uint64_t(i) * uint64_t(p.n_total) + j;
    if (p.out_is_u8 != 0u) {
        out_u8[out_idx] = q_val;
    } else {
        out_u64[out_idx] = uint64_t(q_val);
    }
}

struct GrottoWindowParams {
    uint n_total;
    uint j_offset;
    uint n_chunk;
    uint party_id;
    uint nbits;
    uint J;
    uint j_depth;
    uint out_is_u8;
    uint rounds;
};

static inline uint64_t u64_bitmask(uint b) {
    return (b >= 64u) ? ~0ull : ((b == 0u) ? 0ull : ((1ull << b) - 1ull));
}

// Stage 0: Descend top `up = nbits - J - j_depth` levels to the 2 adjacent
// block roots (`blk0`, `blk0 + 1` mod 2^up) for chunk [j_offset, j_offset + n_chunk).
kernel void grotto_window_roots(
    device const uint64_t* e_val [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device uint64_t* roots [[buffer(3)]],
    constant GrottoWindowParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t nc = uint64_t(p.n_chunk);
    uint64_t total = 2ull * nc;
    if (uint64_t(gid) >= total) return;
    uint blk_idx = uint(uint64_t(gid) / nc);
    uint jl = uint(uint64_t(gid) % nc);
    uint j = p.j_offset + jl;

    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[uint64_t(p.n_total) + j];
    uint64_t t = uint64_t(p.party_id & 1u);

    uint up = p.nbits - p.J - p.j_depth;
    if (up > 0u) {
        uint64_t e = e_val[j] & u64_bitmask(p.nbits);
        uint64_t e_hi = (p.j_depth >= 64u) ? 0ull : ((p.j_depth > 0u) ? (e >> p.j_depth) : e);
        uint64_t blk = ((e_hi >> p.J) + uint64_t(blk_idx)) & u64_bitmask(up);
        uint32_t w[16];
        for (uint lvl = 0; lvl < up; ++lvl) {
            uint64_t bit = (blk >> (up - 1u - lvl)) & 1ull;
            chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);
            uint64_t s_nr_lo = (bit ? pack_u64(w[4], w[5]) : pack_u64(w[0], w[1])) & ~3ull;
            uint64_t s_nr_hi = (bit ? pack_u64(w[6], w[7]) : pack_u64(w[2], w[3]));
            uint64_t t_nr = uint64_t((bit ? w[9] : w[8]) & 1u);

            uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_total);
            uint64_t cw_lo = cw_all[cw_off + j];
            uint64_t cw_hi = cw_all[cw_off + uint64_t(p.n_total) + j];
            uint64_t t_cw = (cw_lo >> bit) & 1ull;
            uint64_t mask_t = 0ull - t;
            s_lo = s_nr_lo ^ ((cw_lo & ~3ull) & mask_t);
            s_hi = s_nr_hi ^ (cw_hi & mask_t);
            t = t_nr ^ (t & t_cw);
        }
    }
    uint64_t r_off = uint64_t(blk_idx) * 2ull * nc;
    roots[r_off + jl] = (s_lo & ~3ull) | (t & 1ull);
    roots[r_off + nc + jl] = s_hi;
}

// Stage 1: Each thread (i, jl) for i in [0, 2^J] starts from its BFS-expanded
// node `pos = off + i` (in [0, 2 * 2^J)) and walks j_depth levels along `e mod 2^j_depth`.
kernel void grotto_window_walk(
    device const uint64_t* e_val [[buffer(0)]],
    device const uint64_t* nodes [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device uint8_t* scratch [[buffer(3)]],
    constant GrottoWindowParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t two_J = 1ull << p.J;
    uint64_t nc = uint64_t(p.n_chunk);
    uint64_t total = (two_J + 1ull) * nc;
    if (uint64_t(gid) >= total) return;
    uint i = uint(uint64_t(gid) / nc);
    uint jl = uint(uint64_t(gid) % nc);
    uint j = p.j_offset + jl;

    uint up = p.nbits - p.J - p.j_depth;
    uint64_t e = e_val[j] & u64_bitmask(p.nbits);
    uint64_t e_lo = (p.j_depth > 0u) ? (e & u64_bitmask(p.j_depth)) : 0ull;
    uint64_t e_hi = (p.j_depth >= 64u) ? 0ull : ((p.j_depth > 0u) ? (e >> p.j_depth) : e);
    uint off = uint(e_hi & (two_J - 1ull));
    uint pos = off + i;

    uint64_t n_off = uint64_t(pos) * 2ull * nc;
    uint64_t r_lo = nodes[n_off + jl];
    uint64_t s_lo = r_lo & ~3ull;
    uint64_t s_hi = nodes[n_off + nc + jl];
    uint64_t t = r_lo & 1ull;

    uint8_t P = uint8_t(t & 1ull);
    uint8_t B = P;
    if (p.j_depth > 0u) {
        uint64_t beta = 0ull;
        uint32_t w[16];
        for (uint k = 0; k < p.j_depth; ++k) {
            uint64_t go_r = (e_lo >> (p.j_depth - 1u - k)) & 1ull;
            chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);
            uint64_t s_nr_lo = (go_r ? pack_u64(w[4], w[5]) : pack_u64(w[0], w[1])) & ~3ull;
            uint64_t s_nr_hi = (go_r ? pack_u64(w[6], w[7]) : pack_u64(w[2], w[3]));
            uint64_t t_nr = uint64_t((go_r ? w[9] : w[8]) & 1u);

            uint64_t cw_off = uint64_t(up + p.J + k) * 2ull * uint64_t(p.n_total);
            uint64_t cw_lo = cw_all[cw_off + j];
            uint64_t cw_hi = cw_all[cw_off + uint64_t(p.n_total) + j];
            uint64_t t_cw = (cw_lo >> go_r) & 1ull;
            uint64_t t_cw_r = (cw_lo >> 1ull) & 1ull;
            uint64_t t_r = uint64_t(w[9] & 1u) ^ (t & t_cw_r);
            beta ^= (1ull - go_r) & t_r;

            uint64_t mask_t = 0ull - t;
            s_lo = s_nr_lo ^ ((cw_lo & ~3ull) & mask_t);
            s_hi = s_nr_hi ^ (cw_hi & mask_t);
            t = t_nr ^ (t & t_cw);
        }
        B = uint8_t((beta ^ t) & 1ull);
    }
    scratch[gid] = uint8_t((P << 1) | B);
}

// Stage 2: Combine out[i] = B[i] ^ P[i + 1] ^ B[i + 1] for i in [0, 2^J).
kernel void grotto_window_combine(
    device const uint8_t* scratch [[buffer(0)]],
    device uint8_t* out_u8 [[buffer(1)]],
    device uint64_t* out_u64 [[buffer(2)]],
    constant GrottoWindowParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t two_J = 1ull << p.J;
    uint64_t nc = uint64_t(p.n_chunk);
    uint64_t total = two_J * nc;
    if (uint64_t(gid) >= total) return;
    uint i = uint(uint64_t(gid) / nc);
    uint jl = uint(uint64_t(gid) % nc);
    uint j = p.j_offset + jl;

    uint8_t s0 = scratch[uint64_t(i) * nc + jl];
    uint8_t s1 = scratch[uint64_t(i + 1u) * nc + jl];
    uint8_t val = ((s0 & 1u) ^ ((s1 >> 1) & 1u) ^ (s1 & 1u)) & 1u;
    uint64_t out_idx = uint64_t(i) * uint64_t(p.n_total) + j;
    if (p.out_is_u8 != 0u) {
        out_u8[out_idx] = val;
    } else {
        out_u64[out_idx] = uint64_t(val);
    }
}

struct OneHotParams {
    uint n_elems;
    uint party_id;
    uint J;
    uint vocab_size;
    uint rounds;
};

kernel void dpf_one_hot_gen_chacha(
    device const uint64_t* alpha [[buffer(0)]],
    device const uint64_t* k0_in [[buffer(1)]],
    device const uint64_t* k1_in [[buffer(2)]],
    device uint64_t* cw_out [[buffer(3)]],
    device int64_t* g_cw_out [[buffer(4)]],
    constant OneHotParams& p [[buffer(5)]],
    uint j [[thread_position_in_grid]]
) {
    if (j >= p.n_elems) return;
    uint64_t a = alpha[j];
    uint64_t s0_lo = k0_in[j] & ~3ull;
    uint64_t s0_hi = k0_in[p.n_elems + j];
    uint64_t s1_lo = k1_in[j] & ~3ull;
    uint64_t s1_hi = k1_in[p.n_elems + j];
    uint64_t t0 = 0ull;
    uint64_t t1 = 1ull;

    uint32_t w0[16], w1[16];
    for (uint lvl = 0; lvl < p.J; ++lvl) {
        uint shift = p.J - 1u - lvl;
        uint64_t ai = (a >> shift) & 1ull;
        chacha_fss_block(s0_lo, s0_hi, NONCE_PRG4, p.rounds, w0);
        chacha_fss_block(s1_lo, s1_hi, NONCE_PRG4, p.rounds, w1);

        uint64_t s0L_lo = pack_u64(w0[0], w0[1]) & ~3ull;
        uint64_t s0L_hi = pack_u64(w0[2], w0[3]);
        uint64_t s0R_lo = pack_u64(w0[4], w0[5]) & ~3ull;
        uint64_t s0R_hi = pack_u64(w0[6], w0[7]);
        uint64_t t0L = uint64_t(w0[8] & 1u);
        uint64_t t0R = uint64_t(w0[9] & 1u);

        uint64_t s1L_lo = pack_u64(w1[0], w1[1]) & ~3ull;
        uint64_t s1L_hi = pack_u64(w1[2], w1[3]);
        uint64_t s1R_lo = pack_u64(w1[4], w1[5]) & ~3ull;
        uint64_t s1R_hi = pack_u64(w1[6], w1[7]);
        uint64_t t1L = uint64_t(w1[8] & 1u);
        uint64_t t1R = uint64_t(w1[9] & 1u);

        uint64_t s_cw_lo = sel64(ai, s0L_lo ^ s1L_lo, s0R_lo ^ s1R_lo) & ~3ull;
        uint64_t s_cw_hi = sel64(ai, s0L_hi ^ s1L_hi, s0R_hi ^ s1R_hi);
        uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ull;
        uint64_t t_cw_R = t0R ^ t1R ^ ai;

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        cw_out[cw_off + j] = s_cw_lo | t_cw_L | (t_cw_R << 1);
        cw_out[cw_off + p.n_elems + j] = s_cw_hi;

        uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
        uint64_t m0 = 0ull - t0;
        uint64_t m1 = 0ull - t1;
        s0_lo = sel64(ai, s0R_lo, s0L_lo) ^ (s_cw_lo & m0);
        s0_hi = sel64(ai, s0R_hi, s0L_hi) ^ (s_cw_hi & m0);
        s1_lo = sel64(ai, s1R_lo, s1L_lo) ^ (s_cw_lo & m1);
        s1_hi = sel64(ai, s1R_hi, s1L_hi) ^ (s_cw_hi & m1);
        t0 = sel64(ai, t0R, t0L) ^ (t0 & t_cw_keep);
        t1 = sel64(ai, t1R, t1L) ^ (t1 & t_cw_keep);
    }
    uint64_t diff = 1ull - s0_hi + s1_hi;
    g_cw_out[j] = int64_t(t1 ? (0ull - diff) : diff);
}

kernel void dpf_one_hot_eval_chacha(
    device const uint64_t* x_J [[buffer(0)]],
    device const uint64_t* s_init [[buffer(1)]],
    device const uint64_t* cw_all [[buffer(2)]],
    device const int64_t* g_cw [[buffer(3)]],
    device int64_t* out_i64 [[buffer(4)]],
    constant OneHotParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = uint64_t(p.n_elems) * uint64_t(p.vocab_size);
    if (uint64_t(gid) >= total) return;
    uint j = uint(uint64_t(gid) / uint64_t(p.vocab_size));
    uint i = uint(uint64_t(gid) % uint64_t(p.vocab_size));

    uint mask_J = (1u << p.J) - 1u;
    uint m = (i + (uint(x_J[j]) & mask_J)) & mask_J;

    uint64_t s_lo = s_init[j] & ~3ull;
    uint64_t s_hi = s_init[p.n_elems + j];
    uint64_t t = uint64_t(p.party_id & 1u);

    uint32_t w[16];
    for (uint lvl = 0; lvl < p.J; ++lvl) {
        uint bit = (m >> (p.J - 1u - lvl)) & 1u;
        chacha_fss_block(s_lo, s_hi, NONCE_PRG4, p.rounds, w);
        uint64_t s_nr_lo = (bit ? pack_u64(w[4], w[5]) : pack_u64(w[0], w[1])) & ~3ull;
        uint64_t s_nr_hi = (bit ? pack_u64(w[6], w[7]) : pack_u64(w[2], w[3]));
        uint64_t t_nr = uint64_t((bit ? w[9] : w[8]) & 1u);

        uint64_t cw_off = uint64_t(lvl) * 2ull * uint64_t(p.n_elems);
        uint64_t cw_lo = cw_all[cw_off + j];
        uint64_t cw_hi = cw_all[cw_off + p.n_elems + j];
        uint64_t t_cw = (cw_lo >> bit) & 1ull;
        uint64_t mask_t = 0ull - t;
        s_lo = s_nr_lo ^ ((cw_lo & ~3ull) & mask_t);
        s_hi = s_nr_hi ^ (cw_hi & mask_t);
        t = t_nr ^ (t & t_cw);
    }

    uint64_t val = s_hi + (t ? uint64_t(g_cw[j]) : 0ull);
    out_i64[gid] = int64_t((p.party_id == 1u) ? (0ull - val) : val);
}

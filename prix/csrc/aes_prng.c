// Copyright (c) Mehmet Ugurbil.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Hardware-accelerated AES-128-CTR counter-mode cryptographic PRNG using x86-64 AES-NI
// intrinsics (`_mm_aesenc_si128`, `_mm_aesenclast_si128`) with 4-way pipelined block
// unrolling (>10 GB/s per core on modern Intel/AMD CPUs).

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <wmmintrin.h>

static inline __m128i aes128_key_assist(__m128i temp1, __m128i temp2) {
    __m128i temp3;
    temp2 = _mm_shuffle_epi32(temp2, 0xff);
    temp3 = _mm_slli_si128(temp1, 0x4);
    temp1 = _mm_xor_si128(temp1, temp3);
    temp3 = _mm_slli_si128(temp3, 0x4);
    temp1 = _mm_xor_si128(temp1, temp3);
    temp3 = _mm_slli_si128(temp3, 0x4);
    temp1 = _mm_xor_si128(temp1, temp3);
    temp1 = _mm_xor_si128(temp1, temp2);
    return temp1;
}

static inline void aes128_expand_key(__m128i user_key, __m128i rk[11]) {
    rk[0]  = user_key;
    rk[1]  = aes128_key_assist(rk[0], _mm_aeskeygenassist_si128(rk[0], 0x01));
    rk[2]  = aes128_key_assist(rk[1], _mm_aeskeygenassist_si128(rk[1], 0x02));
    rk[3]  = aes128_key_assist(rk[2], _mm_aeskeygenassist_si128(rk[2], 0x04));
    rk[4]  = aes128_key_assist(rk[3], _mm_aeskeygenassist_si128(rk[3], 0x08));
    rk[5]  = aes128_key_assist(rk[4], _mm_aeskeygenassist_si128(rk[4], 0x10));
    rk[6]  = aes128_key_assist(rk[5], _mm_aeskeygenassist_si128(rk[5], 0x20));
    rk[7]  = aes128_key_assist(rk[6], _mm_aeskeygenassist_si128(rk[6], 0x40));
    rk[8]  = aes128_key_assist(rk[7], _mm_aeskeygenassist_si128(rk[7], 0x80));
    rk[9]  = aes128_key_assist(rk[8], _mm_aeskeygenassist_si128(rk[8], 0x1b));
    rk[10] = aes128_key_assist(rk[9], _mm_aeskeygenassist_si128(rk[9], 0x36));
}

void prix_aes128_ctr_u64(
    uint64_t seed_lo,
    uint64_t seed_hi,
    uint64_t start_offset_u64,
    uint64_t* out,
    size_t n_u64
) {
    __m128i rk[11];
    __m128i key = _mm_set_epi64x((long long)seed_hi, (long long)seed_lo);
    aes128_expand_key(key, rk);

    uint64_t blk_idx = start_offset_u64 >> 1;
    size_t pos = 0;

    // Handle unaligned odd start_offset_u64
    if ((start_offset_u64 & 1ULL) && n_u64 > 0) {
        __m128i b = _mm_set_epi64x(0LL, (long long)blk_idx);
        b = _mm_xor_si128(b, rk[0]);
        for (int r = 1; r < 10; ++r) {
            b = _mm_aesenc_si128(b, rk[r]);
        }
        b = _mm_aesenclast_si128(b, rk[10]);
        uint64_t tmp[2];
        _mm_storeu_si128((__m128i*)tmp, b);
        out[0] = tmp[1];
        pos = 1;
        blk_idx += 1;
    }

    // 4-block (8 x uint64_t = 64 bytes) pipelined AES-NI loop
    while (pos + 8 <= n_u64) {
        __m128i b0 = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)(blk_idx + 0)), rk[0]);
        __m128i b1 = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)(blk_idx + 1)), rk[0]);
        __m128i b2 = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)(blk_idx + 2)), rk[0]);
        __m128i b3 = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)(blk_idx + 3)), rk[0]);

        for (int r = 1; r < 10; ++r) {
            __m128i k = rk[r];
            b0 = _mm_aesenc_si128(b0, k);
            b1 = _mm_aesenc_si128(b1, k);
            b2 = _mm_aesenc_si128(b2, k);
            b3 = _mm_aesenc_si128(b3, k);
        }
        __m128i k10 = rk[10];
        b0 = _mm_aesenclast_si128(b0, k10);
        b1 = _mm_aesenclast_si128(b1, k10);
        b2 = _mm_aesenclast_si128(b2, k10);
        b3 = _mm_aesenclast_si128(b3, k10);

        _mm_storeu_si128((__m128i*)(out + pos + 0), b0);
        _mm_storeu_si128((__m128i*)(out + pos + 2), b1);
        _mm_storeu_si128((__m128i*)(out + pos + 4), b2);
        _mm_storeu_si128((__m128i*)(out + pos + 6), b3);

        pos += 8;
        blk_idx += 4;
    }

    // Remaining blocks
    while (pos < n_u64) {
        __m128i b = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)blk_idx), rk[0]);
        for (int r = 1; r < 10; ++r) {
            b = _mm_aesenc_si128(b, rk[r]);
        }
        b = _mm_aesenclast_si128(b, rk[10]);
        if (pos + 2 <= n_u64) {
            _mm_storeu_si128((__m128i*)(out + pos), b);
            pos += 2;
        } else {
            uint64_t tmp[2];
            _mm_storeu_si128((__m128i*)tmp, b);
            out[pos] = tmp[0];
            pos += 1;
        }
        blk_idx += 1;
    }
}

// ==============================================================================
// Fixed-Key AES-128 Davies-Meyer FSS Tree Expansion (lambda = 128)
//   DM_k(x) = AES_{K_k}(x) ^ x
// ==============================================================================

static inline void get_fss_round_keys(__m128i rkL[11], __m128i rkR[11], __m128i rkV[11]) {
    aes128_expand_key(_mm_set_epi64x((long long)0x6A09E667F3BCC908ULL, (long long)0x9E3779B97F4A7C15ULL), rkL);
    aes128_expand_key(_mm_set_epi64x((long long)0xBB67AE8584CAA73BULL, (long long)0xBF58476D1CE4E5B9ULL), rkR);
    aes128_expand_key(_mm_set_epi64x((long long)0x3C6EF372FE94F82AULL, (long long)0x94D049BB133111EBULL), rkV);
}

static inline __m128i aes128_dm(__m128i x, const __m128i rk[11]) {
    __m128i b = _mm_xor_si128(x, rk[0]);
    for (int r = 1; r < 10; ++r) {
        b = _mm_aesenc_si128(b, rk[r]);
    }
    b = _mm_aesenclast_si128(b, rk[10]);
    return _mm_xor_si128(b, x);
}

static inline void aes128_dm2(
    __m128i x,
    const __m128i rk0[11],
    const __m128i rk1[11],
    __m128i* y0,
    __m128i* y1
) {
    __m128i b0 = _mm_xor_si128(x, rk0[0]);
    __m128i b1 = _mm_xor_si128(x, rk1[0]);
    for (int r = 1; r < 10; ++r) {
        b0 = _mm_aesenc_si128(b0, rk0[r]);
        b1 = _mm_aesenc_si128(b1, rk1[r]);
    }
    *y0 = _mm_xor_si128(_mm_aesenclast_si128(b0, rk0[10]), x);
    *y1 = _mm_xor_si128(_mm_aesenclast_si128(b1, rk1[10]), x);
}

static inline void aes128_dm4_same_key(
    __m128i x0, __m128i x1, __m128i x2, __m128i x3,
    const __m128i rk[11],
    __m128i* y0, __m128i* y1, __m128i* y2, __m128i* y3
) {
    __m128i b0 = _mm_xor_si128(x0, rk[0]);
    __m128i b1 = _mm_xor_si128(x1, rk[0]);
    __m128i b2 = _mm_xor_si128(x2, rk[0]);
    __m128i b3 = _mm_xor_si128(x3, rk[0]);
    for (int r = 1; r < 10; ++r) {
        __m128i k = rk[r];
        b0 = _mm_aesenc_si128(b0, k);
        b1 = _mm_aesenc_si128(b1, k);
        b2 = _mm_aesenc_si128(b2, k);
        b3 = _mm_aesenc_si128(b3, k);
    }
    __m128i k10 = rk[10];
    *y0 = _mm_xor_si128(_mm_aesenclast_si128(b0, k10), x0);
    *y1 = _mm_xor_si128(_mm_aesenclast_si128(b1, k10), x1);
    *y2 = _mm_xor_si128(_mm_aesenclast_si128(b2, k10), x2);
    *y3 = _mm_xor_si128(_mm_aesenclast_si128(b3, k10), x3);
}

void prix_aes128_prg2(
    const uint64_t* seed,
    uint64_t* sL_out,
    uint64_t* tL_out,
    uint64_t* sR_out,
    uint64_t* tR_out,
    size_t n
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* s_lo = seed;
    const uint64_t* s_hi = seed + n;
    uint64_t* sL_lo = sL_out;
    uint64_t* sL_hi = sL_out + n;
    uint64_t* sR_lo = sR_out;
    uint64_t* sR_hi = sR_out + n;

    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        __m128i x0 = _mm_set_epi64x((long long)s_hi[j + 0], (long long)(s_lo[j + 0] & ~3ULL));
        __m128i x1 = _mm_set_epi64x((long long)s_hi[j + 1], (long long)(s_lo[j + 1] & ~3ULL));
        __m128i x2 = _mm_set_epi64x((long long)s_hi[j + 2], (long long)(s_lo[j + 2] & ~3ULL));
        __m128i x3 = _mm_set_epi64x((long long)s_hi[j + 3], (long long)(s_lo[j + 3] & ~3ULL));
        __m128i yL0, yL1, yL2, yL3, yR0, yR1, yR2, yR3;
        aes128_dm4_same_key(x0, x1, x2, x3, rkL, &yL0, &yL1, &yL2, &yL3);
        aes128_dm4_same_key(x0, x1, x2, x3, rkR, &yR0, &yR1, &yR2, &yR3);

        uint64_t l0_lo = (uint64_t)_mm_cvtsi128_si64(yL0);
        uint64_t l1_lo = (uint64_t)_mm_cvtsi128_si64(yL1);
        uint64_t l2_lo = (uint64_t)_mm_cvtsi128_si64(yL2);
        uint64_t l3_lo = (uint64_t)_mm_cvtsi128_si64(yL3);
        sL_lo[j + 0] = l0_lo & ~3ULL; sL_hi[j + 0] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL0, 8)); tL_out[j + 0] = l0_lo & 1ULL;
        sL_lo[j + 1] = l1_lo & ~3ULL; sL_hi[j + 1] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL1, 8)); tL_out[j + 1] = l1_lo & 1ULL;
        sL_lo[j + 2] = l2_lo & ~3ULL; sL_hi[j + 2] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL2, 8)); tL_out[j + 2] = l2_lo & 1ULL;
        sL_lo[j + 3] = l3_lo & ~3ULL; sL_hi[j + 3] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL3, 8)); tL_out[j + 3] = l3_lo & 1ULL;

        uint64_t r0_lo = (uint64_t)_mm_cvtsi128_si64(yR0);
        uint64_t r1_lo = (uint64_t)_mm_cvtsi128_si64(yR1);
        uint64_t r2_lo = (uint64_t)_mm_cvtsi128_si64(yR2);
        uint64_t r3_lo = (uint64_t)_mm_cvtsi128_si64(yR3);
        sR_lo[j + 0] = r0_lo & ~3ULL; sR_hi[j + 0] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR0, 8)); tR_out[j + 0] = r0_lo & 1ULL;
        sR_lo[j + 1] = r1_lo & ~3ULL; sR_hi[j + 1] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR1, 8)); tR_out[j + 1] = r1_lo & 1ULL;
        sR_lo[j + 2] = r2_lo & ~3ULL; sR_hi[j + 2] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR2, 8)); tR_out[j + 2] = r2_lo & 1ULL;
        sR_lo[j + 3] = r3_lo & ~3ULL; sR_hi[j + 3] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR3, 8)); tR_out[j + 3] = r3_lo & 1ULL;
    }
    for (; j < n; ++j) {
        __m128i x = _mm_set_epi64x((long long)s_hi[j], (long long)(s_lo[j] & ~3ULL));
        __m128i yL, yR;
        aes128_dm2(x, rkL, rkR, &yL, &yR);
        uint64_t l_lo = (uint64_t)_mm_cvtsi128_si64(yL);
        uint64_t r_lo = (uint64_t)_mm_cvtsi128_si64(yR);
        sL_lo[j] = l_lo & ~3ULL;
        sL_hi[j] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL, 8));
        tL_out[j] = l_lo & 1ULL;
        sR_lo[j] = r_lo & ~3ULL;
        sR_hi[j] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR, 8));
        tR_out[j] = r_lo & 1ULL;
    }
}

void prix_aes128_prg4(
    const uint64_t* seed,
    uint64_t* sL_out,
    uint64_t* tL_out,
    int64_t* vL_out,
    uint64_t* sR_out,
    uint64_t* tR_out,
    int64_t* vR_out,
    size_t n
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* s_lo = seed;
    const uint64_t* s_hi = seed + n;
    uint64_t* sL_lo = sL_out;
    uint64_t* sL_hi = sL_out + n;
    uint64_t* sR_lo = sR_out;
    uint64_t* sR_hi = sR_out + n;

    for (size_t j = 0; j < n; ++j) {
        __m128i x = _mm_set_epi64x((long long)s_hi[j], (long long)(s_lo[j] & ~3ULL));
        __m128i yL, yR;
        aes128_dm2(x, rkL, rkR, &yL, &yR);
        __m128i yV = aes128_dm(x, rkV);
        uint64_t l_lo = (uint64_t)_mm_cvtsi128_si64(yL);
        uint64_t r_lo = (uint64_t)_mm_cvtsi128_si64(yR);
        sL_lo[j] = l_lo & ~3ULL;
        sL_hi[j] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yL, 8));
        tL_out[j] = l_lo & 1ULL;
        vL_out[j] = (int64_t)_mm_cvtsi128_si64(yV);
        sR_lo[j] = r_lo & ~3ULL;
        sR_hi[j] = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(yR, 8));
        tR_out[j] = r_lo & 1ULL;
        vR_out[j] = (int64_t)_mm_cvtsi128_si64(_mm_srli_si128(yV, 8));
    }
}

void prix_aes128_dpf_gen(
    const uint64_t* alpha,
    const uint64_t* k0_in,
    const uint64_t* k1_in,
    uint64_t* cw_out,
    size_t n,
    int nbits
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* k0_lo_in = k0_in;
    const uint64_t* k0_hi_in = k0_in + n;
    const uint64_t* k1_lo_in = k1_in;
    const uint64_t* k1_hi_in = k1_in + n;

    for (size_t j = 0; j < n; ++j) {
        uint64_t a = alpha[j];
        uint64_t s0_lo = k0_lo_in[j] & ~3ULL;
        uint64_t s0_hi = k0_hi_in[j];
        uint64_t s1_lo = k1_lo_in[j] & ~3ULL;
        uint64_t s1_hi = k1_hi_in[j];
        uint64_t t0 = 0ULL;
        uint64_t t1 = 1ULL;

        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            uint64_t alpha_i = (a >> shift) & 1ULL;

            __m128i x0 = _mm_set_epi64x((long long)s0_hi, (long long)s0_lo);
            __m128i x1 = _mm_set_epi64x((long long)s1_hi, (long long)s1_lo);
            __m128i y0L, y0R, y1L, y1R;
            aes128_dm2(x0, rkL, rkR, &y0L, &y0R);
            aes128_dm2(x1, rkL, rkR, &y1L, &y1R);

            uint64_t r0L_lo = (uint64_t)_mm_cvtsi128_si64(y0L);
            uint64_t r0L_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y0L, 8));
            uint64_t r0R_lo = (uint64_t)_mm_cvtsi128_si64(y0R);
            uint64_t r0R_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y0R, 8));

            uint64_t r1L_lo = (uint64_t)_mm_cvtsi128_si64(y1L);
            uint64_t r1L_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y1L, 8));
            uint64_t r1R_lo = (uint64_t)_mm_cvtsi128_si64(y1R);
            uint64_t r1R_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y1R, 8));

            uint64_t s0L_lo = r0L_lo & ~3ULL, t0L = r0L_lo & 1ULL;
            uint64_t s0R_lo = r0R_lo & ~3ULL, t0R = r0R_lo & 1ULL;
            uint64_t s1L_lo = r1L_lo & ~3ULL, t1L = r1L_lo & 1ULL;
            uint64_t s1R_lo = r1R_lo & ~3ULL, t1R = r1R_lo & 1ULL;

            uint64_t s_cw_lo = alpha_i ? (s0L_lo ^ s1L_lo) : (s0R_lo ^ s1R_lo);
            uint64_t s_cw_hi = alpha_i ? (r0L_hi ^ r1L_hi) : (r0R_hi ^ r1R_hi);
            uint64_t t_cw_L = t0L ^ t1L ^ alpha_i ^ 1ULL;
            uint64_t t_cw_R = t0R ^ t1R ^ alpha_i;

            uint64_t* cw_lvl = cw_out + (size_t)lvl * 2 * n;
            cw_lvl[j] = s_cw_lo | t_cw_L | (t_cw_R << 1);
            cw_lvl[n + j] = s_cw_hi;

            uint64_t s0_keep_lo = alpha_i ? s0R_lo : s0L_lo;
            uint64_t s0_keep_hi = alpha_i ? r0R_hi : r0L_hi;
            uint64_t s1_keep_lo = alpha_i ? s1R_lo : s1L_lo;
            uint64_t s1_keep_hi = alpha_i ? r1R_hi : r1L_hi;
            uint64_t t0_keep = alpha_i ? t0R : t0L;
            uint64_t t1_keep = alpha_i ? t1R : t1L;
            uint64_t t_cw_keep = alpha_i ? t_cw_R : t_cw_L;

            uint64_t m0 = 0ULL - t0;
            uint64_t m1 = 0ULL - t1;
            s0_lo = s0_keep_lo ^ (s_cw_lo & m0);
            s0_hi = s0_keep_hi ^ (s_cw_hi & m0);
            s1_lo = s1_keep_lo ^ (s_cw_lo & m1);
            s1_hi = s1_keep_hi ^ (s_cw_hi & m1);
            t0 = t0_keep ^ (t0 & t_cw_keep);
            t1 = t1_keep ^ (t1 & t_cw_keep);
        }
    }
}

void prix_aes128_dpf_eval_lt(
    const uint64_t* x,
    const uint64_t* s_init,
    const uint64_t* cw_all,
    uint64_t* out,
    size_t m_queries,
    size_t n_elems,
    int party_id,
    int nbits
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;

    for (size_t q = 0; q < m_queries; ++q) {
        const uint64_t* x_q = x + q * n_elems;
        uint64_t* out_q = out + q * n_elems;
        size_t j = 0;
        for (; j + 4 <= n_elems; j += 4) {
            uint64_t x0 = x_q[j + 0], x1 = x_q[j + 1], x2 = x_q[j + 2], x3 = x_q[j + 3];
            uint64_t s0_lo = s0_lo_in[j + 0] & ~3ULL, s0_hi = s0_hi_in[j + 0];
            uint64_t s1_lo = s0_lo_in[j + 1] & ~3ULL, s1_hi = s0_hi_in[j + 1];
            uint64_t s2_lo = s0_lo_in[j + 2] & ~3ULL, s2_hi = s0_hi_in[j + 2];
            uint64_t s3_lo = s0_lo_in[j + 3] & ~3ULL, s3_hi = s0_hi_in[j + 3];
            uint64_t t0 = t_init, t1 = t_init, t2 = t_init, t3 = t_init;
            uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;

            for (int lvl = 0; lvl < nbits; ++lvl) {
                int shift = nbits - 1 - lvl;
                uint64_t b0_i = (x0 >> shift) & 1ULL;
                uint64_t b1_i = (x1 >> shift) & 1ULL;
                uint64_t b2_i = (x2 >> shift) & 1ULL;
                uint64_t b3_i = (x3 >> shift) & 1ULL;

                const __m128i* k0 = b0_i ? rkR : rkL;
                const __m128i* k1 = b1_i ? rkR : rkL;
                const __m128i* k2 = b2_i ? rkR : rkL;
                const __m128i* k3 = b3_i ? rkR : rkL;

                __m128i v0 = _mm_set_epi64x((long long)s0_hi, (long long)s0_lo);
                __m128i v1 = _mm_set_epi64x((long long)s1_hi, (long long)s1_lo);
                __m128i v2 = _mm_set_epi64x((long long)s2_hi, (long long)s2_lo);
                __m128i v3 = _mm_set_epi64x((long long)s3_hi, (long long)s3_lo);

                __m128i c0 = _mm_xor_si128(v0, k0[0]);
                __m128i c1 = _mm_xor_si128(v1, k1[0]);
                __m128i c2 = _mm_xor_si128(v2, k2[0]);
                __m128i c3 = _mm_xor_si128(v3, k3[0]);
                for (int r = 1; r < 10; ++r) {
                    c0 = _mm_aesenc_si128(c0, k0[r]);
                    c1 = _mm_aesenc_si128(c1, k1[r]);
                    c2 = _mm_aesenc_si128(c2, k2[r]);
                    c3 = _mm_aesenc_si128(c3, k3[r]);
                }
                c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), v0);
                c1 = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), v1);
                c2 = _mm_xor_si128(_mm_aesenclast_si128(c2, k2[10]), v2);
                c3 = _mm_xor_si128(_mm_aesenclast_si128(c3, k3[10]), v3);

                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                uint64_t cw0_lo = cw_lvl[j + 0], cw0_hi = cw_lvl[n_elems + j + 0];
                uint64_t cw1_lo = cw_lvl[j + 1], cw1_hi = cw_lvl[n_elems + j + 1];
                uint64_t cw2_lo = cw_lvl[j + 2], cw2_hi = cw_lvl[n_elems + j + 2];
                uint64_t cw3_lo = cw_lvl[j + 3], cw3_hi = cw_lvl[n_elems + j + 3];

                uint64_t y0_lo = (uint64_t)_mm_cvtsi128_si64(c0);
                uint64_t y1_lo = (uint64_t)_mm_cvtsi128_si64(c1);
                uint64_t y2_lo = (uint64_t)_mm_cvtsi128_si64(c2);
                uint64_t y3_lo = (uint64_t)_mm_cvtsi128_si64(c3);

                uint64_t m0 = 0ULL - t0, m1 = 0ULL - t1, m2 = 0ULL - t2, m3 = 0ULL - t3;
                s0_lo = (y0_lo & ~3ULL) ^ ((cw0_lo & ~3ULL) & m0);
                s0_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(c0, 8)) ^ (cw0_hi & m0);
                s1_lo = (y1_lo & ~3ULL) ^ ((cw1_lo & ~3ULL) & m1);
                s1_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(c1, 8)) ^ (cw1_hi & m1);
                s2_lo = (y2_lo & ~3ULL) ^ ((cw2_lo & ~3ULL) & m2);
                s2_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(c2, 8)) ^ (cw2_hi & m2);
                s3_lo = (y3_lo & ~3ULL) ^ ((cw3_lo & ~3ULL) & m3);
                s3_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(c3, 8)) ^ (cw3_hi & m3);

                uint64_t tn0 = (y0_lo & 1ULL) ^ (t0 & ((cw0_lo >> b0_i) & 1ULL));
                uint64_t tn1 = (y1_lo & 1ULL) ^ (t1 & ((cw1_lo >> b1_i) & 1ULL));
                uint64_t tn2 = (y2_lo & 1ULL) ^ (t2 & ((cw2_lo >> b2_i) & 1ULL));
                uint64_t tn3 = (y3_lo & 1ULL) ^ (t3 & ((cw3_lo >> b3_i) & 1ULL));

                a0 ^= (1ULL - b0_i) & (t0 ^ tn0);
                a1 ^= (1ULL - b1_i) & (t1 ^ tn1);
                a2 ^= (1ULL - b2_i) & (t2 ^ tn2);
                a3 ^= (1ULL - b3_i) & (t3 ^ tn3);
                t0 = tn0; t1 = tn1; t2 = tn2; t3 = tn3;
            }
            out_q[j + 0] = a0 & 1ULL;
            out_q[j + 1] = a1 & 1ULL;
            out_q[j + 2] = a2 & 1ULL;
            out_q[j + 3] = a3 & 1ULL;
        }
        for (; j < n_elems; ++j) {
            uint64_t x_val = x_q[j];
            uint64_t s_lo = s0_lo_in[j] & ~3ULL;
            uint64_t s_hi = s0_hi_in[j];
            uint64_t t = t_init;
            uint64_t acc = 0ULL;
            for (int lvl = 0; lvl < nbits; ++lvl) {
                int shift = nbits - 1 - lvl;
                uint64_t x_i = (x_val >> shift) & 1ULL;
                __m128i v = _mm_set_epi64x((long long)s_hi, (long long)s_lo);
                __m128i y = aes128_dm(v, x_i ? rkR : rkL);
                uint64_t y_lo = (uint64_t)_mm_cvtsi128_si64(y);
                uint64_t y_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y, 8));
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                uint64_t cw_lo = cw_lvl[j];
                uint64_t cw_hi = cw_lvl[n_elems + j];
                uint64_t m = 0ULL - t;
                s_lo = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                s_hi = y_hi ^ (cw_hi & m);
                uint64_t t_next = (y_lo & 1ULL) ^ (t & ((cw_lo >> x_i) & 1ULL));
                acc ^= (1ULL - x_i) & (t ^ t_next);
                t = t_next;
            }
            out_q[j] = acc & 1ULL;
        }
    }
}

void prix_aes128_dcf_gen_arith(
    const uint64_t* alpha,
    const uint64_t* k0_in,
    const uint64_t* k1_in,
    uint64_t* cw_out,
    int64_t* v_cw_out,
    int64_t* g_cw_out,
    size_t n,
    int nbits
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* k0_lo_in = k0_in;
    const uint64_t* k0_hi_in = k0_in + n;
    const uint64_t* k1_lo_in = k1_in;
    const uint64_t* k1_hi_in = k1_in + n;

    for (size_t j = 0; j < n; ++j) {
        uint64_t a = alpha[j];
        uint64_t s0_lo = k0_lo_in[j] & ~3ULL;
        uint64_t s0_hi = k0_hi_in[j];
        uint64_t s1_lo = k1_lo_in[j] & ~3ULL;
        uint64_t s1_hi = k1_hi_in[j];
        uint64_t t0 = 0ULL;
        uint64_t t1 = 1ULL;
        uint64_t V = 0ULL;

        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            uint64_t alpha_i = (a >> shift) & 1ULL;

            __m128i x0 = _mm_set_epi64x((long long)s0_hi, (long long)s0_lo);
            __m128i x1 = _mm_set_epi64x((long long)s1_hi, (long long)s1_lo);
            __m128i y0L, y0R, y1L, y1R;
            aes128_dm2(x0, rkL, rkR, &y0L, &y0R);
            aes128_dm2(x1, rkL, rkR, &y1L, &y1R);
            __m128i y0V = aes128_dm(x0, rkV);
            __m128i y1V = aes128_dm(x1, rkV);

            uint64_t r0L_lo = (uint64_t)_mm_cvtsi128_si64(y0L);
            uint64_t r0L_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y0L, 8));
            uint64_t r0R_lo = (uint64_t)_mm_cvtsi128_si64(y0R);
            uint64_t r0R_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y0R, 8));

            uint64_t r1L_lo = (uint64_t)_mm_cvtsi128_si64(y1L);
            uint64_t r1L_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y1L, 8));
            uint64_t r1R_lo = (uint64_t)_mm_cvtsi128_si64(y1R);
            uint64_t r1R_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y1R, 8));

            uint64_t v0L = (uint64_t)_mm_cvtsi128_si64(y0V);
            uint64_t v0R = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y0V, 8));
            uint64_t v1L = (uint64_t)_mm_cvtsi128_si64(y1V);
            uint64_t v1R = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y1V, 8));

            uint64_t s0L_lo = r0L_lo & ~3ULL, t0L = r0L_lo & 1ULL;
            uint64_t s0R_lo = r0R_lo & ~3ULL, t0R = r0R_lo & 1ULL;
            uint64_t s1L_lo = r1L_lo & ~3ULL, t1L = r1L_lo & 1ULL;
            uint64_t s1R_lo = r1R_lo & ~3ULL, t1R = r1R_lo & 1ULL;

            uint64_t s_cw_lo = alpha_i ? (s0L_lo ^ s1L_lo) : (s0R_lo ^ s1R_lo);
            uint64_t s_cw_hi = alpha_i ? (r0L_hi ^ r1L_hi) : (r0R_hi ^ r1R_hi);
            uint64_t t_cw_L = t0L ^ t1L ^ alpha_i ^ 1ULL;
            uint64_t t_cw_R = t0R ^ t1R ^ alpha_i;

            uint64_t* cw_lvl = cw_out + (size_t)lvl * 2 * n;
            cw_lvl[j] = s_cw_lo | t_cw_L | (t_cw_R << 1);
            cw_lvl[n + j] = s_cw_hi;

            uint64_t dL = v0L - v1L;
            uint64_t dR = v0R - v1R;
            uint64_t d_lose = alpha_i ? dL : dR;
            uint64_t d_keep = alpha_i ? dR : dL;
            uint64_t raw_vcw = alpha_i - V - d_lose;
            uint64_t v_cw_u = t1 ? (0ULL - raw_vcw) : raw_vcw;
            v_cw_out[(size_t)lvl * n + j] = (int64_t)v_cw_u;
            V = V + d_keep + (t1 ? (0ULL - v_cw_u) : v_cw_u);

            uint64_t s0_keep_lo = alpha_i ? s0R_lo : s0L_lo;
            uint64_t s0_keep_hi = alpha_i ? r0R_hi : r0L_hi;
            uint64_t s1_keep_lo = alpha_i ? s1R_lo : s1L_lo;
            uint64_t s1_keep_hi = alpha_i ? r1R_hi : r1L_hi;
            uint64_t t0_keep = alpha_i ? t0R : t0L;
            uint64_t t1_keep = alpha_i ? t1R : t1L;
            uint64_t t_cw_keep = alpha_i ? t_cw_R : t_cw_L;

            uint64_t m0 = 0ULL - t0;
            uint64_t m1 = 0ULL - t1;
            s0_lo = s0_keep_lo ^ (s_cw_lo & m0);
            s0_hi = s0_keep_hi ^ (s_cw_hi & m0);
            s1_lo = s1_keep_lo ^ (s_cw_lo & m1);
            s1_hi = s1_keep_hi ^ (s_cw_hi & m1);
            t0 = t0_keep ^ (t0 & t_cw_keep);
            t1 = t1_keep ^ (t1 & t_cw_keep);
        }
        uint64_t neg_V = 0ULL - V;
        g_cw_out[j] = (int64_t)(t1 ? (0ULL - neg_V) : neg_V);
    }
}

void prix_aes128_dcf_eval_arith(
    const uint64_t* x,
    const uint64_t* s_init,
    const uint64_t* cw_all,
    const int64_t* v_cw_all,
    const int64_t* g_cw,
    int64_t* out,
    size_t n_elems,
    int party_id,
    int nbits
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;

    for (size_t j = 0; j < n_elems; ++j) {
        uint64_t x_val = x[j];
        uint64_t s_lo = s0_lo_in[j] & ~3ULL;
        uint64_t s_hi = s0_hi_in[j];
        uint64_t t = t_init;
        uint64_t acc = 0ULL;

        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            uint64_t x_i = (x_val >> shift) & 1ULL;
            __m128i v = _mm_set_epi64x((long long)s_hi, (long long)s_lo);
            __m128i y_s, y_v;
            aes128_dm2(v, x_i ? rkR : rkL, rkV, &y_s, &y_v);

            uint64_t y_lo = (uint64_t)_mm_cvtsi128_si64(y_s);
            uint64_t y_hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y_s, 8));
            uint64_t v_raw = x_i
                ? (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(y_v, 8))
                : (uint64_t)_mm_cvtsi128_si64(y_v);

            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            uint64_t cw_lo = cw_lvl[j];
            uint64_t cw_hi = cw_lvl[n_elems + j];
            uint64_t v_cw_u = (uint64_t)v_cw_all[(size_t)lvl * n_elems + j];

            uint64_t m = 0ULL - t;
            uint64_t step_val = v_raw + (v_cw_u & m);
            acc += (party_id == 1) ? (0ULL - step_val) : step_val;

            s_lo = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
            s_hi = y_hi ^ (cw_hi & m);
            t = (y_lo & 1ULL) ^ (t & ((cw_lo >> x_i) & 1ULL));
        }
        uint64_t g_term = ((uint64_t)g_cw[j]) & (0ULL - t);
        acc += (party_id == 1) ? (0ULL - g_term) : g_term;
        out[j] = (int64_t)acc;
    }
}

void prix_aes128_grotto_parities(
    const uint64_t* x_J,
    const uint64_t* z_lo,
    const uint64_t* s_init,
    const uint64_t* cw_all,
    void* out_buf,
    size_t n_elems,
    int party_id,
    int J,
    int j_depth,
    int out_is_u8
) {
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const size_t two_J = (size_t)1ULL << J;
    const size_t mask_J = two_J - 1;
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const int total_levels = J + j_depth;

    __m128i* tree_s = (__m128i*)malloc(two_J * sizeof(__m128i));
    uint8_t* tree_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
    uint8_t* beta   = (uint8_t*)malloc(two_J * sizeof(uint8_t));
    uint64_t cw_lo_local[64];
    uint64_t cw_hi_local[64];

    for (size_t j = 0; j < n_elems; ++j) {
        for (int lvl = 0; lvl < total_levels; ++lvl) {
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            cw_lo_local[lvl] = cw_lvl[j];
            cw_hi_local[lvl] = cw_lvl[n_elems + j];
        }

        tree_s[0] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
        tree_t[0] = (uint8_t)t_init;

        // Top J levels: full binary tree expansion in cache
        for (int lvl = 0; lvl < J; ++lvl) {
            size_t width = (size_t)1ULL << lvl;
            uint64_t cw_lo = cw_lo_local[lvl];
            uint64_t cw_hi = cw_hi_local[lvl];
            __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
            uint8_t t_cw_L = (uint8_t)(cw_lo & 1ULL);
            uint8_t t_cw_R = (uint8_t)((cw_lo >> 1) & 1ULL);

            // Expand backwards from m = width - 1 down to 0 in-place
            for (ptrdiff_t m = (ptrdiff_t)width - 1; m >= 0; --m) {
                __m128i s_in = tree_s[m];
                uint8_t t_in = tree_t[m];
                __m128i yL, yR;
                aes128_dm2(s_in, rkL, rkR, &yL, &yR);

                uint8_t tL = (uint8_t)(_mm_cvtsi128_si64(yL) & 1LL);
                uint8_t tR = (uint8_t)(_mm_cvtsi128_si64(yR) & 1LL);
                __m128i mask_vec = _mm_set_epi64x(-1LL, (long long)(~3ULL));
                yL = _mm_and_si128(yL, mask_vec);
                yR = _mm_and_si128(yR, mask_vec);
                if (t_in) {
                    yL = _mm_xor_si128(yL, cw_vec);
                    yR = _mm_xor_si128(yR, cw_vec);
                    tL ^= t_cw_L;
                    tR ^= t_cw_R;
                }
                tree_s[2 * m]     = yL;
                tree_s[2 * m + 1] = yR;
                tree_t[2 * m]     = tL;
                tree_t[2 * m + 1] = tR;
            }
        }

        if (j_depth > 0) {
            for (size_t m = 0; m < two_J; ++m) {
                beta[m] = 0;
            }
            // Copy tree_t to keep t_top in upper bit (bit 1 of beta) or separate
            for (size_t m = 0; m < two_J; ++m) {
                beta[m] = (uint8_t)(tree_t[m] << 1);  // bit 1 holds t_top, bit 0 holds beta
            }
            uint64_t z_val = z_lo[j];
            __m128i clear_low2 = _mm_set_epi64x(-1LL, (long long)(~3ULL));

            for (int k = 0; k < j_depth; ++k) {
                int shift = j_depth - 1 - k;
                uint64_t z_k = (z_val >> shift) & 1ULL;
                const __m128i* rk = z_k ? rkR : rkL;
                uint64_t cw_lo = cw_lo_local[J + k];
                uint64_t cw_hi = cw_hi_local[J + k];
                __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
                uint8_t t_cw = (uint8_t)((cw_lo >> z_k) & 1ULL);
                uint8_t one_minus_zk = (uint8_t)(1ULL - z_k);

                size_t m = 0;
                for (; m + 4 <= two_J; m += 4) {
                    __m128i y0, y1, y2, y3;
                    aes128_dm4_same_key(tree_s[m], tree_s[m + 1], tree_s[m + 2], tree_s[m + 3], rk, &y0, &y1, &y2, &y3);
                    __m128i ys[4] = {y0, y1, y2, y3};
                    for (int u = 0; u < 4; ++u) {
                        uint8_t t_cur = tree_t[m + u];
                        uint8_t t_nr = (uint8_t)(_mm_cvtsi128_si64(ys[u]) & 1LL);
                        __m128i s_next = _mm_and_si128(ys[u], clear_low2);
                        if (t_cur) {
                            s_next = _mm_xor_si128(s_next, cw_vec);
                        }
                        uint8_t t_next = t_nr ^ (t_cur & t_cw);
                        beta[m + u] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                        tree_s[m + u] = s_next;
                        tree_t[m + u] = t_next;
                    }
                }
                for (; m < two_J; ++m) {
                    uint8_t t_cur = tree_t[m];
                    __m128i y = aes128_dm(tree_s[m], rk);
                    uint8_t t_nr = (uint8_t)(_mm_cvtsi128_si64(y) & 1LL);
                    __m128i s_next = _mm_and_si128(y, clear_low2);
                    if (t_cur) {
                        s_next = _mm_xor_si128(s_next, cw_vec);
                    }
                    uint8_t t_next = t_nr ^ (t_cur & t_cw);
                    beta[m] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                    tree_s[m] = s_next;
                    tree_t[m] = t_next;
                }
            }
            for (size_t m = 0; m < two_J; ++m) {
                uint8_t t_top_m = (uint8_t)(beta[m] >> 1);
                uint8_t b_m = (uint8_t)(beta[m] & 1U);
                uint8_t b_next = (uint8_t)(beta[(m + 1) & mask_J] & 1U);
                tree_t[m] = (uint8_t)((t_top_m ^ b_m ^ b_next) & 1U);
            }
        }

        size_t xj = (size_t)(x_J[j] & mask_J);
        if (out_is_u8) {
            uint8_t* out_u8 = (uint8_t*)out_buf;
            for (size_t i = 0; i < two_J; ++i) {
                out_u8[i * n_elems + j] = tree_t[(i + xj) & mask_J];
            }
        } else {
            uint64_t* out_u64 = (uint64_t*)out_buf;
            for (size_t i = 0; i < two_J; ++i) {
                out_u64[i * n_elems + j] = (uint64_t)tree_t[(i + xj) & mask_J];
            }
        }
    }

    free(tree_s);
    free(tree_t);
    free(beta);
}
#endif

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
#endif

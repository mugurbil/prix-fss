// Copyright (c) Mehmet Ugurbil.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// x86-64 AES-NI kernels for PriX:
//   - prix_aes128_ctr_u64: AES-128 in counter mode (the "aes128-ni" stream PRG), keyed with the
//     full 128-bit generator key; 4 blocks in flight, OpenMP over large requests.
//   - FSS tree PRG (DPF / DCF / Grotto generation and evaluation, lambda = 128): fixed-key
//     AES in the Matyas-Meyer-Oseas mode, MMO_K(x) = AES_K(x) ^ x, with three public fixed keys
//     (left child, right child, DCF payload). Fixed-key MMO is the standard correlation-robust
//     hash used as a length-doubling PRG in FSS (Guo et al., S&P 2020; Boyle-Gilboa-Ishai DPF
//     implementations); it is NOT Davies-Meyer (which keys the cipher with the message).
//   - Generation / evaluation kernels process 4 elements (8-16 independent AES blocks) per
//     iteration so the AES-NI pipeline stays full, and parallelize over elements with OpenMP
//     when built with -fopenmp (thread count: prix_aes_set_threads).
//
// Functions returning int return 0 on success and a negative value on invalid arguments or
// allocation failure (outputs are then left unspecified).

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#elif defined(__APPLE__) && defined(__BLOCKS__)
#include <pthread.h>
#define PRIX_USE_PTHREADS 1
#endif

static void prix_secure_zero(void* ptr, size_t len) {
    volatile unsigned char* p = (volatile unsigned char*)ptr;
    while (len--) *p++ = 0;
}

static int g_prix_threads = 1;

void prix_aes_set_threads(int threads) {
    int v = threads > 0 ? threads : 1;
    __atomic_store_n(&g_prix_threads, v, __ATOMIC_RELAXED);
}

int prix_aes_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int prix_aes_pthreads(void) {
#ifdef PRIX_USE_PTHREADS
    return 1;
#else
    return 0;
#endif
}

#ifdef PRIX_USE_PTHREADS
typedef struct {
    void (^fn)(ptrdiff_t, ptrdiff_t);
    ptrdiff_t start;
    ptrdiff_t end;
} prix_pfor_arg_t;

static void* prix_pfor_worker(void* raw) {
    prix_pfor_arg_t* a = (prix_pfor_arg_t*)raw;
    a->fn(a->start, a->end);
    return NULL;
}

// Ephemeral pthread range-parallel launcher (joins all threads before returning,
// leaving no persistent pool so fork() remains safe between calls).
static void prix_pfor(ptrdiff_t total, int cond, void (^fn)(ptrdiff_t, ptrdiff_t)) {
    int t_cfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);
    int nt = (cond && t_cfg > 1 && total > 1) ? t_cfg : 1;
    if (nt > 64) nt = 64;
    if ((ptrdiff_t)nt > total) nt = (int)total;
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    pthread_t threads[64];
    prix_pfor_arg_t args[64];
    ptrdiff_t base = total / nt;
    ptrdiff_t rem = total % nt;
    ptrdiff_t cur = 0;
    int spawned = 0;
    for (int t = 0; t < nt; ++t) {
        ptrdiff_t len = base + (t < rem ? 1 : 0);
        args[t].fn = fn;
        args[t].start = cur;
        args[t].end = cur + len;
        cur += len;
        if (t < nt - 1) {
            if (pthread_create(&threads[t], NULL, prix_pfor_worker, &args[t]) == 0) {
                spawned = t + 1;
            } else {
                fn(args[t].start, total);
                break;
            }
        } else {
            fn(args[t].start, args[t].end);
        }
    }
    for (int t = 0; t < spawned; ++t) {
        pthread_join(threads[t], NULL);
    }
}
#endif

#if defined(_OPENMP)
#define PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)                                             \
    do {                                                                                             \
        const ptrdiff_t _prix_tot = (TOTAL);                                                         \
        const int _prix_nt = ((COND) && g_prix_threads > 1 && _prix_tot > 1) ? g_prix_threads : 1;   \
        _Pragma("omp parallel num_threads(_prix_nt) if (_prix_nt > 1)")                              \
        {                                                                                            \
            int _prix_tid = omp_get_thread_num();                                                    \
            int _prix_n = omp_get_num_threads();                                                     \
            ptrdiff_t _prix_base = _prix_tot / _prix_n;                                              \
            ptrdiff_t _prix_rem = _prix_tot % _prix_n;                                               \
            ptrdiff_t BEG = _prix_tid * _prix_base + (_prix_tid < _prix_rem ? _prix_tid : _prix_rem); \
            ptrdiff_t END = BEG + _prix_base + (_prix_tid < _prix_rem ? 1 : 0);
#define PRIX_PARALLEL_RANGE_END                                                                      \
        }                                                                                            \
    } while (0)
#elif defined(PRIX_USE_PTHREADS)
#define PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)                                             \
    prix_pfor((TOTAL), (COND), ^(ptrdiff_t BEG, ptrdiff_t END) {
#define PRIX_PARALLEL_RANGE_END                                                                      \
    })
#else
#define PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)                                             \
    do {                                                                                             \
        ptrdiff_t BEG = 0, END = (TOTAL);
#define PRIX_PARALLEL_RANGE_END                                                                      \
    } while (0)
#endif

// Runtime CPUID / HWCAP check: calling the kernels on a CPU without hardware AES would raise SIGILL.
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_AES
#define HWCAP_AES (1 << 3)
#endif
#endif

int prix_aes_supported(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    return (__builtin_cpu_supports("aes") && __builtin_cpu_supports("sse2")) ? 1 : 0;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_AES) ? 1 : 0;
#else
    return 1;
#endif
#else
    return 0;
#endif
}

int prix_aes_vaes(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    return (__builtin_cpu_supports("vaes") && __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512vl"))
               ? 1
               : 0;
#else
    return 0;
#endif
}

#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))
#define PRIX_OMP_MIN_BATCHES 64  // below this many 4-element batches, run single-threaded

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <wmmintrin.h>
#include <immintrin.h>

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

static inline uint64_t lo64(__m128i v) { return (uint64_t)_mm_cvtsi128_si64(v); }
static inline uint64_t hi64(__m128i v) { return (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(v, 8)); }
#else  // __aarch64__ && __ARM_FEATURE_CRYPTO
#include <arm_neon.h>
typedef uint8x16_t __m128i;

static inline __m128i _mm_set_epi64x(long long hi, long long lo) {
    uint64_t v[2] = {(uint64_t)lo, (uint64_t)hi};
    return vreinterpretq_u8_u64(vld1q_u64(v));
}
static inline __m128i _mm_set1_epi64x(long long a) { return _mm_set_epi64x(a, a); }
static inline __m128i _mm_setzero_si128(void) { return vdupq_n_u8(0); }
static inline __m128i _mm_xor_si128(__m128i a, __m128i b) { return veorq_u8(a, b); }
static inline __m128i _mm_and_si128(__m128i a, __m128i b) { return vandq_u8(a, b); }
static inline __m128i _mm_loadu_si128(const __m128i* src) { return vld1q_u8((const uint8_t*)src); }
static inline void _mm_storeu_si128(__m128i* dst, __m128i v) { vst1q_u8((uint8_t*)dst, v); }
static inline __m128i _mm_aesenc_si128(__m128i b, __m128i k) {
    return veorq_u8(vaesmcq_u8(vaeseq_u8(b, vdupq_n_u8(0))), k);
}
static inline __m128i _mm_aesenclast_si128(__m128i b, __m128i k) {
    return veorq_u8(vaeseq_u8(b, vdupq_n_u8(0)), k);
}
static inline uint64_t lo64(__m128i v) { return vgetq_lane_u64(vreinterpretq_u64_u8(v), 0); }
static inline uint64_t hi64(__m128i v) { return vgetq_lane_u64(vreinterpretq_u64_u8(v), 1); }

static inline __m128i aes128_key_step(__m128i k, uint8_t rcon) {
    __m128i s = vaeseq_u8(k, vdupq_n_u8(0));
    // RotWord(SubWord(w3)) ^ rcon; vaeseq_u8 applies ShiftRows, hence lanes 9, 6, 3, 12.
    uint32_t rot = (((uint32_t)vgetq_lane_u8(s, 9)) | ((uint32_t)vgetq_lane_u8(s, 6) << 8) |
                    ((uint32_t)vgetq_lane_u8(s, 3) << 16) | ((uint32_t)vgetq_lane_u8(s, 12) << 24)) ^
                   (uint32_t)rcon;
    uint32x4_t w = vreinterpretq_u32_u8(k);
    uint32_t w0 = vgetq_lane_u32(w, 0) ^ rot;
    uint32_t w1 = vgetq_lane_u32(w, 1) ^ w0;
    uint32_t w2 = vgetq_lane_u32(w, 2) ^ w1;
    uint32_t w3 = vgetq_lane_u32(w, 3) ^ w2;
    uint32_t out[4] = {w0, w1, w2, w3};
    return vreinterpretq_u8_u32(vld1q_u32(out));
}

static inline void aes128_expand_key(__m128i user_key, __m128i rk[11]) {
    static const uint8_t rcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36};
    rk[0] = user_key;
    for (int i = 0; i < 10; ++i) rk[i + 1] = aes128_key_step(rk[i], rcon[i]);
}
#endif

static inline uint64_t sel64(uint64_t bit, uint64_t if1, uint64_t if0) {
    uint64_t m = 0ULL - bit;  // branch-free select (bit in {0, 1})
    return (if1 & m) | (if0 & ~m);
}

// ------------------------------------------------------------------------------------------
// AES-128-CTR stream
// ------------------------------------------------------------------------------------------

static void aes128_ctr_range(const __m128i rk[11], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    uint64_t blk_idx = start_offset_u64 >> 1;
    size_t pos = 0;

    if ((start_offset_u64 & 1ULL) && n_u64 > 0) {  // odd start: second word of a block
        __m128i b = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)blk_idx), rk[0]);
        for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, rk[r]);
        b = _mm_aesenclast_si128(b, rk[10]);
        out[0] = hi64(b);
        pos = 1;
        blk_idx += 1;
    }
    while (pos + 8 <= n_u64) {  // 4 blocks (8 words) in flight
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
        _mm_storeu_si128((__m128i*)(out + pos + 0), _mm_aesenclast_si128(b0, k10));
        _mm_storeu_si128((__m128i*)(out + pos + 2), _mm_aesenclast_si128(b1, k10));
        _mm_storeu_si128((__m128i*)(out + pos + 4), _mm_aesenclast_si128(b2, k10));
        _mm_storeu_si128((__m128i*)(out + pos + 6), _mm_aesenclast_si128(b3, k10));
        pos += 8;
        blk_idx += 4;
    }
    while (pos < n_u64) {
        __m128i b = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)blk_idx), rk[0]);
        for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, rk[r]);
        b = _mm_aesenclast_si128(b, rk[10]);
        if (pos + 2 <= n_u64) {
            _mm_storeu_si128((__m128i*)(out + pos), b);
            pos += 2;
        } else {
            out[pos] = lo64(b);
            pos += 1;
        }
        blk_idx += 1;
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
__attribute__((target("vaes,avx512f,avx512vl")))
static void aes128_ctr_range_vaes(const __m128i rk[11], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    uint64_t blk_idx = start_offset_u64 >> 1;
    size_t pos = 0;

    if ((start_offset_u64 & 1ULL) && n_u64 > 0) {
        __m128i b = _mm_xor_si128(_mm_set_epi64x(0LL, (long long)blk_idx), rk[0]);
        for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, rk[r]);
        b = _mm_aesenclast_si128(b, rk[10]);
        out[0] = hi64(b);
        pos = 1;
        blk_idx += 1;
    }
    __m512i rk512[11];
    for (int r = 0; r < 11; ++r) rk512[r] = _mm512_broadcast_i32x4(rk[r]);
    while (pos + 16 <= n_u64) {  // 8 blocks (16 uint64 words) across two 512-bit VAES vectors
        __m512i b0 = _mm512_xor_si512(
            _mm512_set_epi64(0LL, (long long)(blk_idx + 3), 0LL, (long long)(blk_idx + 2), 0LL,
                             (long long)(blk_idx + 1), 0LL, (long long)(blk_idx + 0)),
            rk512[0]);
        __m512i b1 = _mm512_xor_si512(
            _mm512_set_epi64(0LL, (long long)(blk_idx + 7), 0LL, (long long)(blk_idx + 6), 0LL,
                             (long long)(blk_idx + 5), 0LL, (long long)(blk_idx + 4)),
            rk512[0]);
        for (int r = 1; r < 10; ++r) {
            b0 = _mm512_aesenc_epi128(b0, rk512[r]);
            b1 = _mm512_aesenc_epi128(b1, rk512[r]);
        }
        _mm512_storeu_si512((void*)(out + pos + 0), _mm512_aesenclast_epi128(b0, rk512[10]));
        _mm512_storeu_si512((void*)(out + pos + 8), _mm512_aesenclast_epi128(b1, rk512[10]));
        pos += 16;
        blk_idx += 8;
    }
    if (pos < n_u64) {
        aes128_ctr_range(rk, blk_idx << 1, out + pos, n_u64 - pos);
    }
    prix_secure_zero(rk512, sizeof(rk512));
}
#endif

void prix_aes128_ctr_u64(uint64_t seed_lo, uint64_t seed_hi, uint64_t start_offset_u64, uint64_t* out,
                         size_t n_u64) {
    if (!out || n_u64 == 0) return;
    __m128i rk[11];
    aes128_expand_key(_mm_set_epi64x((long long)seed_hi, (long long)seed_lo), rk);
    const int use_vaes = prix_aes_vaes();
    const size_t chunk = (size_t)1 << 16;  // words per parallel task (even: chunks stay block-aligned)
    const ptrdiff_t n_chunks = (ptrdiff_t)((n_u64 + chunk - 1) / chunk);
    const __m128i* rk_p = rk;
    PRIX_PARALLEL_RANGE_BEGIN(_c_beg, _c_end, n_chunks, n_chunks > 1) {
    for (ptrdiff_t c = _c_beg; c < _c_end; ++c) {
        size_t begin = (size_t)c * chunk;
        size_t len = (begin + chunk <= n_u64) ? chunk : (n_u64 - begin);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
        if (use_vaes) {
            aes128_ctr_range_vaes(rk_p, start_offset_u64 + (uint64_t)begin, out + begin, len);
            continue;
        }
#else
        (void)use_vaes;
#endif
        aes128_ctr_range(rk_p, start_offset_u64 + (uint64_t)begin, out + begin, len);
    }
    } PRIX_PARALLEL_RANGE_END;
    prix_secure_zero(rk, sizeof(rk));
}

// ------------------------------------------------------------------------------------------
// Fixed-key AES-128 MMO tree PRG (lambda = 128): MMO_K(x) = AES_K(x) ^ x
// ------------------------------------------------------------------------------------------

// Cached CPUID + pre-expanded FSS round keys, initialized once via prix_aes_init() before any
// OpenMP parallel region runs (avoiding concurrent writes to globals or __cpu_model).
static int g_fss_vaes = -1;
static int g_fss_keys_ready = 0;
static __m128i g_rkL[11], g_rkR[11], g_rkV[11];

void prix_aes_init(void) {
    if (g_fss_vaes < 0) g_fss_vaes = prix_aes_vaes();
    if (!g_fss_keys_ready) {
        aes128_expand_key(_mm_set_epi64x((long long)0x6A09E667F3BCC908ULL, (long long)0x9E3779B97F4A7C15ULL), g_rkL);
        aes128_expand_key(_mm_set_epi64x((long long)0xBB67AE8584CAA73BULL, (long long)0xBF58476D1CE4E5B9ULL), g_rkR);
        aes128_expand_key(_mm_set_epi64x((long long)0x3C6EF372FE94F82AULL, (long long)0x94D049BB133111EBULL), g_rkV);
        g_fss_keys_ready = 1;
    }
}

static inline void get_fss_round_keys(__m128i rkL[11], __m128i rkR[11], __m128i rkV[11]) {
    if (!g_fss_keys_ready || g_fss_vaes < 0) prix_aes_init();
    for (int r = 0; r < 11; ++r) {
        rkL[r] = g_rkL[r];
        rkR[r] = g_rkR[r];
        rkV[r] = g_rkV[r];
    }
}

static inline __m128i aes128_mmo(__m128i x, const __m128i rk[11]) {
    __m128i b = _mm_xor_si128(x, rk[0]);
    for (int r = 1; r < 10; ++r) b = _mm_aesenc_si128(b, rk[r]);
    return _mm_xor_si128(_mm_aesenclast_si128(b, rk[10]), x);
}

static inline void aes128_mmo2(__m128i x, const __m128i rk0[11], const __m128i rk1[11], __m128i* y0, __m128i* y1) {
    __m128i b0 = _mm_xor_si128(x, rk0[0]);
    __m128i b1 = _mm_xor_si128(x, rk1[0]);
    for (int r = 1; r < 10; ++r) {
        b0 = _mm_aesenc_si128(b0, rk0[r]);
        b1 = _mm_aesenc_si128(b1, rk1[r]);
    }
    *y0 = _mm_xor_si128(_mm_aesenclast_si128(b0, rk0[10]), x);
    *y1 = _mm_xor_si128(_mm_aesenclast_si128(b1, rk1[10]), x);
}

// 4 independent blocks, one key.
static inline void aes128_mmo4_same_key(__m128i x0, __m128i x1, __m128i x2, __m128i x3, const __m128i rk[11],
                                        __m128i* y0, __m128i* y1, __m128i* y2, __m128i* y3) {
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

static inline int fss_use_vaes(void) {
    return g_fss_vaes > 0 ? 1 : 0;
}

// 8 independent blocks, one key (x and y must not alias). Written out so the 8 states stay
// in registers (an array loop nest may be kept in memory by the compiler).
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
__attribute__((target("vaes,avx512f,avx512vl")))
static void aes128_mmo8_same_key_vaes(const __m128i x[8], const __m128i rk[11], __m128i y[8]) {
    __m512i x0 = _mm512_loadu_si512((const void*)&x[0]);
    __m512i x1 = _mm512_loadu_si512((const void*)&x[4]);
    __m512i k0 = _mm512_broadcast_i32x4(rk[0]);
    __m512i b0 = _mm512_xor_si512(x0, k0);
    __m512i b1 = _mm512_xor_si512(x1, k0);
    for (int r = 1; r < 10; ++r) {
        __m512i kr = _mm512_broadcast_i32x4(rk[r]);
        b0 = _mm512_aesenc_epi128(b0, kr);
        b1 = _mm512_aesenc_epi128(b1, kr);
    }
    __m512i k10 = _mm512_broadcast_i32x4(rk[10]);
    _mm512_storeu_si512((void*)&y[0], _mm512_xor_si512(_mm512_aesenclast_epi128(b0, k10), x0));
    _mm512_storeu_si512((void*)&y[4], _mm512_xor_si512(_mm512_aesenclast_epi128(b1, k10), x1));
}
#endif

#define PRIX_MMO8_ROUND(K, F)                                                                   \
    b0 = F(b0, K); b1 = F(b1, K); b2 = F(b2, K); b3 = F(b3, K);                                 \
    b4 = F(b4, K); b5 = F(b5, K); b6 = F(b6, K); b7 = F(b7, K)
static inline void aes128_mmo8_same_key(const __m128i x[8], const __m128i rk[11], __m128i y[8]) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (fss_use_vaes()) {
        aes128_mmo8_same_key_vaes(x, rk, y);
        return;
    }
#endif
    __m128i x0 = _mm_loadu_si128(&x[0]), x1 = _mm_loadu_si128(&x[1]);
    __m128i x2 = _mm_loadu_si128(&x[2]), x3 = _mm_loadu_si128(&x[3]);
    __m128i x4 = _mm_loadu_si128(&x[4]), x5 = _mm_loadu_si128(&x[5]);
    __m128i x6 = _mm_loadu_si128(&x[6]), x7 = _mm_loadu_si128(&x[7]);
    __m128i b0 = _mm_xor_si128(x0, rk[0]), b1 = _mm_xor_si128(x1, rk[0]);
    __m128i b2 = _mm_xor_si128(x2, rk[0]), b3 = _mm_xor_si128(x3, rk[0]);
    __m128i b4 = _mm_xor_si128(x4, rk[0]), b5 = _mm_xor_si128(x5, rk[0]);
    __m128i b6 = _mm_xor_si128(x6, rk[0]), b7 = _mm_xor_si128(x7, rk[0]);
    PRIX_MMO8_ROUND(rk[1], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[2], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[3], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[4], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[5], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[6], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[7], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[8], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[9], _mm_aesenc_si128);
    PRIX_MMO8_ROUND(rk[10], _mm_aesenclast_si128);
    _mm_storeu_si128(&y[0], _mm_xor_si128(b0, x0)); _mm_storeu_si128(&y[1], _mm_xor_si128(b1, x1));
    _mm_storeu_si128(&y[2], _mm_xor_si128(b2, x2)); _mm_storeu_si128(&y[3], _mm_xor_si128(b3, x3));
    _mm_storeu_si128(&y[4], _mm_xor_si128(b4, x4)); _mm_storeu_si128(&y[5], _mm_xor_si128(b5, x5));
    _mm_storeu_si128(&y[6], _mm_xor_si128(b6, x6)); _mm_storeu_si128(&y[7], _mm_xor_si128(b7, x7));
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
#define PRIX_Z8(F, K)                                                                           \
    b0 = F(b0, K); b1 = F(b1, K); b2 = F(b2, K); b3 = F(b3, K);                                 \
    b4 = F(b4, K); b5 = F(b5, K); b6 = F(b6, K); b7 = F(b7, K)
// `n` is a multiple of 8 blocks: 32 blocks (8 ZMM states) per step, then 8 blocks per step.
__attribute__((target("vaes,avx512f,avx512vl")))
static void aes128_mmo_batch_vaes(const __m128i* x, size_t n, const __m128i rk[11], __m128i* y) {
    __m512i K[11];
    for (int r = 0; r < 11; ++r) K[r] = _mm512_broadcast_i32x4(rk[r]);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512i x0 = _mm512_loadu_si512((const void*)&x[i + 0]);
        __m512i x1 = _mm512_loadu_si512((const void*)&x[i + 4]);
        __m512i x2 = _mm512_loadu_si512((const void*)&x[i + 8]);
        __m512i x3 = _mm512_loadu_si512((const void*)&x[i + 12]);
        __m512i x4 = _mm512_loadu_si512((const void*)&x[i + 16]);
        __m512i x5 = _mm512_loadu_si512((const void*)&x[i + 20]);
        __m512i x6 = _mm512_loadu_si512((const void*)&x[i + 24]);
        __m512i x7 = _mm512_loadu_si512((const void*)&x[i + 28]);
        __m512i b0 = x0, b1 = x1, b2 = x2, b3 = x3, b4 = x4, b5 = x5, b6 = x6, b7 = x7;
        PRIX_Z8(_mm512_xor_si512, K[0]);
        for (int r = 1; r < 10; ++r) {
            PRIX_Z8(_mm512_aesenc_epi128, K[r]);
        }
        PRIX_Z8(_mm512_aesenclast_epi128, K[10]);
        _mm512_storeu_si512((void*)&y[i + 0], _mm512_xor_si512(b0, x0));
        _mm512_storeu_si512((void*)&y[i + 4], _mm512_xor_si512(b1, x1));
        _mm512_storeu_si512((void*)&y[i + 8], _mm512_xor_si512(b2, x2));
        _mm512_storeu_si512((void*)&y[i + 12], _mm512_xor_si512(b3, x3));
        _mm512_storeu_si512((void*)&y[i + 16], _mm512_xor_si512(b4, x4));
        _mm512_storeu_si512((void*)&y[i + 20], _mm512_xor_si512(b5, x5));
        _mm512_storeu_si512((void*)&y[i + 24], _mm512_xor_si512(b6, x6));
        _mm512_storeu_si512((void*)&y[i + 28], _mm512_xor_si512(b7, x7));
    }
    for (; i < n; i += 8) {
        __m512i x0 = _mm512_loadu_si512((const void*)&x[i + 0]);
        __m512i x1 = _mm512_loadu_si512((const void*)&x[i + 4]);
        __m512i b0 = _mm512_xor_si512(x0, K[0]), b1 = _mm512_xor_si512(x1, K[0]);
        for (int r = 1; r < 10; ++r) {
            b0 = _mm512_aesenc_epi128(b0, K[r]);
            b1 = _mm512_aesenc_epi128(b1, K[r]);
        }
        _mm512_storeu_si512((void*)&y[i + 0], _mm512_xor_si512(_mm512_aesenclast_epi128(b0, K[10]), x0));
        _mm512_storeu_si512((void*)&y[i + 4], _mm512_xor_si512(_mm512_aesenclast_epi128(b1, K[10]), x1));
    }
}
#endif

// y[i] = AES_rk(x[i]) ^ x[i] for `n` blocks under one key. `x` and `y` hold `n` rounded up to
// 8 blocks; the padding of `x` is zeroed here.
static inline void aes128_mmo_batch(__m128i* x, size_t n, const __m128i rk[11], __m128i* y) {
    if (n == 0) return;
    const size_t n8 = (n + 7) & ~(size_t)7;
    for (size_t i = n; i < n8; ++i) x[i] = _mm_set_epi64x(0, 0);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (fss_use_vaes()) {
        aes128_mmo_batch_vaes(x, n8, rk, y);
        return;
    }
#endif
    for (size_t i = 0; i < n8; i += 8) aes128_mmo8_same_key(x + i, rk, y + i);
}

// 4 independent blocks, one key schedule per block.
static inline void aes128_mmo4_keys(const __m128i x[4], const __m128i* const rk[4], __m128i y[4]) {
    const __m128i *k0 = rk[0], *k1 = rk[1], *k2 = rk[2], *k3 = rk[3];
    __m128i b0 = _mm_xor_si128(x[0], k0[0]), b1 = _mm_xor_si128(x[1], k1[0]);
    __m128i b2 = _mm_xor_si128(x[2], k2[0]), b3 = _mm_xor_si128(x[3], k3[0]);
    for (int r = 1; r < 10; ++r) {
        b0 = _mm_aesenc_si128(b0, k0[r]); b1 = _mm_aesenc_si128(b1, k1[r]);
        b2 = _mm_aesenc_si128(b2, k2[r]); b3 = _mm_aesenc_si128(b3, k3[r]);
    }
    y[0] = _mm_xor_si128(_mm_aesenclast_si128(b0, k0[10]), x[0]);
    y[1] = _mm_xor_si128(_mm_aesenclast_si128(b1, k1[10]), x[1]);
    y[2] = _mm_xor_si128(_mm_aesenclast_si128(b2, k2[10]), x[2]);
    y[3] = _mm_xor_si128(_mm_aesenclast_si128(b3, k3[10]), x[3]);
}

// 8 independent blocks, one key schedule per block.
static inline void aes128_mmo8_keys(const __m128i x[8], const __m128i* const rk[8], __m128i y[8]) {
    const __m128i *k0 = rk[0], *k1 = rk[1], *k2 = rk[2], *k3 = rk[3];
    const __m128i *k4 = rk[4], *k5 = rk[5], *k6 = rk[6], *k7 = rk[7];
    __m128i b0 = _mm_xor_si128(x[0], k0[0]), b1 = _mm_xor_si128(x[1], k1[0]);
    __m128i b2 = _mm_xor_si128(x[2], k2[0]), b3 = _mm_xor_si128(x[3], k3[0]);
    __m128i b4 = _mm_xor_si128(x[4], k4[0]), b5 = _mm_xor_si128(x[5], k5[0]);
    __m128i b6 = _mm_xor_si128(x[6], k6[0]), b7 = _mm_xor_si128(x[7], k7[0]);
    for (int r = 1; r < 10; ++r) {
        b0 = _mm_aesenc_si128(b0, k0[r]); b1 = _mm_aesenc_si128(b1, k1[r]);
        b2 = _mm_aesenc_si128(b2, k2[r]); b3 = _mm_aesenc_si128(b3, k3[r]);
        b4 = _mm_aesenc_si128(b4, k4[r]); b5 = _mm_aesenc_si128(b5, k5[r]);
        b6 = _mm_aesenc_si128(b6, k6[r]); b7 = _mm_aesenc_si128(b7, k7[r]);
    }
    y[0] = _mm_xor_si128(_mm_aesenclast_si128(b0, k0[10]), x[0]);
    y[1] = _mm_xor_si128(_mm_aesenclast_si128(b1, k1[10]), x[1]);
    y[2] = _mm_xor_si128(_mm_aesenclast_si128(b2, k2[10]), x[2]);
    y[3] = _mm_xor_si128(_mm_aesenclast_si128(b3, k3[10]), x[3]);
    y[4] = _mm_xor_si128(_mm_aesenclast_si128(b4, k4[10]), x[4]);
    y[5] = _mm_xor_si128(_mm_aesenclast_si128(b5, k5[10]), x[5]);
    y[6] = _mm_xor_si128(_mm_aesenclast_si128(b6, k6[10]), x[6]);
    y[7] = _mm_xor_si128(_mm_aesenclast_si128(b7, k7[10]), x[7]);
}

static inline size_t clamp_idx(size_t j, size_t n) { return j < n ? j : n - 1; }

void prix_aes128_prg2(const uint64_t* seed, uint64_t* sL_out, uint64_t* tL_out, uint64_t* sR_out, uint64_t* tR_out,
                      size_t n) {
    if (!seed || !sL_out || !tL_out || !sR_out || !tR_out || n == 0) return;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* s_lo = seed;
    const uint64_t* s_hi = seed + n;
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= 4 * PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        __m128i x[4], yL[4], yR[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            x[u] = _mm_set_epi64x((long long)s_hi[j], (long long)(s_lo[j] & ~3ULL));
        }
        aes128_mmo4_same_key(x[0], x[1], x[2], x[3], rkL_p, &yL[0], &yL[1], &yL[2], &yL[3]);
        aes128_mmo4_same_key(x[0], x[1], x[2], x[3], rkR_p, &yR[0], &yR[1], &yR[2], &yR[3]);
        for (int u = 0; u < 4; ++u) {
            size_t j = j0 + u;
            if (j >= n) break;
            uint64_t l = lo64(yL[u]), r = lo64(yR[u]);
            sL_out[j] = l & ~3ULL;
            sL_out[n + j] = hi64(yL[u]);
            tL_out[j] = l & 1ULL;
            sR_out[j] = r & ~3ULL;
            sR_out[n + j] = hi64(yR[u]);
            tR_out[j] = r & 1ULL;
        }
    }
    } PRIX_PARALLEL_RANGE_END;
}

void prix_aes128_prg4(const uint64_t* seed, uint64_t* sL_out, uint64_t* tL_out, int64_t* vL_out, uint64_t* sR_out,
                      uint64_t* tR_out, int64_t* vR_out, size_t n) {
    if (!seed || !sL_out || !tL_out || !vL_out || !sR_out || !tR_out || !vR_out || n == 0) return;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t* s_lo = seed;
    const uint64_t* s_hi = seed + n;
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= 4 * PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        __m128i x[4], yL[4], yR[4], yV[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            x[u] = _mm_set_epi64x((long long)s_hi[j], (long long)(s_lo[j] & ~3ULL));
        }
        aes128_mmo4_same_key(x[0], x[1], x[2], x[3], rkL_p, &yL[0], &yL[1], &yL[2], &yL[3]);
        aes128_mmo4_same_key(x[0], x[1], x[2], x[3], rkR_p, &yR[0], &yR[1], &yR[2], &yR[3]);
        aes128_mmo4_same_key(x[0], x[1], x[2], x[3], rkV_p, &yV[0], &yV[1], &yV[2], &yV[3]);
        for (int u = 0; u < 4; ++u) {
            size_t j = j0 + u;
            if (j >= n) break;
            uint64_t l = lo64(yL[u]), r = lo64(yR[u]);
            sL_out[j] = l & ~3ULL;
            sL_out[n + j] = hi64(yL[u]);
            tL_out[j] = l & 1ULL;
            vL_out[j] = (int64_t)lo64(yV[u]);
            sR_out[j] = r & ~3ULL;
            sR_out[n + j] = hi64(yR[u]);
            tR_out[j] = r & 1ULL;
            vR_out[j] = (int64_t)hi64(yV[u]);
        }
    }
    } PRIX_PARALLEL_RANGE_END;
}

static inline void dpf_gen_step4(const uint64_t a[4], uint64_t s_lo[8], uint64_t s_hi[8], uint64_t t[8],
                                 uint64_t* cw_lvl, size_t j0, size_t n, int shift, const __m128i rkL[11],
                                 const __m128i rkR[11]) {
    __m128i x[8], yL[8], yR[8];
    for (int v = 0; v < 8; ++v) x[v] = _mm_set_epi64x((long long)s_hi[v], (long long)s_lo[v]);
    aes128_mmo8_same_key(x, rkL, yL);
    aes128_mmo8_same_key(x, rkR, yR);
    for (int u = 0; u < 4; ++u) {
        const int p = 2 * u, q = 2 * u + 1;
        uint64_t ai = (a[u] >> shift) & 1ULL;
        uint64_t r0L_lo = lo64(yL[p]), r0L_hi = hi64(yL[p]), r0R_lo = lo64(yR[p]), r0R_hi = hi64(yR[p]);
        uint64_t r1L_lo = lo64(yL[q]), r1L_hi = hi64(yL[q]), r1R_lo = lo64(yR[q]), r1R_hi = hi64(yR[q]);
        uint64_t t0L = r0L_lo & 1ULL, t0R = r0R_lo & 1ULL, t1L = r1L_lo & 1ULL, t1R = r1R_lo & 1ULL;
        // lose branch = L if alpha_i == 1 else R
        uint64_t s_cw_lo = sel64(ai, r0L_lo ^ r1L_lo, r0R_lo ^ r1R_lo) & ~3ULL;
        uint64_t s_cw_hi = sel64(ai, r0L_hi ^ r1L_hi, r0R_hi ^ r1R_hi);
        uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ULL;
        uint64_t t_cw_R = t0R ^ t1R ^ ai;
        if (j0 + u < n) {
            cw_lvl[j0 + u] = s_cw_lo | t_cw_L | (t_cw_R << 1);
            cw_lvl[n + j0 + u] = s_cw_hi;
        }
        uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
        uint64_t m0 = 0ULL - t[p], m1 = 0ULL - t[q];
        s_lo[p] = (sel64(ai, r0R_lo, r0L_lo) & ~3ULL) ^ (s_cw_lo & m0);
        s_hi[p] = sel64(ai, r0R_hi, r0L_hi) ^ (s_cw_hi & m0);
        s_lo[q] = (sel64(ai, r1R_lo, r1L_lo) & ~3ULL) ^ (s_cw_lo & m1);
        s_hi[q] = sel64(ai, r1R_hi, r1L_hi) ^ (s_cw_hi & m1);
        t[p] = sel64(ai, t0R, t0L) ^ (t[p] & t_cw_keep);
        t[q] = sel64(ai, t1R, t1L) ^ (t[q] & t_cw_keep);
    }
}

// DPF key generation for 1{x < alpha} (nbits levels), 4 elements = 8 seeds per iteration.
int prix_aes128_dpf_gen(const uint64_t* alpha, const uint64_t* k0_in, const uint64_t* k1_in, uint64_t* cw_out,
                        size_t n, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t a[4], s_lo[8], s_hi[8], t[8];  // seed 2u: party 0, seed 2u + 1: party 1 (element u)
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            a[u] = alpha[j];
            s_lo[2 * u] = k0_in[j] & ~3ULL;
            s_hi[2 * u] = k0_in[n + j];
            s_lo[2 * u + 1] = k1_in[j] & ~3ULL;
            s_hi[2 * u + 1] = k1_in[n + j];
            t[2 * u] = 0ULL;
            t[2 * u + 1] = 1ULL;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            dpf_gen_step4(a, s_lo, s_hi, t, cw_out + (size_t)lvl * 2 * n, j0, n, nbits - 1 - lvl, rkL_p, rkR_p);
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_aes128_dpf_eval_lt(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all, uint64_t* out,
                            size_t m_queries, size_t n_elems, int party_id, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const size_t nb = (n_elems + 3) / 4;
    const ptrdiff_t total = (ptrdiff_t)(m_queries * nb);
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_it_beg, _it_end, total, total >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t it = _it_beg; it < _it_end; ++it) {
        size_t q = (size_t)it / nb;
        size_t j0 = ((size_t)it % nb) * 4;
        const uint64_t* x_q = x + q * n_elems;
        uint64_t* out_q = out + q * n_elems;
        uint64_t xv[4], s_lo[4], s_hi[4], t[4], acc[4];
        size_t idx[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n_elems);
            idx[u] = j;
            xv[u] = x_q[j];
            s_lo[u] = s0_lo_in[j] & ~3ULL;
            s_hi[u] = s0_hi_in[j];
            t[u] = t_init;
            acc[u] = 0ULL;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            uint64_t bi[4];
            __m128i v[4], c[4];
            for (int u = 0; u < 4; ++u) {
                bi[u] = (xv[u] >> shift) & 1ULL;
                v[u] = _mm_set_epi64x((long long)s_hi[u], (long long)s_lo[u]);
            }
            const __m128i* k[4] = {bi[0] ? rkR_p : rkL_p, bi[1] ? rkR_p : rkL_p, bi[2] ? rkR_p : rkL_p, bi[3] ? rkR_p : rkL_p};
            for (int u = 0; u < 4; ++u) c[u] = _mm_xor_si128(v[u], k[u][0]);
            for (int r = 1; r < 10; ++r) {
                for (int u = 0; u < 4; ++u) c[u] = _mm_aesenc_si128(c[u], k[u][r]);
            }
            for (int u = 0; u < 4; ++u) {
                c[u] = _mm_xor_si128(_mm_aesenclast_si128(c[u], k[u][10]), v[u]);
                uint64_t cw_lo = cw_lvl[idx[u]], cw_hi = cw_lvl[n_elems + idx[u]];
                uint64_t y_lo = lo64(c[u]);
                uint64_t m = 0ULL - t[u];
                s_lo[u] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                s_hi[u] = hi64(c[u]) ^ (cw_hi & m);
                uint64_t tn = (y_lo & 1ULL) ^ (t[u] & ((cw_lo >> bi[u]) & 1ULL));
                acc[u] ^= (1ULL - bi[u]) & (t[u] ^ tn);
                t[u] = tn;
            }
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n_elems) out_q[j0 + u] = acc[u] & 1ULL;
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// prix_aes128_dpf_eval_lt at m public points per key with shared-prefix memoization
// (Grotto's path memoizer, Storrier et al. CCS'23): each element's points are visited
// in sorted order and every point re-expands only the levels below its longest common
// prefix with the previous one. x is (m_queries, n_elems); outputs match
// prix_aes128_dpf_eval_lt bit for bit.
static int cmp_u64_idx(const void* a, const void* b) {
    const uint64_t* x = (const uint64_t*)a;
    const uint64_t* y = (const uint64_t*)b;
    return (x[0] > y[0]) - (x[0] < y[0]);
}

int prix_aes128_dpf_eval_lt_shared(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all,
                                   uint64_t* out, size_t m_queries, size_t n_elems, int party_id, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t vmask = nbits == 64 ? ~0ULL : ((1ULL << nbits) - 1ULL);
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n_elems, n_elems >= PRIX_OMP_MIN_BATCHES) {
        uint64_t* pts = (uint64_t*)malloc(2 * m_queries * sizeof(uint64_t));
        if (!pts) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }
        uint64_t s_lo[65], s_hi[65], t[65], acc[65];
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            if (!pts) continue;
            size_t j = (size_t)jj;
            for (size_t q = 0; q < m_queries; ++q) {
                pts[2 * q] = x[q * n_elems + j] & vmask;
                pts[2 * q + 1] = q;
            }
            qsort(pts, m_queries, 2 * sizeof(uint64_t), cmp_u64_idx);
            s_lo[0] = s_init[j] & ~3ULL;
            s_hi[0] = s_init[n_elems + j];
            t[0] = t_init;
            acc[0] = 0ULL;
            uint64_t prev = 0;
            for (size_t k = 0; k < m_queries; ++k) {
                uint64_t xv = pts[2 * k];
                int start = 0;
                if (k > 0) {
                    uint64_t d = (xv ^ prev) << (64 - nbits);
                    start = d ? __builtin_clzll(d) : nbits;
                }
                for (int lvl = start; lvl < nbits; ++lvl) {
                    int shift = nbits - 1 - lvl;
                    uint64_t bi = (xv >> shift) & 1ULL;
                    const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                    const __m128i* kk = bi ? rkR_p : rkL_p;
                    __m128i v = _mm_set_epi64x((long long)s_hi[lvl], (long long)s_lo[lvl]);
                    __m128i c = _mm_xor_si128(v, kk[0]);
                    for (int r = 1; r < 10; ++r) c = _mm_aesenc_si128(c, kk[r]);
                    c = _mm_xor_si128(_mm_aesenclast_si128(c, kk[10]), v);
                    uint64_t cw_lo = cw_lvl[j], cw_hi = cw_lvl[n_elems + j];
                    uint64_t y_lo = lo64(c);
                    uint64_t msk = 0ULL - t[lvl];
                    s_lo[lvl + 1] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & msk);
                    s_hi[lvl + 1] = hi64(c) ^ (cw_hi & msk);
                    uint64_t tn = (y_lo & 1ULL) ^ (t[lvl] & ((cw_lo >> bi) & 1ULL));
                    acc[lvl + 1] = acc[lvl] ^ ((1ULL - bi) & (t[lvl] ^ tn));
                    t[lvl + 1] = tn;
                }
                out[pts[2 * k + 1] * n_elems + j] = acc[nbits] & 1ULL;
                prev = xv;
            }
        }
        free(pts);
    } PRIX_PARALLEL_RANGE_END;
    return failed ? -3 : 0;
}

// Early-terminated DPF key generation for 1{x < alpha} (d = nbits - 7 tree levels + 1 128-bit CDF leaf).
int prix_aes128_dpf_gen_et(const uint64_t* alpha, const uint64_t* k0_in, const uint64_t* k1_in, uint64_t* cw_out,
                           size_t n, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out) return -2;
    if (nbits < 8) return prix_aes128_dpf_gen(alpha, k0_in, k1_in, cw_out, n, nbits);
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const int d = nbits - 7;
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t a[4], s_lo[8], s_hi[8], t[8];  // seed 2u: party 0, seed 2u + 1: party 1 (element u)
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            a[u] = alpha[j];
            s_lo[2 * u] = k0_in[j] & ~3ULL;
            s_hi[2 * u] = k0_in[n + j];
            s_lo[2 * u + 1] = k1_in[j] & ~3ULL;
            s_hi[2 * u + 1] = k1_in[n + j];
            t[2 * u] = 0ULL;
            t[2 * u + 1] = 1ULL;
        }
        for (int lvl = 0; lvl < d; ++lvl) {
            dpf_gen_step4(a, s_lo, s_hi, t, cw_out + (size_t)lvl * 2 * n, j0, n, nbits - 1 - lvl, rkL_p, rkR_p);
        }
        // Leaf level d: expand s^(d) with rkV into 128-bit leaf PRG and mask with 128-bit CDF step.
        __m128i x_leaf[8], yV[8];
        for (int v = 0; v < 8; ++v) x_leaf[v] = _mm_set_epi64x((long long)s_hi[v], (long long)s_lo[v]);
        aes128_mmo8_same_key(x_leaf, rkV_p, yV);
        uint64_t* cw_leaf = cw_out + (size_t)d * 2 * n;
        for (int u = 0; u < 4; ++u) {
            const int p = 2 * u, q = 2 * u + 1;
            uint64_t a_lo = a[u] & 127ULL;
            uint64_t cdf_lo = (a_lo == 0ULL) ? 0ULL : ((a_lo >= 64ULL) ? ~0ULL : ((1ULL << a_lo) - 1ULL));
            uint64_t cdf_hi = (a_lo <= 64ULL) ? 0ULL : ((1ULL << (a_lo - 64ULL)) - 1ULL);
            if (j0 + u < n) {
                cw_leaf[j0 + u] = lo64(yV[p]) ^ lo64(yV[q]) ^ cdf_lo;
                cw_leaf[n + j0 + u] = hi64(yV[p]) ^ hi64(yV[q]) ^ cdf_hi;
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// Early-terminated DPF evaluation for 1{x < alpha} with 128-bit CDF leaf.
int prix_aes128_dpf_eval_lt_et(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all, uint64_t* out,
                               size_t m_queries, size_t n_elems, int party_id, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !out) return -2;
    if (nbits < 8) return prix_aes128_dpf_eval_lt(x, s_init, cw_all, out, m_queries, n_elems, party_id, nbits);
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const int d = nbits - 7;
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const size_t nb = (n_elems + 3) / 4;
    const ptrdiff_t total = (ptrdiff_t)(m_queries * nb);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_it_beg, _it_end, total, total >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t it = _it_beg; it < _it_end; ++it) {
        size_t q = (size_t)it / nb;
        size_t j0 = ((size_t)it % nb) * 4;
        const uint64_t* x_q = x + q * n_elems;
        uint64_t* out_q = out + q * n_elems;
        uint64_t xv[4], s_lo[4], s_hi[4], t[4], acc[4];
        size_t idx[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n_elems);
            idx[u] = j;
            xv[u] = x_q[j];
            s_lo[u] = s0_lo_in[j] & ~3ULL;
            s_hi[u] = s0_hi_in[j];
            t[u] = t_init;
            acc[u] = 0ULL;
        }
        for (int lvl = 0; lvl < d; ++lvl) {
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            uint64_t bi[4];
            __m128i v[4], c[4];
            for (int u = 0; u < 4; ++u) {
                bi[u] = (xv[u] >> shift) & 1ULL;
                v[u] = _mm_set_epi64x((long long)s_hi[u], (long long)s_lo[u]);
            }
            const __m128i* k[4] = {bi[0] ? rkR_p : rkL_p, bi[1] ? rkR_p : rkL_p, bi[2] ? rkR_p : rkL_p, bi[3] ? rkR_p : rkL_p};
            for (int u = 0; u < 4; ++u) c[u] = _mm_xor_si128(v[u], k[u][0]);
            for (int r = 1; r < 10; ++r) {
                for (int u = 0; u < 4; ++u) c[u] = _mm_aesenc_si128(c[u], k[u][r]);
            }
            for (int u = 0; u < 4; ++u) {
                c[u] = _mm_xor_si128(_mm_aesenclast_si128(c[u], k[u][10]), v[u]);
                uint64_t cw_lo = cw_lvl[idx[u]], cw_hi = cw_lvl[n_elems + idx[u]];
                uint64_t y_lo = lo64(c[u]);
                uint64_t m = 0ULL - t[u];
                s_lo[u] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                s_hi[u] = hi64(c[u]) ^ (cw_hi & m);
                uint64_t tn = (y_lo & 1ULL) ^ (t[u] & ((cw_lo >> bi[u]) & 1ULL));
                acc[u] ^= (1ULL - bi[u]) & (t[u] ^ tn);
                t[u] = tn;
            }
        }
        // Leaf level d: expand s^(d) with rkV into 128-bit PRG, unmask with cw_leaf, and select bit x_lo.
        __m128i v_leaf[4], yV[4];
        for (int u = 0; u < 4; ++u) v_leaf[u] = _mm_set_epi64x((long long)s_hi[u], (long long)s_lo[u]);
        aes128_mmo4_same_key(v_leaf[0], v_leaf[1], v_leaf[2], v_leaf[3], rkV_p, &yV[0], &yV[1], &yV[2], &yV[3]);
        const uint64_t* cw_leaf = cw_all + (size_t)d * 2 * n_elems;
        for (int u = 0; u < 4; ++u) {
            uint64_t x_lo = xv[u] & 127ULL;
            uint64_t m = 0ULL - t[u];
            uint64_t u_lo = lo64(yV[u]) ^ (cw_leaf[idx[u]] & m);
            uint64_t u_hi = hi64(yV[u]) ^ (cw_leaf[n_elems + idx[u]] & m);
            uint64_t u_word = (x_lo >= 64ULL) ? u_hi : u_lo;
            uint64_t leaf_bit = (u_word >> (x_lo & 63ULL)) & 1ULL;
            if (j0 + u < n_elems) out_q[j0 + u] = (acc[u] ^ leaf_bit) & 1ULL;
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// Arithmetic-output DCF key generation (Boyle et al. 2021, beta = 1), 4 elements per iteration.
int prix_aes128_dcf_gen_arith(const uint64_t* alpha, const uint64_t* k0_in, const uint64_t* k1_in, uint64_t* cw_out,
                              int64_t* v_cw_out, int64_t* g_cw_out, size_t n, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out || !v_cw_out || !g_cw_out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t a[4], s_lo[8], s_hi[8], t[8], V[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            a[u] = alpha[j];
            s_lo[2 * u] = k0_in[j] & ~3ULL;
            s_hi[2 * u] = k0_in[n + j];
            s_lo[2 * u + 1] = k1_in[j] & ~3ULL;
            s_hi[2 * u + 1] = k1_in[n + j];
            t[2 * u] = 0ULL;
            t[2 * u + 1] = 1ULL;
            V[u] = 0ULL;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            __m128i x[8], yL[8], yR[8], yV[8];
            for (int v = 0; v < 8; ++v) x[v] = _mm_set_epi64x((long long)s_hi[v], (long long)s_lo[v]);
            aes128_mmo8_same_key(x, rkL_p, yL);
            aes128_mmo8_same_key(x, rkR_p, yR);
            aes128_mmo8_same_key(x, rkV_p, yV);
            uint64_t* cw_lvl = cw_out + (size_t)lvl * 2 * n;
            for (int u = 0; u < 4; ++u) {
                const int p = 2 * u, q = 2 * u + 1;
                uint64_t ai = (a[u] >> shift) & 1ULL;
                uint64_t r0L_lo = lo64(yL[p]), r0L_hi = hi64(yL[p]), r0R_lo = lo64(yR[p]), r0R_hi = hi64(yR[p]);
                uint64_t r1L_lo = lo64(yL[q]), r1L_hi = hi64(yL[q]), r1R_lo = lo64(yR[q]), r1R_hi = hi64(yR[q]);
                uint64_t t0L = r0L_lo & 1ULL, t0R = r0R_lo & 1ULL, t1L = r1L_lo & 1ULL, t1R = r1R_lo & 1ULL;
                uint64_t s_cw_lo = sel64(ai, r0L_lo ^ r1L_lo, r0R_lo ^ r1R_lo) & ~3ULL;
                uint64_t s_cw_hi = sel64(ai, r0L_hi ^ r1L_hi, r0R_hi ^ r1R_hi);
                uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ULL;
                uint64_t t_cw_R = t0R ^ t1R ^ ai;

                uint64_t dL = lo64(yV[p]) - lo64(yV[q]);
                uint64_t dR = hi64(yV[p]) - hi64(yV[q]);
                uint64_t d_lose = sel64(ai, dL, dR);
                uint64_t d_keep = sel64(ai, dR, dL);
                uint64_t raw_vcw = ai - V[u] - d_lose;
                uint64_t v_cw_u = sel64(t[q], 0ULL - raw_vcw, raw_vcw);
                V[u] = V[u] + d_keep + sel64(t[q], 0ULL - v_cw_u, v_cw_u);
                if (j0 + u < n) {
                    cw_lvl[j0 + u] = s_cw_lo | t_cw_L | (t_cw_R << 1);
                    cw_lvl[n + j0 + u] = s_cw_hi;
                    v_cw_out[(size_t)lvl * n + j0 + u] = (int64_t)v_cw_u;
                }
                uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
                uint64_t m0 = 0ULL - t[p], m1 = 0ULL - t[q];
                s_lo[p] = (sel64(ai, r0R_lo, r0L_lo) & ~3ULL) ^ (s_cw_lo & m0);
                s_hi[p] = sel64(ai, r0R_hi, r0L_hi) ^ (s_cw_hi & m0);
                s_lo[q] = (sel64(ai, r1R_lo, r1L_lo) & ~3ULL) ^ (s_cw_lo & m1);
                s_hi[q] = sel64(ai, r1R_hi, r1L_hi) ^ (s_cw_hi & m1);
                t[p] = sel64(ai, t0R, t0L) ^ (t[p] & t_cw_keep);
                t[q] = sel64(ai, t1R, t1L) ^ (t[q] & t_cw_keep);
            }
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n) {
                uint64_t neg_V = 0ULL - V[u];
                g_cw_out[j0 + u] = (int64_t)sel64(t[2 * u + 1], 0ULL - neg_V, neg_V);
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_aes128_dcf_eval_arith(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all,
                               const int64_t* v_cw_all, const int64_t* g_cw, int64_t* out, size_t n_elems,
                               int party_id, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !v_cw_all || !g_cw || !out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const ptrdiff_t nb = (ptrdiff_t)((n_elems + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t xv[4], s_lo[4], s_hi[4], t[4], acc[4];
        size_t idx[4];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n_elems);
            idx[u] = j;
            xv[u] = x[j];
            s_lo[u] = s0_lo_in[j] & ~3ULL;
            s_hi[u] = s0_hi_in[j];
            t[u] = t_init;
            acc[u] = 0ULL;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems;
            uint64_t bi[4];
            __m128i xin[8], y[8];
            const __m128i* ks[8];
            for (int u = 0; u < 4; ++u) {
                bi[u] = (xv[u] >> shift) & 1ULL;
                __m128i v = _mm_set_epi64x((long long)s_hi[u], (long long)s_lo[u]);
                xin[2 * u] = v;      // seed PRG (left / right key by the input bit)
                xin[2 * u + 1] = v;  // payload PRG
                ks[2 * u] = bi[u] ? rkR_p : rkL_p;
                ks[2 * u + 1] = rkV_p;
            }
            aes128_mmo8_keys(xin, ks, y);
            for (int u = 0; u < 4; ++u) {
                __m128i y_s = y[2 * u], y_v = y[2 * u + 1];
                uint64_t y_lo = lo64(y_s);
                uint64_t v_raw = bi[u] ? hi64(y_v) : lo64(y_v);
                uint64_t cw_lo = cw_lvl[idx[u]], cw_hi = cw_lvl[n_elems + idx[u]];
                uint64_t v_cw_u = (uint64_t)vcw_lvl[idx[u]];
                uint64_t m = 0ULL - t[u];
                uint64_t step_val = v_raw + (v_cw_u & m);
                acc[u] += (party_id == 1) ? (0ULL - step_val) : step_val;
                s_lo[u] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                s_hi[u] = hi64(y_s) ^ (cw_hi & m);
                t[u] = (y_lo & 1ULL) ^ (t[u] & ((cw_lo >> bi[u]) & 1ULL));
            }
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n_elems) {
                uint64_t g_term = ((uint64_t)g_cw[idx[u]]) & (0ULL - t[u]);
                acc[u] += (party_id == 1) ? (0ULL - g_term) : g_term;
                out[j0 + u] = (int64_t)acc[u];
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// Expand top `J` DPF tree levels in-place from 1 root into `2^J` leaves `(tree_s, tree_t)`.
static inline void dpf_expand_full_tree(uint64_t s0_lo, uint64_t s0_hi, uint8_t t_init,
                                        const uint64_t* cw_lo_local, const uint64_t* cw_hi_local, int J,
                                        const __m128i rkL[11], const __m128i rkR[11], __m128i* tree_s,
                                        uint8_t* tree_t) {
    tree_s[0] = _mm_set_epi64x((long long)s0_hi, (long long)(s0_lo & ~3ULL));
    tree_t[0] = t_init;
    const __m128i mask_vec = _mm_set_epi64x(-1LL, (long long)(~3ULL));

    for (int lvl = 0; lvl < J; ++lvl) {
        size_t width = (size_t)1ULL << lvl;
        uint64_t cw_lo = cw_lo_local[lvl];
        uint64_t cw_hi = cw_hi_local[lvl];
        __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
        uint8_t t_cw_L = (uint8_t)(cw_lo & 1ULL);
        uint8_t t_cw_R = (uint8_t)((cw_lo >> 1) & 1ULL);

        if (lvl >= 5) {
            for (ptrdiff_t b = (ptrdiff_t)(width >> 5) - 1; b >= 0; --b) {
                size_t m0 = (size_t)b * 32;
                __m128i x[32], yL[32], yR[32];
                uint8_t t_in[32];
                for (int u = 0; u < 32; ++u) {
                    x[u] = tree_s[m0 + (size_t)u];
                    t_in[u] = tree_t[m0 + (size_t)u];
                }
                aes128_mmo_batch(x, 32, rkL, yL);
                aes128_mmo_batch(x, 32, rkR, yR);
                for (int u = 0; u < 32; ++u) {
                    uint8_t tL = (uint8_t)(lo64(yL[u]) & 1ULL);
                    uint8_t tR = (uint8_t)(lo64(yR[u]) & 1ULL);
                    __m128i sL = _mm_and_si128(yL[u], mask_vec);
                    __m128i sR = _mm_and_si128(yR[u], mask_vec);
                    __m128i m_vec = _mm_set1_epi64x(-(long long)t_in[u]);
                    __m128i cw_m = _mm_and_si128(cw_vec, m_vec);
                    sL = _mm_xor_si128(sL, cw_m);
                    sR = _mm_xor_si128(sR, cw_m);
                    tL ^= (uint8_t)(t_cw_L & (0U - (unsigned)t_in[u]));
                    tR ^= (uint8_t)(t_cw_R & (0U - (unsigned)t_in[u]));
                    size_t dst = 2 * (m0 + (size_t)u);
                    tree_s[dst] = sL;
                    tree_s[dst + 1] = sR;
                    tree_t[dst] = tL;
                    tree_t[dst + 1] = tR;
                }
            }
        } else if (lvl >= 3) {
            for (ptrdiff_t b = (ptrdiff_t)(width >> 3) - 1; b >= 0; --b) {
                size_t m0 = (size_t)b * 8;
                __m128i x[8], yL[8], yR[8];
                uint8_t t_in[8];
                for (int u = 0; u < 8; ++u) {
                    x[u] = tree_s[m0 + (size_t)u];
                    t_in[u] = tree_t[m0 + (size_t)u];
                }
                aes128_mmo8_same_key(x, rkL, yL);
                aes128_mmo8_same_key(x, rkR, yR);
                for (int u = 0; u < 8; ++u) {
                    uint8_t tL = (uint8_t)(lo64(yL[u]) & 1ULL);
                    uint8_t tR = (uint8_t)(lo64(yR[u]) & 1ULL);
                    __m128i sL = _mm_and_si128(yL[u], mask_vec);
                    __m128i sR = _mm_and_si128(yR[u], mask_vec);
                    __m128i m_vec = _mm_set1_epi64x(-(long long)t_in[u]);
                    __m128i cw_m = _mm_and_si128(cw_vec, m_vec);
                    sL = _mm_xor_si128(sL, cw_m);
                    sR = _mm_xor_si128(sR, cw_m);
                    tL ^= (uint8_t)(t_cw_L & (0U - (unsigned)t_in[u]));
                    tR ^= (uint8_t)(t_cw_R & (0U - (unsigned)t_in[u]));
                    size_t dst = 2 * (m0 + (size_t)u);
                    tree_s[dst] = sL;
                    tree_s[dst + 1] = sR;
                    tree_t[dst] = tL;
                    tree_t[dst + 1] = tR;
                }
            }
        } else {
            for (ptrdiff_t m = (ptrdiff_t)width - 1; m >= 0; --m) {
                __m128i s_in = tree_s[m];
                uint8_t t_in = tree_t[m];
                __m128i yL, yR;
                aes128_mmo2(s_in, rkL, rkR, &yL, &yR);
                uint8_t tL = (uint8_t)(lo64(yL) & 1ULL);
                uint8_t tR = (uint8_t)(lo64(yR) & 1ULL);
                yL = _mm_and_si128(yL, mask_vec);
                yR = _mm_and_si128(yR, mask_vec);
                __m128i m_vec = _mm_set1_epi64x(-(long long)t_in);
                __m128i cw_m = _mm_and_si128(cw_vec, m_vec);
                yL = _mm_xor_si128(yL, cw_m);
                yR = _mm_xor_si128(yR, cw_m);
                tL ^= (uint8_t)(t_cw_L & (0U - (unsigned)t_in));
                tR ^= (uint8_t)(t_cw_R & (0U - (unsigned)t_in));
                tree_s[2 * m] = yL;
                tree_s[2 * m + 1] = yR;
                tree_t[2 * m] = tL;
                tree_t[2 * m + 1] = tR;
            }
        }
    }
}

int prix_aes128_grotto_parities(const uint64_t* x_J, const uint64_t* z_lo, const uint64_t* s_init,
                                const uint64_t* cw_all, void* out_buf, size_t n_elems, int party_id, int J,
                                int j_depth, int out_is_u8) {
    if (J < 0 || J > 30 || j_depth < 0 || J + j_depth > 64 || J + j_depth < 1) return -1;
    if (n_elems == 0) return 0;
    if (!x_J || !z_lo || !s_init || !cw_all || !out_buf) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const size_t two_J = (size_t)1ULL << J;
    const size_t mask_J = two_J - 1;
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const int total_levels = J + j_depth;
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n_elems, n_elems >= 4 * PRIX_OMP_MIN_BATCHES) {
        // Per-thread scratch: the 2^J tree level (seeds, control bits) and the parities.
        __m128i* tree_s = (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* tree_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint8_t* beta = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint64_t cw_lo_local[64];
        uint64_t cw_hi_local[64];
        int ok = tree_s && tree_t && beta;
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            if (!ok) continue;
            size_t j = (size_t)jj;
            for (int lvl = 0; lvl < total_levels; ++lvl) {
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                cw_lo_local[lvl] = cw_lvl[j];
                cw_hi_local[lvl] = cw_lvl[n_elems + j];
            }

            dpf_expand_full_tree(s0_lo_in[j], s0_hi_in[j], (uint8_t)t_init, cw_lo_local, cw_hi_local, J, rkL_p,
                                 rkR_p, tree_s, tree_t);

            if (j_depth > 0) {
                for (size_t m = 0; m < two_J; ++m) {
                    beta[m] = (uint8_t)(tree_t[m] << 1);  // bit 1 holds t_top, bit 0 holds beta
                }
                uint64_t z_val = z_lo[j];
                __m128i clear_low2 = _mm_set_epi64x(-1LL, (long long)(~3ULL));

                for (int k = 0; k < j_depth; ++k) {
                    int shift = j_depth - 1 - k;
                    uint64_t z_k = (z_val >> shift) & 1ULL;
                    const __m128i* rk = z_k ? rkR_p : rkL_p;
                    uint64_t cw_lo = cw_lo_local[J + k];
                    uint64_t cw_hi = cw_hi_local[J + k];
                    __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
                    uint8_t t_cw = (uint8_t)((cw_lo >> z_k) & 1ULL);
                    uint8_t one_minus_zk = (uint8_t)(1ULL - z_k);

                    size_t m = 0;
                    for (; m + 8 <= two_J; m += 8) {
                        __m128i ys[8];
                        aes128_mmo8_same_key(&tree_s[m], rk, ys);
                        for (int u = 0; u < 8; ++u) {
                            uint8_t t_cur = tree_t[m + u];
                            uint8_t t_nr = (uint8_t)(lo64(ys[u]) & 1ULL);
                            __m128i s_next = _mm_and_si128(ys[u], clear_low2);
                            s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                            uint8_t t_next = t_nr ^ (t_cur & t_cw);
                            beta[m + u] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                            tree_s[m + u] = s_next;
                            tree_t[m + u] = t_next;
                        }
                    }
                    for (; m + 4 <= two_J; m += 4) {
                        __m128i ys[4];
                        aes128_mmo4_same_key(tree_s[m], tree_s[m + 1], tree_s[m + 2], tree_s[m + 3], rk, &ys[0],
                                             &ys[1], &ys[2], &ys[3]);
                        for (int u = 0; u < 4; ++u) {
                            uint8_t t_cur = tree_t[m + u];
                            uint8_t t_nr = (uint8_t)(lo64(ys[u]) & 1ULL);
                            __m128i s_next = _mm_and_si128(ys[u], clear_low2);
                            s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                            uint8_t t_next = t_nr ^ (t_cur & t_cw);
                            beta[m + u] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                            tree_s[m + u] = s_next;
                            tree_t[m + u] = t_next;
                        }
                    }
                    for (; m < two_J; ++m) {
                        uint8_t t_cur = tree_t[m];
                        __m128i y = aes128_mmo(tree_s[m], rk);
                        uint8_t t_nr = (uint8_t)(lo64(y) & 1ULL);
                        __m128i s_next = _mm_and_si128(y, clear_low2);
                        s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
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
                for (size_t i = 0; i < two_J; ++i) out_u8[i * n_elems + j] = tree_t[(i + xj) & mask_J];
            } else {
                uint64_t* out_u64 = (uint64_t*)out_buf;
                for (size_t i = 0; i < two_J; ++i) out_u64[i * n_elems + j] = (uint64_t)tree_t[(i + xj) & mask_J];
            }
        }
        free(tree_s);
        free(tree_t);
        free(beta);
    } PRIX_PARALLEL_RANGE_END;
    return failed ? -3 : 0;
}

static inline void dpf_descend_step(uint64_t* s_lo, uint64_t* s_hi, uint8_t* t, uint64_t cw_lo, uint64_t cw_hi,
                                    uint64_t go_r, const __m128i rkL[11], const __m128i rkR[11]) {
    __m128i x = _mm_set_epi64x((long long)(*s_hi), (long long)(*s_lo));
    __m128i y = aes128_mmo(x, go_r ? rkR : rkL);
    uint64_t y_lo = lo64(y);
    uint64_t m = 0ULL - (uint64_t)(*t);
    *s_lo = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
    *s_hi = hi64(y) ^ (cw_hi & m);
    *t = (uint8_t)((y_lo & 1ULL) ^ ((uint64_t)(*t) & ((cw_lo >> go_r) & 1ULL)));
}

// Expand only the subtrees of a `J`-level DPF overlapping leaf range `[lo, hi)`
// (0 <= lo < hi <= 2^J) into `out_s[0 .. hi - lo - 1]`, `out_t[0 .. hi - lo - 1]`.
// Scratch buffers `cur_s/cur_t` and `next_s/next_t` must hold at least `2^J` items.
static inline void dpf_expand_range(uint64_t s0_lo, uint64_t s0_hi, uint8_t t_init,
                                    const uint64_t* cw_lo_local, const uint64_t* cw_hi_local, int J,
                                    size_t lo, size_t hi, const __m128i rkL[11], const __m128i rkR[11],
                                    __m128i* cur_s, uint8_t* cur_t, __m128i* next_s, uint8_t* next_t,
                                    __m128i* out_s, uint8_t* out_t) {
    cur_s[0] = _mm_set_epi64x((long long)s0_hi, (long long)(s0_lo & ~3ULL));
    cur_t[0] = t_init;
    const __m128i mask_vec = _mm_set_epi64x(-1LL, (long long)(~3ULL));
    size_t count = 1;

    for (int lvl = 0; lvl < J; ++lvl) {
        int sh_cur = J - lvl;
        int sh_nxt = J - lvl - 1;
        size_t a = lo >> sh_cur;
        size_t a_nxt = lo >> sh_nxt;
        size_t b_nxt = (hi - 1) >> sh_nxt;
        size_t drop_l = a_nxt - (a << 1);
        size_t new_count = b_nxt - a_nxt + 1;

        uint64_t cw_lo = cw_lo_local[lvl];
        uint64_t cw_hi = cw_hi_local[lvl];
        __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
        uint8_t t_cw_L = (uint8_t)(cw_lo & 1ULL);
        uint8_t t_cw_R = (uint8_t)((cw_lo >> 1) & 1ULL);

        if (count == 1 && new_count == 1) {
            uint64_t go_r = a_nxt & 1ULL;
            __m128i y = aes128_mmo(cur_s[0], go_r ? rkR : rkL);
            uint8_t t_cur = cur_t[0];
            __m128i cw_m = _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur));
            cur_s[0] = _mm_xor_si128(_mm_and_si128(y, mask_vec), cw_m);
            cur_t[0] = (uint8_t)((lo64(y) & 1ULL) ^ (t_cur & (go_r ? t_cw_R : t_cw_L)));
            continue;
        }

        size_t m = 0;
        for (; m + 8 <= count; m += 8) {
            __m128i yL[8], yR[8];
            aes128_mmo8_same_key(&cur_s[m], rkL, yL);
            aes128_mmo8_same_key(&cur_s[m], rkR, yR);
            for (int u = 0; u < 8; ++u) {
                uint8_t t_in = cur_t[m + (size_t)u];
                __m128i cw_m = _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_in));
                size_t dst = 2 * (m + (size_t)u);
                next_s[dst] = _mm_xor_si128(_mm_and_si128(yL[u], mask_vec), cw_m);
                next_s[dst + 1] = _mm_xor_si128(_mm_and_si128(yR[u], mask_vec), cw_m);
                next_t[dst] = (uint8_t)((lo64(yL[u]) & 1ULL) ^ (t_in & t_cw_L));
                next_t[dst + 1] = (uint8_t)((lo64(yR[u]) & 1ULL) ^ (t_in & t_cw_R));
            }
        }
        for (; m < count; ++m) {
            __m128i yL, yR;
            aes128_mmo2(cur_s[m], rkL, rkR, &yL, &yR);
            uint8_t t_in = cur_t[m];
            __m128i cw_m = _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_in));
            size_t dst = 2 * m;
            next_s[dst] = _mm_xor_si128(_mm_and_si128(yL, mask_vec), cw_m);
            next_s[dst + 1] = _mm_xor_si128(_mm_and_si128(yR, mask_vec), cw_m);
            next_t[dst] = (uint8_t)((lo64(yL) & 1ULL) ^ (t_in & t_cw_L));
            next_t[dst + 1] = (uint8_t)((lo64(yR) & 1ULL) ^ (t_in & t_cw_R));
        }
        for (size_t i = 0; i < new_count; ++i) {
            cur_s[i] = next_s[drop_l + i];
            cur_t[i] = next_t[drop_l + i];
        }
        count = new_count;
    }

    for (size_t i = 0; i < count; ++i) {
        out_s[i] = cur_s[i];
        out_t[i] = cur_t[i];
    }
}

int prix_aes128_grotto_window_parities(const uint64_t* e_val, const uint64_t* s_init, const uint64_t* cw_all,
                                        void* out_buf, size_t n_elems, int party_id, int nbits, int J,
                                        int j_depth, int out_is_u8) {
    if (J < 0 || J > 24 || j_depth < 0 || nbits < 1 || nbits > 64 || J + j_depth > nbits) return -1;
    if (n_elems == 0) return 0;
    if (!e_val || !s_init || !cw_all || !out_buf) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const size_t two_J = (size_t)1ULL << J;
    const size_t mask_J = two_J - 1;
    const size_t win_len = two_J + 1;
    const uint8_t t_init = (uint8_t)(party_id & 1);
    const int up = nbits - J - j_depth;
    const uint64_t mask_nb = (nbits < 64) ? ((1ULL << nbits) - 1ULL) : ~0ULL;
    const uint64_t mask_lo = (j_depth > 0) ? ((j_depth < 64) ? ((1ULL << j_depth) - 1ULL) : ~0ULL) : 0ULL;
    const uint64_t mask_up = (up > 0) ? ((up < 64) ? ((1ULL << up) - 1ULL) : ~0ULL) : 0ULL;
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n_elems, n_elems * two_J >= 4096 && n_elems >= 4) {
        __m128i* cur_s = (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* cur_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        __m128i* next_s = (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* next_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        __m128i* win_s = (__m128i*)malloc(win_len * sizeof(__m128i));
        uint8_t* P = (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint8_t* win_t = (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint8_t* beta = (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint64_t cw_lo_local[64];
        uint64_t cw_hi_local[64];
        int ok = cur_s && cur_t && next_s && next_t && win_s && P && win_t && beta;
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        const __m128i clear_low2 = _mm_set_epi64x(-1LL, (long long)(~3ULL));
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            if (!ok) continue;
            size_t j = (size_t)jj;
            for (int lvl = 0; lvl < nbits; ++lvl) {
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                cw_lo_local[lvl] = cw_lvl[j];
                cw_hi_local[lvl] = cw_lvl[n_elems + j];
            }

            uint64_t e = e_val[j] & mask_nb;
            uint64_t e_lo = (j_depth > 0) ? (e & mask_lo) : 0ULL;
            uint64_t e_hi = (j_depth > 0) ? ((j_depth < 64) ? (e >> j_depth) : 0ULL) : e;
            size_t off = (size_t)(e_hi & mask_J);

            uint64_t s0_lo = s0_lo_in[j] & ~3ULL, s0_hi = s0_hi_in[j];
            uint64_t s1_lo = s0_lo, s1_hi = s0_hi;
            uint8_t t0 = t_init, t1 = t_init;
            if (up > 0) {
                uint64_t blk0 = (e_hi >> J) & mask_up;
                uint64_t blk1 = (blk0 + 1ULL) & mask_up;
                for (int k = 0; k < up; ++k) {
                    int sh = up - 1 - k;
                    dpf_descend_step(&s0_lo, &s0_hi, &t0, cw_lo_local[k], cw_hi_local[k], (blk0 >> sh) & 1ULL,
                                     rkL_p, rkR_p);
                    dpf_descend_step(&s1_lo, &s1_hi, &t1, cw_lo_local[k], cw_hi_local[k], (blk1 >> sh) & 1ULL,
                                     rkL_p, rkR_p);
                }
            }

            dpf_expand_range(s0_lo, s0_hi, t0, cw_lo_local + up, cw_hi_local + up, J, off, two_J, rkL_p, rkR_p,
                             cur_s, cur_t, next_s, next_t, win_s, win_t);
            dpf_expand_range(s1_lo, s1_hi, t1, cw_lo_local + up, cw_hi_local + up, J, 0, off + 1, rkL_p, rkR_p,
                             cur_s, cur_t, next_s, next_t, win_s + (two_J - off), win_t + (two_J - off));

            for (size_t m = 0; m < win_len; ++m) {
                P[m] = win_t[m];
                beta[m] = 0;
            }

            for (int k = 0; k < j_depth; ++k) {
                int sh = j_depth - 1 - k;
                uint64_t go_r = (e_lo >> sh) & 1ULL;
                uint64_t cw_lo = cw_lo_local[up + J + k];
                uint64_t cw_hi = cw_hi_local[up + J + k];
                __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
                const __m128i* rk_keep = go_r ? rkR_p : rkL_p;
                uint8_t t_cw_keep = (uint8_t)((cw_lo >> go_r) & 1ULL);
                uint8_t one_minus_gor = (uint8_t)(1ULL - go_r);

                size_t m = 0;
                for (; m + 8 <= win_len; m += 8) {
                    __m128i yk[8];
                    aes128_mmo8_same_key(&win_s[m], rk_keep, yk);
                    for (int u = 0; u < 8; ++u) {
                        uint8_t t_cur = win_t[m + u];
                        __m128i s_next = _mm_and_si128(yk[u], clear_low2);
                        s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                        uint8_t t_next = (uint8_t)((lo64(yk[u]) & 1ULL) ^ (t_cur & t_cw_keep));
                        // DPF invariant: t_L ^ t_R = t_cur in XOR shares, so going left gives the
                        // right-sibling control bit share `t_cur ^ t_next` with one AES call.
                        beta[m + u] ^= (uint8_t)(one_minus_gor & (t_cur ^ t_next));
                        win_s[m + u] = s_next;
                        win_t[m + u] = t_next;
                    }
                }
                for (; m + 4 <= win_len; m += 4) {
                    __m128i yk[4];
                    aes128_mmo4_same_key(win_s[m], win_s[m + 1], win_s[m + 2], win_s[m + 3], rk_keep, &yk[0],
                                         &yk[1], &yk[2], &yk[3]);
                    for (int u = 0; u < 4; ++u) {
                        uint8_t t_cur = win_t[m + u];
                        __m128i s_next = _mm_and_si128(yk[u], clear_low2);
                        s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                        uint8_t t_next = (uint8_t)((lo64(yk[u]) & 1ULL) ^ (t_cur & t_cw_keep));
                        beta[m + u] ^= (uint8_t)(one_minus_gor & (t_cur ^ t_next));
                        win_s[m + u] = s_next;
                        win_t[m + u] = t_next;
                    }
                }
                for (; m < win_len; ++m) {
                    uint8_t t_cur = win_t[m];
                    __m128i yk = aes128_mmo(win_s[m], rk_keep);
                    __m128i s_next = _mm_and_si128(yk, clear_low2);
                    s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                    uint8_t t_next = (uint8_t)((lo64(yk) & 1ULL) ^ (t_cur & t_cw_keep));
                    beta[m] ^= (uint8_t)(one_minus_gor & (t_cur ^ t_next));
                    win_s[m] = s_next;
                    win_t[m] = t_next;
                }
            }

            if (out_is_u8) {
                uint8_t* out_u8 = (uint8_t*)out_buf;
                for (size_t i = 0; i < two_J; ++i) {
                    uint8_t B_i = (uint8_t)(beta[i] ^ win_t[i]);
                    uint8_t B_n = (uint8_t)(beta[i + 1] ^ win_t[i + 1]);
                    out_u8[i * n_elems + j] = (uint8_t)((B_i ^ P[i + 1] ^ B_n) & 1U);
                }
            } else {
                uint64_t* out_u64 = (uint64_t*)out_buf;
                for (size_t i = 0; i < two_J; ++i) {
                    uint8_t B_i = (uint8_t)(beta[i] ^ win_t[i]);
                    uint8_t B_n = (uint8_t)(beta[i + 1] ^ win_t[i + 1]);
                    out_u64[i * n_elems + j] = (uint64_t)((B_i ^ P[i + 1] ^ B_n) & 1U);
                }
            }
        }
        free(cur_s);
        free(cur_t);
        free(next_s);
        free(next_t);
        free(win_s);
        free(P);
        free(win_t);
        free(beta);
    } PRIX_PARALLEL_RANGE_END;
    return failed ? -3 : 0;
}

// ------------------------------------------------------------------------------------------
// Vector-payload DCF (Boyle et al. 2021, beta in Z_{2^64}^p, 1 <= p <= 3) & Spline Evaluation
// ------------------------------------------------------------------------------------------

int prix_aes128_vdcf_gen(const uint64_t* alpha, const int64_t* beta, const uint64_t* k0_in, const uint64_t* k1_in,
                         uint64_t* cw_out, int64_t* v_cw_out, int64_t* g_cw_out, size_t n, int nbits, int p) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3) return -1;
    if (n == 0) return 0;
    if (!alpha || !beta || !k0_in || !k1_in || !g_cw_out) return -2;
    if (nbits > 1 && (!cw_out || !v_cw_out)) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= (PRIX_OMP_MIN_BATCHES / 2)) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t a[4], s_lo[8], s_hi[8], t[8], V[4][3];
        uint64_t b_u[4][3];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            a[u] = alpha[j];
            s_lo[2 * u] = k0_in[j] & ~3ULL;
            s_hi[2 * u] = k0_in[n + j];
            s_lo[2 * u + 1] = k1_in[j] & ~3ULL;
            s_hi[2 * u + 1] = k1_in[n + j];
            t[2 * u] = 0ULL;
            t[2 * u + 1] = 1ULL;
            for (int c = 0; c < 3; ++c) {
                V[u][c] = 0ULL;
                b_u[u][c] = (c < p) ? (uint64_t)beta[j * (size_t)p + c] : 0ULL;
            }
        }
        for (int lvl = 0; lvl < nbits - 1; ++lvl) {
            int shift = nbits - 1 - lvl;
            __m128i x_tree[8], yL[8], yR[8], x_v1[8], yVL[8], x_v2[8], yVR[8], x_v3[8], yV3[8];
            for (int v = 0; v < 8; ++v) {
                x_tree[v] = _mm_set_epi64x((long long)s_hi[v], (long long)s_lo[v]);
                x_v1[v]   = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 1ULL));
                x_v2[v]   = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 2ULL));
                if (p == 3) {
                    x_v3[v] = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 3ULL));
                }
            }
            aes128_mmo8_same_key(x_tree, rkL_p, yL);
            aes128_mmo8_same_key(x_tree, rkR_p, yR);
            aes128_mmo8_same_key(x_v1, rkV_p, yVL);
            aes128_mmo8_same_key(x_v2, rkV_p, yVR);
            if (p == 3) {
                aes128_mmo8_same_key(x_v3, rkV_p, yV3);
            }
            uint64_t* cw_lvl = cw_out + (size_t)lvl * 2 * n;
            for (int u = 0; u < 4; ++u) {
                const int p0 = 2 * u, p1 = 2 * u + 1;
                uint64_t ai = (a[u] >> shift) & 1ULL;
                uint64_t r0L_lo = lo64(yL[p0]), r0L_hi = hi64(yL[p0]), r0R_lo = lo64(yR[p0]), r0R_hi = hi64(yR[p0]);
                uint64_t r1L_lo = lo64(yL[p1]), r1L_hi = hi64(yL[p1]), r1R_lo = lo64(yR[p1]), r1R_hi = hi64(yR[p1]);
                uint64_t t0L = r0L_lo & 1ULL, t0R = r0R_lo & 1ULL, t1L = r1L_lo & 1ULL, t1R = r1R_lo & 1ULL;
                uint64_t s_cw_lo = sel64(ai, r0L_lo ^ r1L_lo, r0R_lo ^ r1R_lo) & ~3ULL;
                uint64_t s_cw_hi = sel64(ai, r0L_hi ^ r1L_hi, r0R_hi ^ r1R_hi);
                uint64_t t_cw_L = t0L ^ t1L ^ ai ^ 1ULL;
                uint64_t t_cw_R = t0R ^ t1R ^ ai;

                for (int c = 0; c < p; ++c) {
                    uint64_t w0L = (c == 0) ? lo64(yVL[p0]) : ((c == 1) ? hi64(yVL[p0]) : lo64(yV3[p0]));
                    uint64_t w1L = (c == 0) ? lo64(yVL[p1]) : ((c == 1) ? hi64(yVL[p1]) : lo64(yV3[p1]));
                    uint64_t w0R = (c == 0) ? lo64(yVR[p0]) : ((c == 1) ? hi64(yVR[p0]) : hi64(yV3[p0]));
                    uint64_t w1R = (c == 0) ? lo64(yVR[p1]) : ((c == 1) ? hi64(yVR[p1]) : hi64(yV3[p1]));
                    uint64_t dL = w0L - w1L;
                    uint64_t dR = w0R - w1R;
                    uint64_t d_lose = sel64(ai, dL, dR);
                    uint64_t d_keep = sel64(ai, dR, dL);
                    uint64_t target_lose = (0ULL - ai) & b_u[u][c];
                    uint64_t raw_vcw = target_lose - V[u][c] - d_lose;
                    uint64_t v_cw_c = sel64(t[p1], 0ULL - raw_vcw, raw_vcw);
                    V[u][c] = V[u][c] + d_keep + sel64(t[p1], 0ULL - v_cw_c, v_cw_c);
                    if (j0 + u < n) {
                        v_cw_out[((size_t)lvl * n + j0 + u) * (size_t)p + c] = (int64_t)v_cw_c;
                    }
                }
                if (j0 + u < n) {
                    cw_lvl[j0 + u] = s_cw_lo | t_cw_L | (t_cw_R << 1);
                    cw_lvl[n + j0 + u] = s_cw_hi;
                }
                uint64_t t_cw_keep = sel64(ai, t_cw_R, t_cw_L);
                uint64_t m0 = 0ULL - t[p0], m1 = 0ULL - t[p1];
                s_lo[p0] = (sel64(ai, r0R_lo, r0L_lo) & ~3ULL) ^ (s_cw_lo & m0);
                s_hi[p0] = sel64(ai, r0R_hi, r0L_hi) ^ (s_cw_hi & m0);
                s_lo[p1] = (sel64(ai, r1R_lo, r1L_lo) & ~3ULL) ^ (s_cw_lo & m1);
                s_hi[p1] = sel64(ai, r1R_hi, r1L_hi) ^ (s_cw_hi & m1);
                t[p0] = sel64(ai, t0R, t0L) ^ (t[p0] & t_cw_keep);
                t[p1] = sel64(ai, t1R, t1L) ^ (t[p1] & t_cw_keep);
            }
        }
        // Leaf level (shift = 0): only rkV value evaluations for b in {0, 1}
        __m128i x_v1[8], yVL[8], x_v2[8], yVR[8], x_v3[8], yV3[8];
        for (int v = 0; v < 8; ++v) {
            x_v1[v] = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 1ULL));
            x_v2[v] = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 2ULL));
            if (p == 3) {
                x_v3[v] = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | 3ULL));
            }
        }
        aes128_mmo8_same_key(x_v1, rkV_p, yVL);
        aes128_mmo8_same_key(x_v2, rkV_p, yVR);
        if (p == 3) {
            aes128_mmo8_same_key(x_v3, rkV_p, yV3);
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n) {
                const int p0 = 2 * u, p1 = 2 * u + 1;
                uint64_t a0 = a[u] & 1ULL;
                int64_t* g_u = g_cw_out + (j0 + u) * 2 * (size_t)p;
                for (int c = 0; c < p; ++c) {
                    uint64_t w0L = (c == 0) ? lo64(yVL[p0]) : ((c == 1) ? hi64(yVL[p0]) : lo64(yV3[p0]));
                    uint64_t w1L = (c == 0) ? lo64(yVL[p1]) : ((c == 1) ? hi64(yVL[p1]) : lo64(yV3[p1]));
                    uint64_t w0R = (c == 0) ? lo64(yVR[p0]) : ((c == 1) ? hi64(yVR[p0]) : hi64(yV3[p0]));
                    uint64_t w1R = (c == 0) ? lo64(yVR[p1]) : ((c == 1) ? hi64(yVR[p1]) : hi64(yV3[p1]));
                    uint64_t dL = w0L - w1L;
                    uint64_t dR = w0R - w1R;
                    uint64_t raw0 = ((0ULL - a0) & b_u[u][c]) - V[u][c] - dL;
                    uint64_t raw1 = 0ULL - V[u][c] - dR;
                    g_u[c]     = (int64_t)sel64(t[p1], 0ULL - raw0, raw0);
                    g_u[p + c] = (int64_t)sel64(t[p1], 0ULL - raw1, raw1);
                }
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// Frontier state of one element's vector-DCF walk. Queries are sorted ascending, so the queries
// under one tree node are contiguous and query `i` starts a new node from level `split[i]` on
// (the first bit, counted from the top, where it differs from query `i - 1`). `node[i]` is the
// index of the query's node at the current level and `rep[e]` one query of node `e`; nodes carry
// seed, control bit and value sum.
typedef struct {
    uint64_t uz[64];
    uint8_t orig_q[64], split[64], node[64], rep[64];
    uint8_t e_nd[64], e_bi[64];
    uint16_t e_si[64];
    uint64_t slo[2][64], shi[2][64], t[2][64], acc[2][64][3];
    uint64_t split_lvls;  // bit `l` set: some query starts a new node at level `l`
    int n_edges;
} vdcf_frontier_t;

// Sorts `m_q <= 64` queries ascending. Spline queries `x - start_i mod 2^k` arrive as a rotated
// descending sequence, so reverse and rotate to the minimum first; the insertion sort is then one
// pass for them and still sorts any other input.
static inline void vdcf_frontier_sort(vdcf_frontier_t* F, const uint64_t* zv, size_t m_q, int nbits) {
    size_t k_min = 0;
    for (size_t i = 1; i < m_q; ++i) {
        if (zv[m_q - 1 - i] < zv[m_q - 1 - k_min]) k_min = i;
    }
    for (size_t i = 0; i < m_q; ++i) {
        size_t src = k_min + i;
        if (src >= m_q) src -= m_q;
        F->uz[i] = zv[m_q - 1 - src];
        F->orig_q[i] = (uint8_t)(m_q - 1 - src);
    }
    for (size_t i = 1; i < m_q; ++i) {
        uint64_t key_z = F->uz[i];
        uint8_t key_q = F->orig_q[i];
        size_t k = i;
        while (k > 0 && F->uz[k - 1] > key_z) {
            F->uz[k] = F->uz[k - 1];
            F->orig_q[k] = F->orig_q[k - 1];
            --k;
        }
        F->uz[k] = key_z;
        F->orig_q[k] = key_q;
    }
    F->split[0] = 0;
    F->node[0] = 0;
    F->split_lvls = 1ULL;
    for (size_t i = 1; i < m_q; ++i) {
        const uint64_t d = F->uz[i - 1] ^ F->uz[i];
        // Equal queries never split (255 exceeds every level).
        if (d) {
            int sp = nbits - 64 + __builtin_clzll(d);
            if (sp < 0) sp = 0;
            F->split[i] = (uint8_t)sp;
            F->split_lvls |= 1ULL << sp;
        } else {
            F->split[i] = (uint8_t)255;
        }
        F->node[i] = 0;
    }
}

// Evaluates up to 8 elements' vector DCFs at `m_q <= 64` queries each (`zv[u]`), sharing every
// tree node that several queries of an element pass through. The elements advance one level at
// a time together, so each level's PRG calls (all elements, all live nodes) run as three
// single-key AES batches: left children, right children, values. The per-node bookkeeping
// selects by index arithmetic, not by branches on the (secret-independent but unpredictable)
// query bits.
static void vdcf_eval_frontier_tile(
    uint64_t zv[8][64], size_t m_q, size_t tile_len,
    const uint64_t* s0_lo, const uint64_t* s0_hi, uint64_t t_init,
    uint64_t cw_lo_tile[8][64], uint64_t cw_hi_tile[8][64], int64_t vcw_tile[8][64 * 3],
    const int64_t* gcw, int p, int party_id, int nbits,
    const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11],
    uint64_t out_acc[8][64][3]) {
    enum { CAP = 8 * 64 + 8 };
    vdcf_frontier_t fr[8];
    // AES blocks as (lo, hi) word pairs: children by branch bit, then values.
    _Alignas(16) uint64_t xC[2][2 * CAP], yC[2][2 * CAP], xV[4 * CAP], yV[4 * CAP];
    size_t v_base[8];
    const size_t vb = (p == 3) ? 2 : 1;
    const uint64_t neg = (party_id == 1) ? ~0ULL : 0ULL;

    for (size_t u = 0; u < tile_len; ++u) {
        vdcf_frontier_t* F = &fr[u];
        vdcf_frontier_sort(F, zv[u], m_q, nbits);
        F->slo[0][0] = s0_lo[u] & ~3ULL;
        F->shi[0][0] = s0_hi[u];
        F->t[0][0] = t_init;
        F->acc[0][0][0] = 0ULL; F->acc[0][0][1] = 0ULL; F->acc[0][0][2] = 0ULL;
    }

    for (int lvl = 0; lvl < nbits; ++lvl) {
        const int leaf = (lvl == nbits - 1);
        const int shift = nbits - 1 - lvl;
        const int cur = lvl & 1, nxt = cur ^ 1;
        size_t n_c[2] = {0, 0}, nV = 0;
        for (size_t u = 0; u < tile_len; ++u) {
            vdcf_frontier_t* F = &fr[u];
            // Edges (child nodes) of this level: a query that does not start one rewrites its
            // predecessor's edge with the same parent and bit.
            int ne;
            if ((F->split_lvls >> lvl) & 1ULL) {
                ne = -1;
                for (size_t i = 0; i < m_q; ++i) {
                    ne += (F->split[i] <= lvl);
                    F->e_nd[ne] = F->node[i];
                    F->e_bi[ne] = (uint8_t)((F->uz[i] >> shift) & 1ULL);
                    F->rep[ne] = (uint8_t)i;
                    F->node[i] = (uint8_t)ne;
                }
                ++ne;
                F->n_edges = ne;
            } else {
                // No node splits here: each node has one child, on its queries' common bit.
                ne = F->n_edges;
                for (int e = 0; e < ne; ++e) {
                    F->e_nd[e] = (uint8_t)e;
                    F->e_bi[e] = (uint8_t)((F->uz[F->rep[e]] >> shift) & 1ULL);
                }
            }
            v_base[u] = nV;
            size_t nL = n_c[0], nR = n_c[1];
            for (int e = 0; e < ne; ++e) {
                const int nd = F->e_nd[e];
                const uint64_t bi = F->e_bi[e];
                const uint64_t slo = F->slo[cur][nd], shi = F->shi[cur][nd];
                xC[0][2 * nL] = slo; xC[0][2 * nL + 1] = shi;
                xC[1][2 * nR] = slo; xC[1][2 * nR + 1] = shi;
                F->e_si[e] = (uint16_t)(bi ? nR : nL);
                nL += 1 - bi;
                nR += bi;
                xV[2 * nV] = slo | (1ULL + bi); xV[2 * nV + 1] = shi;
                xV[2 * nV + 2] = slo | 3ULL; xV[2 * nV + 3] = shi;
                nV += vb;
            }
            n_c[0] = nL;
            n_c[1] = nR;
        }
        if (!leaf) {
            aes128_mmo_batch((__m128i*)xC[0], n_c[0], rkL, (__m128i*)yC[0]);
            aes128_mmo_batch((__m128i*)xC[1], n_c[1], rkR, (__m128i*)yC[1]);
        }
        aes128_mmo_batch((__m128i*)xV, nV, rkV, (__m128i*)yV);

        for (size_t u = 0; u < tile_len; ++u) {
            vdcf_frontier_t* F = &fr[u];
            // Correction words: this level's value CW, or at the leaf the final CW of the branch.
            const int64_t* corr0 = leaf ? (gcw + u * 2 * (size_t)p) : (vcw_tile[u] + (size_t)lvl * (size_t)p);
            const size_t corr_step = leaf ? (size_t)p : 0;
            const uint64_t cw_lo = leaf ? 0ULL : cw_lo_tile[u][lvl];
            const uint64_t cw_hi = leaf ? 0ULL : cw_hi_tile[u][lvl];
            const uint64_t* yv = yV + 2 * v_base[u];
            const int ne = F->n_edges;
            for (int e = 0; e < ne; ++e, yv += 2 * vb) {
                const int nd = F->e_nd[e];
                const uint64_t bi = F->e_bi[e];
                const uint64_t t = F->t[cur][nd];
                const uint64_t m = 0ULL - t;
                const int64_t* corr = corr0 + bi * corr_step;
                // Value words: block 0 holds two, the third is half of block 1 chosen by the bit.
                const uint64_t w[3] = {yv[0], yv[1], yv[(2 + bi) * (vb - 1)]};
                for (int c = 0; c < p; ++c) {
                    const uint64_t step_val = w[c] + (((uint64_t)corr[c]) & m);
                    F->acc[nxt][e][c] = F->acc[cur][nd][c] + ((step_val ^ neg) - neg);
                }
                if (leaf) continue;
                const uint64_t* ys = yC[bi] + 2 * (size_t)F->e_si[e];
                const uint64_t y_lo = ys[0];
                F->slo[nxt][e] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                F->shi[nxt][e] = ys[1] ^ (cw_hi & m);
                F->t[nxt][e] = (y_lo & 1ULL) ^ (t & ((cw_lo >> bi) & 1ULL));
            }
            if (leaf) {
                for (size_t i = 0; i < m_q; ++i) {
                    const uint64_t* a = F->acc[nxt][F->node[i]];
                    uint64_t* o = out_acc[u][F->orig_q[i]];
                    for (int c = 0; c < p; ++c) o[c] = a[c];
                }
            }
        }
    }
}

int prix_aes128_vdcf_eval(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all,
                          const int64_t* v_cw_all, const int64_t* g_cw, int64_t* out,
                          size_t m_queries, size_t n_elems, int p, int party_id, int nbits) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !g_cw || !out) return -2;
    if (nbits > 1 && (!cw_all || !v_cw_all)) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;

    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    if (m_queries == 1) {
        const ptrdiff_t nb = (ptrdiff_t)((n_elems + 3) / 4);
        PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
        for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
            size_t j0 = (size_t)b * 4;
            uint64_t xv[4], s_lo[4], s_hi[4], t[4], acc[4][3];
            size_t idx[4];
            for (int u = 0; u < 4; ++u) {
                size_t j = clamp_idx(j0 + u, n_elems);
                idx[u] = j;
                xv[u] = x[j];
                s_lo[u] = s0_lo_in[j] & ~3ULL;
                s_hi[u] = s0_hi_in[j];
                t[u] = t_init;
                for (int c = 0; c < 3; ++c) acc[u][c] = 0ULL;
            }
            for (int lvl = 0; lvl < nbits - 1; ++lvl) {
                int shift = nbits - 1 - lvl;
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems * (size_t)p;
                uint64_t bi[4];
                __m128i xin[8], yout[8];
                const __m128i* ks[8];
                for (int u = 0; u < 4; ++u) {
                    bi[u] = (xv[u] >> shift) & 1ULL;
                    xin[2 * u] = _mm_set_epi64x((long long)s_hi[u], (long long)s_lo[u]);
                    ks[2 * u] = bi[u] ? rkR_p : rkL_p;
                    xin[2 * u + 1] = _mm_set_epi64x((long long)s_hi[u], (long long)(s_lo[u] | (1ULL + bi[u])));
                    ks[2 * u + 1] = rkV_p;
                }
                aes128_mmo8_keys(xin, ks, yout);
                __m128i yv3[4];
                if (p == 3) {
                    __m128i xv3[4];
                    for (int u = 0; u < 4; ++u) {
                        xv3[u] = _mm_set_epi64x((long long)s_hi[u], (long long)(s_lo[u] | 3ULL));
                    }
                    aes128_mmo4_same_key(xv3[0], xv3[1], xv3[2], xv3[3], rkV_p, &yv3[0], &yv3[1], &yv3[2], &yv3[3]);
                }
                for (int u = 0; u < 4; ++u) {
                    __m128i y_s = yout[2 * u];
                    __m128i y_v = yout[2 * u + 1];
                    uint64_t y_lo = lo64(y_s);
                    uint64_t cw_lo = cw_lvl[idx[u]], cw_hi = cw_lvl[n_elems + idx[u]];
                    const int64_t* vcw = vcw_lvl + idx[u] * (size_t)p;
                    uint64_t m = 0ULL - t[u];
                    s_lo[u] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                    s_hi[u] = hi64(y_s) ^ (cw_hi & m);
                    t[u] = (y_lo & 1ULL) ^ (t[u] & ((cw_lo >> bi[u]) & 1ULL));
                    for (int c = 0; c < p; ++c) {
                        uint64_t w = (c == 0) ? lo64(y_v) : ((c == 1) ? hi64(y_v) : (bi[u] ? hi64(yv3[u]) : lo64(yv3[u])));
                        uint64_t step_val = w + (((uint64_t)vcw[c]) & m);
                        acc[u][c] += (party_id == 1) ? (0ULL - step_val) : step_val;
                    }
                }
            }
            // Leaf level (shift = 0): only rkV value evaluations
            uint64_t bi[4];
            __m128i xin[8], yout[8];
            if (p == 3) {
                for (int u = 0; u < 4; ++u) {
                    bi[u] = xv[u] & 1ULL;
                    xin[2 * u + 0] = _mm_set_epi64x((long long)s_hi[u], (long long)(s_lo[u] | (1ULL + bi[u])));
                    xin[2 * u + 1] = _mm_set_epi64x((long long)s_hi[u], (long long)(s_lo[u] | 3ULL));
                }
                aes128_mmo8_same_key(xin, rkV_p, yout);
            } else {
                for (int u = 0; u < 4; ++u) {
                    bi[u] = xv[u] & 1ULL;
                    xin[u] = _mm_set_epi64x((long long)s_hi[u], (long long)(s_lo[u] | (1ULL + bi[u])));
                }
                aes128_mmo4_same_key(xin[0], xin[1], xin[2], xin[3], rkV_p, &yout[0], &yout[1], &yout[2], &yout[3]);
            }
            for (int u = 0; u < 4; ++u) {
                if (j0 + u < n_elems) {
                    __m128i y_v = (p == 3) ? yout[2 * u + 0] : yout[u];
                    __m128i y_v3 = (p == 3) ? yout[2 * u + 1] : _mm_setzero_si128();
                    const int64_t* gcw = g_cw + (idx[u] * 2 + (size_t)bi[u]) * (size_t)p;
                    uint64_t g_m = 0ULL - t[u];
                    for (int c = 0; c < p; ++c) {
                        uint64_t w = (c == 0) ? lo64(y_v) : ((c == 1) ? hi64(y_v) : (bi[u] ? hi64(y_v3) : lo64(y_v3)));
                        uint64_t step_val = w + (((uint64_t)gcw[c]) & g_m);
                        acc[u][c] += (party_id == 1) ? (0ULL - step_val) : step_val;
                        out[(j0 + u) * (size_t)p + c] = (int64_t)acc[u][c];
                    }
                }
            }
        }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }

    // m_queries >= 2
    const uint64_t vmask = (nbits < 64) ? ((1ULL << nbits) - 1ULL) : ~0ULL;
    const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + 7) / 8);
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, n_tiles, n_tiles * (ptrdiff_t)m_queries >= 32) {
    for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
        size_t j0 = (size_t)t_idx * 8;
        size_t tile_len = (j0 + 8 <= n_elems) ? 8 : (n_elems - j0);
        uint64_t cw_lo_tile[8][64], cw_hi_tile[8][64];
        int64_t vcw_tile[8][64 * 3];
        for (int lvl = 0; lvl < nbits - 1; ++lvl) {
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems * (size_t)p;
            for (size_t u = 0; u < tile_len; ++u) {
                size_t j = j0 + u;
                cw_lo_tile[u][lvl] = cw_lvl[j];
                cw_hi_tile[u][lvl] = cw_lvl[n_elems + j];
                for (int c = 0; c < p; ++c) {
                    vcw_tile[u][lvl * p + c] = vcw_lvl[j * (size_t)p + c];
                }
            }
        }
        for (size_t q0 = 0; q0 < m_queries; q0 += 64) {
            size_t rem = (q0 + 64 <= m_queries) ? 64 : (m_queries - q0);
            uint64_t zv[8][64];
            uint64_t out_acc[8][64][3];
            for (size_t u = 0; u < tile_len; ++u) {
                for (size_t k = 0; k < rem; ++k) {
                    zv[u][k] = x[(q0 + k) * n_elems + j0 + u] & vmask;
                }
            }
            vdcf_eval_frontier_tile(
                zv, rem, tile_len, s0_lo_in + j0, s0_hi_in + j0, t_init,
                cw_lo_tile, cw_hi_tile, vcw_tile, g_cw + j0 * 2 * (size_t)p,
                p, party_id, nbits, rkL_p, rkR_p, rkV_p, out_acc);
            for (size_t u = 0; u < tile_len; ++u) {
                for (size_t k = 0; k < rem; ++k) {
                    size_t q = q0 + k;
                    for (int c = 0; c < p; ++c) {
                        out[(q * n_elems + j0 + u) * (size_t)p + c] = (int64_t)out_acc[u][k][c];
                    }
                }
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_aes128_spline_eval(const int64_t* x_hat, const int64_t* rho_sh, const uint64_t* s_init,
                            const uint64_t* cw_all, const int64_t* v_cw_all, const int64_t* g_cw,
                            const uint64_t* starts, const int64_t* W, const int64_t* W_lo,
                            const int64_t* W_hi, const int64_t* a_last, int64_t* out_y,
                            size_t m_starts, size_t n_elems, int p, int party_id,
                            int nbits, int index_shift, int poly_shift, int poly_nbits) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 || index_shift < 0 || index_shift > 63 ||
        poly_shift < 0 || poly_shift > 63 || poly_nbits < 1 || poly_nbits > 64 ||
        (poly_shift > 0 && poly_shift + poly_nbits > 64)) return -1;
    if (n_elems == 0) return 0;
    if (!x_hat || !rho_sh || !s_init || !g_cw || !starts || !W || !a_last || !out_y || m_starts == 0)
        return -2;
    if (nbits > 1 && (!cw_all || !v_cw_all)) return -2;
    if (poly_shift > 0 && (!W_lo || !W_hi)) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const uint64_t mask = (nbits < 64) ? ((1ULL << nbits) - 1ULL) : ~0ULL;
    const uint64_t p_mask = (poly_nbits < 64) ? ((1ULL << poly_nbits) - 1ULL) : ~0ULL;
    const uint64_t bias_u64 = (poly_shift > 0) ? (1ULL << (poly_shift + poly_nbits - 1)) : 0ULL;

    const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + 7) / 8);
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, n_tiles, n_tiles >= 8) {
    for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
        size_t j0 = (size_t)t_idx * 8;
        size_t tile_len = (j0 + 8 <= n_elems) ? 8 : (n_elems - j0);
        uint64_t cw_lo_tile[8][64], cw_hi_tile[8][64];
        int64_t vcw_tile[8][64 * 3];
        for (int lvl = 0; lvl < nbits - 1; ++lvl) {
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems * (size_t)p;
            for (size_t u = 0; u < tile_len; ++u) {
                size_t j = j0 + u;
                cw_lo_tile[u][lvl] = cw_lvl[j];
                cw_hi_tile[u][lvl] = cw_lvl[n_elems + j];
                for (int c = 0; c < p; ++c) {
                    vcw_tile[u][lvl * p + c] = vcw_lvl[j * (size_t)p + c];
                }
            }
        }
        uint64_t xk[8], xh_poly[8], e[8][3];
        for (size_t u = 0; u < tile_len; ++u) {
            size_t j = j0 + u;
            int64_t xh_s = x_hat[j];
            if (poly_shift > 0) {
                uint64_t zh_u = (uint64_t)xh_s + bias_u64;
                xk[u] = (zh_u >> index_shift) & mask;
                xh_poly[u] = (zh_u >> poly_shift) & p_mask;
            } else {
                uint64_t xh_u = (uint64_t)xh_s;
                uint64_t xh_shifted = (index_shift == 0)
                    ? xh_u
                    : ((xh_u >> index_shift) | (xh_s < 0 ? (~0ULL << (64 - index_shift)) : 0ULL));
                xk[u] = xh_shifted & mask;
                xh_poly[u] = xh_u;
            }
            const int64_t* rho_j = rho_sh + j * (size_t)p;
            e[u][0] = 0; e[u][1] = 0; e[u][2] = 0;
            for (int d = 0; d < p; ++d) {
                uint64_t sum_d = 0;
                for (int s = 0; s < p; ++s) {
                    sum_d += (uint64_t)a_last[d * p + s] * (uint64_t)rho_j[s];
                }
                e[u][d] = sum_d;
            }
        }

        for (size_t q0 = 0; q0 < m_starts; q0 += 64) {
            size_t rem = (q0 + 64 <= m_starts) ? 64 : (m_starts - q0);
            uint64_t zv[8][64];
            uint64_t out_acc[8][64][3];
            for (size_t u = 0; u < tile_len; ++u) {
                for (size_t k = 0; k < rem; ++k) {
                    zv[u][k] = (xk[u] - starts[q0 + k]) & mask;
                }
            }
            vdcf_eval_frontier_tile(
                zv, rem, tile_len, s0_lo_in + j0, s0_hi_in + j0, t_init,
                cw_lo_tile, cw_hi_tile, vcw_tile, g_cw + j0 * 2 * (size_t)p,
                p, party_id, nbits, rkL_p, rkR_p, rkV_p, out_acc);

            for (size_t u = 0; u < tile_len; ++u) {
                const int64_t* rho_j = rho_sh + (j0 + u) * (size_t)p;
                for (size_t k = 0; k < rem; ++k) {
                    size_t q = q0 + k;
                    int is_below = (xk[u] < starts[q]);
                    uint64_t below_mask = is_below ? ~0ULL : 0ULL;
                    const int64_t* W_q = W + (q * (size_t)p) * (size_t)p;
                    const int64_t* Wd_q = (poly_shift > 0)
                        ? ((is_below ? W_hi : W_lo) + (q * (size_t)p) * (size_t)p)
                        : W_q;
                    for (int d = 0; d < p; ++d) {
                        uint64_t sum_q = 0;
                        for (int s = 0; s < p; ++s) {
                            sum_q += (uint64_t)Wd_q[d * p + s] * out_acc[u][k][s] +
                                     (uint64_t)W_q[d * p + s] * (((uint64_t)rho_j[s]) & below_mask);
                        }
                        e[u][d] += sum_q;
                    }
                }
            }
        }
        for (size_t u = 0; u < tile_len; ++u) {
            uint64_t y = e[u][p - 1];
            for (int d = p - 2; d >= 0; --d) {
                y = y * xh_poly[u] + e[u][d];
            }
            out_y[j0 + u] = (int64_t)y;
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// ------------------------------------------------------------------------------------------
// Arithmetic full-domain DPF one-hot (Boyle-Gilboa-Ishai 2016) for FSS embedding lookup
// ------------------------------------------------------------------------------------------

int prix_aes128_dpf_one_hot_gen(const uint64_t* alpha, const uint64_t* k0_in, const uint64_t* k1_in,
                                uint64_t* cw_out, int64_t* g_cw_out, size_t n, int nbits) {
    if (nbits < 1 || nbits > 30) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out || !g_cw_out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const ptrdiff_t nb = (ptrdiff_t)((n + 3) / 4);
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= PRIX_OMP_MIN_BATCHES) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * 4;
        uint64_t a[4], s_lo[8], s_hi[8], t[8];
        for (int u = 0; u < 4; ++u) {
            size_t j = clamp_idx(j0 + u, n);
            a[u] = alpha[j];
            s_lo[2 * u] = k0_in[j] & ~3ULL;
            s_hi[2 * u] = k0_in[n + j];
            s_lo[2 * u + 1] = k1_in[j] & ~3ULL;
            s_hi[2 * u + 1] = k1_in[n + j];
            t[2 * u] = 0ULL;
            t[2 * u + 1] = 1ULL;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            dpf_gen_step4(a, s_lo, s_hi, t, cw_out + (size_t)lvl * 2 * n, j0, n, nbits - 1 - lvl, rkL_p, rkR_p);
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n) {
                const int p = 2 * u, q = 2 * u + 1;
                uint64_t diff = 1ULL - s_hi[p] + s_hi[q];
                uint64_t g = t[q] ? (0ULL - diff) : diff;
                g_cw_out[j0 + u] = (int64_t)g;
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_aes128_dpf_one_hot_eval(const uint64_t* x_J, const uint64_t* s_init, const uint64_t* cw_all,
                                 const int64_t* g_cw, int64_t* out_i64, size_t n_elems, int party_id,
                                 int J, size_t vocab_size) {
    if (J < 1 || J > 30) return -1;
    const size_t two_J = (size_t)1ULL << J;
    if (vocab_size == 0 || vocab_size > two_J) return -1;
    if (n_elems == 0) return 0;
    if (!x_J || !s_init || !cw_all || !g_cw || !out_i64) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const size_t mask_J = two_J - 1;
    const uint8_t t_init = (uint8_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n_elems, n_elems * two_J >= 4096 && n_elems >= 2) {
        __m128i* tree_s = (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* tree_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint64_t cw_lo_local[30];
        uint64_t cw_hi_local[30];
        int ok = tree_s && tree_t;
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            if (!ok) continue;
            size_t j = (size_t)jj;
            for (int lvl = 0; lvl < J; ++lvl) {
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                cw_lo_local[lvl] = cw_lvl[j];
                cw_hi_local[lvl] = cw_lvl[n_elems + j];
            }

            dpf_expand_full_tree(s0_lo_in[j], s0_hi_in[j], t_init, cw_lo_local, cw_hi_local, J, rkL_p, rkR_p, tree_s,
                                 tree_t);

            size_t xj = (size_t)(x_J[j] & mask_J);
            uint64_t g_u = (uint64_t)g_cw[j];
            int64_t* row = out_i64 + j * vocab_size;
            if (party_id == 1) {
                for (size_t i = 0; i < vocab_size; ++i) {
                    size_t m = (i + xj) & mask_J;
                    uint64_t val = hi64(tree_s[m]) + (tree_t[m] ? g_u : 0ULL);
                    row[i] = (int64_t)(0ULL - val);
                }
            } else {
                for (size_t i = 0; i < vocab_size; ++i) {
                    size_t m = (i + xj) & mask_J;
                    uint64_t val = hi64(tree_s[m]) + (tree_t[m] ? g_u : 0ULL);
                    row[i] = (int64_t)val;
                }
            }
        }
        free(tree_s);
        free(tree_t);
    } PRIX_PARALLEL_RANGE_END;
    return failed ? -3 : 0;
}

#endif

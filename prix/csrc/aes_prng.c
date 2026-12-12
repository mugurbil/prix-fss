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
#include <string.h>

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
    ptrdiff_t total;
    int nt;
    ptrdiff_t next_idx;
} prix_guided_t;

static inline int prix_guided_claim(prix_guided_t* g, ptrdiff_t* beg_out, ptrdiff_t* end_out) {
    const ptrdiff_t div = (ptrdiff_t)(4 * g->nt);
    ptrdiff_t cur = __atomic_load_n(&g->next_idx, __ATOMIC_RELAXED);
    for (;;) {
        if (cur >= g->total) return 0;
        ptrdiff_t rem = g->total - cur;
        ptrdiff_t chunk = rem / div;
        if (chunk < 1) chunk = 1;
        ptrdiff_t end = cur + chunk;
        if (__atomic_compare_exchange_n(&g->next_idx, &cur, end, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            *beg_out = cur;
            *end_out = end;
            return 1;
        }
    }
}

typedef struct {
    void (^fn)(prix_guided_t*);
    prix_guided_t* g;
} prix_pthreads_arg_t;

static void* prix_pthreads_worker(void* raw) {
    prix_pthreads_arg_t* a = (prix_pthreads_arg_t*)raw;
    a->fn(a->g);
    return NULL;
}

// Ephemeral pthread guided work-stealing launcher (joins all threads before returning,
// leaving no persistent pool so fork() remains safe between calls). Guided chunks balance
// across Apple Silicon P-cores and E-cores (and concurrent 2PC party processes) without
// E-core tail stragglers.
static void prix_pfor_threads(ptrdiff_t total, int cond, void (^fn)(prix_guided_t*)) {
    int t_cfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);
    int nt = (cond && t_cfg > 1 && total > 1) ? t_cfg : 1;
    if (nt > 64) nt = 64;
    if ((ptrdiff_t)nt > total) nt = (int)total;
    prix_guided_t g = {total, nt, 0};
    if (nt <= 1) {
        fn(&g);
        return;
    }
    pthread_t threads[64];
    prix_pthreads_arg_t arg = {fn, &g};
    int spawned = 0;
    for (int t = 0; t < nt - 1; ++t) {
        if (pthread_create(&threads[t], NULL, prix_pthreads_worker, &arg) == 0) {
            spawned = t + 1;
        } else {
            break;
        }
    }
    fn(&g);
    for (int t = 0; t < spawned; ++t) {
        pthread_join(threads[t], NULL);
    }
}

static void prix_pfor(ptrdiff_t total, int cond, void (^fn)(ptrdiff_t, ptrdiff_t)) {
    prix_pfor_threads(total, cond, ^(prix_guided_t* g) {
        if (g->nt <= 1) {
            fn(0, g->total);
            return;
        }
        ptrdiff_t beg, end;
        while (prix_guided_claim(g, &beg, &end)) {
            fn(beg, end);
        }
    });
}

static void prix_pfor_nt(ptrdiff_t total, int max_nt, void (^fn)(ptrdiff_t, ptrdiff_t)) {
    int nt = (max_nt > 1 && total > 1) ? max_nt : 1;
    if (nt > 64) nt = 64;
    if ((ptrdiff_t)nt > total) nt = (int)total;
    prix_guided_t g = {total, nt, 0};
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    pthread_t threads[64];
    void (^worker_fn)(prix_guided_t*) = ^(prix_guided_t* gg) {
        ptrdiff_t beg, end;
        while (prix_guided_claim(gg, &beg, &end)) {
            fn(beg, end);
        }
    };
    prix_pthreads_arg_t arg = {worker_fn, &g};
    int spawned = 0;
    for (int t = 0; t < nt - 1; ++t) {
        if (pthread_create(&threads[t], NULL, prix_pthreads_worker, &arg) == 0) {
            spawned = t + 1;
        } else {
            break;
        }
    }
    worker_fn(&g);
    for (int t = 0; t < spawned; ++t) {
        pthread_join(threads[t], NULL);
    }
}

typedef struct {
    void (^fn)(ptrdiff_t, ptrdiff_t);
    ptrdiff_t start;
    ptrdiff_t end;
} prix_pfor_static_arg_t;

static void* prix_pfor_static_worker(void* raw) {
    prix_pfor_static_arg_t* a = (prix_pfor_static_arg_t*)raw;
    a->fn(a->start, a->end);
    return NULL;
}

// Ephemeral pthread static contiguous range-parallel launcher (no persistent pool).
// Used by bandwidth/page-locality-sensitive kernels with uniform per-element work
// (e.g. multi-GB FuseFSS vDCF evaluation) where sequential per-thread streams beat
// guided chunk interleaving.
static void prix_pfor_static(ptrdiff_t total, int cond, void (^fn)(ptrdiff_t, ptrdiff_t)) {
    int t_cfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);
    int nt = (cond && t_cfg > 1 && total > 1) ? t_cfg : 1;
    if (nt > 64) nt = 64;
    if ((ptrdiff_t)nt > total) nt = (int)total;
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    pthread_t threads[64];
    prix_pfor_static_arg_t args[64];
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
            if (pthread_create(&threads[t], NULL, prix_pfor_static_worker, &args[t]) == 0) {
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
        const int _prix_tcfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);                   \
        const int _prix_nt0 = ((COND) && _prix_tcfg > 1 && _prix_tot > 1) ? _prix_tcfg : 1;          \
        const int _prix_nt = ((ptrdiff_t)_prix_nt0 > _prix_tot && _prix_tot > 0) ? (int)_prix_tot : _prix_nt0; \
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
#define PRIX_PARALLEL_STATIC_RANGE_BEGIN(BEG, END, TOTAL, COND)                                      \
    PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)
#define PRIX_PARALLEL_STATIC_RANGE_END PRIX_PARALLEL_RANGE_END
#define PRIX_PARALLEL_THREAD_BEGIN(TOTAL, COND)                                                      \
    do {                                                                                             \
        const ptrdiff_t _prix_tot = (TOTAL);                                                         \
        const int _prix_tcfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);                   \
        const int _prix_nt0 = ((COND) && _prix_tcfg > 1 && _prix_tot > 1) ? _prix_tcfg : 1;          \
        const int _prix_nt = ((ptrdiff_t)_prix_nt0 > _prix_tot && _prix_tot > 0) ? (int)_prix_tot : _prix_nt0; \
        _Pragma("omp parallel num_threads(_prix_nt) if (_prix_nt > 1)")                              \
        {                                                                                            \
            int _prix_tid = omp_get_thread_num();                                                    \
            int _prix_n = omp_get_num_threads();                                                     \
            ptrdiff_t _prix_base = _prix_tot / _prix_n;                                              \
            ptrdiff_t _prix_rem = _prix_tot % _prix_n;                                               \
            ptrdiff_t _prix_tbeg = _prix_tid * _prix_base + (_prix_tid < _prix_rem ? _prix_tid : _prix_rem); \
            ptrdiff_t _prix_tend = _prix_tbeg + _prix_base + (_prix_tid < _prix_rem ? 1 : 0);        \
            int _prix_once = 1;
#define PRIX_PARALLEL_NEXT_CHUNK(BEG, END)                                                           \
            for (ptrdiff_t BEG = _prix_tbeg, END = _prix_tend; _prix_once; _prix_once = 0)
#define PRIX_PARALLEL_THREAD_END                                                                     \
        }                                                                                            \
    } while (0)
#define PRIX_PARALLEL_RANGE_NT_BEGIN(BEG, END, TOTAL, NT)                                            \
    do {                                                                                             \
        const ptrdiff_t _prix_tot = (TOTAL);                                                         \
        const int _prix_tcfg = (NT);                                                                 \
        const int _prix_nt0 = (_prix_tcfg > 1 && _prix_tot > 1) ? _prix_tcfg : 1;                    \
        const int _prix_nt = ((ptrdiff_t)_prix_nt0 > _prix_tot && _prix_tot > 0) ? (int)_prix_tot : _prix_nt0; \
        _Pragma("omp parallel num_threads(_prix_nt) if (_prix_nt > 1)")                              \
        {                                                                                            \
            int _prix_tid = omp_get_thread_num();                                                    \
            int _prix_n = omp_get_num_threads();                                                     \
            ptrdiff_t _prix_base = _prix_tot / _prix_n;                                              \
            ptrdiff_t _prix_rem = _prix_tot % _prix_n;                                               \
            ptrdiff_t BEG = _prix_tid * _prix_base + (_prix_tid < _prix_rem ? _prix_tid : _prix_rem); \
            ptrdiff_t END = BEG + _prix_base + (_prix_tid < _prix_rem ? 1 : 0);
#define PRIX_PARALLEL_RANGE_NT_END                                                                   \
        }                                                                                            \
    } while (0)
#elif defined(PRIX_USE_PTHREADS)
#define PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)                                             \
    prix_pfor((TOTAL), (COND), ^(ptrdiff_t BEG, ptrdiff_t END) {
#define PRIX_PARALLEL_RANGE_END                                                                      \
    })
#define PRIX_PARALLEL_STATIC_RANGE_BEGIN(BEG, END, TOTAL, COND)                                      \
    prix_pfor_static((TOTAL), (COND), ^(ptrdiff_t BEG, ptrdiff_t END) {
#define PRIX_PARALLEL_STATIC_RANGE_END                                                               \
    })
#define PRIX_PARALLEL_THREAD_BEGIN(TOTAL, COND)                                                      \
    prix_pfor_threads((TOTAL), (COND), ^(prix_guided_t* _prix_g) {                                   \
        int _prix_once = 1;
#define PRIX_PARALLEL_NEXT_CHUNK(BEG, END)                                                           \
        for (ptrdiff_t BEG = 0, END = _prix_g->total;                                                \
             (_prix_g->nt <= 1) ? (_prix_once && ((_prix_once = 0), 1))                              \
                                : prix_guided_claim(_prix_g, &(BEG), &(END)); )
#define PRIX_PARALLEL_THREAD_END                                                                     \
    })
#define PRIX_PARALLEL_RANGE_NT_BEGIN(BEG, END, TOTAL, NT)                                            \
    prix_pfor_nt((TOTAL), (NT), ^(ptrdiff_t BEG, ptrdiff_t END) {
#define PRIX_PARALLEL_RANGE_NT_END                                                                   \
    })
#else
#define PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)                                             \
    do {                                                                                             \
        ptrdiff_t BEG = 0, END = (TOTAL);
#define PRIX_PARALLEL_RANGE_END                                                                      \
    } while (0)
#define PRIX_PARALLEL_STATIC_RANGE_BEGIN(BEG, END, TOTAL, COND)                                      \
    PRIX_PARALLEL_RANGE_BEGIN(BEG, END, TOTAL, COND)
#define PRIX_PARALLEL_STATIC_RANGE_END PRIX_PARALLEL_RANGE_END
#define PRIX_PARALLEL_THREAD_BEGIN(TOTAL, COND)                                                      \
    do {                                                                                             \
        const ptrdiff_t _prix_tot = (TOTAL);                                                         \
        int _prix_once = 1;
#define PRIX_PARALLEL_NEXT_CHUNK(BEG, END)                                                           \
        for (ptrdiff_t BEG = 0, END = _prix_tot; _prix_once; _prix_once = 0)
#define PRIX_PARALLEL_THREAD_END                                                                     \
    } while (0)
#define PRIX_PARALLEL_RANGE_NT_BEGIN(BEG, END, TOTAL, NT)                                            \
    do {                                                                                             \
        (void)(NT);                                                                                  \
        ptrdiff_t BEG = 0, END = (TOTAL);
#define PRIX_PARALLEL_RANGE_NT_END                                                                   \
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
    const char* dis = getenv("PRIX_DISABLE_VAES");
    if (dis && dis[0] == '1' && dis[1] == '\0') return 0;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("vaes") && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl")) {
        return 2;
    }
    if (__builtin_cpu_supports("vaes") && __builtin_cpu_supports("avx2")) {
        return 1;
    }
    return 0;
#else
    return 0;
#endif
}

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <wmmintrin.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

// ------------------------------------------------------------------------------------------
// ChaCha12-CTR stream (128-bit key, 64-bit block counter, AVX-512 / AVX2 / NEON / scalar)
// ------------------------------------------------------------------------------------------

static int g_chacha_isa = -1;

int prix_chacha12_isa(void) {
    const char* dis = getenv("PRIX_DISABLE_CHACHA_SIMD");
    if (dis && dis[0] == '1' && dis[1] == '\0') return 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
#elif defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}

static inline int chacha12_active_isa(void) {
    int v = __atomic_load_n(&g_chacha_isa, __ATOMIC_RELAXED);
    if (v < 0) {
        v = prix_chacha12_isa();
        __atomic_store_n(&g_chacha_isa, v, __ATOMIC_RELAXED);
    }
    return v;
}

static inline uint32_t chacha_rotl32(uint32_t v, int r) {
    return (v << r) | (v >> (32 - r));
}

#define PRIX_CHACHA_QR32(x, a, b, c, d)                     \
    do {                                                    \
        (x)[a] += (x)[b];                                   \
        (x)[d] = chacha_rotl32((x)[d] ^ (x)[a], 16);        \
        (x)[c] += (x)[d];                                   \
        (x)[b] = chacha_rotl32((x)[b] ^ (x)[c], 12);        \
        (x)[a] += (x)[b];                                   \
        (x)[d] = chacha_rotl32((x)[d] ^ (x)[a], 8);         \
        (x)[c] += (x)[d];                                   \
        (x)[b] = chacha_rotl32((x)[b] ^ (x)[c], 7);         \
    } while (0)

static inline void chacha12_block_scalar(const uint32_t kw[4], uint64_t blk, uint64_t out8[8]) {
    const uint32_t init[16] = {
        0x61707865u, 0x3120646Eu, 0x79622D36u, 0x6B206574u,
        kw[0], kw[1], kw[2], kw[3],
        kw[0], kw[1], kw[2], kw[3],
        (uint32_t)blk, (uint32_t)(blk >> 32), 0x53585250u, 0x4D525453u,
    };
    uint32_t x[16];
    for (int i = 0; i < 16; ++i) x[i] = init[i];
    for (int dr = 0; dr < 6; ++dr) {
        PRIX_CHACHA_QR32(x, 0, 4, 8, 12);
        PRIX_CHACHA_QR32(x, 1, 5, 9, 13);
        PRIX_CHACHA_QR32(x, 2, 6, 10, 14);
        PRIX_CHACHA_QR32(x, 3, 7, 11, 15);
        PRIX_CHACHA_QR32(x, 0, 5, 10, 15);
        PRIX_CHACHA_QR32(x, 1, 6, 11, 12);
        PRIX_CHACHA_QR32(x, 2, 7, 8, 13);
        PRIX_CHACHA_QR32(x, 3, 4, 9, 14);
    }
    for (int j = 0; j < 8; ++j) {
        uint32_t lo = x[2 * j] + init[2 * j];
        uint32_t hi = x[2 * j + 1] + init[2 * j + 1];
        out8[j] = (uint64_t)lo | ((uint64_t)hi << 32);
    }
}

static void chacha12_ctr_aligned_scalar(const uint32_t kw[4], uint64_t blk_idx, uint64_t* out, size_t rem) {
    size_t pos = 0;
    while (pos + 8u <= rem) {
        chacha12_block_scalar(kw, blk_idx, out + pos);
        pos += 8u;
        blk_idx += 1ULL;
    }
    if (pos < rem) {
        uint64_t tmp[8];
        chacha12_block_scalar(kw, blk_idx, tmp);
        memcpy(out + pos, tmp, (rem - pos) * sizeof(uint64_t));
    }
}

static void chacha12_ctr_range_scalar(const uint32_t kw[4], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    if (n_u64 == 0u) return;
    uint64_t blk_idx = start_offset_u64 >> 3;
    size_t pos = 0u;
    size_t start = (size_t)(start_offset_u64 & 7ULL);
    if (start != 0u) {
        uint64_t tmp[8];
        chacha12_block_scalar(kw, blk_idx, tmp);
        size_t take = 8u - start;
        if (take > n_u64) take = n_u64;
        memcpy(out, tmp + start, take * sizeof(uint64_t));
        pos += take;
        blk_idx += 1ULL;
    }
    if (pos < n_u64) {
        chacha12_ctr_aligned_scalar(kw, blk_idx, out + pos, n_u64 - pos);
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
#define PRIX_CHACHA_AVX2_QR(X, a, b, c, d, rot16, rot8)                    \
    do {                                                                   \
        (X)[a] = _mm256_add_epi32((X)[a], (X)[b]);                         \
        (X)[d] = _mm256_shuffle_epi8(_mm256_xor_si256((X)[d], (X)[a]), (rot16)); \
        (X)[c] = _mm256_add_epi32((X)[c], (X)[d]);                         \
        {                                                                  \
            __m256i _t = _mm256_xor_si256((X)[b], (X)[c]);                 \
            (X)[b] = _mm256_or_si256(_mm256_slli_epi32(_t, 12),            \
                                     _mm256_srli_epi32(_t, 20));           \
        }                                                                  \
        (X)[a] = _mm256_add_epi32((X)[a], (X)[b]);                         \
        (X)[d] = _mm256_shuffle_epi8(_mm256_xor_si256((X)[d], (X)[a]), (rot8));  \
        (X)[c] = _mm256_add_epi32((X)[c], (X)[d]);                         \
        {                                                                  \
            __m256i _t = _mm256_xor_si256((X)[b], (X)[c]);                 \
            (X)[b] = _mm256_or_si256(_mm256_slli_epi32(_t, 7),             \
                                     _mm256_srli_epi32(_t, 25));           \
        }                                                                  \
    } while (0)

__attribute__((target("avx2")))
static void chacha12_ctr_aligned_avx2(const uint32_t kw[4], uint64_t blk_idx, uint64_t* out, size_t rem) {
    size_t pos = 0u;
    if (rem >= 64u) {
        const __m256i rot16 = _mm256_set_epi8(
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
        const __m256i rot8 = _mm256_set_epi8(
            14, 13, 12, 15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3,
            14, 13, 12, 15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3);
        const __m256i init_const[16] = {
            _mm256_set1_epi32((int)0x61707865u),
            _mm256_set1_epi32((int)0x3120646Eu),
            _mm256_set1_epi32((int)0x79622D36u),
            _mm256_set1_epi32((int)0x6B206574u),
            _mm256_set1_epi32((int)kw[0]),
            _mm256_set1_epi32((int)kw[1]),
            _mm256_set1_epi32((int)kw[2]),
            _mm256_set1_epi32((int)kw[3]),
            _mm256_set1_epi32((int)kw[0]),
            _mm256_set1_epi32((int)kw[1]),
            _mm256_set1_epi32((int)kw[2]),
            _mm256_set1_epi32((int)kw[3]),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_set1_epi32((int)0x53585250u),
            _mm256_set1_epi32((int)0x4D525453u),
        };
        while (pos + 64u <= rem) {
            const __m256i i12 = _mm256_setr_epi32(
                (int)(uint32_t)(blk_idx + 0u), (int)(uint32_t)(blk_idx + 1u),
                (int)(uint32_t)(blk_idx + 2u), (int)(uint32_t)(blk_idx + 3u),
                (int)(uint32_t)(blk_idx + 4u), (int)(uint32_t)(blk_idx + 5u),
                (int)(uint32_t)(blk_idx + 6u), (int)(uint32_t)(blk_idx + 7u));
            const __m256i i13 = _mm256_setr_epi32(
                (int)(uint32_t)((blk_idx + 0u) >> 32), (int)(uint32_t)((blk_idx + 1u) >> 32),
                (int)(uint32_t)((blk_idx + 2u) >> 32), (int)(uint32_t)((blk_idx + 3u) >> 32),
                (int)(uint32_t)((blk_idx + 4u) >> 32), (int)(uint32_t)((blk_idx + 5u) >> 32),
                (int)(uint32_t)((blk_idx + 6u) >> 32), (int)(uint32_t)((blk_idx + 7u) >> 32));
            __m256i x[16];
            for (int i = 0; i < 12; ++i) x[i] = init_const[i];
            x[12] = i12;
            x[13] = i13;
            x[14] = init_const[14];
            x[15] = init_const[15];

            for (int dr = 0; dr < 6; ++dr) {
                PRIX_CHACHA_AVX2_QR(x, 0, 4, 8, 12, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 1, 5, 9, 13, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 2, 6, 10, 14, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 3, 7, 11, 15, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 0, 5, 10, 15, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 1, 6, 11, 12, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 2, 7, 8, 13, rot16, rot8);
                PRIX_CHACHA_AVX2_QR(x, 3, 4, 9, 14, rot16, rot8);
            }

            for (int i = 0; i < 12; ++i) x[i] = _mm256_add_epi32(x[i], init_const[i]);
            x[12] = _mm256_add_epi32(x[12], i12);
            x[13] = _mm256_add_epi32(x[13], i13);
            x[14] = _mm256_add_epi32(x[14], init_const[14]);
            x[15] = _mm256_add_epi32(x[15], init_const[15]);

            for (int g = 0; g < 4; ++g) {
                __m256i a = x[4 * g + 0], b = x[4 * g + 1];
                __m256i c = x[4 * g + 2], d = x[4 * g + 3];
                __m256i t0 = _mm256_unpacklo_epi32(a, b);
                __m256i t1 = _mm256_unpackhi_epi32(a, b);
                __m256i t2 = _mm256_unpacklo_epi32(c, d);
                __m256i t3 = _mm256_unpackhi_epi32(c, d);
                __m256i p0 = _mm256_unpacklo_epi64(t0, t2);
                __m256i p1 = _mm256_unpackhi_epi64(t0, t2);
                __m256i p2 = _mm256_unpacklo_epi64(t1, t3);
                __m256i p3 = _mm256_unpackhi_epi64(t1, t3);
                _mm_storeu_si128((__m128i*)(out + pos + 0u * 8u + (size_t)(2 * g)), _mm256_castsi256_si128(p0));
                _mm_storeu_si128((__m128i*)(out + pos + 4u * 8u + (size_t)(2 * g)), _mm256_extracti128_si256(p0, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 1u * 8u + (size_t)(2 * g)), _mm256_castsi256_si128(p1));
                _mm_storeu_si128((__m128i*)(out + pos + 5u * 8u + (size_t)(2 * g)), _mm256_extracti128_si256(p1, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 2u * 8u + (size_t)(2 * g)), _mm256_castsi256_si128(p2));
                _mm_storeu_si128((__m128i*)(out + pos + 6u * 8u + (size_t)(2 * g)), _mm256_extracti128_si256(p2, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 3u * 8u + (size_t)(2 * g)), _mm256_castsi256_si128(p3));
                _mm_storeu_si128((__m128i*)(out + pos + 7u * 8u + (size_t)(2 * g)), _mm256_extracti128_si256(p3, 1));
            }
            pos += 64u;
            blk_idx += 8ULL;
        }
    }
    if (pos < rem) {
        chacha12_ctr_aligned_scalar(kw, blk_idx, out + pos, rem - pos);
    }
}

__attribute__((target("avx2")))
static void chacha12_ctr_range_avx2(const uint32_t kw[4], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    if (n_u64 == 0u) return;
    uint64_t blk_idx = start_offset_u64 >> 3;
    size_t pos = 0u;
    size_t start = (size_t)(start_offset_u64 & 7ULL);
    if (start != 0u) {
        uint64_t tmp[8];
        chacha12_block_scalar(kw, blk_idx, tmp);
        size_t take = 8u - start;
        if (take > n_u64) take = n_u64;
        memcpy(out, tmp + start, take * sizeof(uint64_t));
        pos += take;
        blk_idx += 1ULL;
    }
    if (pos < n_u64) {
        chacha12_ctr_aligned_avx2(kw, blk_idx, out + pos, n_u64 - pos);
    }
}

#define PRIX_CHACHA_AVX512_QR(X, a, b, c, d)                               \
    do {                                                                   \
        (X)[a] = _mm512_add_epi32((X)[a], (X)[b]);                         \
        (X)[d] = _mm512_rol_epi32(_mm512_xor_si512((X)[d], (X)[a]), 16);   \
        (X)[c] = _mm512_add_epi32((X)[c], (X)[d]);                         \
        (X)[b] = _mm512_rol_epi32(_mm512_xor_si512((X)[b], (X)[c]), 12);   \
        (X)[a] = _mm512_add_epi32((X)[a], (X)[b]);                         \
        (X)[d] = _mm512_rol_epi32(_mm512_xor_si512((X)[d], (X)[a]), 8);    \
        (X)[c] = _mm512_add_epi32((X)[c], (X)[d]);                         \
        (X)[b] = _mm512_rol_epi32(_mm512_xor_si512((X)[b], (X)[c]), 7);    \
    } while (0)

__attribute__((target("avx512f")))
static void chacha12_ctr_range_avx512(const uint32_t kw[4], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    if (n_u64 == 0u) return;
    uint64_t blk_idx = start_offset_u64 >> 3;
    size_t pos = 0u;
    size_t start = (size_t)(start_offset_u64 & 7ULL);
    if (start != 0u) {
        uint64_t tmp[8];
        chacha12_block_scalar(kw, blk_idx, tmp);
        size_t take = 8u - start;
        if (take > n_u64) take = n_u64;
        memcpy(out, tmp + start, take * sizeof(uint64_t));
        pos += take;
        blk_idx += 1ULL;
    }
    if (pos + 128u <= n_u64) {
        const __m512i init_const[16] = {
            _mm512_set1_epi32((int)0x61707865u),
            _mm512_set1_epi32((int)0x3120646Eu),
            _mm512_set1_epi32((int)0x79622D36u),
            _mm512_set1_epi32((int)0x6B206574u),
            _mm512_set1_epi32((int)kw[0]),
            _mm512_set1_epi32((int)kw[1]),
            _mm512_set1_epi32((int)kw[2]),
            _mm512_set1_epi32((int)kw[3]),
            _mm512_set1_epi32((int)kw[0]),
            _mm512_set1_epi32((int)kw[1]),
            _mm512_set1_epi32((int)kw[2]),
            _mm512_set1_epi32((int)kw[3]),
            _mm512_setzero_si512(),
            _mm512_setzero_si512(),
            _mm512_set1_epi32((int)0x53585250u),
            _mm512_set1_epi32((int)0x4D525453u),
        };
        while (pos + 128u <= n_u64) {
            const __m512i i12 = _mm512_setr_epi32(
                (int)(uint32_t)(blk_idx + 0u), (int)(uint32_t)(blk_idx + 1u),
                (int)(uint32_t)(blk_idx + 2u), (int)(uint32_t)(blk_idx + 3u),
                (int)(uint32_t)(blk_idx + 4u), (int)(uint32_t)(blk_idx + 5u),
                (int)(uint32_t)(blk_idx + 6u), (int)(uint32_t)(blk_idx + 7u),
                (int)(uint32_t)(blk_idx + 8u), (int)(uint32_t)(blk_idx + 9u),
                (int)(uint32_t)(blk_idx + 10u), (int)(uint32_t)(blk_idx + 11u),
                (int)(uint32_t)(blk_idx + 12u), (int)(uint32_t)(blk_idx + 13u),
                (int)(uint32_t)(blk_idx + 14u), (int)(uint32_t)(blk_idx + 15u));
            const __m512i i13 = _mm512_setr_epi32(
                (int)(uint32_t)((blk_idx + 0u) >> 32), (int)(uint32_t)((blk_idx + 1u) >> 32),
                (int)(uint32_t)((blk_idx + 2u) >> 32), (int)(uint32_t)((blk_idx + 3u) >> 32),
                (int)(uint32_t)((blk_idx + 4u) >> 32), (int)(uint32_t)((blk_idx + 5u) >> 32),
                (int)(uint32_t)((blk_idx + 6u) >> 32), (int)(uint32_t)((blk_idx + 7u) >> 32),
                (int)(uint32_t)((blk_idx + 8u) >> 32), (int)(uint32_t)((blk_idx + 9u) >> 32),
                (int)(uint32_t)((blk_idx + 10u) >> 32), (int)(uint32_t)((blk_idx + 11u) >> 32),
                (int)(uint32_t)((blk_idx + 12u) >> 32), (int)(uint32_t)((blk_idx + 13u) >> 32),
                (int)(uint32_t)((blk_idx + 14u) >> 32), (int)(uint32_t)((blk_idx + 15u) >> 32));
            __m512i x[16];
            for (int i = 0; i < 12; ++i) x[i] = init_const[i];
            x[12] = i12;
            x[13] = i13;
            x[14] = init_const[14];
            x[15] = init_const[15];

            for (int dr = 0; dr < 6; ++dr) {
                PRIX_CHACHA_AVX512_QR(x, 0, 4, 8, 12);
                PRIX_CHACHA_AVX512_QR(x, 1, 5, 9, 13);
                PRIX_CHACHA_AVX512_QR(x, 2, 6, 10, 14);
                PRIX_CHACHA_AVX512_QR(x, 3, 7, 11, 15);
                PRIX_CHACHA_AVX512_QR(x, 0, 5, 10, 15);
                PRIX_CHACHA_AVX512_QR(x, 1, 6, 11, 12);
                PRIX_CHACHA_AVX512_QR(x, 2, 7, 8, 13);
                PRIX_CHACHA_AVX512_QR(x, 3, 4, 9, 14);
            }

            for (int i = 0; i < 12; ++i) x[i] = _mm512_add_epi32(x[i], init_const[i]);
            x[12] = _mm512_add_epi32(x[12], i12);
            x[13] = _mm512_add_epi32(x[13], i13);
            x[14] = _mm512_add_epi32(x[14], init_const[14]);
            x[15] = _mm512_add_epi32(x[15], init_const[15]);

            for (int g = 0; g < 4; ++g) {
                __m512i a = x[4 * g + 0], b = x[4 * g + 1];
                __m512i c = x[4 * g + 2], d = x[4 * g + 3];
                __m512i t0 = _mm512_unpacklo_epi32(a, b);
                __m512i t1 = _mm512_unpackhi_epi32(a, b);
                __m512i t2 = _mm512_unpacklo_epi32(c, d);
                __m512i t3 = _mm512_unpackhi_epi32(c, d);
                __m512i p0 = _mm512_unpacklo_epi64(t0, t2);
                __m512i p1 = _mm512_unpackhi_epi64(t0, t2);
                __m512i p2 = _mm512_unpacklo_epi64(t1, t3);
                __m512i p3 = _mm512_unpackhi_epi64(t1, t3);
                _mm_storeu_si128((__m128i*)(out + pos + 0u * 8u + (size_t)(2 * g)), _mm512_castsi512_si128(p0));
                _mm_storeu_si128((__m128i*)(out + pos + 4u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p0, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 8u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p0, 2));
                _mm_storeu_si128((__m128i*)(out + pos + 12u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p0, 3));
                _mm_storeu_si128((__m128i*)(out + pos + 1u * 8u + (size_t)(2 * g)), _mm512_castsi512_si128(p1));
                _mm_storeu_si128((__m128i*)(out + pos + 5u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p1, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 9u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p1, 2));
                _mm_storeu_si128((__m128i*)(out + pos + 13u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p1, 3));
                _mm_storeu_si128((__m128i*)(out + pos + 2u * 8u + (size_t)(2 * g)), _mm512_castsi512_si128(p2));
                _mm_storeu_si128((__m128i*)(out + pos + 6u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p2, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 10u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p2, 2));
                _mm_storeu_si128((__m128i*)(out + pos + 14u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p2, 3));
                _mm_storeu_si128((__m128i*)(out + pos + 3u * 8u + (size_t)(2 * g)), _mm512_castsi512_si128(p3));
                _mm_storeu_si128((__m128i*)(out + pos + 7u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p3, 1));
                _mm_storeu_si128((__m128i*)(out + pos + 11u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p3, 2));
                _mm_storeu_si128((__m128i*)(out + pos + 15u * 8u + (size_t)(2 * g)), _mm512_extracti32x4_epi32(p3, 3));
            }
            pos += 128u;
            blk_idx += 16ULL;
        }
    }
    if (pos < n_u64) {
        chacha12_ctr_aligned_avx2(kw, blk_idx, out + pos, n_u64 - pos);
    }
}
#elif defined(__aarch64__)
#define PRIX_CHACHA_NEON_QR(X, a, b, c, d)                                 \
    do {                                                                   \
        (X)[a] = vaddq_u32((X)[a], (X)[b]);                                \
        (X)[d] = vreinterpretq_u32_u16(                                    \
            vrev32q_u16(vreinterpretq_u16_u32(veorq_u32((X)[d], (X)[a])))); \
        (X)[c] = vaddq_u32((X)[c], (X)[d]);                                \
        {                                                                  \
            uint32x4_t _t = veorq_u32((X)[b], (X)[c]);                     \
            (X)[b] = vorrq_u32(vshlq_n_u32(_t, 12), vshrq_n_u32(_t, 20));  \
        }                                                                  \
        (X)[a] = vaddq_u32((X)[a], (X)[b]);                                \
        {                                                                  \
            uint32x4_t _t = veorq_u32((X)[d], (X)[a]);                     \
            (X)[d] = vorrq_u32(vshlq_n_u32(_t, 8), vshrq_n_u32(_t, 24));   \
        }                                                                  \
        (X)[c] = vaddq_u32((X)[c], (X)[d]);                                \
        {                                                                  \
            uint32x4_t _t = veorq_u32((X)[b], (X)[c]);                     \
            (X)[b] = vorrq_u32(vshlq_n_u32(_t, 7), vshrq_n_u32(_t, 25));   \
        }                                                                  \
    } while (0)

static void chacha12_ctr_range_neon(const uint32_t kw[4], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    if (n_u64 == 0u) return;
    uint64_t blk_idx = start_offset_u64 >> 3;
    size_t pos = 0u;
    size_t start = (size_t)(start_offset_u64 & 7ULL);
    if (start != 0u) {
        uint64_t tmp[8];
        chacha12_block_scalar(kw, blk_idx, tmp);
        size_t take = 8u - start;
        if (take > n_u64) take = n_u64;
        memcpy(out, tmp + start, take * sizeof(uint64_t));
        pos += take;
        blk_idx += 1ULL;
    }
    if (pos + 32u <= n_u64) {
        const uint32x4_t init_const[16] = {
            vdupq_n_u32(0x61707865u), vdupq_n_u32(0x3120646Eu),
            vdupq_n_u32(0x79622D36u), vdupq_n_u32(0x6B206574u),
            vdupq_n_u32(kw[0]), vdupq_n_u32(kw[1]),
            vdupq_n_u32(kw[2]), vdupq_n_u32(kw[3]),
            vdupq_n_u32(kw[0]), vdupq_n_u32(kw[1]),
            vdupq_n_u32(kw[2]), vdupq_n_u32(kw[3]),
            vdupq_n_u32(0u), vdupq_n_u32(0u),
            vdupq_n_u32(0x53585250u), vdupq_n_u32(0x4D525453u),
        };
        while (pos + 32u <= n_u64) {
            const uint32_t lo_arr[4] = {
                (uint32_t)(blk_idx + 0u), (uint32_t)(blk_idx + 1u),
                (uint32_t)(blk_idx + 2u), (uint32_t)(blk_idx + 3u),
            };
            const uint32_t hi_arr[4] = {
                (uint32_t)((blk_idx + 0u) >> 32), (uint32_t)((blk_idx + 1u) >> 32),
                (uint32_t)((blk_idx + 2u) >> 32), (uint32_t)((blk_idx + 3u) >> 32),
            };
            const uint32x4_t i12 = vld1q_u32(lo_arr);
            const uint32x4_t i13 = vld1q_u32(hi_arr);
            uint32x4_t x[16];
            for (int i = 0; i < 12; ++i) x[i] = init_const[i];
            x[12] = i12;
            x[13] = i13;
            x[14] = init_const[14];
            x[15] = init_const[15];

            for (int dr = 0; dr < 6; ++dr) {
                PRIX_CHACHA_NEON_QR(x, 0, 4, 8, 12);
                PRIX_CHACHA_NEON_QR(x, 1, 5, 9, 13);
                PRIX_CHACHA_NEON_QR(x, 2, 6, 10, 14);
                PRIX_CHACHA_NEON_QR(x, 3, 7, 11, 15);
                PRIX_CHACHA_NEON_QR(x, 0, 5, 10, 15);
                PRIX_CHACHA_NEON_QR(x, 1, 6, 11, 12);
                PRIX_CHACHA_NEON_QR(x, 2, 7, 8, 13);
                PRIX_CHACHA_NEON_QR(x, 3, 4, 9, 14);
            }

            for (int i = 0; i < 12; ++i) x[i] = vaddq_u32(x[i], init_const[i]);
            x[12] = vaddq_u32(x[12], i12);
            x[13] = vaddq_u32(x[13], i13);
            x[14] = vaddq_u32(x[14], init_const[14]);
            x[15] = vaddq_u32(x[15], init_const[15]);

            for (int g = 0; g < 4; ++g) {
                uint32x4_t a = x[4 * g + 0], b = x[4 * g + 1];
                uint32x4_t c = x[4 * g + 2], d = x[4 * g + 3];
                uint32x4_t t0 = vzip1q_u32(a, b);
                uint32x4_t t1 = vzip2q_u32(a, b);
                uint32x4_t t2 = vzip1q_u32(c, d);
                uint32x4_t t3 = vzip2q_u32(c, d);
                uint64x2_t p0 = vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2));
                uint64x2_t p1 = vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2));
                uint64x2_t p2 = vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3));
                uint64x2_t p3 = vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3));
                vst1q_u64(out + pos + 0u * 8u + (size_t)(2 * g), p0);
                vst1q_u64(out + pos + 1u * 8u + (size_t)(2 * g), p1);
                vst1q_u64(out + pos + 2u * 8u + (size_t)(2 * g), p2);
                vst1q_u64(out + pos + 3u * 8u + (size_t)(2 * g), p3);
            }
            pos += 32u;
            blk_idx += 4ULL;
        }
    }
    if (pos < n_u64) {
        chacha12_ctr_aligned_scalar(kw, blk_idx, out + pos, n_u64 - pos);
    }
}
#endif

static inline void chacha12_ctr_fill(const uint32_t kw[4], int isa, uint64_t off, uint64_t* dst, size_t len) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (isa >= 2) {
        chacha12_ctr_range_avx512(kw, off, dst, len);
        return;
    }
    if (isa == 1) {
        chacha12_ctr_range_avx2(kw, off, dst, len);
        return;
    }
#elif defined(__aarch64__)
    if (isa >= 1) {
        chacha12_ctr_range_neon(kw, off, dst, len);
        return;
    }
#else
    (void)isa;
#endif
    chacha12_ctr_range_scalar(kw, off, dst, len);
}

void prix_chacha12_ctr_u64(uint64_t seed_lo, uint64_t seed_hi, uint64_t start_offset_u64, uint64_t* out,
                           size_t n_u64) {
    if (!out || n_u64 == 0u) return;
    uint32_t kw[4] = {
        (uint32_t)seed_lo,
        (uint32_t)(seed_lo >> 32),
        (uint32_t)seed_hi,
        (uint32_t)(seed_hi >> 32),
    };
    const int isa = chacha12_active_isa();
    const size_t chunk = (size_t)1 << 16;  // multiple of 8: chunks stay ChaCha block-aligned
    const ptrdiff_t n_chunks = (ptrdiff_t)((n_u64 + chunk - 1u) / chunk);
    const uint32_t* kw_p = kw;
    PRIX_PARALLEL_RANGE_BEGIN(_c_beg, _c_end, n_chunks, n_chunks > 1 && n_u64 >= 4096u) {
    for (ptrdiff_t c = _c_beg; c < _c_end; ++c) {
        size_t begin = (size_t)c * chunk;
        size_t len = (begin + chunk <= n_u64) ? chunk : (n_u64 - begin);
        chacha12_ctr_fill(kw_p, isa, start_offset_u64 + (uint64_t)begin, out + begin, len);
    }
    } PRIX_PARALLEL_RANGE_END;
    prix_secure_zero(kw, sizeof(kw));
}

void prix_chacha12_ctr_soa_u64(uint64_t seed_lo, uint64_t seed_hi, uint64_t base_offset_u64, uint64_t n_rows,
                               uint64_t row0, uint64_t* out, size_t width, size_t rows) {
    if (!out || width == 0u || rows == 0u) return;
    uint32_t kw[4] = {
        (uint32_t)seed_lo,
        (uint32_t)(seed_lo >> 32),
        (uint32_t)seed_hi,
        (uint32_t)(seed_hi >> 32),
    };
    const int isa = chacha12_active_isa();
    const size_t tile = (size_t)1 << 16;
    const size_t chunks_per_row = (rows + tile - 1u) / tile;
    const ptrdiff_t total_tasks = (ptrdiff_t)(width * chunks_per_row);
    const uint32_t* kw_p = kw;
    const int do_parallel = total_tasks > 1 && (rows > tile || width > tile / rows) && (width * rows >= 4096u);
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, total_tasks, do_parallel) {
    for (ptrdiff_t t = _t_beg; t < _t_end; ++t) {
        size_t w = (size_t)t / chunks_per_row;
        size_t c = (size_t)t % chunks_per_row;
        size_t begin = c * tile;
        size_t len = (begin + tile <= rows) ? tile : (rows - begin);
        uint64_t off = base_offset_u64 + (uint64_t)w * n_rows + row0 + (uint64_t)begin;
        uint64_t* dst = out + w * rows + begin;
        chacha12_ctr_fill(kw_p, isa, off, dst, len);
    }
    } PRIX_PARALLEL_RANGE_END;
    prix_secure_zero(kw, sizeof(kw));
}

#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))
#define PRIX_OMP_MIN_BATCHES 64  // below this many 4-element batches, run single-threaded

#if defined(__x86_64__) || defined(_M_X64)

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
static inline __m128i _mm_or_si128(__m128i a, __m128i b) { return vorrq_u8(a, b); }
static inline __m128i _mm_add_epi64(__m128i a, __m128i b) {
    return vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
}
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

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
static inline uint8x16_t aes128_enc1_arm64(const uint8x16_t rk[11], uint64_t blk_idx) {
    uint8x16_t b = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx, vdupq_n_u64(0), 0));
    for (int r = 0; r < 9; ++r) {
        b = vaesmcq_u8(vaeseq_u8(b, rk[r]));
    }
    return veorq_u8(vaeseq_u8(b, rk[9]), rk[10]);
}

static void aes128_ctr_range(const __m128i rk[11], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
    uint64_t blk_idx = start_offset_u64 >> 1;
    size_t pos = 0;

    if ((start_offset_u64 & 1ULL) && n_u64 > 0) {
        uint8x16_t b = aes128_enc1_arm64(rk, blk_idx);
        out[0] = hi64(b);
        pos = 1;
        blk_idx += 1;
    }
    while (pos + 16 <= n_u64) {  // 8 blocks in flight: vaeseq + vaesmcq pair fuses on Apple Silicon
        uint64x2_t z = vdupq_n_u64(0);
        uint8x16_t b0 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 0, z, 0));
        uint8x16_t b1 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 1, z, 0));
        uint8x16_t b2 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 2, z, 0));
        uint8x16_t b3 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 3, z, 0));
        uint8x16_t b4 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 4, z, 0));
        uint8x16_t b5 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 5, z, 0));
        uint8x16_t b6 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 6, z, 0));
        uint8x16_t b7 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 7, z, 0));
        for (int r = 0; r < 9; ++r) {
            uint8x16_t k = rk[r];
            b0 = vaesmcq_u8(vaeseq_u8(b0, k));
            b1 = vaesmcq_u8(vaeseq_u8(b1, k));
            b2 = vaesmcq_u8(vaeseq_u8(b2, k));
            b3 = vaesmcq_u8(vaeseq_u8(b3, k));
            b4 = vaesmcq_u8(vaeseq_u8(b4, k));
            b5 = vaesmcq_u8(vaeseq_u8(b5, k));
            b6 = vaesmcq_u8(vaeseq_u8(b6, k));
            b7 = vaesmcq_u8(vaeseq_u8(b7, k));
        }
        uint8x16_t k9 = rk[9], k10 = rk[10];
        vst1q_u8((uint8_t*)(out + pos + 0), veorq_u8(vaeseq_u8(b0, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 2), veorq_u8(vaeseq_u8(b1, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 4), veorq_u8(vaeseq_u8(b2, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 6), veorq_u8(vaeseq_u8(b3, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 8), veorq_u8(vaeseq_u8(b4, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 10), veorq_u8(vaeseq_u8(b5, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 12), veorq_u8(vaeseq_u8(b6, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 14), veorq_u8(vaeseq_u8(b7, k9), k10));
        pos += 16;
        blk_idx += 8;
    }
    while (pos + 8 <= n_u64) {
        uint64x2_t z = vdupq_n_u64(0);
        uint8x16_t b0 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 0, z, 0));
        uint8x16_t b1 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 1, z, 0));
        uint8x16_t b2 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 2, z, 0));
        uint8x16_t b3 = vreinterpretq_u8_u64(vsetq_lane_u64(blk_idx + 3, z, 0));
        for (int r = 0; r < 9; ++r) {
            uint8x16_t k = rk[r];
            b0 = vaesmcq_u8(vaeseq_u8(b0, k));
            b1 = vaesmcq_u8(vaeseq_u8(b1, k));
            b2 = vaesmcq_u8(vaeseq_u8(b2, k));
            b3 = vaesmcq_u8(vaeseq_u8(b3, k));
        }
        uint8x16_t k9 = rk[9], k10 = rk[10];
        vst1q_u8((uint8_t*)(out + pos + 0), veorq_u8(vaeseq_u8(b0, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 2), veorq_u8(vaeseq_u8(b1, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 4), veorq_u8(vaeseq_u8(b2, k9), k10));
        vst1q_u8((uint8_t*)(out + pos + 6), veorq_u8(vaeseq_u8(b3, k9), k10));
        pos += 8;
        blk_idx += 4;
    }
    while (pos < n_u64) {
        uint8x16_t b = aes128_enc1_arm64(rk, blk_idx);
        if (pos + 2 <= n_u64) {
            vst1q_u8((uint8_t*)(out + pos), b);
            pos += 2;
        } else {
            out[pos] = lo64(b);
            pos += 1;
        }
        blk_idx += 1;
    }
}
#else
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
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
__attribute__((target("vaes,avx2,aes")))
static void aes128_ctr_range_vaes256(const __m128i rk[11], uint64_t start_offset_u64, uint64_t* out, size_t n_u64) {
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
    __m256i rk256[11];
    for (int r = 0; r < 11; ++r) rk256[r] = _mm256_broadcastsi128_si256(rk[r]);
    while (pos + 16 <= n_u64) {  // 8 blocks (16 uint64 words) across four 256-bit VAES vectors
        __m256i b0 = _mm256_xor_si256(_mm256_set_epi64x(0LL, (long long)(blk_idx + 1), 0LL, (long long)(blk_idx + 0)), rk256[0]);
        __m256i b1 = _mm256_xor_si256(_mm256_set_epi64x(0LL, (long long)(blk_idx + 3), 0LL, (long long)(blk_idx + 2)), rk256[0]);
        __m256i b2 = _mm256_xor_si256(_mm256_set_epi64x(0LL, (long long)(blk_idx + 5), 0LL, (long long)(blk_idx + 4)), rk256[0]);
        __m256i b3 = _mm256_xor_si256(_mm256_set_epi64x(0LL, (long long)(blk_idx + 7), 0LL, (long long)(blk_idx + 6)), rk256[0]);
        for (int r = 1; r < 10; ++r) {
            __m256i kr = rk256[r];
            b0 = _mm256_aesenc_epi128(b0, kr);
            b1 = _mm256_aesenc_epi128(b1, kr);
            b2 = _mm256_aesenc_epi128(b2, kr);
            b3 = _mm256_aesenc_epi128(b3, kr);
        }
        __m256i k10 = rk256[10];
        _mm256_storeu_si256((__m256i*)(out + pos + 0), _mm256_aesenclast_epi128(b0, k10));
        _mm256_storeu_si256((__m256i*)(out + pos + 4), _mm256_aesenclast_epi128(b1, k10));
        _mm256_storeu_si256((__m256i*)(out + pos + 8), _mm256_aesenclast_epi128(b2, k10));
        _mm256_storeu_si256((__m256i*)(out + pos + 12), _mm256_aesenclast_epi128(b3, k10));
        pos += 16;
        blk_idx += 8;
    }
    if (pos < n_u64) {
        aes128_ctr_range(rk, blk_idx << 1, out + pos, n_u64 - pos);
    }
    prix_secure_zero(rk256, sizeof(rk256));
}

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

static inline void aes128_ctr_fill(const __m128i rk[11], int use_vaes, uint64_t off, uint64_t* dst, size_t len) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (use_vaes >= 2) {
        aes128_ctr_range_vaes(rk, off, dst, len);
        return;
    }
    if (use_vaes == 1) {
        aes128_ctr_range_vaes256(rk, off, dst, len);
        return;
    }
#else
    (void)use_vaes;
#endif
    aes128_ctr_range(rk, off, dst, len);
}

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
        if (use_vaes >= 2) {
            aes128_ctr_range_vaes(rk_p, start_offset_u64 + (uint64_t)begin, out + begin, len);
            continue;
        }
        if (use_vaes == 1) {
            aes128_ctr_range_vaes256(rk_p, start_offset_u64 + (uint64_t)begin, out + begin, len);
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

void prix_aes128_ctr_soa_u64(uint64_t seed_lo, uint64_t seed_hi, uint64_t base_offset_u64, uint64_t n_rows,
                             uint64_t row0, uint64_t* out, size_t width, size_t rows) {
    if (!out || width == 0 || rows == 0) return;
    __m128i rk[11];
    aes128_expand_key(_mm_set_epi64x((long long)seed_hi, (long long)seed_lo), rk);
    const int use_vaes = prix_aes_vaes();
    const size_t tile = (size_t)1 << 16;  // words per parallel task (even: block-aligned)
    const size_t chunks_per_row = (rows + tile - 1) / tile;
    const ptrdiff_t total_tasks = (ptrdiff_t)(width * chunks_per_row);
    const __m128i* rk_p = rk;
    const int do_parallel = total_tasks > 1 && (rows > tile || width > tile / rows);
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, total_tasks, do_parallel) {
    for (ptrdiff_t t = _t_beg; t < _t_end; ++t) {
        size_t w = (size_t)t / chunks_per_row;
        size_t c = (size_t)t % chunks_per_row;
        size_t begin = c * tile;
        size_t len = (begin + tile <= rows) ? tile : (rows - begin);
        uint64_t off = base_offset_u64 + (uint64_t)w * n_rows + row0 + (uint64_t)begin;
        uint64_t* dst = out + w * rows + begin;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
        if (use_vaes >= 2) {
            aes128_ctr_range_vaes(rk_p, off, dst, len);
            continue;
        }
        if (use_vaes == 1) {
            aes128_ctr_range_vaes256(rk_p, off, dst, len);
            continue;
        }
#else
        (void)use_vaes;
#endif
        aes128_ctr_range(rk_p, off, dst, len);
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

void prix_aes_set_vaes(int enable) {
    int v = (enable < 0) ? prix_aes_vaes() : (enable ? prix_aes_vaes() : 0);
    __atomic_store_n(&g_fss_vaes, v, __ATOMIC_RELAXED);
}

void prix_aes_init(void) {
    if (__atomic_load_n(&g_fss_vaes, __ATOMIC_RELAXED) < 0) {
        __atomic_store_n(&g_fss_vaes, prix_aes_vaes(), __ATOMIC_RELAXED);
    }
    if (__atomic_load_n(&g_chacha_isa, __ATOMIC_RELAXED) < 0) {
        __atomic_store_n(&g_chacha_isa, prix_chacha12_isa(), __ATOMIC_RELAXED);
    }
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
    return __atomic_load_n(&g_fss_vaes, __ATOMIC_RELAXED) >= 2 ? 1 : 0;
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

// Evaluate one DPF level on 8 contiguous elements (zero-copy, branchless key pointer select),
// keeping 8 independent AES blocks in flight and updating `__m128i s[8]`, `uint8_t t[8]`, `uint8_t acc[8]`.
static inline void dpf_eval_lt_step8_contig(const uint64_t* xv, __m128i* s, uint8_t* t, uint8_t* acc,
                                            const uint64_t* cw_lo_p, const uint64_t* cw_hi_p, int shift,
                                            const __m128i rkL[11], const __m128i rkR[11]) {
    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    const uint64_t bi[8] = {
        (xv[0] >> shift) & 1ULL, (xv[1] >> shift) & 1ULL, (xv[2] >> shift) & 1ULL, (xv[3] >> shift) & 1ULL,
        (xv[4] >> shift) & 1ULL, (xv[5] >> shift) & 1ULL, (xv[6] >> shift) & 1ULL, (xv[7] >> shift) & 1ULL,
    };
    const __m128i* const rks[8] = {
        bi[0] ? rkR : rkL, bi[1] ? rkR : rkL, bi[2] ? rkR : rkL, bi[3] ? rkR : rkL,
        bi[4] ? rkR : rkL, bi[5] ? rkR : rkL, bi[6] ? rkR : rkL, bi[7] ? rkR : rkL,
    };
    __m128i yc[8];
    aes128_mmo8_keys(s, rks, yc);
    for (int u = 0; u < 8; ++u) {
        uint64_t cw_lo = cw_lo_p[u], cw_hi = cw_hi_p[u];
        uint64_t y_lo = lo64(yc[u]);
        uint64_t tu = (uint64_t)t[u];
        uint64_t m = 0ULL - tu;
        __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
        s[u] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                             _mm_and_si128(cw_vec, _mm_set1_epi64x((long long)m)));
        uint64_t tn = (y_lo & 1ULL) ^ (tu & ((cw_lo >> bi[u]) & 1ULL));
        acc[u] ^= (uint8_t)((1ULL - bi[u]) & (tu ^ tn));
        t[u] = (uint8_t)tn;
    }
}

int prix_aes128_dpf_eval_lt(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all, uint64_t* out,
                            size_t m_queries, size_t n_elems, int party_id, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !out) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint8_t t_init = (uint8_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    enum { DPF_BLK = 128 };
    const size_t nb = (n_elems + DPF_BLK - 1) / DPF_BLK;
    const ptrdiff_t total = (ptrdiff_t)(m_queries * nb);
    const __m128i *rkL_p = rkL, *rkR_p = rkR;
    PRIX_PARALLEL_RANGE_BEGIN(_it_beg, _it_end, total, total >= 4 && m_queries * n_elems >= 512) {
    for (ptrdiff_t it = _it_beg; it < _it_end; ++it) {
        size_t q = (size_t)it / nb;
        size_t j0 = ((size_t)it % nb) * DPF_BLK;
        size_t blen = (j0 + DPF_BLK <= n_elems) ? DPF_BLK : (n_elems - j0);
        size_t blen8 = (blen + 7) & ~(size_t)7;
        const uint64_t* x_q = x + q * n_elems;
        uint64_t* out_q = out + q * n_elems;
        uint64_t xv[DPF_BLK];
        _Alignas(16) __m128i s[DPF_BLK];
        uint8_t t[DPF_BLK], acc[DPF_BLK];
        for (size_t u = 0; u < blen; ++u) {
            size_t j = j0 + u;
            xv[u] = x_q[j];
            s[u] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
            t[u] = t_init;
            acc[u] = 0;
        }
        for (size_t u = blen; u < blen8; ++u) {
            xv[u] = 0ULL; s[u] = _mm_setzero_si128(); t[u] = 0; acc[u] = 0;
        }
        for (int lvl = 0; lvl < nbits; ++lvl) {
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lo_lvl = cw_all + (size_t)lvl * 2 * n_elems + j0;
            const uint64_t* cw_hi_lvl = cw_lo_lvl + n_elems;
            size_t u = 0;
            for (; u + 8 <= blen; u += 8) {
                dpf_eval_lt_step8_contig(xv + u, s + u, t + u, acc + u, cw_lo_lvl + u, cw_hi_lvl + u,
                                         shift, rkL_p, rkR_p);
            }
            if (u < blen) {
                uint64_t cwl[8], cwh[8];
                for (size_t k = 0; k < 8; ++k) {
                    size_t off = (u + k < blen) ? (u + k) : (blen - 1);
                    cwl[k] = cw_lo_lvl[off]; cwh[k] = cw_hi_lvl[off];
                }
                dpf_eval_lt_step8_contig(xv + u, s + u, t + u, acc + u, cwl, cwh, shift, rkL_p, rkR_p);
            }
        }
        for (size_t u = 0; u < blen; ++u) out_q[j0 + u] = (uint64_t)(acc[u] & 1U);
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// prix_aes128_dpf_eval_lt at m public points per key with shared-prefix memoization
// (Grotto's path memoizer, Storrier et al. CCS'23): for m_queries <= 64, evaluates 8-element
// tiles in a level-synchronous batched frontier (8-wide AES across active nodes) up to the last
// split level and finishes remaining levels in `dpf_sh_bottom`; larger m_queries fall back to
// per-element sorted DFS memoization. x is (m_queries, n_elems); outputs match
// prix_aes128_dpf_eval_lt bit for bit.
static int cmp_u64_idx(const void* a, const void* b) {
    const uint64_t* x = (const uint64_t*)a;
    const uint64_t* y = (const uint64_t*)b;
    return (x[0] > y[0]) - (x[0] < y[0]);
}

typedef struct {
    uint64_t uz[64];
    uint8_t orig_q[64], split[64], node[64], rep[64];
    uint8_t e_nd[64], e_bi[64];
    uint64_t split_lvls;
    int n_edges;
    int last_split;
} dpf_sh_fr_t;

static inline void dpf_sh_sort(dpf_sh_fr_t* F, const uint64_t* zv, size_t m_q, int nbits) {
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
    F->n_edges = 1;
    F->rep[0] = 0;
    for (size_t i = 1; i < m_q; ++i) {
        const uint64_t d = F->uz[i - 1] ^ F->uz[i];
        if (d) {
            int sp = nbits - 64 + __builtin_clzll(d);
            if (sp < 0) sp = 0;
            if (sp < nbits) {
                F->split[i] = (uint8_t)sp;
                F->split_lvls |= 1ULL << sp;
            } else {
                F->split[i] = (uint8_t)255;
            }
        } else {
            F->split[i] = (uint8_t)255;
        }
        F->node[i] = 0;
    }
    F->last_split = F->split_lvls ? (63 - __builtin_clzll(F->split_lvls)) : -1;
}

static inline void dpf_sh_step_flat(__m128i* s, uint8_t* t, uint8_t* acc, const uint8_t* bi,
                                    const uint64_t* cw_lo, const uint64_t* cw_hi, size_t n_nodes,
                                    const __m128i rkL[11], const __m128i rkR[11]) {
    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    size_t i = 0;
    for (; i + 8 <= n_nodes; i += 8) {
        const uint64_t bv[8] = {
            bi[i + 0], bi[i + 1], bi[i + 2], bi[i + 3], bi[i + 4], bi[i + 5], bi[i + 6], bi[i + 7],
        };
        const __m128i* const rks[8] = {
            bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
            bv[4] ? rkR : rkL, bv[5] ? rkR : rkL, bv[6] ? rkR : rkL, bv[7] ? rkR : rkL,
        };
        __m128i yc[8];
        aes128_mmo8_keys(s + i, rks, yc);
        for (int u = 0; u < 8; ++u) {
            size_t idx = i + (size_t)u;
            uint64_t clo = cw_lo[idx], chi = cw_hi[idx];
            uint64_t y_lo = lo64(yc[u]);
            uint64_t tu = (uint64_t)t[idx];
            uint64_t m = 0ULL - tu;
            __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
            s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                   _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
            uint64_t tn = (y_lo & 1ULL) ^ (tu & ((clo >> bv[u]) & 1ULL));
            acc[idx] ^= (uint8_t)((1ULL - bv[u]) & (tu ^ tn));
            t[idx] = (uint8_t)tn;
        }
    }
    if (i + 4 <= n_nodes) {
        const uint64_t bv[4] = {bi[i + 0], bi[i + 1], bi[i + 2], bi[i + 3]};
        const __m128i* const rks[4] = {
            bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
        };
        __m128i yc[4];
        aes128_mmo4_keys(s + i, rks, yc);
        for (int u = 0; u < 4; ++u) {
            size_t idx = i + (size_t)u;
            uint64_t clo = cw_lo[idx], chi = cw_hi[idx];
            uint64_t y_lo = lo64(yc[u]);
            uint64_t tu = (uint64_t)t[idx];
            uint64_t m = 0ULL - tu;
            __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
            s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                   _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
            uint64_t tn = (y_lo & 1ULL) ^ (tu & ((clo >> bv[u]) & 1ULL));
            acc[idx] ^= (uint8_t)((1ULL - bv[u]) & (tu ^ tn));
            t[idx] = (uint8_t)tn;
        }
        i += 4;
    }
    for (; i < n_nodes; ++i) {
        uint64_t b0 = bi[i];
        __m128i yc = aes128_mmo(s[i], b0 ? rkR : rkL);
        uint64_t clo = cw_lo[i], chi = cw_hi[i];
        uint64_t y_lo = lo64(yc);
        uint64_t tu = (uint64_t)t[i];
        uint64_t m = 0ULL - tu;
        __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
        s[i] = _mm_xor_si128(_mm_and_si128(yc, mask_no2),
                             _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
        uint64_t tn = (y_lo & 1ULL) ^ (tu & ((clo >> b0) & 1ULL));
        acc[i] ^= (uint8_t)((1ULL - b0) & (tu ^ tn));
        t[i] = (uint8_t)tn;
    }
}

static inline void dpf_sh_bottom(__m128i* s, uint8_t* t, uint8_t* acc, const uint64_t* uz, size_t n_nodes,
                                 int start_lvl, int nbits, const uint64_t* cw_lo_u, const uint64_t* cw_hi_u,
                                 const __m128i rkL[11], const __m128i rkR[11]) {
    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    for (int lvl = start_lvl; lvl < nbits; ++lvl) {
        const int shift = nbits - 1 - lvl;
        const uint64_t clo = cw_lo_u[lvl], chi = cw_hi_u[lvl];
        const __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
        const uint64_t tcw_L = clo & 1ULL, tcw_R = (clo >> 1) & 1ULL;
        size_t i = 0;
        for (; i + 8 <= n_nodes; i += 8) {
            const uint64_t bv[8] = {
                (uz[i + 0] >> shift) & 1ULL, (uz[i + 1] >> shift) & 1ULL, (uz[i + 2] >> shift) & 1ULL,
                (uz[i + 3] >> shift) & 1ULL, (uz[i + 4] >> shift) & 1ULL, (uz[i + 5] >> shift) & 1ULL,
                (uz[i + 6] >> shift) & 1ULL, (uz[i + 7] >> shift) & 1ULL,
            };
            const __m128i* const rks[8] = {
                bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
                bv[4] ? rkR : rkL, bv[5] ? rkR : rkL, bv[6] ? rkR : rkL, bv[7] ? rkR : rkL,
            };
            __m128i yc[8];
            aes128_mmo8_keys(s + i, rks, yc);
            for (int u = 0; u < 8; ++u) {
                size_t idx = i + (size_t)u;
                uint64_t y_lo = lo64(yc[u]);
                uint64_t tu = (uint64_t)t[idx];
                uint64_t m = 0ULL - tu;
                s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                       _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
                uint64_t tn = (y_lo & 1ULL) ^ (tu & (bv[u] ? tcw_R : tcw_L));
                acc[idx] ^= (uint8_t)((1ULL - bv[u]) & (tu ^ tn));
                t[idx] = (uint8_t)tn;
            }
        }
        if (i + 4 <= n_nodes) {
            const uint64_t bv[4] = {
                (uz[i + 0] >> shift) & 1ULL, (uz[i + 1] >> shift) & 1ULL,
                (uz[i + 2] >> shift) & 1ULL, (uz[i + 3] >> shift) & 1ULL,
            };
            const __m128i* const rks[4] = {
                bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
            };
            __m128i yc[4];
            aes128_mmo4_keys(s + i, rks, yc);
            for (int u = 0; u < 4; ++u) {
                size_t idx = i + (size_t)u;
                uint64_t y_lo = lo64(yc[u]);
                uint64_t tu = (uint64_t)t[idx];
                uint64_t m = 0ULL - tu;
                s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                       _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
                uint64_t tn = (y_lo & 1ULL) ^ (tu & (bv[u] ? tcw_R : tcw_L));
                acc[idx] ^= (uint8_t)((1ULL - bv[u]) & (tu ^ tn));
                t[idx] = (uint8_t)tn;
            }
            i += 4;
        }
        for (; i < n_nodes; ++i) {
            uint64_t b0 = (uz[i] >> shift) & 1ULL;
            __m128i yc = aes128_mmo(s[i], b0 ? rkR : rkL);
            uint64_t y_lo = lo64(yc);
            uint64_t tu = (uint64_t)t[i];
            uint64_t m = 0ULL - tu;
            s[i] = _mm_xor_si128(_mm_and_si128(yc, mask_no2),
                                 _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
            uint64_t tn = (y_lo & 1ULL) ^ (tu & (b0 ? tcw_R : tcw_L));
            acc[i] ^= (uint8_t)((1ULL - b0) & (tu ^ tn));
            t[i] = (uint8_t)tn;
        }
    }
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
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    if (m_queries <= 64) {
        const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + 7) / 8);
        PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, n_tiles, n_tiles >= 8) {
        for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
            size_t j0 = (size_t)t_idx * 8;
            size_t tile_len = (j0 + 8 <= n_elems) ? 8 : (n_elems - j0);
            uint64_t cw_lo_tile[8][64], cw_hi_tile[8][64];
            for (int lvl = 0; lvl < nbits; ++lvl) {
                const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                for (size_t u = 0; u < tile_len; ++u) {
                    cw_lo_tile[u][lvl] = cw_lvl[j0 + u];
                    cw_hi_tile[u][lvl] = cw_lvl[n_elems + j0 + u];
                }
            }
            dpf_sh_fr_t fr[8];
            _Alignas(16) __m128i s_arr[8][64];
            uint8_t t_arr[8][64], acc_arr[8][64];
            int max_last_split = -1;
            for (size_t u = 0; u < tile_len; ++u) {
                size_t j = j0 + u;
                uint64_t zv[64];
                for (size_t q = 0; q < m_queries; ++q) zv[q] = x[q * n_elems + j] & vmask;
                dpf_sh_sort(&fr[u], zv, m_queries, nbits);
                if (fr[u].last_split > max_last_split) max_last_split = fr[u].last_split;
                s_arr[u][0] = _mm_set_epi64x((long long)s_init[n_elems + j], (long long)(s_init[j] & ~3ULL));
                t_arr[u][0] = (uint8_t)t_init;
                acc_arr[u][0] = 0;
            }
            enum { SH_CAP = 8 * 64 };
            _Alignas(16) __m128i s_flat[SH_CAP];
            uint64_t cw_lo_flat[SH_CAP], cw_hi_flat[SH_CAP];
            uint8_t bi_flat[SH_CAP], t_flat[SH_CAP], acc_flat[SH_CAP];
            size_t u_off[8];
            for (int lvl = 0; lvl <= max_last_split; ++lvl) {
                const int shift = nbits - 1 - lvl;
                size_t tot = 0;
                for (size_t u = 0; u < tile_len; ++u) {
                    dpf_sh_fr_t* F = &fr[u];
                    if (lvl > F->last_split) {
                        u_off[u] = (size_t)-1;
                        continue;
                    }
                    int ne;
                    if ((F->split_lvls >> lvl) & 1ULL) {
                        ne = -1;
                        for (size_t i = 0; i < m_queries; ++i) {
                            ne += (F->split[i] <= lvl);
                            F->e_nd[ne] = F->node[i];
                            F->e_bi[ne] = (uint8_t)((F->uz[i] >> shift) & 1ULL);
                            F->rep[ne] = (uint8_t)i;
                            F->node[i] = (uint8_t)ne;
                        }
                        ++ne;
                        F->n_edges = ne;
                    } else {
                        ne = F->n_edges;
                        for (int e = 0; e < ne; ++e) {
                            F->e_nd[e] = (uint8_t)e;
                            F->e_bi[e] = (uint8_t)((F->uz[F->rep[e]] >> shift) & 1ULL);
                        }
                    }
                    u_off[u] = tot;
                    uint64_t clo = cw_lo_tile[u][lvl], chi = cw_hi_tile[u][lvl];
                    for (int e = 0; e < ne; ++e) {
                        int nd = F->e_nd[e];
                        s_flat[tot] = s_arr[u][nd];
                        t_flat[tot] = t_arr[u][nd];
                        acc_flat[tot] = acc_arr[u][nd];
                        bi_flat[tot] = F->e_bi[e];
                        cw_lo_flat[tot] = clo;
                        cw_hi_flat[tot] = chi;
                        ++tot;
                    }
                }
                dpf_sh_step_flat(s_flat, t_flat, acc_flat, bi_flat, cw_lo_flat, cw_hi_flat, tot, rkL_p, rkR_p);
                for (size_t u = 0; u < tile_len; ++u) {
                    if (u_off[u] == (size_t)-1) continue;
                    size_t off = u_off[u];
                    int ne = fr[u].n_edges;
                    for (int e = 0; e < ne; ++e) {
                        s_arr[u][e] = s_flat[off + (size_t)e];
                        t_arr[u][e] = t_flat[off + (size_t)e];
                        acc_arr[u][e] = acc_flat[off + (size_t)e];
                    }
                }
            }
            uint8_t out_tile[64][8];
            for (size_t u = 0; u < tile_len; ++u) {
                dpf_sh_fr_t* F = &fr[u];
                int start_lvl = F->last_split + 1;
                int ne = F->n_edges;
                if (start_lvl < nbits) {
                    if ((size_t)ne == m_queries) {
                        dpf_sh_bottom(s_arr[u], t_arr[u], acc_arr[u], F->uz, m_queries, start_lvl, nbits,
                                      cw_lo_tile[u], cw_hi_tile[u], rkL_p, rkR_p);
                    } else {
                        uint64_t uz_node[64];
                        for (int e = 0; e < ne; ++e) uz_node[e] = F->uz[F->rep[e]];
                        dpf_sh_bottom(s_arr[u], t_arr[u], acc_arr[u], uz_node, (size_t)ne, start_lvl, nbits,
                                      cw_lo_tile[u], cw_hi_tile[u], rkL_p, rkR_p);
                    }
                }
                for (size_t i = 0; i < m_queries; ++i) {
                    out_tile[F->orig_q[i]][u] = (uint8_t)(acc_arr[u][F->node[i]] & 1U);
                }
            }
            for (size_t q = 0; q < m_queries; ++q) {
                uint64_t* out_q = out + q * n_elems + j0;
                for (size_t u = 0; u < tile_len; ++u) out_q[u] = (uint64_t)out_tile[q][u];
            }
        }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }

    int failed = 0;
    int* failed_p = &failed;
    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_elems, n_elems >= PRIX_OMP_MIN_BATCHES) {
        uint64_t* pts = (uint64_t*)malloc(2 * m_queries * sizeof(uint64_t));
        if (!pts) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }
        uint64_t s_lo[65], s_hi[65], t[65], acc[65];
        if (pts) {
        PRIX_PARALLEL_NEXT_CHUNK(_j_beg, _j_end) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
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
        }
        }
        free(pts);
    } PRIX_PARALLEL_THREAD_END;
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

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
static const uint8_t k_dbl4[16] = {
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F,
    0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF
};

__attribute__((target("vaes,avx512f,avx512vl")))
static void init_vaes_fss_keys(const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11],
                               __m512i KL[11], __m512i KR[11], __m512i KV[11]) {
    for (int r = 0; r < 11; ++r) {
        KL[r] = _mm512_broadcast_i32x4(rkL[r]);
        KR[r] = _mm512_broadcast_i32x4(rkR[r]);
        KV[r] = _mm512_broadcast_i32x4(rkV[r]);
    }
}

__attribute__((target("vaes,avx512f,avx512vl")))
static void dpf_eval_lt_et_vaes_tile(const uint64_t* x_q, const uint64_t* s0_lo_in, const uint64_t* s0_hi_in,
                                     const uint64_t* cw_all, uint64_t* out_q, size_t j0, size_t n_elems,
                                     int d, int nbits, uint64_t t_init,
                                     const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11]) {
    __m512i KL[11], KR[11], KV[11];
    init_vaes_fss_keys(rkL, rkR, rkV, KL, KR, KV);
    const __m512i mask_no2 = _mm512_set_epi64(-1LL, (long long)~3ULL, -1LL, (long long)~3ULL,
                                              -1LL, (long long)~3ULL, -1LL, (long long)~3ULL);
    const __m512i v_or1 = _mm512_set_epi64(0LL, 1LL, 0LL, 1LL, 0LL, 1LL, 0LL, 1LL);

    uint64_t xv[16];
    size_t idx[16];
    _Alignas(64) uint64_t s_buf[32];
    for (int u = 0; u < 16; ++u) {
        size_t j = clamp_idx(j0 + (size_t)u, n_elems);
        idx[u] = j;
        xv[u] = x_q[j];
        s_buf[2 * u + 0] = s0_lo_in[j] & ~3ULL;
        s_buf[2 * u + 1] = s0_hi_in[j];
    }
    __m512i s0 = _mm512_load_si512((const void*)&s_buf[0]);
    __m512i s1 = _mm512_load_si512((const void*)&s_buf[8]);
    __m512i s2 = _mm512_load_si512((const void*)&s_buf[16]);
    __m512i s3 = _mm512_load_si512((const void*)&s_buf[24]);
    __m512i xv0 = _mm512_loadu_si512((const void*)&xv[0]);
    __m512i xv1 = _mm512_loadu_si512((const void*)&xv[8]);
    uint32_t t_bits = t_init ? 0xFFFFU : 0U;
    uint32_t acc_bits = 0U;

    for (int lvl = 0; lvl < d; ++lvl) {
        const int shift = nbits - 1 - lvl;
        const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
        __m512i smask = _mm512_set1_epi64((long long)(1ULL << shift));
        uint32_t bi = (uint32_t)_mm512_test_epi64_mask(xv0, smask) |
                      ((uint32_t)_mm512_test_epi64_mask(xv1, smask) << 8);
        __mmask8 mk0 = k_dbl4[(bi >> 0) & 0xFU];
        __mmask8 mk1 = k_dbl4[(bi >> 4) & 0xFU];
        __mmask8 mk2 = k_dbl4[(bi >> 8) & 0xFU];
        __mmask8 mk3 = k_dbl4[(bi >> 12) & 0xFU];

        __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
        __m512i c1 = _mm512_xor_si512(s1, _mm512_mask_blend_epi64(mk1, KL[0], KR[0]));
        __m512i c2 = _mm512_xor_si512(s2, _mm512_mask_blend_epi64(mk2, KL[0], KR[0]));
        __m512i c3 = _mm512_xor_si512(s3, _mm512_mask_blend_epi64(mk3, KL[0], KR[0]));
        for (int r = 1; r < 10; ++r) {
            __m512i kl = KL[r], kr = KR[r];
            c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, kl, kr));
            c1 = _mm512_aesenc_epi128(c1, _mm512_mask_blend_epi64(mk1, kl, kr));
            c2 = _mm512_aesenc_epi128(c2, _mm512_mask_blend_epi64(mk2, kl, kr));
            c3 = _mm512_aesenc_epi128(c3, _mm512_mask_blend_epi64(mk3, kl, kr));
        }
        c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
        c1 = _mm512_xor_si512(_mm512_aesenclast_epi128(c1, _mm512_mask_blend_epi64(mk1, KL[10], KR[10])), s1);
        c2 = _mm512_xor_si512(_mm512_aesenclast_epi128(c2, _mm512_mask_blend_epi64(mk2, KL[10], KR[10])), s2);
        c3 = _mm512_xor_si512(_mm512_aesenclast_epi128(c3, _mm512_mask_blend_epi64(mk3, KL[10], KR[10])), s3);

        _Alignas(64) uint64_t cw_pack[32];
        uint32_t tcw_bits = 0U;
        for (int u = 0; u < 16; ++u) {
            uint64_t clo = cw_lvl[idx[u]];
            cw_pack[2 * u + 0] = clo & ~3ULL;
            cw_pack[2 * u + 1] = cw_lvl[n_elems + idx[u]];
            tcw_bits |= (uint32_t)((clo >> ((bi >> u) & 1U)) & 1ULL) << u;
        }
        __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
        __mmask8 l1 = _mm512_test_epi64_mask(c1, v_or1);
        __mmask8 l2 = _mm512_test_epi64_mask(c2, v_or1);
        __mmask8 l3 = _mm512_test_epi64_mask(c3, v_or1);
        uint32_t y_bits = ((l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U)) |
                          (((l1 & 1U) | ((l1 >> 1) & 2U) | ((l1 >> 2) & 4U) | ((l1 >> 3) & 8U)) << 4) |
                          (((l2 & 1U) | ((l2 >> 1) & 2U) | ((l2 >> 2) & 4U) | ((l2 >> 3) & 8U)) << 8) |
                          (((l3 & 1U) | ((l3 >> 1) & 2U) | ((l3 >> 2) & 4U) | ((l3 >> 3) & 8U)) << 12);
        uint32_t tn_bits = y_bits ^ (t_bits & tcw_bits);
        acc_bits ^= (~bi & 0xFFFFU) & (t_bits ^ tn_bits);

        __mmask8 tm0 = k_dbl4[(t_bits >> 0) & 0xFU];
        __mmask8 tm1 = k_dbl4[(t_bits >> 4) & 0xFU];
        __mmask8 tm2 = k_dbl4[(t_bits >> 8) & 0xFU];
        __mmask8 tm3 = k_dbl4[(t_bits >> 12) & 0xFU];
        __m512i ns0 = _mm512_and_si512(c0, mask_no2);
        __m512i ns1 = _mm512_and_si512(c1, mask_no2);
        __m512i ns2 = _mm512_and_si512(c2, mask_no2);
        __m512i ns3 = _mm512_and_si512(c3, mask_no2);
        s0 = _mm512_mask_xor_epi64(ns0, tm0, ns0, _mm512_load_si512((const void*)&cw_pack[0]));
        s1 = _mm512_mask_xor_epi64(ns1, tm1, ns1, _mm512_load_si512((const void*)&cw_pack[8]));
        s2 = _mm512_mask_xor_epi64(ns2, tm2, ns2, _mm512_load_si512((const void*)&cw_pack[16]));
        s3 = _mm512_mask_xor_epi64(ns3, tm3, ns3, _mm512_load_si512((const void*)&cw_pack[24]));
        t_bits = tn_bits;
    }

    // Leaf level d: expand 16 seeds with KV in 4 ZMMs.
    __m512i v0 = _mm512_xor_si512(s0, KV[0]), v1 = _mm512_xor_si512(s1, KV[0]);
    __m512i v2 = _mm512_xor_si512(s2, KV[0]), v3 = _mm512_xor_si512(s3, KV[0]);
    for (int r = 1; r < 10; ++r) {
        __m512i kv = KV[r];
        v0 = _mm512_aesenc_epi128(v0, kv); v1 = _mm512_aesenc_epi128(v1, kv);
        v2 = _mm512_aesenc_epi128(v2, kv); v3 = _mm512_aesenc_epi128(v3, kv);
    }
    _Alignas(64) uint64_t yv[32];
    _mm512_store_si512((void*)&yv[0],  _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), s0));
    _mm512_store_si512((void*)&yv[8],  _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), s1));
    _mm512_store_si512((void*)&yv[16], _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), s2));
    _mm512_store_si512((void*)&yv[24], _mm512_xor_si512(_mm512_aesenclast_epi128(v3, KV[10]), s3));
    const uint64_t* cw_leaf = cw_all + (size_t)d * 2 * n_elems;
    for (int u = 0; u < 16; ++u) {
        if (j0 + (size_t)u < n_elems) {
            uint64_t x_lo = xv[u] & 127ULL;
            uint64_t m = 0ULL - ((uint64_t)((t_bits >> u) & 1U));
            uint64_t u_lo = yv[2 * u + 0] ^ (cw_leaf[idx[u]] & m);
            uint64_t u_hi = yv[2 * u + 1] ^ (cw_leaf[n_elems + idx[u]] & m);
            uint64_t u_word = (x_lo >= 64ULL) ? u_hi : u_lo;
            uint64_t leaf_bit = (u_word >> (x_lo & 63ULL)) & 1ULL;
            out_q[j0 + (size_t)u] = (((uint64_t)((acc_bits >> u) & 1U)) ^ leaf_bit) & 1ULL;
        }
    }
}
#endif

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
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (fss_use_vaes()) {
        const size_t nb16 = (n_elems + 15) / 16;
        const ptrdiff_t total16 = (ptrdiff_t)(m_queries * nb16);
        PRIX_PARALLEL_RANGE_BEGIN(_it_beg, _it_end, total16, total16 >= 16) {
        for (ptrdiff_t it = _it_beg; it < _it_end; ++it) {
            size_t q = (size_t)it / nb16;
            size_t j0 = ((size_t)it % nb16) * 16;
            dpf_eval_lt_et_vaes_tile(x + q * n_elems, s0_lo_in, s0_hi_in, cw_all, out + q * n_elems,
                                     j0, n_elems, d, nbits, t_init, rkL_p, rkR_p, rkV_p);
        }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }
#endif
    enum { DPF_BLK = 128 };
    const size_t nb = (n_elems + DPF_BLK - 1) / DPF_BLK;
    const ptrdiff_t total = (ptrdiff_t)(m_queries * nb);
    PRIX_PARALLEL_RANGE_BEGIN(_it_beg, _it_end, total, total >= 4 && m_queries * n_elems >= 512) {
    for (ptrdiff_t it = _it_beg; it < _it_end; ++it) {
        size_t q = (size_t)it / nb;
        size_t j0 = ((size_t)it % nb) * DPF_BLK;
        size_t blen = (j0 + DPF_BLK <= n_elems) ? DPF_BLK : (n_elems - j0);
        size_t blen8 = (blen + 7) & ~(size_t)7;
        const uint64_t* x_q = x + q * n_elems;
        uint64_t* out_q = out + q * n_elems;
        uint64_t xv[DPF_BLK];
        _Alignas(16) __m128i s[DPF_BLK], yV[DPF_BLK];
        uint8_t t[DPF_BLK], acc[DPF_BLK];
        for (size_t u = 0; u < blen; ++u) {
            size_t j = j0 + u;
            xv[u] = x_q[j];
            s[u] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
            t[u] = (uint8_t)t_init;
            acc[u] = 0;
        }
        for (size_t u = blen; u < blen8; ++u) {
            xv[u] = 0ULL; s[u] = _mm_setzero_si128(); t[u] = 0; acc[u] = 0;
        }
        for (int lvl = 0; lvl < d; ++lvl) {
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lo_lvl = cw_all + (size_t)lvl * 2 * n_elems + j0;
            const uint64_t* cw_hi_lvl = cw_lo_lvl + n_elems;
            size_t u = 0;
            for (; u + 8 <= blen; u += 8) {
                dpf_eval_lt_step8_contig(xv + u, s + u, t + u, acc + u, cw_lo_lvl + u, cw_hi_lvl + u,
                                         shift, rkL_p, rkR_p);
            }
            if (u < blen) {
                uint64_t cwl[8], cwh[8];
                for (size_t k = 0; k < 8; ++k) {
                    size_t off = (u + k < blen) ? (u + k) : (blen - 1);
                    cwl[k] = cw_lo_lvl[off]; cwh[k] = cw_hi_lvl[off];
                }
                dpf_eval_lt_step8_contig(xv + u, s + u, t + u, acc + u, cwl, cwh, shift, rkL_p, rkR_p);
            }
        }
        // Leaf level d: expand L1-resident block seeds with rkV in same-key batch.
        aes128_mmo_batch(s, blen, rkV_p, yV);
        const uint64_t* cw_leaf_lo = cw_all + (size_t)d * 2 * n_elems + j0;
        const uint64_t* cw_leaf_hi = cw_leaf_lo + n_elems;
        for (size_t u = 0; u < blen; ++u) {
            uint64_t x_lo = xv[u] & 127ULL;
            uint64_t m = 0ULL - (uint64_t)t[u];
            uint64_t u_lo = lo64(yV[u]) ^ (cw_leaf_lo[u] & m);
            uint64_t u_hi = hi64(yV[u]) ^ (cw_leaf_hi[u] & m);
            uint64_t u_word = (x_lo >= 64ULL) ? u_hi : u_lo;
            uint64_t leaf_bit = (u_word >> (x_lo & 63ULL)) & 1ULL;
            out_q[j0 + u] = (((uint64_t)acc[u]) ^ leaf_bit) & 1ULL;
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// Arithmetic-output DCF key generation (Boyle et al. 2021, beta = 1) with 3-bit early-terminated
// 8-word leaf `g_cw` (cw_lvls = max(0, nbits - 3)), 4 elements per iteration.
int prix_aes128_dcf_gen_arith(const uint64_t* alpha, const uint64_t* k0_in, const uint64_t* k1_in, uint64_t* cw_out,
                              int64_t* v_cw_out, int64_t* g_cw_out, size_t n, int nbits) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n == 0) return 0;
    const int cw_lvls = (nbits > 3) ? (nbits - 3) : 0;
    if (!alpha || !k0_in || !k1_in || !g_cw_out) return -2;
    if (cw_lvls > 0 && (!cw_out || !v_cw_out)) return -2;
    const int rem = nbits - cw_lvls;
    const uint64_t leaf_mask = (1ULL << rem) - 1ULL;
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
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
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
        // 3-bit early-terminated leaf: 4 AES blocks per seed (pair = 0..3 -> 8 uint64 words).
        __m128i x_lf[8], y_lf[4][8];
        for (uint64_t pair = 0; pair < 4; ++pair) {
            for (int v = 0; v < 8; ++v) {
                x_lf[v] = _mm_set_epi64x((long long)s_hi[v], (long long)(s_lo[v] | pair));
            }
            aes128_mmo8_same_key(x_lf, rkV_p, y_lf[pair]);
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n) {
                const int p = 2 * u, q = 2 * u + 1;
                uint64_t a_lo = a[u] & leaf_mask;
                size_t j = j0 + u;
                for (uint64_t pair = 0; pair < 4; ++pair) {
                    uint64_t d0 = lo64(y_lf[pair][p]) - lo64(y_lf[pair][q]);
                    uint64_t d1 = hi64(y_lf[pair][p]) - hi64(y_lf[pair][q]);
                    uint64_t b0 = 2 * pair, b1 = 2 * pair + 1;
                    uint64_t raw0 = (b0 < a_lo ? 1ULL : 0ULL) - V[u] - d0;
                    uint64_t raw1 = (b1 < a_lo ? 1ULL : 0ULL) - V[u] - d1;
                    g_cw_out[(size_t)b0 * n + j] = (int64_t)sel64(t[q], 0ULL - raw0, raw0);
                    g_cw_out[(size_t)b1 * n + j] = (int64_t)sel64(t[q], 0ULL - raw1, raw1);
                }
            }
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

#ifdef __GNUC__
#define PRIX_PREFETCH(ptr, loc) __builtin_prefetch((const void*)(ptr), 0, (loc))
#else
#define PRIX_PREFETCH(ptr, loc) ((void)0)
#endif

static inline int64_t dcf_eval_arith_finish(
    uint64_t xv_u, uint64_t val, int64_t r_hi_val, int64_t msb_r_val,
    int party_id, int nbits, int trunc_mode) {
    uint64_t carry_u = (party_id == 1) ? (0ULL - val) : val;
    if (trunc_mode == 0) {
        return (int64_t)carry_u;
    }
    uint64_t x_hi = (nbits >= 64) ? 0ULL : (xv_u >> nbits);
    uint64_t tr = ((party_id == 0) ? x_hi : 0ULL) - (uint64_t)r_hi_val - carry_u;
    if (trunc_mode == 2) {
        uint64_t not_msb_mask = (xv_u >> 63) - 1ULL;  // ~0ULL if msb == 0, else 0ULL
        if (nbits < 64) {
            tr += (((uint64_t)msb_r_val & not_msb_mask) << (64 - nbits));
        }
        if (party_id == 0 && nbits <= 62) {
            tr -= (1ULL << (62 - nbits));
        }
    }
    return (int64_t)tr;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
__attribute__((target("vaes,avx512f,avx512vl")))
static void dcf_eval_arith_vaes_tile(const uint64_t* x, const int64_t* r_hi, const int64_t* msb_r,
                                     const uint64_t* s0_lo_in, const uint64_t* s0_hi_in,
                                     const uint64_t* cw_all, const int64_t* v_cw_all, const int64_t* g_cw,
                                     int64_t* out, size_t j0, size_t n_elems, int party_id, int nbits,
                                     int cw_lvls, int trunc_mode,
                                     const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11]) {
    __m512i KL[11], KR[11], KV[11];
    init_vaes_fss_keys(rkL, rkR, rkV, KL, KR, KV);
    const __m512i mask_no2 = _mm512_set_epi64(-1LL, (long long)~3ULL, -1LL, (long long)~3ULL,
                                              -1LL, (long long)~3ULL, -1LL, (long long)~3ULL);
    const __m512i v_or1 = _mm512_set_epi64(0LL, 1LL, 0LL, 1LL, 0LL, 1LL, 0LL, 1LL);
    const uint64_t leaf_mask = (1ULL << (nbits - cw_lvls)) - 1ULL;

    uint64_t xv[16];
    size_t idx[16];
    _Alignas(64) uint64_t s_buf[32];
    for (int u = 0; u < 16; ++u) {
        size_t j = clamp_idx(j0 + (size_t)u, n_elems);
        idx[u] = j;
        xv[u] = x[j];
        s_buf[2 * u + 0] = s0_lo_in[j] & ~3ULL;
        s_buf[2 * u + 1] = s0_hi_in[j];
    }
    __m512i s0 = _mm512_load_si512((const void*)&s_buf[0]);
    __m512i s1 = _mm512_load_si512((const void*)&s_buf[8]);
    __m512i s2 = _mm512_load_si512((const void*)&s_buf[16]);
    __m512i s3 = _mm512_load_si512((const void*)&s_buf[24]);
    __m512i xv0 = _mm512_loadu_si512((const void*)&xv[0]);
    __m512i xv1 = _mm512_loadu_si512((const void*)&xv[8]);
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    uint32_t t_bits = (party_id & 1) ? 0xFFFFU : 0U;

    for (int lvl = 0; lvl < cw_lvls; ++lvl) {
        if (lvl + 1 < cw_lvls) {
            const uint64_t* n_cw_lo = cw_all + (size_t)(lvl + 1) * 2 * n_elems + j0;
            const uint64_t* n_cw_hi = n_cw_lo + n_elems;
            const int64_t* n_vcw = v_cw_all + (size_t)(lvl + 1) * n_elems + j0;
            PRIX_PREFETCH(n_cw_lo, 1);
            PRIX_PREFETCH(n_cw_hi, 1);
            PRIX_PREFETCH(n_vcw, 1);
            if (j0 + 8 < n_elems) {
                PRIX_PREFETCH(n_cw_lo + 8, 1);
                PRIX_PREFETCH(n_cw_hi + 8, 1);
                PRIX_PREFETCH(n_vcw + 8, 1);
            }
        }
        const int shift = nbits - 1 - lvl;
        const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
        const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems;
        __m512i smask = _mm512_set1_epi64((long long)(1ULL << shift));
        uint32_t bi = (uint32_t)_mm512_test_epi64_mask(xv0, smask) |
                      ((uint32_t)_mm512_test_epi64_mask(xv1, smask) << 8);
        __mmask8 mk0 = k_dbl4[(bi >> 0) & 0xFU];
        __mmask8 mk1 = k_dbl4[(bi >> 4) & 0xFU];
        __mmask8 mk2 = k_dbl4[(bi >> 8) & 0xFU];
        __mmask8 mk3 = k_dbl4[(bi >> 12) & 0xFU];

        __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
        __m512i c1 = _mm512_xor_si512(s1, _mm512_mask_blend_epi64(mk1, KL[0], KR[0]));
        __m512i c2 = _mm512_xor_si512(s2, _mm512_mask_blend_epi64(mk2, KL[0], KR[0]));
        __m512i c3 = _mm512_xor_si512(s3, _mm512_mask_blend_epi64(mk3, KL[0], KR[0]));
        __m512i v0 = _mm512_xor_si512(s0, KV[0]);
        __m512i v1 = _mm512_xor_si512(s1, KV[0]);
        __m512i v2 = _mm512_xor_si512(s2, KV[0]);
        __m512i v3 = _mm512_xor_si512(s3, KV[0]);
        for (int r = 1; r < 10; ++r) {
            __m512i kl = KL[r], kr = KR[r], kv = KV[r];
            c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, kl, kr));
            c1 = _mm512_aesenc_epi128(c1, _mm512_mask_blend_epi64(mk1, kl, kr));
            c2 = _mm512_aesenc_epi128(c2, _mm512_mask_blend_epi64(mk2, kl, kr));
            c3 = _mm512_aesenc_epi128(c3, _mm512_mask_blend_epi64(mk3, kl, kr));
            v0 = _mm512_aesenc_epi128(v0, kv);
            v1 = _mm512_aesenc_epi128(v1, kv);
            v2 = _mm512_aesenc_epi128(v2, kv);
            v3 = _mm512_aesenc_epi128(v3, kv);
        }
        c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
        c1 = _mm512_xor_si512(_mm512_aesenclast_epi128(c1, _mm512_mask_blend_epi64(mk1, KL[10], KR[10])), s1);
        c2 = _mm512_xor_si512(_mm512_aesenclast_epi128(c2, _mm512_mask_blend_epi64(mk2, KL[10], KR[10])), s2);
        c3 = _mm512_xor_si512(_mm512_aesenclast_epi128(c3, _mm512_mask_blend_epi64(mk3, KL[10], KR[10])), s3);
        v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), s0);
        v1 = _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), s1);
        v2 = _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), s2);
        v3 = _mm512_xor_si512(_mm512_aesenclast_epi128(v3, KV[10]), s3);

        // Select v_raw = bi ? hi64(v) : lo64(v) for each of the 16 elements into two 8x64-bit vectors.
        __m512i p0 = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
        __m512i p1 = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
        __m512i vlo0 = _mm512_permutex2var_epi64(v0, p0, v1);
        __m512i vhi0 = _mm512_permutex2var_epi64(v0, p1, v1);
        __m512i vlo1 = _mm512_permutex2var_epi64(v2, p0, v3);
        __m512i vhi1 = _mm512_permutex2var_epi64(v2, p1, v3);
        __m512i vr0 = _mm512_mask_blend_epi64((__mmask8)(bi & 0xFFU), vlo0, vhi0);
        __m512i vr1 = _mm512_mask_blend_epi64((__mmask8)(bi >> 8), vlo1, vhi1);

        _Alignas(64) uint64_t cw_pack[32];
        _Alignas(64) int64_t vcw_pack[16];
        uint32_t tcw_bits = 0U;
        for (int u = 0; u < 16; ++u) {
            size_t j = idx[u];
            uint64_t clo = cw_lvl[j];
            cw_pack[2 * u + 0] = clo & ~3ULL;
            cw_pack[2 * u + 1] = cw_lvl[n_elems + j];
            vcw_pack[u] = vcw_lvl[j];
            tcw_bits |= (uint32_t)((clo >> ((bi >> u) & 1U)) & 1ULL) << u;
        }
        acc0 = _mm512_add_epi64(acc0, _mm512_mask_add_epi64(vr0, (__mmask8)(t_bits & 0xFFU), vr0, _mm512_load_si512((const void*)&vcw_pack[0])));
        acc1 = _mm512_add_epi64(acc1, _mm512_mask_add_epi64(vr1, (__mmask8)(t_bits >> 8), vr1, _mm512_load_si512((const void*)&vcw_pack[8])));

        __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
        __mmask8 l1 = _mm512_test_epi64_mask(c1, v_or1);
        __mmask8 l2 = _mm512_test_epi64_mask(c2, v_or1);
        __mmask8 l3 = _mm512_test_epi64_mask(c3, v_or1);
        uint32_t y_bits = ((l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U)) |
                          (((l1 & 1U) | ((l1 >> 1) & 2U) | ((l1 >> 2) & 4U) | ((l1 >> 3) & 8U)) << 4) |
                          (((l2 & 1U) | ((l2 >> 1) & 2U) | ((l2 >> 2) & 4U) | ((l2 >> 3) & 8U)) << 8) |
                          (((l3 & 1U) | ((l3 >> 1) & 2U) | ((l3 >> 2) & 4U) | ((l3 >> 3) & 8U)) << 12);

        __mmask8 tm0 = k_dbl4[(t_bits >> 0) & 0xFU];
        __mmask8 tm1 = k_dbl4[(t_bits >> 4) & 0xFU];
        __mmask8 tm2 = k_dbl4[(t_bits >> 8) & 0xFU];
        __mmask8 tm3 = k_dbl4[(t_bits >> 12) & 0xFU];
        __m512i ns0 = _mm512_and_si512(c0, mask_no2);
        __m512i ns1 = _mm512_and_si512(c1, mask_no2);
        __m512i ns2 = _mm512_and_si512(c2, mask_no2);
        __m512i ns3 = _mm512_and_si512(c3, mask_no2);
        s0 = _mm512_mask_xor_epi64(ns0, tm0, ns0, _mm512_load_si512((const void*)&cw_pack[0]));
        s1 = _mm512_mask_xor_epi64(ns1, tm1, ns1, _mm512_load_si512((const void*)&cw_pack[8]));
        s2 = _mm512_mask_xor_epi64(ns2, tm2, ns2, _mm512_load_si512((const void*)&cw_pack[16]));
        s3 = _mm512_mask_xor_epi64(ns3, tm3, ns3, _mm512_load_si512((const void*)&cw_pack[24]));
        t_bits = y_bits ^ (t_bits & tcw_bits);
    }

    // 3-bit leaf: 1 VAES pass over (s_lo | (x_lo >> 1), s_hi) with KV.
    _Alignas(64) uint64_t xlf_or[32];
    uint64_t xlo_v[16];
    for (int u = 0; u < 16; ++u) {
        xlo_v[u] = xv[u] & leaf_mask;
        xlf_or[2 * u + 0] = xlo_v[u] >> 1;
        xlf_or[2 * u + 1] = 0ULL;
        PRIX_PREFETCH(&g_cw[(size_t)xlo_v[u] * n_elems + idx[u]], 0);
    }
    if (trunc_mode >= 1) {
        PRIX_PREFETCH(r_hi + j0, 0);
        if (trunc_mode == 2) PRIX_PREFETCH(msb_r + j0, 0);
        if (j0 + 8 < n_elems) {
            PRIX_PREFETCH(r_hi + j0 + 8, 0);
            if (trunc_mode == 2) PRIX_PREFETCH(msb_r + j0 + 8, 0);
        }
    }
    __m512i lx0 = _mm512_or_si512(s0, _mm512_load_si512((const void*)&xlf_or[0]));
    __m512i lx1 = _mm512_or_si512(s1, _mm512_load_si512((const void*)&xlf_or[8]));
    __m512i lx2 = _mm512_or_si512(s2, _mm512_load_si512((const void*)&xlf_or[16]));
    __m512i lx3 = _mm512_or_si512(s3, _mm512_load_si512((const void*)&xlf_or[24]));
    __m512i lv0 = _mm512_xor_si512(lx0, KV[0]), lv1 = _mm512_xor_si512(lx1, KV[0]);
    __m512i lv2 = _mm512_xor_si512(lx2, KV[0]), lv3 = _mm512_xor_si512(lx3, KV[0]);
    for (int r = 1; r < 10; ++r) {
        __m512i kv = KV[r];
        lv0 = _mm512_aesenc_epi128(lv0, kv); lv1 = _mm512_aesenc_epi128(lv1, kv);
        lv2 = _mm512_aesenc_epi128(lv2, kv); lv3 = _mm512_aesenc_epi128(lv3, kv);
    }
    _Alignas(64) uint64_t yv[32], acc_arr[16];
    _mm512_store_si512((void*)&yv[0],  _mm512_xor_si512(_mm512_aesenclast_epi128(lv0, KV[10]), lx0));
    _mm512_store_si512((void*)&yv[8],  _mm512_xor_si512(_mm512_aesenclast_epi128(lv1, KV[10]), lx1));
    _mm512_store_si512((void*)&yv[16], _mm512_xor_si512(_mm512_aesenclast_epi128(lv2, KV[10]), lx2));
    _mm512_store_si512((void*)&yv[24], _mm512_xor_si512(_mm512_aesenclast_epi128(lv3, KV[10]), lx3));
    _mm512_store_si512((void*)&acc_arr[0], acc0);
    _mm512_store_si512((void*)&acc_arr[8], acc1);
    for (int u = 0; u < 16; ++u) {
        if (j0 + (size_t)u < n_elems) {
            size_t j = j0 + (size_t)u;
            uint64_t xl = xlo_v[u];
            uint64_t v_leaf = yv[2 * u + (xl & 1ULL)];
            uint64_t g_term = ((uint64_t)g_cw[(size_t)xl * n_elems + j]) & (0ULL - (uint64_t)((t_bits >> u) & 1U));
            uint64_t val = acc_arr[u] + v_leaf + g_term;
            int64_t rhi = (trunc_mode >= 1) ? r_hi[j] : 0;
            int64_t msb = (trunc_mode == 2) ? msb_r[j] : 0;
            out[j] = dcf_eval_arith_finish(xv[u], val, rhi, msb, party_id, nbits, trunc_mode);
        }
    }
}
#endif

static int dcf_eval_arith_impl(const uint64_t* x, const int64_t* r_hi, const int64_t* msb_r,
                               const uint64_t* s_init, const uint64_t* cw_all,
                               const int64_t* v_cw_all, const int64_t* g_cw, int64_t* out, size_t n_elems,
                               int party_id, int nbits, int trunc_mode) {
    if (nbits < 1 || nbits > 64) return -1;
    if (n_elems == 0) return 0;
    const int cw_lvls = (nbits > 3) ? (nbits - 3) : 0;
    if (!x || !s_init || !g_cw || !out) return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    if (trunc_mode >= 1 && !r_hi) return -2;
    if (trunc_mode == 2 && !msb_r) return -2;
    const uint64_t leaf_mask = (1ULL << (nbits - cw_lvls)) - 1ULL;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;
    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (fss_use_vaes()) {
        const ptrdiff_t nb16 = (ptrdiff_t)((n_elems + 15) / 16);
        PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb16, nb16 >= 16) {
        for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
            dcf_eval_arith_vaes_tile(x, r_hi, msb_r, s0_lo_in, s0_hi_in, cw_all, v_cw_all, g_cw, out,
                                     (size_t)b * 16, n_elems, party_id, nbits, cw_lvls, trunc_mode,
                                     rkL_p, rkR_p, rkV_p);
        }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }
#endif
    enum { DCF_BLK = 128 };
    const ptrdiff_t nb = (ptrdiff_t)((n_elems + DCF_BLK - 1) / DCF_BLK);
    PRIX_PARALLEL_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= 4) {
    for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
        size_t j0 = (size_t)b * DCF_BLK;
        size_t blen = (j0 + DCF_BLK <= n_elems) ? DCF_BLK : (n_elems - j0);
        size_t blen4 = (blen + 3) & ~(size_t)3;
        uint64_t xv[DCF_BLK], acc[DCF_BLK];
        _Alignas(16) __m128i s[DCF_BLK], lx[DCF_BLK], ly[DCF_BLK];
        uint8_t t[DCF_BLK];
        for (size_t u = 0; u < blen; ++u) {
            size_t j = j0 + u;
            xv[u] = x[j];
            s[u] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
            t[u] = (uint8_t)t_init;
            acc[u] = 0ULL;
        }
        for (size_t u = blen; u < blen4; ++u) {
            xv[u] = 0ULL; s[u] = _mm_setzero_si128(); t[u] = 0; acc[u] = 0ULL;
        }
        const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
            if (lvl + 1 < cw_lvls) {
                const uint64_t* n_cw_lo = cw_all + (size_t)(lvl + 1) * 2 * n_elems + j0;
                const uint64_t* n_cw_hi = n_cw_lo + n_elems;
                const int64_t* n_vcw = v_cw_all + (size_t)(lvl + 1) * n_elems + j0;
                for (size_t pf = 0; pf < blen; pf += 8) {
                    PRIX_PREFETCH(n_cw_lo + pf, 1);
                    PRIX_PREFETCH(n_cw_hi + pf, 1);
                    PRIX_PREFETCH(n_vcw + pf, 1);
                }
            }
            int shift = nbits - 1 - lvl;
            const uint64_t* cw_lo_lvl = cw_all + (size_t)lvl * 2 * n_elems + j0;
            const uint64_t* cw_hi_lvl = cw_lo_lvl + n_elems;
            const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems + j0;
            for (size_t g = 0; g < blen; g += 4) {
                uint64_t b0 = (xv[g + 0] >> shift) & 1ULL;
                uint64_t b1 = (xv[g + 1] >> shift) & 1ULL;
                uint64_t b2 = (xv[g + 2] >> shift) & 1ULL;
                uint64_t b3 = (xv[g + 3] >> shift) & 1ULL;
                const __m128i* k0 = b0 ? rkR_p : rkL_p;
                const __m128i* k1 = b1 ? rkR_p : rkL_p;
                const __m128i* k2 = b2 ? rkR_p : rkL_p;
                const __m128i* k3 = b3 ? rkR_p : rkL_p;
                __m128i s0 = s[g + 0], s1 = s[g + 1], s2 = s[g + 2], s3 = s[g + 3];
                __m128i c0 = _mm_xor_si128(s0, k0[0]), c1 = _mm_xor_si128(s1, k1[0]);
                __m128i c2 = _mm_xor_si128(s2, k2[0]), c3 = _mm_xor_si128(s3, k3[0]);
                __m128i v0 = _mm_xor_si128(s0, rkV_p[0]), v1 = _mm_xor_si128(s1, rkV_p[0]);
                __m128i v2 = _mm_xor_si128(s2, rkV_p[0]), v3 = _mm_xor_si128(s3, rkV_p[0]);
                for (int r = 1; r < 10; ++r) {
                    __m128i kv = rkV_p[r];
                    c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
                    c2 = _mm_aesenc_si128(c2, k2[r]); c3 = _mm_aesenc_si128(c3, k3[r]);
                    v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
                    v2 = _mm_aesenc_si128(v2, kv);    v3 = _mm_aesenc_si128(v3, kv);
                }
                __m128i kv10 = rkV_p[10];
                __m128i yc[4], yv[4];
                yc[0] = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
                yc[1] = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
                yc[2] = _mm_xor_si128(_mm_aesenclast_si128(c2, k2[10]), s2);
                yc[3] = _mm_xor_si128(_mm_aesenclast_si128(c3, k3[10]), s3);
                yv[0] = _mm_xor_si128(_mm_aesenclast_si128(v0, kv10), s0);
                yv[1] = _mm_xor_si128(_mm_aesenclast_si128(v1, kv10), s1);
                yv[2] = _mm_xor_si128(_mm_aesenclast_si128(v2, kv10), s2);
                yv[3] = _mm_xor_si128(_mm_aesenclast_si128(v3, kv10), s3);
                uint64_t bi[4] = {b0, b1, b2, b3};
                size_t rem = (g + 4 <= blen) ? 4 : (blen - g);
                for (size_t u = 0; u < rem; ++u) {
                    size_t gu = g + u;
                    uint64_t y_lo = lo64(yc[u]);
                    uint64_t v_raw = bi[u] ? hi64(yv[u]) : lo64(yv[u]);
                    uint64_t cw_lo = cw_lo_lvl[gu], cw_hi = cw_hi_lvl[gu];
                    uint64_t tu = (uint64_t)t[gu];
                    uint64_t m = 0ULL - tu;
                    acc[gu] += v_raw + (((uint64_t)vcw_lvl[gu]) & m);
                    __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
                    s[gu] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                          _mm_and_si128(cw_vec, _mm_set1_epi64x((long long)m)));
                    t[gu] = (uint8_t)((y_lo & 1ULL) ^ (tu & ((cw_lo >> bi[u]) & 1ULL)));
                }
            }
        }
        // 3-bit leaf: same-key AES batch with rkV over the L1-resident block.
        uint64_t x_lo[DCF_BLK];
        for (size_t u = 0; u < blen; ++u) {
            x_lo[u] = xv[u] & leaf_mask;
            lx[u] = _mm_or_si128(s[u], _mm_set_epi64x(0LL, (long long)(x_lo[u] >> 1)));
            PRIX_PREFETCH(&g_cw[(size_t)x_lo[u] * n_elems + j0 + u], 0);
        }
        if (trunc_mode >= 1) {
            for (size_t pf = 0; pf < blen; pf += 8) {
                PRIX_PREFETCH(r_hi + j0 + pf, 0);
                if (trunc_mode == 2) PRIX_PREFETCH(msb_r + j0 + pf, 0);
            }
        }
        aes128_mmo_batch(lx, blen, rkV_p, ly);
        for (size_t u = 0; u < blen; ++u) {
            size_t j = j0 + u;
            uint64_t v_leaf = (x_lo[u] & 1ULL) ? hi64(ly[u]) : lo64(ly[u]);
            uint64_t g_term = ((uint64_t)g_cw[(size_t)x_lo[u] * n_elems + j]) & (0ULL - (uint64_t)t[u]);
            uint64_t val = acc[u] + v_leaf + g_term;
            int64_t rhi = (trunc_mode >= 1) ? r_hi[j] : 0;
            int64_t msb = (trunc_mode == 2) ? msb_r[j] : 0;
            out[j] = dcf_eval_arith_finish(xv[u], val, rhi, msb, party_id, nbits, trunc_mode);
        }
    }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_aes128_dcf_eval_arith(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all,
                               const int64_t* v_cw_all, const int64_t* g_cw, int64_t* out, size_t n_elems,
                               int party_id, int nbits) {
    return dcf_eval_arith_impl(x, NULL, NULL, s_init, cw_all, v_cw_all, g_cw, out, n_elems, party_id, nbits, 0);
}

int prix_aes128_sigma_tr_eval(const int64_t* x_hat, const int64_t* r_hi, const uint64_t* s_init,
                              const uint64_t* cw_all, const int64_t* v_cw_all, const int64_t* g_cw,
                              int64_t* out, size_t n_elems, int party_id, int nbits) {
    return dcf_eval_arith_impl((const uint64_t*)x_hat, r_hi, NULL, s_init, cw_all, v_cw_all, g_cw, out,
                               n_elems, party_id, nbits, 1);
}

int prix_aes128_sigma_ars_eval(const int64_t* x_hat, const int64_t* r_hi, const int64_t* msb_r,
                               const uint64_t* s_init, const uint64_t* cw_all, const int64_t* v_cw_all,
                               const int64_t* g_cw, int64_t* out, size_t n_elems, int party_id, int nbits) {
    return dcf_eval_arith_impl((const uint64_t*)x_hat, r_hi, msb_r, s_init, cw_all, v_cw_all, g_cw, out,
                               n_elems, party_id, nbits, 2);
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

enum { GROTTO_MAX_TILE_W = 128 };

static inline size_t grotto_tile_w(size_t n_elems, size_t two_J) {
    size_t tw = (two_J <= 512) ? GROTTO_MAX_TILE_W
              : ((two_J <= 2048) ? 64 : ((two_J <= 8192) ? 32 : ((two_J <= 65536) ? 16 : 1)));
    if (n_elems <= 1 || tw <= 1) return 1;
    int t_cfg = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);
    if (t_cfg > 1 && n_elems * two_J >= 4096) {
        size_t max_tw = n_elems / (size_t)(2 * t_cfg);
        if (max_tw < 1) max_tw = 1;
        if (tw > max_tw) tw = max_tw;
    }
    if (tw > n_elems) tw = n_elems;
    return tw;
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
    const size_t tile_w = grotto_tile_w(n_elems, two_J);
    const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + tile_w - 1) / tile_w);
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    PRIX_PARALLEL_THREAD_BEGIN(n_tiles, n_elems * two_J >= 4096 && n_tiles >= 2) {
        enum { STACK_J = 1024 };
        _Alignas(16) __m128i tree_s_stk[STACK_J];
        uint8_t tree_t_stk[STACK_J], beta_stk[STACK_J];
        __m128i* tree_s = (two_J <= STACK_J) ? tree_s_stk : (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* tree_t = (two_J <= STACK_J) ? tree_t_stk : (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint8_t* beta = (two_J <= STACK_J) ? beta_stk : (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint8_t* tile_out = (tile_w > 1) ? (uint8_t*)malloc(two_J * tile_w * sizeof(uint8_t)) : NULL;
        uint64_t cw_lo_local[64];
        uint64_t cw_hi_local[64];
        int ok = tree_s && tree_t && beta && (tile_w == 1 || tile_out != NULL);
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        const __m128i clear_low2 = _mm_set_epi64x(-1LL, (long long)(~3ULL));
        if (ok) {
        PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
        for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
            size_t j0 = (size_t)t_idx * tile_w;
            size_t tlen = (j0 + tile_w <= n_elems) ? tile_w : (n_elems - j0);

            for (size_t u = 0; u < tlen; ++u) {
                size_t j = j0 + u;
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
                            for (int v = 0; v < 8; ++v) {
                                uint8_t t_cur = tree_t[m + v];
                                uint8_t t_nr = (uint8_t)(lo64(ys[v]) & 1ULL);
                                __m128i s_next = _mm_and_si128(ys[v], clear_low2);
                                s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                                uint8_t t_next = t_nr ^ (t_cur & t_cw);
                                beta[m + v] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                                tree_s[m + v] = s_next;
                                tree_t[m + v] = t_next;
                            }
                        }
                        for (; m + 4 <= two_J; m += 4) {
                            __m128i ys[4];
                            aes128_mmo4_same_key(tree_s[m], tree_s[m + 1], tree_s[m + 2], tree_s[m + 3], rk, &ys[0],
                                                 &ys[1], &ys[2], &ys[3]);
                            for (int v = 0; v < 4; ++v) {
                                uint8_t t_cur = tree_t[m + v];
                                uint8_t t_nr = (uint8_t)(lo64(ys[v]) & 1ULL);
                                __m128i s_next = _mm_and_si128(ys[v], clear_low2);
                                s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                                uint8_t t_next = t_nr ^ (t_cur & t_cw);
                                beta[m + v] ^= (uint8_t)(one_minus_zk & (t_cur ^ t_next));
                                tree_s[m + v] = s_next;
                                tree_t[m + v] = t_next;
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
                size_t split = two_J - xj;
                if (tile_w > 1) {
                    uint8_t* dst = tile_out + u;
                    for (size_t i = 0; i < split; ++i) dst[i * tile_w] = tree_t[i + xj];
                    for (size_t i = split; i < two_J; ++i) dst[i * tile_w] = tree_t[i - split];
                } else if (out_is_u8) {
                    uint8_t* out_u8 = (uint8_t*)out_buf;
                    for (size_t i = 0; i < split; ++i) out_u8[i * n_elems + j] = tree_t[i + xj];
                    for (size_t i = split; i < two_J; ++i) out_u8[i * n_elems + j] = tree_t[i - split];
                } else {
                    uint64_t* out_u64 = (uint64_t*)out_buf;
                    for (size_t i = 0; i < split; ++i) out_u64[i * n_elems + j] = (uint64_t)tree_t[i + xj];
                    for (size_t i = split; i < two_J; ++i) out_u64[i * n_elems + j] = (uint64_t)tree_t[i - split];
                }
            }

            if (tile_w > 1) {
                if (out_is_u8) {
                    uint8_t* out_u8 = (uint8_t*)out_buf;
                    for (size_t i = 0; i < two_J; ++i) {
                        memcpy(out_u8 + i * n_elems + j0, tile_out + i * tile_w, tlen);
                    }
                } else {
                    uint64_t* out_u64 = (uint64_t*)out_buf;
                    for (size_t i = 0; i < two_J; ++i) {
                        uint64_t* dst = out_u64 + i * n_elems + j0;
                        const uint8_t* src = tile_out + i * tile_w;
                        for (size_t u = 0; u < tlen; ++u) dst[u] = (uint64_t)src[u];
                    }
                }
            }
        }
        }
        }
        if (two_J > STACK_J) {
            free(tree_s);
            free(tree_t);
            free(beta);
        }
        free(tile_out);
    } PRIX_PARALLEL_THREAD_END;
    return failed ? -3 : 0;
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

static inline void dpf_descend_step_batch(__m128i* s, uint8_t* t, const uint64_t* blk,
                                          const uint64_t* cw_lo_p, const uint64_t* cw_hi_p, size_t n, int shift,
                                          const __m128i rkL[11], const __m128i rkR[11]) {
    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t bv[8] = {
            (blk[i + 0] >> shift) & 1ULL, (blk[i + 1] >> shift) & 1ULL, (blk[i + 2] >> shift) & 1ULL,
            (blk[i + 3] >> shift) & 1ULL, (blk[i + 4] >> shift) & 1ULL, (blk[i + 5] >> shift) & 1ULL,
            (blk[i + 6] >> shift) & 1ULL, (blk[i + 7] >> shift) & 1ULL,
        };
        const __m128i* const rks[8] = {
            bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
            bv[4] ? rkR : rkL, bv[5] ? rkR : rkL, bv[6] ? rkR : rkL, bv[7] ? rkR : rkL,
        };
        __m128i yc[8];
        aes128_mmo8_keys(s + i, rks, yc);
        for (int u = 0; u < 8; ++u) {
            size_t idx = i + (size_t)u;
            uint64_t clo = cw_lo_p[idx], chi = cw_hi_p[idx];
            uint64_t y_lo = lo64(yc[u]);
            uint64_t tu = (uint64_t)t[idx];
            uint64_t m = 0ULL - tu;
            __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
            s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                   _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
            t[idx] = (uint8_t)((y_lo & 1ULL) ^ (tu & ((clo >> bv[u]) & 1ULL)));
        }
    }
    if (i + 4 <= n) {
        const uint64_t bv[4] = {
            (blk[i + 0] >> shift) & 1ULL, (blk[i + 1] >> shift) & 1ULL,
            (blk[i + 2] >> shift) & 1ULL, (blk[i + 3] >> shift) & 1ULL,
        };
        const __m128i* const rks[4] = {
            bv[0] ? rkR : rkL, bv[1] ? rkR : rkL, bv[2] ? rkR : rkL, bv[3] ? rkR : rkL,
        };
        __m128i yc[4];
        aes128_mmo4_keys(s + i, rks, yc);
        for (int u = 0; u < 4; ++u) {
            size_t idx = i + (size_t)u;
            uint64_t clo = cw_lo_p[idx], chi = cw_hi_p[idx];
            uint64_t y_lo = lo64(yc[u]);
            uint64_t tu = (uint64_t)t[idx];
            uint64_t m = 0ULL - tu;
            __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
            s[idx] = _mm_xor_si128(_mm_and_si128(yc[u], mask_no2),
                                   _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
            t[idx] = (uint8_t)((y_lo & 1ULL) ^ (tu & ((clo >> bv[u]) & 1ULL)));
        }
        i += 4;
    }
    for (; i < n; ++i) {
        uint64_t b0 = (blk[i] >> shift) & 1ULL;
        __m128i yc = aes128_mmo(s[i], b0 ? rkR : rkL);
        uint64_t clo = cw_lo_p[i], chi = cw_hi_p[i];
        uint64_t y_lo = lo64(yc);
        uint64_t tu = (uint64_t)t[i];
        uint64_t m = 0ULL - tu;
        __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
        s[i] = _mm_xor_si128(_mm_and_si128(yc, mask_no2),
                             _mm_and_si128(cw_v, _mm_set1_epi64x((long long)m)));
        t[i] = (uint8_t)((y_lo & 1ULL) ^ (tu & ((clo >> b0) & 1ULL)));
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
    const size_t tile_w = grotto_tile_w(n_elems, two_J);
    const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + tile_w - 1) / tile_w);
    int failed = 0;
    int* failed_p = &failed;
    const __m128i *rkL_p = rkL, *rkR_p = rkR;

    PRIX_PARALLEL_THREAD_BEGIN(n_tiles, n_elems * two_J >= 4096 && n_tiles >= 2) {
        enum { STACK_J = 1024 };
        _Alignas(16) __m128i cur_s_stk[STACK_J], next_s_stk[STACK_J], win_s_stk[STACK_J + 1];
        uint8_t cur_t_stk[STACK_J], next_t_stk[STACK_J], P_stk[STACK_J + 1], win_t_stk[STACK_J + 1], beta_stk[STACK_J + 1];
        __m128i* cur_s = (two_J <= STACK_J) ? cur_s_stk : (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* cur_t = (two_J <= STACK_J) ? cur_t_stk : (uint8_t*)malloc(two_J * sizeof(uint8_t));
        __m128i* next_s = (two_J <= STACK_J) ? next_s_stk : (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* next_t = (two_J <= STACK_J) ? next_t_stk : (uint8_t*)malloc(two_J * sizeof(uint8_t));
        __m128i* win_s = (two_J <= STACK_J) ? win_s_stk : (__m128i*)malloc(win_len * sizeof(__m128i));
        uint8_t* P = (two_J <= STACK_J) ? P_stk : (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint8_t* win_t = (two_J <= STACK_J) ? win_t_stk : (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint8_t* beta = (two_J <= STACK_J) ? beta_stk : (uint8_t*)malloc(win_len * sizeof(uint8_t));
        uint8_t* tile_out = (tile_w > 1) ? (uint8_t*)malloc(two_J * tile_w * sizeof(uint8_t)) : NULL;
        uint64_t cw_lo_local[64];
        uint64_t cw_hi_local[64];
        int ok = cur_s && cur_t && next_s && next_t && win_s && P && win_t && beta && (tile_w == 1 || tile_out != NULL);
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        const __m128i clear_low2 = _mm_set_epi64x(-1LL, (long long)(~3ULL));
        if (ok) {
        PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
        for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
            size_t j0 = (size_t)t_idx * tile_w;
            size_t tlen = (j0 + tile_w <= n_elems) ? tile_w : (n_elems - j0);

            _Alignas(16) __m128i s0_t[GROTTO_MAX_TILE_W], s1_t[GROTTO_MAX_TILE_W];
            uint8_t t0_t[GROTTO_MAX_TILE_W], t1_t[GROTTO_MAX_TILE_W];
            uint64_t e_lo_t[GROTTO_MAX_TILE_W], blk0_t[GROTTO_MAX_TILE_W], blk1_t[GROTTO_MAX_TILE_W];
            size_t off_t[GROTTO_MAX_TILE_W];
            uint8_t split_k[GROTTO_MAX_TILE_W];

            for (size_t u = 0; u < tlen; ++u) {
                size_t j = j0 + u;
                uint64_t e = e_val[j] & mask_nb;
                e_lo_t[u] = (j_depth > 0) ? (e & mask_lo) : 0ULL;
                uint64_t e_hi = (j_depth > 0) ? ((j_depth < 64) ? (e >> j_depth) : 0ULL) : e;
                off_t[u] = (size_t)(e_hi & mask_J);
                s0_t[u] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
                t0_t[u] = t_init;
                if (up > 0) {
                    uint64_t b0 = (e_hi >> J) & mask_up;
                    uint64_t b1 = (b0 + 1ULL) & mask_up;
                    blk0_t[u] = b0;
                    blk1_t[u] = b1;
                    uint64_t diff = b0 ^ b1;
                    split_k[u] = (uint8_t)(diff ? (up - 64 + __builtin_clzll(diff)) : up);
                } else {
                    s1_t[u] = s0_t[u];
                    t1_t[u] = t0_t[u];
                }
            }

            // Batched top descent over `up` levels with shared `blk0`/`blk1` prefix:
            // `blk0` and `blk1 = blk0 + 1` share on average `up - 2` top bits, so `s1` only
            // diverges on the last ~2 levels, and all `tlen` elements step in 8-wide batches.
            if (up > 0) {
                uint8_t act[GROTTO_MAX_TILE_W];
                size_t n_act = 0;
                _Alignas(16) __m128i s1_act[GROTTO_MAX_TILE_W];
                uint8_t t1_act[GROTTO_MAX_TILE_W];
                uint64_t blk1_act[GROTTO_MAX_TILE_W], cw_lo_act[GROTTO_MAX_TILE_W], cw_hi_act[GROTTO_MAX_TILE_W];
                for (int k = 0; k < up; ++k) {
                    int sh = up - 1 - k;
                    const uint64_t* cw_lo_lvl = cw_all + (size_t)k * 2 * n_elems + j0;
                    const uint64_t* cw_hi_lvl = cw_lo_lvl + n_elems;
                    for (size_t u = 0; u < tlen; ++u) {
                        if (split_k[u] == (uint8_t)k) {
                            act[n_act] = (uint8_t)u;
                            s1_act[n_act] = s0_t[u];
                            t1_act[n_act] = t0_t[u];
                            blk1_act[n_act] = blk1_t[u];
                            ++n_act;
                        }
                    }
                    dpf_descend_step_batch(s0_t, t0_t, blk0_t, cw_lo_lvl, cw_hi_lvl, tlen, sh, rkL_p, rkR_p);
                    if (n_act > 0) {
                        for (size_t a = 0; a < n_act; ++a) {
                            size_t u = (size_t)act[a];
                            cw_lo_act[a] = cw_lo_lvl[u];
                            cw_hi_act[a] = cw_hi_lvl[u];
                        }
                        dpf_descend_step_batch(s1_act, t1_act, blk1_act, cw_lo_act, cw_hi_act, n_act, sh, rkL_p, rkR_p);
                    }
                }
                for (size_t u = 0; u < tlen; ++u) {
                    s1_t[u] = s0_t[u];
                    t1_t[u] = t0_t[u];
                }
                for (size_t a = 0; a < n_act; ++a) {
                    size_t u = (size_t)act[a];
                    s1_t[u] = s1_act[a];
                    t1_t[u] = t1_act[a];
                }
            }

            for (size_t u = 0; u < tlen; ++u) {
                size_t j = j0 + u;
                for (int lvl = up; lvl < nbits; ++lvl) {
                    const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
                    cw_lo_local[lvl] = cw_lvl[j];
                    cw_hi_local[lvl] = cw_lvl[n_elems + j];
                }

                size_t off = off_t[u];
                uint64_t e_lo = e_lo_t[u];
                dpf_expand_range(lo64(s0_t[u]), hi64(s0_t[u]), t0_t[u], cw_lo_local + up, cw_hi_local + up, J, off,
                                 two_J, rkL_p, rkR_p, cur_s, cur_t, next_s, next_t, win_s, win_t);
                dpf_expand_range(lo64(s1_t[u]), hi64(s1_t[u]), t1_t[u], cw_lo_local + up, cw_hi_local + up, J, 0,
                                 off + 1, rkL_p, rkR_p, cur_s, cur_t, next_s, next_t, win_s + (two_J - off),
                                 win_t + (two_J - off));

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
                        for (int v = 0; v < 8; ++v) {
                            uint8_t t_cur = win_t[m + v];
                            __m128i s_next = _mm_and_si128(yk[v], clear_low2);
                            s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                            uint8_t t_next = (uint8_t)((lo64(yk[v]) & 1ULL) ^ (t_cur & t_cw_keep));
                            // DPF invariant: t_L ^ t_R = t_cur in XOR shares, so going left gives the
                            // right-sibling control bit share `t_cur ^ t_next` with one AES call.
                            beta[m + v] ^= (uint8_t)(one_minus_gor & (t_cur ^ t_next));
                            win_s[m + v] = s_next;
                            win_t[m + v] = t_next;
                        }
                    }
                    for (; m + 4 <= win_len; m += 4) {
                        __m128i yk[4];
                        aes128_mmo4_same_key(win_s[m], win_s[m + 1], win_s[m + 2], win_s[m + 3], rk_keep, &yk[0],
                                             &yk[1], &yk[2], &yk[3]);
                        for (int v = 0; v < 4; ++v) {
                            uint8_t t_cur = win_t[m + v];
                            __m128i s_next = _mm_and_si128(yk[v], clear_low2);
                            s_next = _mm_xor_si128(s_next, _mm_and_si128(cw_vec, _mm_set1_epi64x(-(long long)t_cur)));
                            uint8_t t_next = (uint8_t)((lo64(yk[v]) & 1ULL) ^ (t_cur & t_cw_keep));
                            beta[m + v] ^= (uint8_t)(one_minus_gor & (t_cur ^ t_next));
                            win_s[m + v] = s_next;
                            win_t[m + v] = t_next;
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

                if (tile_w > 1) {
                    uint8_t* dst = tile_out + u;
                    for (size_t i = 0; i < two_J; ++i) {
                        uint8_t B_i = (uint8_t)(beta[i] ^ win_t[i]);
                        uint8_t B_n = (uint8_t)(beta[i + 1] ^ win_t[i + 1]);
                        dst[i * tile_w] = (uint8_t)((B_i ^ P[i + 1] ^ B_n) & 1U);
                    }
                } else if (out_is_u8) {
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

            if (tile_w > 1) {
                if (out_is_u8) {
                    uint8_t* out_u8 = (uint8_t*)out_buf;
                    for (size_t i = 0; i < two_J; ++i) {
                        memcpy(out_u8 + i * n_elems + j0, tile_out + i * tile_w, tlen);
                    }
                } else {
                    uint64_t* out_u64 = (uint64_t*)out_buf;
                    for (size_t i = 0; i < two_J; ++i) {
                        uint64_t* dst = out_u64 + i * n_elems + j0;
                        const uint8_t* src = tile_out + i * tile_w;
                        for (size_t u = 0; u < tlen; ++u) dst[u] = (uint64_t)src[u];
                    }
                }
            }
        }
        }
        }
        if (two_J > STACK_J) {
            free(cur_s);
            free(cur_t);
            free(next_s);
            free(next_t);
            free(win_s);
            free(P);
            free(win_t);
            free(beta);
        }
        free(tile_out);
    } PRIX_PARALLEL_THREAD_END;
    return failed ? -3 : 0;
}

// ------------------------------------------------------------------------------------------
// Vector-payload DCF (Boyle et al. 2021, beta in Z_{2^64}^p, 1 <= p <= 3) & Spline Evaluation
// ------------------------------------------------------------------------------------------

#define PRIX_VDCF_P3_LEAF_TAG 0x56434633ULL

static inline int vdcf_leaf_bits_valid(int nbits, int leaf_bits) {
    return leaf_bits >= 1 && leaf_bits <= 4 && leaf_bits <= nbits;
}

int prix_aes128_vdcf_gen(const uint64_t* alpha, const int64_t* beta, const uint64_t* k0_in, const uint64_t* k1_in,
                         uint64_t* cw_out, int64_t* v_cw_out, int64_t* g_cw_out, size_t n, int nbits, int p,
                         int leaf_bits) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 || !vdcf_leaf_bits_valid(nbits, leaf_bits)) return -1;
    if (n == 0) return 0;
    const int cw_lvls = nbits - leaf_bits;
    const int n_leaves = 1 << leaf_bits;
    if (!alpha || !beta || !k0_in || !k1_in || !g_cw_out) return -2;
    if (cw_lvls > 0 && (!cw_out || !v_cw_out)) return -2;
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
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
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
        // Early-terminated leaf (`leaf_bits` in 1..4, `n_leaves` in {2, 4, 8, 16}).
        __m128i x_lf[8], y_lf[16][8], y_lf3[8][8];
        for (int lb = 0; lb < n_leaves; ++lb) {
            const uint64_t hi_tag = (uint64_t)(lb >> 2);
            const uint64_t lo_tag = (uint64_t)(lb & 3);
            for (int v = 0; v < 8; ++v) {
                x_lf[v] = _mm_set_epi64x((long long)(s_hi[v] ^ hi_tag), (long long)(s_lo[v] | lo_tag));
            }
            aes128_mmo8_same_key(x_lf, rkV_p, y_lf[lb]);
        }
        if (p == 3) {
            for (int pr = 0; pr < (n_leaves >> 1); ++pr) {
                const uint64_t hi_tag = PRIX_VDCF_P3_LEAF_TAG ^ (uint64_t)(pr >> 2);
                const uint64_t lo_tag = (uint64_t)(pr & 3);
                for (int v = 0; v < 8; ++v) {
                    x_lf[v] = _mm_set_epi64x((long long)(s_hi[v] ^ hi_tag), (long long)(s_lo[v] | lo_tag));
                }
                aes128_mmo8_same_key(x_lf, rkV_p, y_lf3[pr]);
            }
        }
        for (int u = 0; u < 4; ++u) {
            if (j0 + u < n) {
                const int p0 = 2 * u, p1 = 2 * u + 1;
                uint64_t a_lo = a[u] & (uint64_t)(n_leaves - 1);
                int64_t* g_u = g_cw_out + (j0 + u) * (size_t)n_leaves * (size_t)p;
                for (int lb = 0; lb < n_leaves; ++lb) {
                    uint64_t lt_m = ((uint64_t)lb < a_lo) ? ~0ULL : 0ULL;
                    for (int c = 0; c < p; ++c) {
                        uint64_t w0, w1;
                        if (c == 0) {
                            w0 = lo64(y_lf[lb][p0]); w1 = lo64(y_lf[lb][p1]);
                        } else if (c == 1) {
                            w0 = hi64(y_lf[lb][p0]); w1 = hi64(y_lf[lb][p1]);
                        } else {
                            int pr = lb >> 1;
                            w0 = (lb & 1) ? hi64(y_lf3[pr][p0]) : lo64(y_lf3[pr][p0]);
                            w1 = (lb & 1) ? hi64(y_lf3[pr][p1]) : lo64(y_lf3[pr][p1]);
                        }
                        uint64_t raw = (lt_m & b_u[u][c]) - V[u][c] - (w0 - w1);
                        g_u[(size_t)lb * (size_t)p + (size_t)c] = (int64_t)sel64(t[p1], 0ULL - raw, raw);
                    }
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
    uint64_t split_lvls;  // bit `l` set: some query starts a new node at level `l` (< cw_lvls)
    int n_edges;
} vdcf_frontier_t;

// Sorts `m_q <= 64` queries ascending. Spline queries `x - start_i mod 2^k` arrive as a rotated
// descending sequence, so reverse and rotate to the minimum first; the insertion sort is then one
// pass for them and still sorts any other input.
static inline void vdcf_frontier_sort(vdcf_frontier_t* F, const uint64_t* zv, size_t m_q, int nbits, int cw_lvls) {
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
    F->split_lvls = (cw_lvls > 0) ? 1ULL : 0ULL;
    F->n_edges = 1;
    F->rep[0] = 0;
    for (size_t i = 1; i < m_q; ++i) {
        const uint64_t d = F->uz[i - 1] ^ F->uz[i];
        // Equal queries (or queries differing only in leaf bits) never split in internal levels.
        if (d) {
            int sp = nbits - 64 + __builtin_clzll(d);
            if (sp < 0) sp = 0;
            if (sp < cw_lvls) {
                F->split[i] = (uint8_t)sp;
                F->split_lvls |= 1ULL << sp;
            } else {
                F->split[i] = (uint8_t)255;
            }
        } else {
            F->split[i] = (uint8_t)255;
        }
        F->node[i] = 0;
    }
}

// Evaluates up to 8 elements' vector DCFs at `m_q <= 64` queries each (`zv[u]`), sharing every
// internal tree node that several queries of an element pass through, then evaluating the
// early-terminated `n_leaves`-way leaf (`leaf_bits` in 1..4).
static void vdcf_eval_frontier_tile(
    uint64_t zv[8][64], size_t m_q, size_t tile_len,
    const uint64_t* s0_lo, const uint64_t* s0_hi, uint64_t t_init,
    uint64_t cw_lo_tile[8][64], uint64_t cw_hi_tile[8][64], int64_t vcw_tile[8][64 * 3],
    const int64_t* gcw, int p, int party_id, int nbits, int leaf_bits,
    const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11],
    uint64_t out_acc[8][64][3]) {
    enum { CAP = 8 * 64 + 8 };
    vdcf_frontier_t fr[8];
    _Alignas(16) uint64_t xC[2][2 * CAP], yC[2][2 * CAP], xV[4 * CAP], yV[4 * CAP];
    size_t v_base[8];
    const size_t vb = (p == 3) ? 2 : 1;
    const int cw_lvls = nbits - leaf_bits;
    const int n_leaves = 1 << leaf_bits;
    const uint64_t leaf_mask = (uint64_t)(n_leaves - 1);

    for (size_t u = 0; u < tile_len; ++u) {
        vdcf_frontier_t* F = &fr[u];
        vdcf_frontier_sort(F, zv[u], m_q, nbits, cw_lvls);
        F->slo[0][0] = s0_lo[u] & ~3ULL;
        F->shi[0][0] = s0_hi[u];
        F->t[0][0] = t_init;
        F->acc[0][0][0] = 0ULL; F->acc[0][0][1] = 0ULL; F->acc[0][0][2] = 0ULL;
    }

    for (int lvl = 0; lvl < cw_lvls; ++lvl) {
        const int shift = nbits - 1 - lvl;
        const int cur = lvl & 1, nxt = cur ^ 1;
        size_t n_c[2] = {0, 0}, nV = 0;
        for (size_t u = 0; u < tile_len; ++u) {
            vdcf_frontier_t* F = &fr[u];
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
                if (p == 3) {
                    xV[2 * nV + 2] = slo | 3ULL; xV[2 * nV + 3] = shi;
                }
                nV += vb;
            }
            n_c[0] = nL;
            n_c[1] = nR;
        }
        aes128_mmo_batch((__m128i*)xC[0], n_c[0], rkL, (__m128i*)yC[0]);
        aes128_mmo_batch((__m128i*)xC[1], n_c[1], rkR, (__m128i*)yC[1]);
        aes128_mmo_batch((__m128i*)xV, nV, rkV, (__m128i*)yV);

        for (size_t u = 0; u < tile_len; ++u) {
            vdcf_frontier_t* F = &fr[u];
            const int64_t* corr = vcw_tile[u] + (size_t)lvl * (size_t)p;
            const uint64_t cw_lo = cw_lo_tile[u][lvl];
            const uint64_t cw_hi = cw_hi_tile[u][lvl];
            const uint64_t* yv = yV + 2 * v_base[u];
            const int ne = F->n_edges;
            for (int e = 0; e < ne; ++e, yv += 2 * vb) {
                const int nd = F->e_nd[e];
                const uint64_t bi = F->e_bi[e];
                const uint64_t t = F->t[cur][nd];
                const uint64_t m = 0ULL - t;
                const uint64_t w[3] = {yv[0], yv[1], (p == 3) ? yv[2 + bi] : 0ULL};
                for (int c = 0; c < p; ++c) {
                    F->acc[nxt][e][c] = F->acc[cur][nd][c] + w[c] + (((uint64_t)corr[c]) & m);
                }
                const uint64_t* ys = yC[bi] + 2 * (size_t)F->e_si[e];
                const uint64_t y_lo = ys[0];
                F->slo[nxt][e] = (y_lo & ~3ULL) ^ ((cw_lo & ~3ULL) & m);
                F->shi[nxt][e] = ys[1] ^ (cw_hi & m);
                F->t[nxt][e] = (y_lo & 1ULL) ^ (t & ((cw_lo >> bi) & 1ULL));
            }
        }
    }

    // Leaf stage: evaluate `n_leaves`-way leaf for each query `i = 0 .. m_q - 1`.
    const int cur = cw_lvls & 1;
    size_t nV = 0;
    for (size_t u = 0; u < tile_len; ++u) {
        vdcf_frontier_t* F = &fr[u];
        v_base[u] = nV;
        for (size_t i = 0; i < m_q; ++i) {
            const int nd = (cw_lvls > 0) ? (int)F->node[i] : 0;
            const uint64_t lb = F->uz[i] & leaf_mask;
            const uint64_t slo = F->slo[cur][nd], shi = F->shi[cur][nd];
            xV[2 * nV] = slo | (lb & 3ULL); xV[2 * nV + 1] = shi ^ (lb >> 2);
            if (p == 3) {
                const uint64_t pr = lb >> 1;
                xV[2 * nV + 2] = slo | (pr & 3ULL);
                xV[2 * nV + 3] = shi ^ PRIX_VDCF_P3_LEAF_TAG ^ (pr >> 2);
            }
            nV += vb;
        }
    }
    aes128_mmo_batch((__m128i*)xV, nV, rkV, (__m128i*)yV);
    for (size_t u = 0; u < tile_len; ++u) {
        vdcf_frontier_t* F = &fr[u];
        const int64_t* g_u = gcw + u * (size_t)n_leaves * (size_t)p;
        const uint64_t* yv = yV + 2 * v_base[u];
        for (size_t i = 0; i < m_q; ++i, yv += 2 * vb) {
            const int nd = (cw_lvls > 0) ? (int)F->node[i] : 0;
            const uint64_t lb = F->uz[i] & leaf_mask;
            const uint64_t m = 0ULL - F->t[cur][nd];
            const int64_t* corr = g_u + lb * (size_t)p;
            const uint64_t w[3] = {yv[0], yv[1], (p == 3) ? yv[2 + (lb & 1ULL)] : 0ULL};
            uint64_t* o = out_acc[u][F->orig_q[i]];
            for (int c = 0; c < p; ++c) {
                uint64_t val = F->acc[cur][nd][c] + w[c] + (((uint64_t)corr[c]) & m);
                o[c] = (party_id == 1) ? (0ULL - val) : val;
            }
        }
    }
}

// ==========================================================================================
// Specialized L1-resident, zero-scatter/gather p == 2 spline evaluation (VAES + AES-NI)
// ==========================================================================================

typedef struct {
    uint64_t uz[64];
    uint8_t orig_q[64], split[64], node[64], rep[64];
    uint8_t e_nd[64], e_bi[64];
    uint64_t split_lvls;
    int n_edges;
    int last_split;
} spline_p2_fr_t;

static inline void spline_p2_sort(spline_p2_fr_t* F, const uint64_t* zv, size_t m_q, int nbits, int cw_lvls) {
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
    const size_t m_pad = (m_q + 7ULL) & ~7ULL;
    for (size_t i = m_q; i < m_pad; ++i) F->uz[i] = 0ULL;
    F->split[0] = 0;
    F->node[0] = 0;
    F->split_lvls = (cw_lvls > 0) ? 1ULL : 0ULL;
    F->n_edges = 1;
    F->rep[0] = 0;
    for (size_t i = 1; i < m_q; ++i) {
        const uint64_t d = F->uz[i - 1] ^ F->uz[i];
        if (d) {
            int sp = nbits - 64 + __builtin_clzll(d);
            if (sp < 0) sp = 0;
            if (sp < cw_lvls) {
                F->split[i] = (uint8_t)sp;
                F->split_lvls |= 1ULL << sp;
            } else {
                F->split[i] = (uint8_t)255;
            }
        } else {
            F->split[i] = (uint8_t)255;
        }
        F->node[i] = 0;
    }
    F->last_split = F->split_lvls ? (63 - __builtin_clzll(F->split_lvls)) : -1;
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
// Process a flat batch of `n_nodes` (rounded to 4) p == 2 child+value AES transitions in VAES.
__attribute__((target("vaes,avx512f,avx512vl")))
static void spline_p2_vaes_step_flat(
    __m128i* s_flat, __m128i* acc_flat, const uint8_t* bi_flat, uint8_t* t_flat,
    const __m128i* cw_flat, const __m128i* vcw_flat, const uint8_t* tcw_flat,
    size_t n_nodes, const __m512i KL[11], const __m512i KR[11], const __m512i KV[11]) {
    const __m512i mask_no2 = _mm512_set_epi64(-1LL, (long long)~3ULL, -1LL, (long long)~3ULL,
                                              -1LL, (long long)~3ULL, -1LL, (long long)~3ULL);
    const __m512i v_or1 = _mm512_set_epi64(0LL, 1LL, 0LL, 1LL, 0LL, 1LL, 0LL, 1LL);
    const __m512i v_or2 = _mm512_set_epi64(0LL, 2LL, 0LL, 2LL, 0LL, 2LL, 0LL, 2LL);

    size_t i = 0;
    for (; i + 16 <= n_nodes; i += 16) {
        __m512i s0 = _mm512_loadu_si512((const void*)(s_flat + i + 0));
        __m512i s1 = _mm512_loadu_si512((const void*)(s_flat + i + 4));
        __m512i s2 = _mm512_loadu_si512((const void*)(s_flat + i + 8));
        __m512i s3 = _mm512_loadu_si512((const void*)(s_flat + i + 12));
        unsigned b0 = bi_flat[i+0] | (bi_flat[i+1]<<1) | (bi_flat[i+2]<<2) | (bi_flat[i+3]<<3);
        unsigned b1 = bi_flat[i+4] | (bi_flat[i+5]<<1) | (bi_flat[i+6]<<2) | (bi_flat[i+7]<<3);
        unsigned b2 = bi_flat[i+8] | (bi_flat[i+9]<<1) | (bi_flat[i+10]<<2) | (bi_flat[i+11]<<3);
        unsigned b3 = bi_flat[i+12] | (bi_flat[i+13]<<1) | (bi_flat[i+14]<<2) | (bi_flat[i+15]<<3);
        __mmask8 mk0 = k_dbl4[b0], mk1 = k_dbl4[b1], mk2 = k_dbl4[b2], mk3 = k_dbl4[b3];

        __m512i xv0 = _mm512_or_si512(s0, _mm512_mask_blend_epi64(mk0, v_or1, v_or2));
        __m512i xv1 = _mm512_or_si512(s1, _mm512_mask_blend_epi64(mk1, v_or1, v_or2));
        __m512i xv2 = _mm512_or_si512(s2, _mm512_mask_blend_epi64(mk2, v_or1, v_or2));
        __m512i xv3 = _mm512_or_si512(s3, _mm512_mask_blend_epi64(mk3, v_or1, v_or2));

        __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
        __m512i c1 = _mm512_xor_si512(s1, _mm512_mask_blend_epi64(mk1, KL[0], KR[0]));
        __m512i c2 = _mm512_xor_si512(s2, _mm512_mask_blend_epi64(mk2, KL[0], KR[0]));
        __m512i c3 = _mm512_xor_si512(s3, _mm512_mask_blend_epi64(mk3, KL[0], KR[0]));
        __m512i v0 = _mm512_xor_si512(xv0, KV[0]), v1 = _mm512_xor_si512(xv1, KV[0]);
        __m512i v2 = _mm512_xor_si512(xv2, KV[0]), v3 = _mm512_xor_si512(xv3, KV[0]);
        for (int r = 1; r < 10; ++r) {
            __m512i kl = KL[r], kr = KR[r], kv = KV[r];
            c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, kl, kr));
            c1 = _mm512_aesenc_epi128(c1, _mm512_mask_blend_epi64(mk1, kl, kr));
            c2 = _mm512_aesenc_epi128(c2, _mm512_mask_blend_epi64(mk2, kl, kr));
            c3 = _mm512_aesenc_epi128(c3, _mm512_mask_blend_epi64(mk3, kl, kr));
            v0 = _mm512_aesenc_epi128(v0, kv); v1 = _mm512_aesenc_epi128(v1, kv);
            v2 = _mm512_aesenc_epi128(v2, kv); v3 = _mm512_aesenc_epi128(v3, kv);
        }
        c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
        c1 = _mm512_xor_si512(_mm512_aesenclast_epi128(c1, _mm512_mask_blend_epi64(mk1, KL[10], KR[10])), s1);
        c2 = _mm512_xor_si512(_mm512_aesenclast_epi128(c2, _mm512_mask_blend_epi64(mk2, KL[10], KR[10])), s2);
        c3 = _mm512_xor_si512(_mm512_aesenclast_epi128(c3, _mm512_mask_blend_epi64(mk3, KL[10], KR[10])), s3);
        v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
        v1 = _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), xv1);
        v2 = _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), xv2);
        v3 = _mm512_xor_si512(_mm512_aesenclast_epi128(v3, KV[10]), xv3);

        unsigned t0 = t_flat[i+0] | (t_flat[i+1]<<1) | (t_flat[i+2]<<2) | (t_flat[i+3]<<3);
        unsigned t1 = t_flat[i+4] | (t_flat[i+5]<<1) | (t_flat[i+6]<<2) | (t_flat[i+7]<<3);
        unsigned t2 = t_flat[i+8] | (t_flat[i+9]<<1) | (t_flat[i+10]<<2) | (t_flat[i+11]<<3);
        unsigned t3 = t_flat[i+12] | (t_flat[i+13]<<1) | (t_flat[i+14]<<2) | (t_flat[i+15]<<3);
        __mmask8 tm0 = k_dbl4[t0], tm1 = k_dbl4[t1], tm2 = k_dbl4[t2], tm3 = k_dbl4[t3];

        _mm512_storeu_si512((void*)(acc_flat + i + 0),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc_flat + i + 0)),  _mm512_mask_add_epi64(v0, tm0, v0, _mm512_loadu_si512((const void*)(vcw_flat + i + 0)))));
        _mm512_storeu_si512((void*)(acc_flat + i + 4),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc_flat + i + 4)),  _mm512_mask_add_epi64(v1, tm1, v1, _mm512_loadu_si512((const void*)(vcw_flat + i + 4)))));
        _mm512_storeu_si512((void*)(acc_flat + i + 8),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc_flat + i + 8)),  _mm512_mask_add_epi64(v2, tm2, v2, _mm512_loadu_si512((const void*)(vcw_flat + i + 8)))));
        _mm512_storeu_si512((void*)(acc_flat + i + 12), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc_flat + i + 12)), _mm512_mask_add_epi64(v3, tm3, v3, _mm512_loadu_si512((const void*)(vcw_flat + i + 12)))));

        __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
        __mmask8 l1 = _mm512_test_epi64_mask(c1, v_or1);
        __mmask8 l2 = _mm512_test_epi64_mask(c2, v_or1);
        __mmask8 l3 = _mm512_test_epi64_mask(c3, v_or1);
        unsigned y0 = (l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U);
        unsigned y1 = (l1 & 1U) | ((l1 >> 1) & 2U) | ((l1 >> 2) & 4U) | ((l1 >> 3) & 8U);
        unsigned y2 = (l2 & 1U) | ((l2 >> 1) & 2U) | ((l2 >> 2) & 4U) | ((l2 >> 3) & 8U);
        unsigned y3 = (l3 & 1U) | ((l3 >> 1) & 2U) | ((l3 >> 2) & 4U) | ((l3 >> 3) & 8U);
        unsigned ys[4] = {y0, y1, y2, y3};
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 4; ++k) {
                size_t idx = i + (size_t)g * 4 + (size_t)k;
                t_flat[idx] = (uint8_t)(((ys[g] >> k) & 1U) ^ (t_flat[idx] & tcw_flat[idx]));
            }
        }
        __m512i ns0 = _mm512_and_si512(c0, mask_no2), ns1 = _mm512_and_si512(c1, mask_no2);
        __m512i ns2 = _mm512_and_si512(c2, mask_no2), ns3 = _mm512_and_si512(c3, mask_no2);
        _mm512_storeu_si512((void*)(s_flat + i + 0),  _mm512_mask_xor_epi64(ns0, tm0, ns0, _mm512_loadu_si512((const void*)(cw_flat + i + 0))));
        _mm512_storeu_si512((void*)(s_flat + i + 4),  _mm512_mask_xor_epi64(ns1, tm1, ns1, _mm512_loadu_si512((const void*)(cw_flat + i + 4))));
        _mm512_storeu_si512((void*)(s_flat + i + 8),  _mm512_mask_xor_epi64(ns2, tm2, ns2, _mm512_loadu_si512((const void*)(cw_flat + i + 8))));
        _mm512_storeu_si512((void*)(s_flat + i + 12), _mm512_mask_xor_epi64(ns3, tm3, ns3, _mm512_loadu_si512((const void*)(cw_flat + i + 12))));
    }
    for (; i < n_nodes; i += 4) {
        __m512i s0 = _mm512_loadu_si512((const void*)(s_flat + i));
        unsigned b0 = bi_flat[i+0] | (bi_flat[i+1]<<1) | (bi_flat[i+2]<<2) | (bi_flat[i+3]<<3);
        __mmask8 mk0 = k_dbl4[b0];
        __m512i xv0 = _mm512_or_si512(s0, _mm512_mask_blend_epi64(mk0, v_or1, v_or2));
        __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
        __m512i v0 = _mm512_xor_si512(xv0, KV[0]);
        for (int r = 1; r < 10; ++r) {
            c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[r], KR[r]));
            v0 = _mm512_aesenc_epi128(v0, KV[r]);
        }
        c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
        v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
        unsigned t0 = t_flat[i+0] | (t_flat[i+1]<<1) | (t_flat[i+2]<<2) | (t_flat[i+3]<<3);
        __mmask8 tm0 = k_dbl4[t0];
        _mm512_storeu_si512((void*)(acc_flat + i), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc_flat + i)), _mm512_mask_add_epi64(v0, tm0, v0, _mm512_loadu_si512((const void*)(vcw_flat + i)))));
        __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
        unsigned y0 = (l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U);
        for (int k = 0; k < 4; ++k) {
            t_flat[i + (size_t)k] = (uint8_t)(((y0 >> k) & 1U) ^ (t_flat[i + (size_t)k] & tcw_flat[i + (size_t)k]));
        }
        __m512i ns0 = _mm512_and_si512(c0, mask_no2);
        _mm512_storeu_si512((void*)(s_flat + i), _mm512_mask_xor_epi64(ns0, tm0, ns0, _mm512_loadu_si512((const void*)(cw_flat + i))));
    }
}

__attribute__((target("vaes,avx512f,avx512vl")))
static void spline_p2_bottom_vaes(
    __m128i* s, __m128i* acc, uint8_t* t_arr, const uint64_t* uz,
    size_t m_q, int start_lvl, int cw_lvls, int nbits,
    const uint64_t* cw_lo, const uint64_t* cw_hi, const int64_t* vcw,
    const int64_t* gcw,
    const __m512i KL[11], const __m512i KR[11], const __m512i KV[11]) {

    const __m512i mask_no2 = _mm512_set_epi64(-1LL, (long long)~3ULL, -1LL, (long long)~3ULL,
                                              -1LL, (long long)~3ULL, -1LL, (long long)~3ULL);
    const __m512i v_or1 = _mm512_set_epi64(0LL, 1LL, 0LL, 1LL, 0LL, 1LL, 0LL, 1LL);
    const __m512i v_or2 = _mm512_set_epi64(0LL, 2LL, 0LL, 2LL, 0LL, 2LL, 0LL, 2LL);

    uint64_t t_bits = 0;
    for (size_t i = 0; i < m_q; ++i) t_bits |= ((uint64_t)(t_arr[i] & 1U)) << i;

    const size_t n_uz_z = (m_q + 7) >> 3;
    __m512i uz_z[8];
    for (size_t k = 0; k < n_uz_z; ++k) uz_z[k] = _mm512_loadu_si512((const void*)(uz + k * 8));

    for (int lvl = start_lvl; lvl < cw_lvls; ++lvl) {
        const int shift = nbits - 1 - lvl;
        const uint64_t clo = cw_lo[lvl];
        const uint64_t chi = cw_hi[lvl];
        const uint64_t tcw_L = clo & 1ULL;
        const uint64_t tcw_R = (clo >> 1) & 1ULL;
        const __m512i cw_vec = _mm512_broadcast_i32x4(_mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL)));
        const __m512i vcw_vec = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(vcw + (size_t)lvl * 2)));

        __m512i smask = _mm512_set1_epi64((long long)(1ULL << shift));
        uint64_t bi_bits = 0;
        for (size_t k = 0; k < n_uz_z; ++k) {
            bi_bits |= ((uint64_t)_mm512_test_epi64_mask(uz_z[k], smask)) << (k * 8);
        }

        uint64_t new_t_bits = 0;
        size_t i = 0;
        for (; i + 16 <= m_q; i += 16) {
            __m512i s0 = _mm512_loadu_si512((const void*)(s + i + 0));
            __m512i s1 = _mm512_loadu_si512((const void*)(s + i + 4));
            __m512i s2 = _mm512_loadu_si512((const void*)(s + i + 8));
            __m512i s3 = _mm512_loadu_si512((const void*)(s + i + 12));
            __mmask8 mk0 = k_dbl4[(bi_bits >> (i + 0)) & 0xFU];
            __mmask8 mk1 = k_dbl4[(bi_bits >> (i + 4)) & 0xFU];
            __mmask8 mk2 = k_dbl4[(bi_bits >> (i + 8)) & 0xFU];
            __mmask8 mk3 = k_dbl4[(bi_bits >> (i + 12)) & 0xFU];

            __m512i xv0 = _mm512_or_si512(s0, _mm512_mask_blend_epi64(mk0, v_or1, v_or2));
            __m512i xv1 = _mm512_or_si512(s1, _mm512_mask_blend_epi64(mk1, v_or1, v_or2));
            __m512i xv2 = _mm512_or_si512(s2, _mm512_mask_blend_epi64(mk2, v_or1, v_or2));
            __m512i xv3 = _mm512_or_si512(s3, _mm512_mask_blend_epi64(mk3, v_or1, v_or2));

            __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
            __m512i c1 = _mm512_xor_si512(s1, _mm512_mask_blend_epi64(mk1, KL[0], KR[0]));
            __m512i c2 = _mm512_xor_si512(s2, _mm512_mask_blend_epi64(mk2, KL[0], KR[0]));
            __m512i c3 = _mm512_xor_si512(s3, _mm512_mask_blend_epi64(mk3, KL[0], KR[0]));
            __m512i v0 = _mm512_xor_si512(xv0, KV[0]), v1 = _mm512_xor_si512(xv1, KV[0]);
            __m512i v2 = _mm512_xor_si512(xv2, KV[0]), v3 = _mm512_xor_si512(xv3, KV[0]);
            for (int r = 1; r < 10; ++r) {
                __m512i kl = KL[r], kr = KR[r], kv = KV[r];
                c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, kl, kr));
                c1 = _mm512_aesenc_epi128(c1, _mm512_mask_blend_epi64(mk1, kl, kr));
                c2 = _mm512_aesenc_epi128(c2, _mm512_mask_blend_epi64(mk2, kl, kr));
                c3 = _mm512_aesenc_epi128(c3, _mm512_mask_blend_epi64(mk3, kl, kr));
                v0 = _mm512_aesenc_epi128(v0, kv); v1 = _mm512_aesenc_epi128(v1, kv);
                v2 = _mm512_aesenc_epi128(v2, kv); v3 = _mm512_aesenc_epi128(v3, kv);
            }
            c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
            c1 = _mm512_xor_si512(_mm512_aesenclast_epi128(c1, _mm512_mask_blend_epi64(mk1, KL[10], KR[10])), s1);
            c2 = _mm512_xor_si512(_mm512_aesenclast_epi128(c2, _mm512_mask_blend_epi64(mk2, KL[10], KR[10])), s2);
            c3 = _mm512_xor_si512(_mm512_aesenclast_epi128(c3, _mm512_mask_blend_epi64(mk3, KL[10], KR[10])), s3);
            v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
            v1 = _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), xv1);
            v2 = _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), xv2);
            v3 = _mm512_xor_si512(_mm512_aesenclast_epi128(v3, KV[10]), xv3);

            __mmask8 tm0 = k_dbl4[(t_bits >> (i + 0)) & 0xFU];
            __mmask8 tm1 = k_dbl4[(t_bits >> (i + 4)) & 0xFU];
            __mmask8 tm2 = k_dbl4[(t_bits >> (i + 8)) & 0xFU];
            __mmask8 tm3 = k_dbl4[(t_bits >> (i + 12)) & 0xFU];
            _mm512_storeu_si512((void*)(acc + i + 0),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 0)),  _mm512_mask_add_epi64(v0, tm0, v0, vcw_vec)));
            _mm512_storeu_si512((void*)(acc + i + 4),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 4)),  _mm512_mask_add_epi64(v1, tm1, v1, vcw_vec)));
            _mm512_storeu_si512((void*)(acc + i + 8),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 8)),  _mm512_mask_add_epi64(v2, tm2, v2, vcw_vec)));
            _mm512_storeu_si512((void*)(acc + i + 12), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 12)), _mm512_mask_add_epi64(v3, tm3, v3, vcw_vec)));

            __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
            __mmask8 l1 = _mm512_test_epi64_mask(c1, v_or1);
            __mmask8 l2 = _mm512_test_epi64_mask(c2, v_or1);
            __mmask8 l3 = _mm512_test_epi64_mask(c3, v_or1);
            uint64_t y16 = (uint64_t)(
                ((l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U)) |
                (((l1 & 1U) | ((l1 >> 1) & 2U) | ((l1 >> 2) & 4U) | ((l1 >> 3) & 8U)) << 4) |
                (((l2 & 1U) | ((l2 >> 1) & 2U) | ((l2 >> 2) & 4U) | ((l2 >> 3) & 8U)) << 8) |
                (((l3 & 1U) | ((l3 >> 1) & 2U) | ((l3 >> 2) & 4U) | ((l3 >> 3) & 8U)) << 12));
            uint64_t b16 = (bi_bits >> i) & 0xFFFFULL;
            uint64_t t16 = (t_bits >> i) & 0xFFFFULL;
            uint64_t tcw16 = (tcw_L ? (~b16 & 0xFFFFULL) : 0ULL) | (tcw_R ? b16 : 0ULL);
            new_t_bits |= (y16 ^ (t16 & tcw16)) << i;

            __m512i ns0 = _mm512_and_si512(c0, mask_no2), ns1 = _mm512_and_si512(c1, mask_no2);
            __m512i ns2 = _mm512_and_si512(c2, mask_no2), ns3 = _mm512_and_si512(c3, mask_no2);
            _mm512_storeu_si512((void*)(s + i + 0),  _mm512_mask_xor_epi64(ns0, tm0, ns0, cw_vec));
            _mm512_storeu_si512((void*)(s + i + 4),  _mm512_mask_xor_epi64(ns1, tm1, ns1, cw_vec));
            _mm512_storeu_si512((void*)(s + i + 8),  _mm512_mask_xor_epi64(ns2, tm2, ns2, cw_vec));
            _mm512_storeu_si512((void*)(s + i + 12), _mm512_mask_xor_epi64(ns3, tm3, ns3, cw_vec));
        }
        if (m_q - i > 8) {
            __m512i s0 = _mm512_loadu_si512((const void*)(s + i + 0));
            __m512i s1 = _mm512_loadu_si512((const void*)(s + i + 4));
            __m512i s2 = _mm512_loadu_si512((const void*)(s + i + 8));
            __mmask8 mk0 = k_dbl4[(bi_bits >> (i + 0)) & 0xFU];
            __mmask8 mk1 = k_dbl4[(bi_bits >> (i + 4)) & 0xFU];
            __mmask8 mk2 = k_dbl4[(bi_bits >> (i + 8)) & 0xFU];
            __m512i xv0 = _mm512_or_si512(s0, _mm512_mask_blend_epi64(mk0, v_or1, v_or2));
            __m512i xv1 = _mm512_or_si512(s1, _mm512_mask_blend_epi64(mk1, v_or1, v_or2));
            __m512i xv2 = _mm512_or_si512(s2, _mm512_mask_blend_epi64(mk2, v_or1, v_or2));
            __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
            __m512i c1 = _mm512_xor_si512(s1, _mm512_mask_blend_epi64(mk1, KL[0], KR[0]));
            __m512i c2 = _mm512_xor_si512(s2, _mm512_mask_blend_epi64(mk2, KL[0], KR[0]));
            __m512i v0 = _mm512_xor_si512(xv0, KV[0]), v1 = _mm512_xor_si512(xv1, KV[0]), v2 = _mm512_xor_si512(xv2, KV[0]);
            for (int r = 1; r < 10; ++r) {
                __m512i kl = KL[r], kr = KR[r], kv = KV[r];
                c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, kl, kr));
                c1 = _mm512_aesenc_epi128(c1, _mm512_mask_blend_epi64(mk1, kl, kr));
                c2 = _mm512_aesenc_epi128(c2, _mm512_mask_blend_epi64(mk2, kl, kr));
                v0 = _mm512_aesenc_epi128(v0, kv); v1 = _mm512_aesenc_epi128(v1, kv); v2 = _mm512_aesenc_epi128(v2, kv);
            }
            c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
            c1 = _mm512_xor_si512(_mm512_aesenclast_epi128(c1, _mm512_mask_blend_epi64(mk1, KL[10], KR[10])), s1);
            c2 = _mm512_xor_si512(_mm512_aesenclast_epi128(c2, _mm512_mask_blend_epi64(mk2, KL[10], KR[10])), s2);
            v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
            v1 = _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), xv1);
            v2 = _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), xv2);
            __mmask8 tm0 = k_dbl4[(t_bits >> (i + 0)) & 0xFU];
            __mmask8 tm1 = k_dbl4[(t_bits >> (i + 4)) & 0xFU];
            __mmask8 tm2 = k_dbl4[(t_bits >> (i + 8)) & 0xFU];
            _mm512_storeu_si512((void*)(acc + i + 0), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 0)), _mm512_mask_add_epi64(v0, tm0, v0, vcw_vec)));
            _mm512_storeu_si512((void*)(acc + i + 4), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 4)), _mm512_mask_add_epi64(v1, tm1, v1, vcw_vec)));
            _mm512_storeu_si512((void*)(acc + i + 8), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i + 8)), _mm512_mask_add_epi64(v2, tm2, v2, vcw_vec)));
            __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
            __mmask8 l1 = _mm512_test_epi64_mask(c1, v_or1);
            __mmask8 l2 = _mm512_test_epi64_mask(c2, v_or1);
            uint64_t y12 = (uint64_t)(
                ((l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U)) |
                (((l1 & 1U) | ((l1 >> 1) & 2U) | ((l1 >> 2) & 4U) | ((l1 >> 3) & 8U)) << 4) |
                (((l2 & 1U) | ((l2 >> 1) & 2U) | ((l2 >> 2) & 4U) | ((l2 >> 3) & 8U)) << 8));
            uint64_t b12 = (bi_bits >> i) & 0xFFFULL;
            uint64_t t12 = (t_bits >> i) & 0xFFFULL;
            uint64_t tcw12 = (tcw_L ? (~b12 & 0xFFFULL) : 0ULL) | (tcw_R ? b12 : 0ULL);
            new_t_bits |= (y12 ^ (t12 & tcw12)) << i;
            __m512i ns0 = _mm512_and_si512(c0, mask_no2), ns1 = _mm512_and_si512(c1, mask_no2), ns2 = _mm512_and_si512(c2, mask_no2);
            _mm512_storeu_si512((void*)(s + i + 0), _mm512_mask_xor_epi64(ns0, tm0, ns0, cw_vec));
            _mm512_storeu_si512((void*)(s + i + 4), _mm512_mask_xor_epi64(ns1, tm1, ns1, cw_vec));
            _mm512_storeu_si512((void*)(s + i + 8), _mm512_mask_xor_epi64(ns2, tm2, ns2, cw_vec));
            i += 12;
        }
        for (; i < m_q; i += 4) {
            __m512i s0 = _mm512_loadu_si512((const void*)(s + i));
            unsigned b0 = (unsigned)((bi_bits >> i) & 0xFU);
            __mmask8 mk0 = k_dbl4[b0];
            __m512i xv0 = _mm512_or_si512(s0, _mm512_mask_blend_epi64(mk0, v_or1, v_or2));
            __m512i c0 = _mm512_xor_si512(s0, _mm512_mask_blend_epi64(mk0, KL[0], KR[0]));
            __m512i v0 = _mm512_xor_si512(xv0, KV[0]);
            for (int r = 1; r < 10; ++r) {
                c0 = _mm512_aesenc_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[r], KR[r]));
                v0 = _mm512_aesenc_epi128(v0, KV[r]);
            }
            c0 = _mm512_xor_si512(_mm512_aesenclast_epi128(c0, _mm512_mask_blend_epi64(mk0, KL[10], KR[10])), s0);
            v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
            unsigned t0 = (unsigned)((t_bits >> i) & 0xFU);
            __mmask8 tm0 = k_dbl4[t0];
            _mm512_storeu_si512((void*)(acc + i), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc + i)), _mm512_mask_add_epi64(v0, tm0, v0, vcw_vec)));
            __mmask8 l0 = _mm512_test_epi64_mask(c0, v_or1);
            unsigned y0 = (l0 & 1U) | ((l0 >> 1) & 2U) | ((l0 >> 2) & 4U) | ((l0 >> 3) & 8U);
            unsigned tcw0 = (tcw_L ? (~b0 & 0xFU) : 0U) | (tcw_R ? b0 : 0U);
            new_t_bits |= ((uint64_t)(y0 ^ (t0 & tcw0))) << i;
            __m512i ns0 = _mm512_and_si512(c0, mask_no2);
            _mm512_storeu_si512((void*)(s + i), _mm512_mask_xor_epi64(ns0, tm0, ns0, cw_vec));
        }
        t_bits = new_t_bits;
    }

    // Early-terminated leaf (`leaf_bits` in 1..4): 1 VAES pass on (s_lo | (lb&3), s_hi ^ (lb>>2)) with KV.
    const uint64_t leaf_mask = (uint64_t)((1 << (nbits - cw_lvls)) - 1);
    __m128i lxor_tbl[16];
    for (int lb = 0; lb < 16; ++lb) {
        lxor_tbl[lb] = _mm_set_epi64x((long long)(lb >> 2), (long long)(lb & 3));
    }
    _Alignas(64) __m128i xv_b[16], gv_b[16];
    size_t i = 0;
    for (; i + 16 <= m_q; i += 16) {
        for (int k = 0; k < 16; ++k) {
            uint64_t lb = uz[i + (size_t)k] & leaf_mask;
            xv_b[k] = _mm_xor_si128(s[i + (size_t)k], lxor_tbl[lb]);
            gv_b[k] = _mm_loadu_si128((const __m128i*)(gcw + lb * 2));
        }
        __m512i xv0 = _mm512_load_si512((const void*)(xv_b + 0));
        __m512i xv1 = _mm512_load_si512((const void*)(xv_b + 4));
        __m512i xv2 = _mm512_load_si512((const void*)(xv_b + 8));
        __m512i xv3 = _mm512_load_si512((const void*)(xv_b + 12));
        __m512i v0 = _mm512_xor_si512(xv0, KV[0]), v1 = _mm512_xor_si512(xv1, KV[0]);
        __m512i v2 = _mm512_xor_si512(xv2, KV[0]), v3 = _mm512_xor_si512(xv3, KV[0]);
        for (int r = 1; r < 10; ++r) {
            __m512i kv = KV[r];
            v0 = _mm512_aesenc_epi128(v0, kv); v1 = _mm512_aesenc_epi128(v1, kv);
            v2 = _mm512_aesenc_epi128(v2, kv); v3 = _mm512_aesenc_epi128(v3, kv);
        }
        v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
        v1 = _mm512_xor_si512(_mm512_aesenclast_epi128(v1, KV[10]), xv1);
        v2 = _mm512_xor_si512(_mm512_aesenclast_epi128(v2, KV[10]), xv2);
        v3 = _mm512_xor_si512(_mm512_aesenclast_epi128(v3, KV[10]), xv3);
        __mmask8 tm0 = k_dbl4[(t_bits >> (i+0)) & 0xFU], tm1 = k_dbl4[(t_bits >> (i+4)) & 0xFU];
        __mmask8 tm2 = k_dbl4[(t_bits >> (i+8)) & 0xFU], tm3 = k_dbl4[(t_bits >> (i+12)) & 0xFU];
        __m512i gv0 = _mm512_load_si512((const void*)(gv_b + 0));
        __m512i gv1 = _mm512_load_si512((const void*)(gv_b + 4));
        __m512i gv2 = _mm512_load_si512((const void*)(gv_b + 8));
        __m512i gv3 = _mm512_load_si512((const void*)(gv_b + 12));
        _mm512_storeu_si512((void*)(acc+i+0),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc+i+0)),  _mm512_mask_add_epi64(v0, tm0, v0, gv0)));
        _mm512_storeu_si512((void*)(acc+i+4),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc+i+4)),  _mm512_mask_add_epi64(v1, tm1, v1, gv1)));
        _mm512_storeu_si512((void*)(acc+i+8),  _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc+i+8)),  _mm512_mask_add_epi64(v2, tm2, v2, gv2)));
        _mm512_storeu_si512((void*)(acc+i+12), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc+i+12)), _mm512_mask_add_epi64(v3, tm3, v3, gv3)));
    }
    for (; i < m_q; i += 4) {
        for (int k = 0; k < 4; ++k) {
            size_t idx = (i + (size_t)k < m_q) ? (i + (size_t)k) : i;
            uint64_t lb = uz[idx] & leaf_mask;
            xv_b[k] = _mm_xor_si128(s[idx], lxor_tbl[lb]);
            gv_b[k] = _mm_loadu_si128((const __m128i*)(gcw + lb * 2));
        }
        __m512i xv0 = _mm512_load_si512((const void*)xv_b);
        __m512i v0 = _mm512_xor_si512(xv0, KV[0]);
        for (int r = 1; r < 10; ++r) v0 = _mm512_aesenc_epi128(v0, KV[r]);
        v0 = _mm512_xor_si512(_mm512_aesenclast_epi128(v0, KV[10]), xv0);
        __mmask8 tm0 = k_dbl4[(t_bits >> i) & 0xFU];
        __m512i gv0 = _mm512_load_si512((const void*)gv_b);
        _mm512_storeu_si512((void*)(acc+i), _mm512_add_epi64(_mm512_loadu_si512((const void*)(acc+i)), _mm512_mask_add_epi64(v0, tm0, v0, gv0)));
    }
}
#endif

// Zero-spill AES-NI step over a flat batch of `n_nodes` p == 2 transitions (4-wide + 2-wide tail).
static void spline_p2_aesni_step_flat(
    __m128i* s_flat, __m128i* acc_flat, const uint8_t* bi_flat, uint8_t* t_flat,
    const __m128i* cw_flat, const __m128i* vcw_flat, const uint8_t* tcw_flat,
    size_t n_nodes, const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11]) {
    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    const __m128i or_tbl[2] = { _mm_set_epi64x(0LL, 1LL), _mm_set_epi64x(0LL, 2LL) };

    size_t i = 0;
    for (; i + 4 <= n_nodes; i += 4) {
        uint64_t b0 = bi_flat[i+0], b1 = bi_flat[i+1], b2 = bi_flat[i+2], b3 = bi_flat[i+3];
        const __m128i* k0 = b0 ? rkR : rkL;
        const __m128i* k1 = b1 ? rkR : rkL;
        const __m128i* k2 = b2 ? rkR : rkL;
        const __m128i* k3 = b3 ? rkR : rkL;
        __m128i c0 = _mm_xor_si128(s_flat[i+0], k0[0]), c1 = _mm_xor_si128(s_flat[i+1], k1[0]);
        __m128i c2 = _mm_xor_si128(s_flat[i+2], k2[0]), c3 = _mm_xor_si128(s_flat[i+3], k3[0]);
        __m128i v0 = _mm_xor_si128(_mm_or_si128(s_flat[i+0], or_tbl[b0]), rkV[0]);
        __m128i v1 = _mm_xor_si128(_mm_or_si128(s_flat[i+1], or_tbl[b1]), rkV[0]);
        __m128i v2 = _mm_xor_si128(_mm_or_si128(s_flat[i+2], or_tbl[b2]), rkV[0]);
        __m128i v3 = _mm_xor_si128(_mm_or_si128(s_flat[i+3], or_tbl[b3]), rkV[0]);
        for (int r = 1; r < 10; ++r) {
            __m128i kv = rkV[r];
            c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
            c2 = _mm_aesenc_si128(c2, k2[r]); c3 = _mm_aesenc_si128(c3, k3[r]);
            v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
            v2 = _mm_aesenc_si128(v2, kv);    v3 = _mm_aesenc_si128(v3, kv);
        }
        __m128i kv10 = rkV[10];
        __m128i s0 = s_flat[i+0], s1 = s_flat[i+1], s2 = s_flat[i+2], s3 = s_flat[i+3];
        c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
        c1 = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
        c2 = _mm_xor_si128(_mm_aesenclast_si128(c2, k2[10]), s2);
        c3 = _mm_xor_si128(_mm_aesenclast_si128(c3, k3[10]), s3);
        v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, kv10), _mm_or_si128(s0, or_tbl[b0]));
        v1 = _mm_xor_si128(_mm_aesenclast_si128(v1, kv10), _mm_or_si128(s1, or_tbl[b1]));
        v2 = _mm_xor_si128(_mm_aesenclast_si128(v2, kv10), _mm_or_si128(s2, or_tbl[b2]));
        v3 = _mm_xor_si128(_mm_aesenclast_si128(v3, kv10), _mm_or_si128(s3, or_tbl[b3]));
        __m128i m0 = _mm_set1_epi64x(-(long long)t_flat[i+0]);
        __m128i m1 = _mm_set1_epi64x(-(long long)t_flat[i+1]);
        __m128i m2 = _mm_set1_epi64x(-(long long)t_flat[i+2]);
        __m128i m3 = _mm_set1_epi64x(-(long long)t_flat[i+3]);
        acc_flat[i+0] = _mm_add_epi64(acc_flat[i+0], _mm_add_epi64(v0, _mm_and_si128(vcw_flat[i+0], m0)));
        acc_flat[i+1] = _mm_add_epi64(acc_flat[i+1], _mm_add_epi64(v1, _mm_and_si128(vcw_flat[i+1], m1)));
        acc_flat[i+2] = _mm_add_epi64(acc_flat[i+2], _mm_add_epi64(v2, _mm_and_si128(vcw_flat[i+2], m2)));
        acc_flat[i+3] = _mm_add_epi64(acc_flat[i+3], _mm_add_epi64(v3, _mm_and_si128(vcw_flat[i+3], m3)));
        t_flat[i+0] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_flat[i+0] & tcw_flat[i+0]));
        t_flat[i+1] = (uint8_t)((lo64(c1) & 1ULL) ^ (t_flat[i+1] & tcw_flat[i+1]));
        t_flat[i+2] = (uint8_t)((lo64(c2) & 1ULL) ^ (t_flat[i+2] & tcw_flat[i+2]));
        t_flat[i+3] = (uint8_t)((lo64(c3) & 1ULL) ^ (t_flat[i+3] & tcw_flat[i+3]));
        s_flat[i+0] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_flat[i+0], m0));
        s_flat[i+1] = _mm_xor_si128(_mm_and_si128(c1, mask_no2), _mm_and_si128(cw_flat[i+1], m1));
        s_flat[i+2] = _mm_xor_si128(_mm_and_si128(c2, mask_no2), _mm_and_si128(cw_flat[i+2], m2));
        s_flat[i+3] = _mm_xor_si128(_mm_and_si128(c3, mask_no2), _mm_and_si128(cw_flat[i+3], m3));
    }
    if (i + 2 <= n_nodes) {
        uint64_t b0 = bi_flat[i+0], b1 = bi_flat[i+1];
        const __m128i* k0 = b0 ? rkR : rkL;
        const __m128i* k1 = b1 ? rkR : rkL;
        __m128i s0 = s_flat[i+0], s1 = s_flat[i+1];
        __m128i xv0 = _mm_or_si128(s0, or_tbl[b0]), xv1 = _mm_or_si128(s1, or_tbl[b1]);
        __m128i c0 = _mm_xor_si128(s0, k0[0]), c1 = _mm_xor_si128(s1, k1[0]);
        __m128i v0 = _mm_xor_si128(xv0, rkV[0]), v1 = _mm_xor_si128(xv1, rkV[0]);
        for (int r = 1; r < 10; ++r) {
            __m128i kv = rkV[r];
            c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
            v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
        }
        c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
        c1 = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
        v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, rkV[10]), xv0);
        v1 = _mm_xor_si128(_mm_aesenclast_si128(v1, rkV[10]), xv1);
        __m128i m0 = _mm_set1_epi64x(-(long long)t_flat[i+0]);
        __m128i m1 = _mm_set1_epi64x(-(long long)t_flat[i+1]);
        acc_flat[i+0] = _mm_add_epi64(acc_flat[i+0], _mm_add_epi64(v0, _mm_and_si128(vcw_flat[i+0], m0)));
        acc_flat[i+1] = _mm_add_epi64(acc_flat[i+1], _mm_add_epi64(v1, _mm_and_si128(vcw_flat[i+1], m1)));
        t_flat[i+0] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_flat[i+0] & tcw_flat[i+0]));
        t_flat[i+1] = (uint8_t)((lo64(c1) & 1ULL) ^ (t_flat[i+1] & tcw_flat[i+1]));
        s_flat[i+0] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_flat[i+0], m0));
        s_flat[i+1] = _mm_xor_si128(_mm_and_si128(c1, mask_no2), _mm_and_si128(cw_flat[i+1], m1));
        i += 2;
    }
    if (i < n_nodes) {
        uint64_t b0 = bi_flat[i];
        const __m128i* k0 = b0 ? rkR : rkL;
        __m128i s0 = s_flat[i], xv0 = _mm_or_si128(s0, or_tbl[b0]);
        __m128i c0 = _mm_xor_si128(s0, k0[0]), v0 = _mm_xor_si128(xv0, rkV[0]);
        for (int r = 1; r < 10; ++r) { c0 = _mm_aesenc_si128(c0, k0[r]); v0 = _mm_aesenc_si128(v0, rkV[r]); }
        c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
        v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, rkV[10]), xv0);
        __m128i m0 = _mm_set1_epi64x(-(long long)t_flat[i]);
        acc_flat[i] = _mm_add_epi64(acc_flat[i], _mm_add_epi64(v0, _mm_and_si128(vcw_flat[i], m0)));
        t_flat[i] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_flat[i] & tcw_flat[i]));
        s_flat[i] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_flat[i], m0));
    }
}

// Zero-spill AES-NI bottom loop for p == 2 (4-wide + exact 2-wide tail, plus 8-wide rkV leaf).
static void spline_p2_bottom_aesni(
    __m128i* s, __m128i* acc, uint8_t* t_arr, const uint64_t* uz,
    size_t m_q, int start_lvl, int cw_lvls, int nbits,
    const uint64_t* cw_lo, const uint64_t* cw_hi, const int64_t* vcw,
    const int64_t* gcw,
    const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11]) {

    const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
    const __m128i or_tbl[2] = { _mm_set_epi64x(0LL, 1LL), _mm_set_epi64x(0LL, 2LL) };

    for (int lvl = start_lvl; lvl < cw_lvls; ++lvl) {
        const int shift = nbits - 1 - lvl;
        const uint64_t clo = cw_lo[lvl];
        const uint64_t chi = cw_hi[lvl];
        const uint8_t tcw_L = (uint8_t)(clo & 1ULL);
        const uint8_t tcw_R = (uint8_t)((clo >> 1) & 1ULL);
        const __m128i cw_vec = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
        const __m128i vcw_vec = _mm_loadu_si128((const __m128i*)(vcw + (size_t)lvl * 2));

        size_t i = 0;
        for (; i + 4 <= m_q; i += 4) {
            uint64_t b0 = (uz[i + 0] >> shift) & 1ULL;
            uint64_t b1 = (uz[i + 1] >> shift) & 1ULL;
            uint64_t b2 = (uz[i + 2] >> shift) & 1ULL;
            uint64_t b3 = (uz[i + 3] >> shift) & 1ULL;
            const __m128i* k0 = b0 ? rkR : rkL;
            const __m128i* k1 = b1 ? rkR : rkL;
            const __m128i* k2 = b2 ? rkR : rkL;
            const __m128i* k3 = b3 ? rkR : rkL;

            __m128i c0 = _mm_xor_si128(s[i + 0], k0[0]), c1 = _mm_xor_si128(s[i + 1], k1[0]);
            __m128i c2 = _mm_xor_si128(s[i + 2], k2[0]), c3 = _mm_xor_si128(s[i + 3], k3[0]);
            __m128i v0 = _mm_xor_si128(_mm_or_si128(s[i + 0], or_tbl[b0]), rkV[0]);
            __m128i v1 = _mm_xor_si128(_mm_or_si128(s[i + 1], or_tbl[b1]), rkV[0]);
            __m128i v2 = _mm_xor_si128(_mm_or_si128(s[i + 2], or_tbl[b2]), rkV[0]);
            __m128i v3 = _mm_xor_si128(_mm_or_si128(s[i + 3], or_tbl[b3]), rkV[0]);
            for (int r = 1; r < 10; ++r) {
                __m128i kv = rkV[r];
                c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
                c2 = _mm_aesenc_si128(c2, k2[r]); c3 = _mm_aesenc_si128(c3, k3[r]);
                v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
                v2 = _mm_aesenc_si128(v2, kv);    v3 = _mm_aesenc_si128(v3, kv);
            }
            __m128i kv10 = rkV[10];
            __m128i s0 = s[i + 0], s1 = s[i + 1], s2 = s[i + 2], s3 = s[i + 3];
            c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
            c1 = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
            c2 = _mm_xor_si128(_mm_aesenclast_si128(c2, k2[10]), s2);
            c3 = _mm_xor_si128(_mm_aesenclast_si128(c3, k3[10]), s3);
            v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, kv10), _mm_or_si128(s0, or_tbl[b0]));
            v1 = _mm_xor_si128(_mm_aesenclast_si128(v1, kv10), _mm_or_si128(s1, or_tbl[b1]));
            v2 = _mm_xor_si128(_mm_aesenclast_si128(v2, kv10), _mm_or_si128(s2, or_tbl[b2]));
            v3 = _mm_xor_si128(_mm_aesenclast_si128(v3, kv10), _mm_or_si128(s3, or_tbl[b3]));

            __m128i m0 = _mm_set1_epi64x(-(long long)t_arr[i + 0]);
            __m128i m1 = _mm_set1_epi64x(-(long long)t_arr[i + 1]);
            __m128i m2 = _mm_set1_epi64x(-(long long)t_arr[i + 2]);
            __m128i m3 = _mm_set1_epi64x(-(long long)t_arr[i + 3]);
            acc[i + 0] = _mm_add_epi64(acc[i + 0], _mm_add_epi64(v0, _mm_and_si128(vcw_vec, m0)));
            acc[i + 1] = _mm_add_epi64(acc[i + 1], _mm_add_epi64(v1, _mm_and_si128(vcw_vec, m1)));
            acc[i + 2] = _mm_add_epi64(acc[i + 2], _mm_add_epi64(v2, _mm_and_si128(vcw_vec, m2)));
            acc[i + 3] = _mm_add_epi64(acc[i + 3], _mm_add_epi64(v3, _mm_and_si128(vcw_vec, m3)));
            t_arr[i + 0] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_arr[i + 0] & (b0 ? tcw_R : tcw_L)));
            t_arr[i + 1] = (uint8_t)((lo64(c1) & 1ULL) ^ (t_arr[i + 1] & (b1 ? tcw_R : tcw_L)));
            t_arr[i + 2] = (uint8_t)((lo64(c2) & 1ULL) ^ (t_arr[i + 2] & (b2 ? tcw_R : tcw_L)));
            t_arr[i + 3] = (uint8_t)((lo64(c3) & 1ULL) ^ (t_arr[i + 3] & (b3 ? tcw_R : tcw_L)));
            s[i + 0] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_vec, m0));
            s[i + 1] = _mm_xor_si128(_mm_and_si128(c1, mask_no2), _mm_and_si128(cw_vec, m1));
            s[i + 2] = _mm_xor_si128(_mm_and_si128(c2, mask_no2), _mm_and_si128(cw_vec, m2));
            s[i + 3] = _mm_xor_si128(_mm_and_si128(c3, mask_no2), _mm_and_si128(cw_vec, m3));
        }
        if (i + 2 <= m_q) {
            uint64_t b0 = (uz[i + 0] >> shift) & 1ULL, b1 = (uz[i + 1] >> shift) & 1ULL;
            const __m128i* k0 = b0 ? rkR : rkL;
            const __m128i* k1 = b1 ? rkR : rkL;
            __m128i s0 = s[i + 0], s1 = s[i + 1];
            __m128i xv0 = _mm_or_si128(s0, or_tbl[b0]), xv1 = _mm_or_si128(s1, or_tbl[b1]);
            __m128i c0 = _mm_xor_si128(s0, k0[0]), c1 = _mm_xor_si128(s1, k1[0]);
            __m128i v0 = _mm_xor_si128(xv0, rkV[0]), v1 = _mm_xor_si128(xv1, rkV[0]);
            for (int r = 1; r < 10; ++r) {
                __m128i kv = rkV[r];
                c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
                v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
            }
            c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
            c1 = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
            v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, rkV[10]), xv0);
            v1 = _mm_xor_si128(_mm_aesenclast_si128(v1, rkV[10]), xv1);
            __m128i m0 = _mm_set1_epi64x(-(long long)t_arr[i + 0]);
            __m128i m1 = _mm_set1_epi64x(-(long long)t_arr[i + 1]);
            acc[i + 0] = _mm_add_epi64(acc[i + 0], _mm_add_epi64(v0, _mm_and_si128(vcw_vec, m0)));
            acc[i + 1] = _mm_add_epi64(acc[i + 1], _mm_add_epi64(v1, _mm_and_si128(vcw_vec, m1)));
            t_arr[i + 0] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_arr[i + 0] & (b0 ? tcw_R : tcw_L)));
            t_arr[i + 1] = (uint8_t)((lo64(c1) & 1ULL) ^ (t_arr[i + 1] & (b1 ? tcw_R : tcw_L)));
            s[i + 0] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_vec, m0));
            s[i + 1] = _mm_xor_si128(_mm_and_si128(c1, mask_no2), _mm_and_si128(cw_vec, m1));
            i += 2;
        }
        if (i < m_q) {
            uint64_t b0 = (uz[i] >> shift) & 1ULL;
            const __m128i* k0 = b0 ? rkR : rkL;
            __m128i s0 = s[i], xv0 = _mm_or_si128(s0, or_tbl[b0]);
            __m128i c0 = _mm_xor_si128(s0, k0[0]), v0 = _mm_xor_si128(xv0, rkV[0]);
            for (int r = 1; r < 10; ++r) { c0 = _mm_aesenc_si128(c0, k0[r]); v0 = _mm_aesenc_si128(v0, rkV[r]); }
            c0 = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
            v0 = _mm_xor_si128(_mm_aesenclast_si128(v0, rkV[10]), xv0);
            __m128i m0 = _mm_set1_epi64x(-(long long)t_arr[i]);
            acc[i] = _mm_add_epi64(acc[i], _mm_add_epi64(v0, _mm_and_si128(vcw_vec, m0)));
            t_arr[i] = (uint8_t)((lo64(c0) & 1ULL) ^ (t_arr[i] & (b0 ? tcw_R : tcw_L)));
            s[i] = _mm_xor_si128(_mm_and_si128(c0, mask_no2), _mm_and_si128(cw_vec, m0));
        }
    }

    // Early-terminated leaf (`leaf_bits` in 1..4): 8-wide same-key rkV!
    const uint64_t leaf_mask = (uint64_t)((1 << (nbits - cw_lvls)) - 1);
    __m128i lxor_tbl[16];
    for (int lb = 0; lb < 16; ++lb) {
        lxor_tbl[lb] = _mm_set_epi64x((long long)(lb >> 2), (long long)(lb & 3));
    }
    for (size_t i = 0; i < m_q; i += 8) {
        __m128i xv[8], yv[8];
        uint64_t b[8];
        for (int k = 0; k < 8; ++k) {
            size_t idx = (i + (size_t)k < m_q) ? (i + (size_t)k) : i;
            b[k] = uz[idx] & leaf_mask;
            xv[k] = _mm_xor_si128(s[idx], lxor_tbl[b[k]]);
        }
        aes128_mmo8_same_key(xv, rkV, yv);
        for (int k = 0; k < 8 && i + (size_t)k < m_q; ++k) {
            __m128i mk = _mm_set1_epi64x(-(long long)t_arr[i + (size_t)k]);
            __m128i gk = _mm_loadu_si128((const __m128i*)(gcw + b[k] * 2));
            acc[i + (size_t)k] = _mm_add_epi64(acc[i + (size_t)k], _mm_add_epi64(yv[k], _mm_and_si128(gk, mk)));
        }
    }
}

static void spline_eval_p2_fast(
    const int64_t* x_hat, const int64_t* rho_sh, const uint64_t* s_init,
    const uint64_t* cw_all, const int64_t* v_cw_all, const int64_t* g_cw,
    const uint64_t* starts, const int64_t* W, const int64_t* W_lo,
    const int64_t* W_hi, const int64_t* a_last, int64_t* out_y,
    size_t m_starts, size_t n_elems, int party_id, int nbits, int leaf_bits,
    int index_shift, int poly_shift, int poly_nbits,
    const __m128i rkL[11], const __m128i rkR[11], const __m128i rkV[11]) {

    const int cw_lvls = nbits - leaf_bits;  // cw_lvls >= 1 guaranteed by caller
    const size_t n_leaves = (size_t)1ULL << leaf_bits;
    const uint64_t mask = (nbits < 64) ? ((1ULL << nbits) - 1ULL) : ~0ULL;
    const uint64_t p_mask = (poly_nbits < 64) ? ((1ULL << poly_nbits) - 1ULL) : ~0ULL;
    const uint64_t bias_u64 = (poly_shift > 0) ? (1ULL << (poly_shift + poly_nbits - 1)) : 0ULL;
    const uint8_t t_init = (uint8_t)(party_id & 1);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    const int use_vaes = fss_use_vaes();
    __m512i KL[11], KR[11], KV[11];
    if (use_vaes) init_vaes_fss_keys(rkL, rkR, rkV, KL, KR, KV);
#endif
    const ptrdiff_t n_tiles = (ptrdiff_t)((n_elems + 7) / 8);

    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, n_tiles, n_tiles >= 8) {
    for (ptrdiff_t t_idx = _t_beg; t_idx < _t_end; ++t_idx) {
        size_t j0 = (size_t)t_idx * 8;
        size_t tile_len = (j0 + 8 <= n_elems) ? 8 : (n_elems - j0);
        uint64_t cw_lo_tile[8][64], cw_hi_tile[8][64];
        int64_t vcw_tile[8][64 * 2];
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
            const uint64_t* cw_lvl = cw_all + (size_t)lvl * 2 * n_elems;
            const int64_t* vcw_lvl = v_cw_all + (size_t)lvl * n_elems * 2;
            for (size_t u = 0; u < tile_len; ++u) {
                size_t j = j0 + u;
                cw_lo_tile[u][lvl] = cw_lvl[j];
                cw_hi_tile[u][lvl] = cw_lvl[n_elems + j];
                vcw_tile[u][lvl * 2 + 0] = vcw_lvl[j * 2 + 0];
                vcw_tile[u][lvl * 2 + 1] = vcw_lvl[j * 2 + 1];
            }
        }

        uint64_t xk[8], xh_poly[8];
        spline_p2_fr_t fr[8];
        _Alignas(64) __m128i s_arr[8][72], acc_arr[8][72];
        uint8_t t_arr[8][72];
        int max_last_split = -1;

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
            uint64_t zv[64];
            for (size_t k = 0; k < m_starts; ++k) zv[k] = (xk[u] - starts[k]) & mask;
            spline_p2_sort(&fr[u], zv, m_starts, nbits, cw_lvls);
            if (fr[u].last_split > max_last_split) max_last_split = fr[u].last_split;
            s_arr[u][0] = _mm_set_epi64x((long long)s_init[n_elems + j], (long long)(s_init[j] & ~3ULL));
            acc_arr[u][0] = _mm_setzero_si128();
            t_arr[u][0] = t_init;
        }

        // Batched top levels [0 .. max_last_split]: packs live nodes of all 8 elements into one
        // contiguous aligned array so even levels 0..9 (2 nodes/elem -> 16 nodes/tile) saturate
        // VAES (32 blocks in flight) and zero-spill AES-NI (8 blocks in flight)!
        enum { FLAT_CAP = 8 * 64 + 16 };
        _Alignas(64) __m128i s_flat[FLAT_CAP], acc_flat[FLAT_CAP], cw_flat[FLAT_CAP], vcw_flat[FLAT_CAP];
        uint8_t bi_flat[FLAT_CAP], t_flat[FLAT_CAP], tcw_flat[FLAT_CAP];
        size_t u_off[8];

        for (int lvl = 0; lvl <= max_last_split; ++lvl) {
            const int shift = nbits - 1 - lvl;
            size_t tot = 0;
            for (size_t u = 0; u < tile_len; ++u) {
                spline_p2_fr_t* F = &fr[u];
                if (lvl > F->last_split) {
                    u_off[u] = (size_t)-1;
                    continue;
                }
                int ne;
                if ((F->split_lvls >> lvl) & 1ULL) {
                    ne = -1;
                    for (size_t i = 0; i < m_starts; ++i) {
                        ne += (F->split[i] <= lvl);
                        F->e_nd[ne] = F->node[i];
                        F->e_bi[ne] = (uint8_t)((F->uz[i] >> shift) & 1ULL);
                        F->rep[ne] = (uint8_t)i;
                        F->node[i] = (uint8_t)ne;
                    }
                    ++ne;
                    F->n_edges = ne;
                } else {
                    ne = F->n_edges;
                    for (int e = 0; e < ne; ++e) {
                        F->e_nd[e] = (uint8_t)e;
                        F->e_bi[e] = (uint8_t)((F->uz[F->rep[e]] >> shift) & 1ULL);
                    }
                }
                u_off[u] = tot;
                const uint64_t clo = cw_lo_tile[u][lvl];
                const uint64_t chi = cw_hi_tile[u][lvl];
                const uint8_t tcw_L = (uint8_t)(clo & 1ULL);
                const uint8_t tcw_R = (uint8_t)((clo >> 1) & 1ULL);
                const __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
                const __m128i vcw_v = _mm_loadu_si128((const __m128i*)(vcw_tile[u] + (size_t)lvl * 2));
                for (int e = 0; e < ne; ++e) {
                    int nd = F->e_nd[e];
                    uint8_t bi = F->e_bi[e];
                    s_flat[tot] = s_arr[u][nd];
                    acc_flat[tot] = acc_arr[u][nd];
                    t_flat[tot] = t_arr[u][nd];
                    bi_flat[tot] = bi;
                    cw_flat[tot] = cw_v;
                    vcw_flat[tot] = vcw_v;
                    tcw_flat[tot] = bi ? tcw_R : tcw_L;
                    ++tot;
                }
            }
            // Zero-pad up to next multiple of 4 for VAES tail
            size_t tot4 = (tot + 3ULL) & ~3ULL;
            for (size_t k = tot; k < tot4; ++k) {
                s_flat[k] = _mm_setzero_si128();
                acc_flat[k] = _mm_setzero_si128();
                cw_flat[k] = _mm_setzero_si128();
                vcw_flat[k] = _mm_setzero_si128();
                bi_flat[k] = 0; t_flat[k] = 0; tcw_flat[k] = 0;
            }
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
            if (use_vaes) {
                spline_p2_vaes_step_flat(s_flat, acc_flat, bi_flat, t_flat, cw_flat, vcw_flat, tcw_flat, tot, KL, KR, KV);
            } else
#endif
            {
                spline_p2_aesni_step_flat(s_flat, acc_flat, bi_flat, t_flat, cw_flat, vcw_flat, tcw_flat, tot, rkL, rkR, rkV);
            }
            for (size_t u = 0; u < tile_len; ++u) {
                if (u_off[u] == (size_t)-1) continue;
                size_t off = u_off[u];
                int ne = fr[u].n_edges;
                for (int e = 0; e < ne; ++e) {
                    s_arr[u][e] = s_flat[off + (size_t)e];
                    acc_arr[u][e] = acc_flat[off + (size_t)e];
                    t_arr[u][e] = t_flat[off + (size_t)e];
                }
            }
        }

        // Zero-split bottom levels + early-terminated leaf + W accumulation + Horner per element!
        for (size_t u = 0; u < tile_len; ++u) {
            size_t j = j0 + u;
            spline_p2_fr_t* F = &fr[u];
            const int start_lvl = F->last_split + 1;
            const int ne = F->n_edges;
            const int64_t* g_u = g_cw + j * (n_leaves * 2);  // n_leaves * 2 words
            const size_t pad_end = (m_starts + 7ULL) & ~7ULL;

            if ((size_t)ne == m_starts) {
                for (size_t k = m_starts; k < pad_end; ++k) {
                    s_arr[u][k] = _mm_setzero_si128();
                    acc_arr[u][k] = _mm_setzero_si128();
                    t_arr[u][k] = 0;
                }
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                if (use_vaes) {
                    spline_p2_bottom_vaes(s_arr[u], acc_arr[u], t_arr[u], F->uz, m_starts,
                                          start_lvl, cw_lvls, nbits,
                                          cw_lo_tile[u], cw_hi_tile[u], vcw_tile[u], g_u, KL, KR, KV);
                } else
#endif
                {
                    spline_p2_bottom_aesni(s_arr[u], acc_arr[u], t_arr[u], F->uz, m_starts,
                                           start_lvl, cw_lvls, nbits,
                                           cw_lo_tile[u], cw_hi_tile[u], vcw_tile[u], g_u, rkL, rkR, rkV);
                }
            } else {
                // Rare case (duplicate queries or starts within 2^leaf_bits ULPs): expand node[i] -> query i.
                uint64_t uz_node[64];
                for (int e = 0; e < ne; ++e) uz_node[e] = F->uz[F->rep[e]];
                // Walk remaining internal levels on the `ne` unique nodes, then expand to `m_starts` at leaf.
                const size_t ne4 = ((size_t)ne + 3ULL) & ~3ULL;
                for (size_t k = (size_t)ne; k < ne4; ++k) {
                    s_arr[u][k] = _mm_setzero_si128();
                    acc_arr[u][k] = _mm_setzero_si128();
                    t_arr[u][k] = 0;
                    bi_flat[k] = 0;
                    cw_flat[k] = _mm_setzero_si128();
                    vcw_flat[k] = _mm_setzero_si128();
                    tcw_flat[k] = 0;
                }
                for (int lvl = start_lvl; lvl < cw_lvls; ++lvl) {
                    const int shift = nbits - 1 - lvl;
                    const uint64_t clo = cw_lo_tile[u][lvl], chi = cw_hi_tile[u][lvl];
                    const uint8_t tcw_L = (uint8_t)(clo & 1ULL), tcw_R = (uint8_t)((clo >> 1) & 1ULL);
                    const __m128i cw_v = _mm_set_epi64x((long long)chi, (long long)(clo & ~3ULL));
                    const __m128i vcw_v = _mm_loadu_si128((const __m128i*)(vcw_tile[u] + (size_t)lvl * 2));
                    for (int e = 0; e < ne; ++e) {
                        uint8_t bi = (uint8_t)((uz_node[e] >> shift) & 1ULL);
                        bi_flat[e] = bi; cw_flat[e] = cw_v; vcw_flat[e] = vcw_v; tcw_flat[e] = bi ? tcw_R : tcw_L;
                    }
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                    if (use_vaes) {
                        spline_p2_vaes_step_flat(s_arr[u], acc_arr[u], bi_flat, t_arr[u], cw_flat, vcw_flat, tcw_flat, (size_t)ne, KL, KR, KV);
                    } else
#endif
                    {
                        spline_p2_aesni_step_flat(s_arr[u], acc_arr[u], bi_flat, t_arr[u], cw_flat, vcw_flat, tcw_flat, (size_t)ne, rkL, rkR, rkV);
                    }
                }
                // Expand `ne` nodes to `m_starts` queries backwards in-place and run early-terminated leaf.
                for (ptrdiff_t i = (ptrdiff_t)m_starts - 1; i >= 0; --i) {
                    int nd = F->node[i];
                    s_arr[u][i] = s_arr[u][nd];
                    acc_arr[u][i] = acc_arr[u][nd];
                    t_arr[u][i] = t_arr[u][nd];
                }
                for (size_t k = m_starts; k < pad_end; ++k) {
                    s_arr[u][k] = _mm_setzero_si128();
                    acc_arr[u][k] = _mm_setzero_si128();
                    t_arr[u][k] = 0;
                }
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                if (use_vaes) {
                    spline_p2_bottom_vaes(s_arr[u], acc_arr[u], t_arr[u], F->uz, m_starts,
                                          cw_lvls, cw_lvls, nbits,
                                          cw_lo_tile[u], cw_hi_tile[u], vcw_tile[u], g_u, KL, KR, KV);
                } else
#endif
                {
                    spline_p2_bottom_aesni(s_arr[u], acc_arr[u], t_arr[u], F->uz, m_starts,
                                           cw_lvls, cw_lvls, nbits,
                                           cw_lo_tile[u], cw_hi_tile[u], vcw_tile[u], g_u, rkL, rkR, rkV);
                }
            }

            const int64_t* rho_j = rho_sh + j * 2;
            uint64_t e0 = (uint64_t)a_last[0] * (uint64_t)rho_j[0] + (uint64_t)a_last[1] * (uint64_t)rho_j[1];
            uint64_t e1 = (uint64_t)a_last[2] * (uint64_t)rho_j[0] + (uint64_t)a_last[3] * (uint64_t)rho_j[1];
            for (size_t i = 0; i < m_starts; ++i) {
                size_t q = F->orig_q[i];
                uint64_t a0 = lo64(acc_arr[u][i]), a1 = hi64(acc_arr[u][i]);
                if (party_id == 1) { a0 = 0ULL - a0; a1 = 0ULL - a1; }
                int is_below = (xk[u] < starts[q]);
                uint64_t bm = is_below ? ~0ULL : 0ULL;
                const int64_t* W_q = W + q * 4;
                if (poly_shift > 0) {
                    const int64_t* Wd_q = (is_below ? W_hi : W_lo) + q * 4;
                    uint64_t r0 = ((uint64_t)rho_j[0]) & bm, r1 = ((uint64_t)rho_j[1]) & bm;
                    e0 += (uint64_t)Wd_q[0] * a0 + (uint64_t)W_q[0] * r0 + (uint64_t)Wd_q[1] * a1 + (uint64_t)W_q[1] * r1;
                    e1 += (uint64_t)Wd_q[2] * a0 + (uint64_t)W_q[2] * r0 + (uint64_t)Wd_q[3] * a1 + (uint64_t)W_q[3] * r1;
                } else {
                    uint64_t v0 = a0 + (((uint64_t)rho_j[0]) & bm);
                    uint64_t v1 = a1 + (((uint64_t)rho_j[1]) & bm);
                    e0 += (uint64_t)W_q[0] * v0 + (uint64_t)W_q[1] * v1;
                    e1 += (uint64_t)W_q[2] * v0 + (uint64_t)W_q[3] * v1;
                }
            }
            out_y[j] = (int64_t)(e1 * xh_poly[u] + e0);
        }
    }
    } PRIX_PARALLEL_RANGE_END;
}

static inline uint64_t vdcf_step_seed(__m128i yc, uint64_t cw_lo, uint64_t cw_hi, uint64_t bi,
                                      __m128i mask_no2, __m128i* s_out, uint8_t* t_io) {
    uint64_t y_lo = lo64(yc);
    uint64_t tu = (uint64_t)(*t_io);
    uint64_t m = 0ULL - tu;
    __m128i cw_vec = _mm_set_epi64x((long long)cw_hi, (long long)(cw_lo & ~3ULL));
    *s_out = _mm_xor_si128(_mm_and_si128(yc, mask_no2),
                           _mm_and_si128(cw_vec, _mm_set1_epi64x((long long)m)));
    *t_io = (uint8_t)((y_lo & 1ULL) ^ (tu & ((cw_lo >> bi) & 1ULL)));
    return m;
}

int prix_aes128_vdcf_eval(const uint64_t* x, const uint64_t* s_init, const uint64_t* cw_all,
                          const int64_t* v_cw_all, const int64_t* g_cw, int64_t* out,
                          size_t m_queries, size_t n_elems, int p, int party_id, int nbits, int leaf_bits) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 || !vdcf_leaf_bits_valid(nbits, leaf_bits)) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    const int cw_lvls = nbits - leaf_bits;
    const int n_leaves = 1 << leaf_bits;
    const uint64_t leaf_mask = (uint64_t)(n_leaves - 1);
    if (!x || !s_init || !g_cw || !out) return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);
    const uint64_t t_init = (uint64_t)(party_id & 1);
    const uint64_t* s0_lo_in = s_init;
    const uint64_t* s0_hi_in = s_init + n_elems;

    const __m128i *rkL_p = rkL, *rkR_p = rkR, *rkV_p = rkV;
    if (m_queries == 1) {
        enum { VDCF_BLK = 128 };
        const ptrdiff_t nb = (ptrdiff_t)((n_elems + VDCF_BLK - 1) / VDCF_BLK);
        PRIX_PARALLEL_STATIC_RANGE_BEGIN(_b_beg, _b_end, nb, nb >= 4) {
        for (ptrdiff_t b = _b_beg; b < _b_end; ++b) {
            size_t j0 = (size_t)b * VDCF_BLK;
            size_t blen = (j0 + VDCF_BLK <= n_elems) ? VDCF_BLK : (n_elems - j0);
            size_t blen4 = (blen + 3) & ~(size_t)3;
            uint64_t xv[VDCF_BLK];
            uint64_t acc0[VDCF_BLK], acc1[VDCF_BLK], acc2[VDCF_BLK];
            _Alignas(16) __m128i s[VDCF_BLK];
            _Alignas(16) __m128i lx[2 * VDCF_BLK], ly[2 * VDCF_BLK];
            uint8_t t[VDCF_BLK];
            for (size_t u = 0; u < blen; ++u) {
                size_t j = j0 + u;
                xv[u] = x[j];
                s[u] = _mm_set_epi64x((long long)s0_hi_in[j], (long long)(s0_lo_in[j] & ~3ULL));
                t[u] = (uint8_t)t_init;
                acc0[u] = 0ULL;
                acc1[u] = 0ULL;
                acc2[u] = 0ULL;
            }
            for (size_t u = blen; u < blen4; ++u) {
                xv[u] = 0ULL;
                s[u] = _mm_setzero_si128();
                t[u] = 0;
                acc0[u] = 0ULL;
                acc1[u] = 0ULL;
                acc2[u] = 0ULL;
            }
            const __m128i mask_no2 = _mm_set_epi64x(-1LL, (long long)~3ULL);
            const __m128i tag3 = _mm_set_epi64x(0LL, 3LL);
            for (int lvl = 0; lvl < cw_lvls; ++lvl) {
                int shift = nbits - 1 - lvl;
                const uint64_t* cw_lo_lvl = cw_all + (size_t)lvl * 2 * n_elems + j0;
                const uint64_t* cw_hi_lvl = cw_lo_lvl + n_elems;
                const int64_t* vcw_lvl = v_cw_all + ((size_t)lvl * n_elems + j0) * (size_t)p;
                if (p == 3) {
                    for (size_t u = 0; u < blen; ++u) {
                        lx[u] = _mm_or_si128(s[u], tag3);
                    }
                    aes128_mmo_batch(lx, blen, rkV_p, ly);
                }
                for (size_t g = 0; g < blen; g += 4) {
                    uint64_t b0 = (xv[g + 0] >> shift) & 1ULL;
                    uint64_t b1 = (xv[g + 1] >> shift) & 1ULL;
                    uint64_t b2 = (xv[g + 2] >> shift) & 1ULL;
                    uint64_t b3 = (xv[g + 3] >> shift) & 1ULL;
                    const __m128i* k0 = b0 ? rkR_p : rkL_p;
                    const __m128i* k1 = b1 ? rkR_p : rkL_p;
                    const __m128i* k2 = b2 ? rkR_p : rkL_p;
                    const __m128i* k3 = b3 ? rkR_p : rkL_p;
                    __m128i s0 = s[g + 0], s1 = s[g + 1], s2 = s[g + 2], s3 = s[g + 3];
                    __m128i vs0 = _mm_or_si128(s0, _mm_set_epi64x(0LL, (long long)(1ULL + b0)));
                    __m128i vs1 = _mm_or_si128(s1, _mm_set_epi64x(0LL, (long long)(1ULL + b1)));
                    __m128i vs2 = _mm_or_si128(s2, _mm_set_epi64x(0LL, (long long)(1ULL + b2)));
                    __m128i vs3 = _mm_or_si128(s3, _mm_set_epi64x(0LL, (long long)(1ULL + b3)));
                    __m128i c0 = _mm_xor_si128(s0, k0[0]), c1 = _mm_xor_si128(s1, k1[0]);
                    __m128i c2 = _mm_xor_si128(s2, k2[0]), c3 = _mm_xor_si128(s3, k3[0]);
                    __m128i kv0 = rkV_p[0];
                    __m128i v0 = _mm_xor_si128(vs0, kv0), v1 = _mm_xor_si128(vs1, kv0);
                    __m128i v2 = _mm_xor_si128(vs2, kv0), v3 = _mm_xor_si128(vs3, kv0);
                    for (int r = 1; r < 10; ++r) {
                        __m128i kv = rkV_p[r];
                        c0 = _mm_aesenc_si128(c0, k0[r]); c1 = _mm_aesenc_si128(c1, k1[r]);
                        c2 = _mm_aesenc_si128(c2, k2[r]); c3 = _mm_aesenc_si128(c3, k3[r]);
                        v0 = _mm_aesenc_si128(v0, kv);    v1 = _mm_aesenc_si128(v1, kv);
                        v2 = _mm_aesenc_si128(v2, kv);    v3 = _mm_aesenc_si128(v3, kv);
                    }
                    __m128i kv10 = rkV_p[10];
                    __m128i yc[4], yv[4];
                    yc[0] = _mm_xor_si128(_mm_aesenclast_si128(c0, k0[10]), s0);
                    yc[1] = _mm_xor_si128(_mm_aesenclast_si128(c1, k1[10]), s1);
                    yc[2] = _mm_xor_si128(_mm_aesenclast_si128(c2, k2[10]), s2);
                    yc[3] = _mm_xor_si128(_mm_aesenclast_si128(c3, k3[10]), s3);
                    yv[0] = _mm_xor_si128(_mm_aesenclast_si128(v0, kv10), vs0);
                    yv[1] = _mm_xor_si128(_mm_aesenclast_si128(v1, kv10), vs1);
                    yv[2] = _mm_xor_si128(_mm_aesenclast_si128(v2, kv10), vs2);
                    yv[3] = _mm_xor_si128(_mm_aesenclast_si128(v3, kv10), vs3);
                    uint64_t bi[4] = {b0, b1, b2, b3};
                    size_t rem = (g + 4 <= blen) ? 4 : (blen - g);
                    if (p == 1) {
                        for (size_t u = 0; u < rem; ++u) {
                            size_t gu = g + u;
                            uint64_t m = vdcf_step_seed(
                                yc[u], cw_lo_lvl[gu], cw_hi_lvl[gu], bi[u], mask_no2, &s[gu], &t[gu]);
                            acc0[gu] += lo64(yv[u]) + (((uint64_t)vcw_lvl[gu]) & m);
                        }
                    } else if (p == 2) {
                        for (size_t u = 0; u < rem; ++u) {
                            size_t gu = g + u;
                            uint64_t m = vdcf_step_seed(
                                yc[u], cw_lo_lvl[gu], cw_hi_lvl[gu], bi[u], mask_no2, &s[gu], &t[gu]);
                            const int64_t* vcw = vcw_lvl + gu * 2;
                            acc0[gu] += lo64(yv[u]) + (((uint64_t)vcw[0]) & m);
                            acc1[gu] += hi64(yv[u]) + (((uint64_t)vcw[1]) & m);
                        }
                    } else {
                        for (size_t u = 0; u < rem; ++u) {
                            size_t gu = g + u;
                            uint64_t m = vdcf_step_seed(
                                yc[u], cw_lo_lvl[gu], cw_hi_lvl[gu], bi[u], mask_no2, &s[gu], &t[gu]);
                            const int64_t* vcw = vcw_lvl + gu * 3;
                            acc0[gu] += lo64(yv[u]) + (((uint64_t)vcw[0]) & m);
                            acc1[gu] += hi64(yv[u]) + (((uint64_t)vcw[1]) & m);
                            acc2[gu] += (bi[u] ? hi64(ly[gu]) : lo64(ly[gu])) + (((uint64_t)vcw[2]) & m);
                        }
                    }
                }
            }
            // Early-terminated leaf (`leaf_bits` in 1..4), batched over the L1-resident block.
            uint64_t lb[VDCF_BLK];
            if (p == 3) {
                for (size_t u = 0; u < blen; ++u) {
                    uint64_t lbu = xv[u] & leaf_mask;
                    lb[u] = lbu;
                    const uint64_t pr = lbu >> 1;
                    lx[2 * u + 0] = _mm_xor_si128(
                        s[u], _mm_set_epi64x((long long)(lbu >> 2), (long long)(lbu & 3ULL)));
                    lx[2 * u + 1] = _mm_xor_si128(
                        s[u],
                        _mm_set_epi64x((long long)(PRIX_VDCF_P3_LEAF_TAG ^ (pr >> 2)), (long long)(pr & 3ULL)));
                }
                aes128_mmo_batch(lx, 2 * blen, rkV_p, ly);
                for (size_t u = 0; u < blen; ++u) {
                    __m128i y_v = ly[2 * u + 0];
                    __m128i y_v3 = ly[2 * u + 1];
                    const int64_t* gcw = g_cw + (((j0 + u) * (size_t)n_leaves + (size_t)lb[u]) * 3);
                    uint64_t g_m = 0ULL - (uint64_t)t[u];
                    uint64_t v0 = acc0[u] + lo64(y_v) + (((uint64_t)gcw[0]) & g_m);
                    uint64_t v1 = acc1[u] + hi64(y_v) + (((uint64_t)gcw[1]) & g_m);
                    uint64_t v2 = acc2[u] + ((lb[u] & 1ULL) ? hi64(y_v3) : lo64(y_v3)) + (((uint64_t)gcw[2]) & g_m);
                    int64_t* dst = out + (j0 + u) * 3;
                    if (party_id == 1) {
                        dst[0] = (int64_t)(0ULL - v0);
                        dst[1] = (int64_t)(0ULL - v1);
                        dst[2] = (int64_t)(0ULL - v2);
                    } else {
                        dst[0] = (int64_t)v0;
                        dst[1] = (int64_t)v1;
                        dst[2] = (int64_t)v2;
                    }
                }
            } else {
                for (size_t u = 0; u < blen; ++u) {
                    uint64_t lbu = xv[u] & leaf_mask;
                    lb[u] = lbu;
                    lx[u] = _mm_xor_si128(
                        s[u], _mm_set_epi64x((long long)(lbu >> 2), (long long)(lbu & 3ULL)));
                }
                aes128_mmo_batch(lx, blen, rkV_p, ly);
                if (p == 1) {
                    for (size_t u = 0; u < blen; ++u) {
                        const int64_t gcw = g_cw[(j0 + u) * (size_t)n_leaves + (size_t)lb[u]];
                        uint64_t g_m = 0ULL - (uint64_t)t[u];
                        uint64_t v0 = acc0[u] + lo64(ly[u]) + (((uint64_t)gcw) & g_m);
                        out[j0 + u] = (int64_t)((party_id == 1) ? (0ULL - v0) : v0);
                    }
                } else {
                    for (size_t u = 0; u < blen; ++u) {
                        const int64_t* gcw = g_cw + (((j0 + u) * (size_t)n_leaves + (size_t)lb[u]) * 2);
                        uint64_t g_m = 0ULL - (uint64_t)t[u];
                        uint64_t v0 = acc0[u] + lo64(ly[u]) + (((uint64_t)gcw[0]) & g_m);
                        uint64_t v1 = acc1[u] + hi64(ly[u]) + (((uint64_t)gcw[1]) & g_m);
                        int64_t* dst = out + (j0 + u) * 2;
                        if (party_id == 1) {
                            dst[0] = (int64_t)(0ULL - v0);
                            dst[1] = (int64_t)(0ULL - v1);
                        } else {
                            dst[0] = (int64_t)v0;
                            dst[1] = (int64_t)v1;
                        }
                    }
                }
            }
        }
        } PRIX_PARALLEL_STATIC_RANGE_END;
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
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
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
                cw_lo_tile, cw_hi_tile, vcw_tile, g_cw + j0 * (size_t)n_leaves * (size_t)p,
                p, party_id, nbits, leaf_bits, rkL_p, rkR_p, rkV_p, out_acc);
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
                            int nbits, int leaf_bits, int index_shift, int poly_shift, int poly_nbits) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 || !vdcf_leaf_bits_valid(nbits, leaf_bits) ||
        index_shift < 0 || index_shift > 63 ||
        poly_shift < 0 || poly_shift > 63 || poly_nbits < 1 || poly_nbits > 64 ||
        (poly_shift > 0 && poly_shift + poly_nbits > 64)) return -1;
    if (n_elems == 0) return 0;
    const int cw_lvls = nbits - leaf_bits;
    const int n_leaves = 1 << leaf_bits;
    if (!x_hat || !rho_sh || !s_init || !g_cw || !starts || !W || !a_last || !out_y || m_starts == 0)
        return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    if (poly_shift > 0 && (!W_lo || !W_hi)) return -2;
    __m128i rkL[11], rkR[11], rkV[11];
    get_fss_round_keys(rkL, rkR, rkV);

    if (p == 2 && m_starts <= 64 && cw_lvls >= 1) {
        spline_eval_p2_fast(
            x_hat, rho_sh, s_init, cw_all, v_cw_all, g_cw, starts, W, W_lo, W_hi, a_last, out_y,
            m_starts, n_elems, party_id, nbits, leaf_bits, index_shift, poly_shift, poly_nbits, rkL, rkR, rkV);
        return 0;
    }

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
        for (int lvl = 0; lvl < cw_lvls; ++lvl) {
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
                cw_lo_tile, cw_hi_tile, vcw_tile, g_cw + j0 * (size_t)n_leaves * (size_t)p,
                p, party_id, nbits, leaf_bits, rkL_p, rkR_p, rkV_p, out_acc);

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

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_elems, n_elems * two_J >= 4096 && n_elems >= 2) {
        __m128i* tree_s = (__m128i*)malloc(two_J * sizeof(__m128i));
        uint8_t* tree_t = (uint8_t*)malloc(two_J * sizeof(uint8_t));
        uint64_t cw_lo_local[30];
        uint64_t cw_hi_local[30];
        int ok = tree_s && tree_t;
        if (!ok) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        }

        if (ok) {
        PRIX_PARALLEL_NEXT_CHUNK(_j_beg, _j_end) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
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
        }
        }
        free(tree_s);
        free(tree_t);
    } PRIX_PARALLEL_THREAD_END;
    return failed ? -3 : 0;
}

#endif

// ------------------------------------------------------------------------------------------
// Weighted chunk-sum Step kernels (Pi^sum): layout parser, online R1/R2, mod unpack, dealer
// ------------------------------------------------------------------------------------------

#define PRIX_SUM_MAX_C 32
#define PRIX_SUM_MAX_M 32
#define PRIX_SUM_MAX_BLOCKS 4096
#define PRIX_SUM_TILE 128

typedef struct {
    uint32_t kind;  // 0=ltz, 1=eqz, 2=ars
    uint32_t nbits;
    uint32_t span;
    uint32_t C;
    uint32_t M;
    uint32_t n_blocks;
    uint32_t cdf_words;
    uint32_t lut_words;
    uint32_t l_max;
    uint32_t r2_bits;
    uint32_t rho_words;
    uint32_t rho_lane_bits;
    uint32_t rho_lanes;
    uint8_t chunk_w[PRIX_SUM_MAX_C];
    uint8_t chunk_shifts[PRIX_SUM_MAX_C];
    uint32_t chunk_offsets[PRIX_SUM_MAX_C];
    uint8_t chunk_ls[PRIX_SUM_MAX_C];
    uint8_t a_ks[PRIX_SUM_MAX_M];
    uint8_t b_ks[PRIX_SUM_MAX_M];
    uint32_t theta_ks[PRIX_SUM_MAX_M];
    uint8_t l_ks[PRIX_SUM_MAX_M];
    uint64_t d_ks[PRIX_SUM_MAX_M];
    uint8_t rho_slot_w[PRIX_SUM_MAX_M];
    uint8_t rho_slot_off[PRIX_SUM_MAX_M];
    uint8_t block_ls[PRIX_SUM_MAX_BLOCKS];
    uint32_t block_plane_offsets[PRIX_SUM_MAX_BLOCKS];
} prix_sum_layout_t;

static int prix_parse_sum_layout(const int64_t* meta, size_t meta_len, prix_sum_layout_t* lay) {
    if (!meta || !lay || meta_len < 16) return -1;
    int64_t kind = meta[0];
    int64_t nbits = meta[1];
    int64_t span = meta[2];
    int64_t C = meta[3];
    int64_t M = meta[4];
    int64_t n_blocks = meta[5];
    int64_t cdf_words = meta[6];
    int64_t lut_words = meta[7];
    int64_t l_max = meta[8];
    int64_t r2_bits = meta[9];
    int64_t rho_words = meta[10];
    int64_t rho_lane_bits = meta[11];
    int64_t rho_lanes = meta[12];
    if (kind < 0 || kind > 2) return -1;
    if (nbits < 1 || nbits > 64) return -1;
    int64_t exp_span = (kind == 0) ? (nbits - 1) : nbits;
    if (exp_span < 1 || span != exp_span) return -1;
    if (C < 1 || C > PRIX_SUM_MAX_C) return -1;
    if (M < 1 || M > PRIX_SUM_MAX_M) return -1;
    if (n_blocks < 1 || n_blocks > PRIX_SUM_MAX_BLOCKS) return -1;
    if (cdf_words < n_blocks || lut_words < 1) return -1;
    if (l_max < 1 || l_max > 16) return -1;
    if (r2_bits < 1 || rho_words < 1 || rho_words > 32) return -1;
    if (rho_lane_bits != 8 && rho_lane_bits != 16 && rho_lane_bits != 32 && rho_lane_bits != 64) return -1;
    if (rho_lanes != 64 / rho_lane_bits) return -1;
    if (rho_lanes > 1 && rho_words != 1) return -1;
    if (meta_len != (size_t)(16 + 4 * C + 7 * M + 2 * n_blocks)) return -1;

    lay->kind = (uint32_t)kind;
    lay->nbits = (uint32_t)nbits;
    lay->span = (uint32_t)span;
    lay->C = (uint32_t)C;
    lay->M = (uint32_t)M;
    lay->n_blocks = (uint32_t)n_blocks;
    lay->cdf_words = (uint32_t)cdf_words;
    lay->lut_words = (uint32_t)lut_words;
    lay->l_max = (uint32_t)l_max;
    lay->r2_bits = (uint32_t)r2_bits;
    lay->rho_words = (uint32_t)rho_words;
    lay->rho_lane_bits = (uint32_t)rho_lane_bits;
    lay->rho_lanes = (uint32_t)rho_lanes;

    const int64_t* p = meta + 16;
    const uint32_t max_entries = (uint32_t)n_blocks * 64u;
    for (uint32_t h = 0; h < lay->C; ++h) {
        int64_t w = p[h];
        int64_t sh = p[C + h];
        int64_t off = p[2 * C + h];
        int64_t lh = p[3 * C + h];
        if (w < 1 || w > 24 || sh < 0 || sh >= 64 || sh + w > 64) return -1;
        if (lh < 1 || lh > l_max) return -1;
        uint32_t csz = (w == 1) ? 1u : (1u << (uint32_t)w);
        if (off < 0 || (uint64_t)off + csz > max_entries) return -1;
        lay->chunk_w[h] = (uint8_t)w;
        lay->chunk_shifts[h] = (uint8_t)sh;
        lay->chunk_offsets[h] = (uint32_t)off;
        lay->chunk_ls[h] = (uint8_t)lh;
    }
    p += 4 * C;
    uint32_t r2_chk = 0;
    uint32_t lut_chk = 0;
    for (uint32_t k = 0; k < lay->M; ++k) {
        int64_t ak = p[k];
        int64_t bk = p[M + k];
        int64_t th = p[2 * M + k];
        int64_t lk = p[3 * M + k];
        int64_t dk = p[4 * M + k];
        int64_t rw = p[5 * M + k];
        int64_t ro = p[6 * M + k];
        if (ak < 0 || bk < ak || bk >= C) return -1;
        if (lk < 1 || lk > l_max || th < 1 || th > (1LL << lk)) return -1;
        if (rw < 0 || rw >= rho_words || ro < 0 || ro + lk > rho_lane_bits) return -1;
        lay->a_ks[k] = (uint8_t)ak;
        lay->b_ks[k] = (uint8_t)bk;
        lay->theta_ks[k] = (uint32_t)th;
        lay->l_ks[k] = (uint8_t)lk;
        lay->d_ks[k] = (uint64_t)dk;
        lay->rho_slot_w[k] = (uint8_t)rw;
        lay->rho_slot_off[k] = (uint8_t)ro;
        r2_chk += (uint32_t)lk;
        lut_chk += (1u << (uint32_t)lk) - 1u;
    }
    if (r2_chk != lay->r2_bits || lut_chk != lay->lut_words) return -1;
    p += 7 * M;
    for (uint32_t b = 0; b < lay->n_blocks; ++b) {
        int64_t lb = p[b];
        int64_t po = p[n_blocks + b];
        if (lb < 1 || lb > l_max || po < 0 || po + lb > cdf_words) return -1;
        lay->block_ls[b] = (uint8_t)lb;
        lay->block_plane_offsets[b] = (uint32_t)po;
    }
    for (uint32_t h = 0; h < lay->C; ++h) {
        uint32_t csz = (lay->chunk_w[h] == 1u) ? 1u : (1u << lay->chunk_w[h]);
        uint32_t b0 = lay->chunk_offsets[h] >> 6;
        uint32_t b1 = (lay->chunk_offsets[h] + csz - 1u) >> 6;
        for (uint32_t b = b0; b <= b1; ++b) {
            if (lay->chunk_ls[h] > lay->block_ls[b]) return -1;
        }
    }
    return 0;
}

static inline void step_sum_sub_planes_mod2l(uint64_t* dst, const uint64_t* a, const uint64_t* b,
                                             size_t dst_stride, size_t a_stride, size_t b_stride,
                                             size_t len, uint32_t lb) {
    if (lb == 1u) {
        for (size_t i = 0; i < len; ++i) dst[i] = a[i] ^ b[i];
        return;
    }
    for (size_t i = 0; i < len; ++i) {
        uint64_t bor = 0ULL;
        for (uint32_t p = 0; p < lb; ++p) {
            uint64_t ap = a[p * a_stride + i];
            uint64_t bp = b[p * b_stride + i];
            dst[p * dst_stride + i] = ap ^ bp ^ bor;
            if (p + 1u < lb) {
                bor = (~ap & (bp | bor)) | (bp & bor);
            }
        }
    }
}

static inline void step_sum_add_planes_mod2l(uint64_t* dst, const uint64_t* a, const uint64_t* b,
                                             size_t dst_stride, size_t a_stride, size_t b_stride,
                                             size_t len, uint32_t lb) {
    if (lb == 1u) {
        for (size_t i = 0; i < len; ++i) dst[i] = a[i] ^ b[i];
        return;
    }
    for (size_t i = 0; i < len; ++i) {
        uint64_t carry = 0ULL;
        for (uint32_t p = 0; p < lb; ++p) {
            uint64_t ap = a[p * a_stride + i];
            uint64_t bp = b[p * b_stride + i];
            dst[p * dst_stride + i] = ap ^ bp ^ carry;
            if (p + 1u < lb) {
                carry = (ap & bp) | ((ap | bp) & carry);
            }
        }
    }
}

static inline void step_sum_half_add_plane0_mod2l(uint64_t* dst, const uint64_t* a, const uint64_t* plane0,
                                                  size_t stride, size_t len, uint32_t lb) {
    if (lb == 1u) {
        for (size_t i = 0; i < len; ++i) dst[i] = a[i] ^ plane0[i];
        return;
    }
    for (size_t i = 0; i < len; ++i) {
        uint64_t a0 = a[i];
        uint64_t p0 = plane0[i];
        dst[i] = a0 ^ p0;
        uint64_t carry = a0 & p0;
        for (uint32_t p = 1u; p < lb; ++p) {
            uint64_t ap = a[p * stride + i];
            dst[p * stride + i] = ap ^ carry;
            if (p + 1u < lb) carry &= ap;
        }
    }
}

static inline void step_sum_plane0_minus_u_mod2l(uint64_t* dst, const uint64_t* plane0, const uint64_t* u,
                                                 size_t dst_stride, size_t u_stride,
                                                 size_t len, uint32_t lb) {
    if (lb == 1u) {
        for (size_t i = 0; i < len; ++i) dst[i] = plane0[i] ^ u[i];
        return;
    }
    for (size_t i = 0; i < len; ++i) {
        uint64_t p0 = plane0[i];
        uint64_t u0 = u[i];
        dst[i] = p0 ^ u0;
        uint64_t bor = (~p0) & u0;
        for (uint32_t p = 1u; p < lb; ++p) {
            uint64_t up = u[p * u_stride + i];
            dst[p * dst_stride + i] = up ^ bor;
            if (p + 1u < lb) bor |= up;
        }
    }
}

static inline void step_sum_build_plane0_elem(uint64_t r_u, const prix_sum_layout_t* lay, uint64_t* p0_out) {
    for (uint32_t b = 0; b < lay->n_blocks; ++b) p0_out[b] = 0ULL;
    for (uint32_t h = 0; h < lay->C; ++h) {
        uint32_t w = lay->chunk_w[h];
        uint64_t rh = (r_u >> lay->chunk_shifts[h]) & ((1ULL << w) - 1ULL);
        uint32_t off = lay->chunk_offsets[h];
        if (w == 1u) {
            p0_out[off >> 6] |= (rh << (off & 63u));
            continue;
        }
        if (lay->kind == 1u) {
            uint32_t pos = off + (uint32_t)rh;
            p0_out[pos >> 6] |= (1ULL << (pos & 63u));
            continue;
        }
        uint32_t sz = 1u << w;
        if (sz <= 64u) {
            uint64_t cw = (1ULL << (uint32_t)rh) - 1ULL;
            uint32_t blk = off >> 6;
            uint32_t bo = off & 63u;
            p0_out[blk] |= (cw << bo);
            if (bo + sz > 64u) {
                p0_out[blk + 1u] |= (cw >> (64u - bo));
            }
        } else {
            uint32_t n_w = sz >> 6;
            uint64_t full = rh >> 6;
            uint32_t rem = (uint32_t)(rh & 63ULL);
            uint32_t bo = off & 63u;
            uint32_t blk0 = off >> 6;
            for (uint32_t j = 0; j < n_w; ++j) {
                uint64_t cw;
                if ((uint64_t)j < full) {
                    cw = ~0ULL;
                } else if ((uint64_t)j == full) {
                    cw = (1ULL << rem) - 1ULL;
                } else {
                    cw = 0ULL;
                }
                uint32_t blk = blk0 + j;
                if (bo == 0u) {
                    p0_out[blk] |= cw;
                } else {
                    p0_out[blk] |= (cw << bo);
                    p0_out[blk + 1u] |= (cw >> (64u - bo));
                }
            }
        }
    }
}

static inline uint64_t step_sum_eval_lut_elem(const uint32_t* s_u32, const uint64_t* s_u64, int s_is_u32,
                                              size_t s_stride, size_t j,
                                              const int64_t* blk, size_t n,
                                              uint32_t lut_offset, const prix_sum_layout_t* lay,
                                              uint64_t z_coeff) {
    uint64_t acc = 0ULL;
    uint32_t off = lut_offset;
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t lk = lay->l_ks[k];
        uint32_t width_k = (1u << lk) - 1u;
        uint32_t raw_sk = s_is_u32 ? s_u32[k * s_stride + j] : (uint32_t)s_u64[k * s_stride + j];
        uint32_t sk = raw_sk & width_k;
        if (sk != 0u) {
            acc += (uint64_t)blk[(size_t)(off + sk - 1u) * n + j];
        } else {
            uint64_t tbl_sum = 0ULL;
            for (uint32_t r = 0; r < width_k; ++r) {
                tbl_sum += (uint64_t)blk[(size_t)(off + r) * n + j];
            }
            acc += (lay->d_ks[k] * z_coeff) - tbl_sum;
        }
        off += width_k;
    }
    return acc;
}

static inline uint32_t step_sum_r1_elem(uint64_t c_u, const uint64_t* cdf_u, size_t n, size_t j,
                                        const uint32_t* rho_slots, const prix_sum_layout_t* lay,
                                        uint32_t is_rank0, uint32_t* sk_out) {
    if (lay->kind == 1u) {
        uint32_t w0 = 0u;
        for (uint32_t h = 0; h < lay->C; ++h) {
            uint32_t w = lay->chunk_w[h];
            uint32_t ch = (uint32_t)((c_u >> lay->chunk_shifts[h]) & ((1ULL << w) - 1ULL));
            uint32_t off = lay->chunk_offsets[h];
            uint32_t lh = lay->chunk_ls[h];
            uint32_t idx = (w == 1u) ? off : (off + ch);
            uint32_t b_idx = idx >> 6;
            uint32_t bo = idx & 63u;
            uint32_t p0 = lay->block_plane_offsets[b_idx];
            uint32_t eq_h = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint32_t bp = (uint32_t)((cdf_u[(size_t)(p0 + p) * n + j] >> bo) & 1ULL);
                eq_h |= (bp << p);
            }
            if (w == 1u && ch == 0u) eq_h = is_rank0 - eq_h;
            w0 += eq_h;
        }
        uint32_t l0 = lay->l_ks[0];
        uint32_t mask0 = (1u << l0) - 1u;
        uint32_t s0 = (w0 + rho_slots[0]) & mask0;
        if (sk_out) sk_out[0] = s0;
        return s0;
    }

    uint32_t lts[PRIX_SUM_MAX_C];
    uint32_t eqs[PRIX_SUM_MAX_C];
    eqs[0] = 0u;
    for (uint32_t h = 0; h < lay->C; ++h) {
        uint32_t w = lay->chunk_w[h];
        uint32_t ch = (uint32_t)((c_u >> lay->chunk_shifts[h]) & ((1ULL << w) - 1ULL));
        uint32_t off = lay->chunk_offsets[h];
        uint32_t lh = lay->chunk_ls[h];
        uint32_t mask_h = (1u << lh) - 1u;
        if (w == 1u) {
            uint32_t b_idx = off >> 6;
            uint32_t bo = off & 63u;
            uint32_t p0 = lay->block_plane_offsets[b_idx];
            uint32_t v = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint32_t bp = (uint32_t)((cdf_u[(size_t)(p0 + p) * n + j] >> bo) & 1ULL);
                v |= (bp << p);
            }
            lts[h] = (ch == 0u) ? v : 0u;
            if (h >= 1u) {
                uint32_t eq_h = (ch == 0u) ? (is_rank0 - v) : v;
                eqs[h] = eq_h & mask_h;
            }
            continue;
        }
        uint32_t idx = off + ch;
        uint32_t b_idx = idx >> 6;
        uint32_t bo = idx & 63u;
        uint32_t p0 = lay->block_plane_offsets[b_idx];
        if (h == 0u || ch == 0u) {
            uint32_t v = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint32_t bp = (uint32_t)((cdf_u[(size_t)(p0 + p) * n + j] >> bo) & 1ULL);
                v |= (bp << p);
            }
            lts[h] = v;
            if (h >= 1u) eqs[h] = (is_rank0 - v) & mask_h;
        } else if (bo > 0u) {
            uint32_t v = 0u;
            uint32_t pv = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint64_t wd = cdf_u[(size_t)(p0 + p) * n + j];
                v |= (uint32_t)((wd >> bo) & 1ULL) << p;
                pv |= (uint32_t)((wd >> (bo - 1u)) & 1ULL) << p;
            }
            lts[h] = v;
            eqs[h] = (pv - v) & mask_h;
        } else {
            uint32_t prev_p0 = lay->block_plane_offsets[b_idx - 1u];
            uint32_t v = 0u;
            uint32_t pv = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint64_t wd = cdf_u[(size_t)(p0 + p) * n + j];
                uint64_t pwd = cdf_u[(size_t)(prev_p0 + p) * n + j];
                v |= (uint32_t)(wd & 1ULL) << p;
                pv |= (uint32_t)(pwd >> 63) << p;
            }
            lts[h] = v;
            eqs[h] = (pv - v) & mask_h;
        }
    }

    uint32_t suffix_eq[PRIX_SUM_MAX_C];
    uint32_t acc_eq = 0u;
    for (int hh = (int)lay->C - 1; hh >= 0; --hh) {
        suffix_eq[hh] = acc_eq;
        if (hh > 0) acc_eq += eqs[hh];
    }

    uint32_t row_w = 0u;
    uint32_t slot_off = 0u;
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t ak = lay->a_ks[k];
        uint32_t bk = lay->b_ks[k];
        uint32_t lk = lay->l_ks[k];
        uint32_t span_k = bk - ak;
        uint32_t wk = suffix_eq[bk] << span_k;
        for (uint32_t m = 0; m <= span_k; ++m) wk += lts[ak + m] << m;
        for (uint32_t m = 1; m <= span_k; ++m) wk += eqs[ak + m] << (m - 1u);
        uint32_t sk = (wk + rho_slots[k]) & ((1u << lk) - 1u);
        if (sk_out) sk_out[k] = sk;
        if (!sk_out && slot_off < 32u) row_w |= (sk << slot_off);
        slot_off += lk;
    }
    return row_w;
}

static inline uint32_t step_sum_r1_elem_cached(
    uint64_t c_u, const uint64_t* cdf_u, size_t n, size_t j,
    const uint32_t* rho_slots, const prix_sum_layout_t* lay,
    uint32_t is_rank0, uint32_t* sk_out,
    uint32_t* prev_ch, uint32_t* prev_lt, uint32_t* prev_eq) {
    if (lay->kind == 1u) {
        return step_sum_r1_elem(c_u, cdf_u, n, j, rho_slots, lay, is_rank0, sk_out);
    }

    uint32_t lts[PRIX_SUM_MAX_C];
    uint32_t eqs[PRIX_SUM_MAX_C];
    eqs[0] = 0u;
    for (uint32_t h = 0; h < lay->C; ++h) {
        uint32_t w = lay->chunk_w[h];
        uint32_t ch = (uint32_t)((c_u >> lay->chunk_shifts[h]) & ((1ULL << w) - 1ULL));
        if (ch == prev_ch[h]) {
            lts[h] = prev_lt[h];
            if (h >= 1u) eqs[h] = prev_eq[h];
            continue;
        }
        uint32_t off = lay->chunk_offsets[h];
        uint32_t lh = lay->chunk_ls[h];
        uint32_t mask_h = (1u << lh) - 1u;
        if (w == 1u) {
            uint32_t b_idx = off >> 6;
            uint32_t bo = off & 63u;
            uint32_t p0 = lay->block_plane_offsets[b_idx];
            uint32_t v = 0u;
            for (uint32_t p = 0; p < lh; ++p) {
                uint32_t bp = (uint32_t)((cdf_u[(size_t)(p0 + p) * n + j] >> bo) & 1ULL);
                v |= (bp << p);
            }
            lts[h] = (ch == 0u) ? v : 0u;
            if (h >= 1u) {
                uint32_t eq_h = (ch == 0u) ? (is_rank0 - v) : v;
                eqs[h] = eq_h & mask_h;
            }
        } else {
            uint32_t idx = off + ch;
            uint32_t b_idx = idx >> 6;
            uint32_t bo = idx & 63u;
            uint32_t p0 = lay->block_plane_offsets[b_idx];
            if (h == 0u || ch == 0u) {
                uint32_t v = 0u;
                for (uint32_t p = 0; p < lh; ++p) {
                    uint32_t bp = (uint32_t)((cdf_u[(size_t)(p0 + p) * n + j] >> bo) & 1ULL);
                    v |= (bp << p);
                }
                lts[h] = v;
                if (h >= 1u) eqs[h] = (is_rank0 - v) & mask_h;
            } else if (bo > 0u) {
                uint32_t v = 0u;
                uint32_t pv = 0u;
                for (uint32_t p = 0; p < lh; ++p) {
                    uint64_t wd = cdf_u[(size_t)(p0 + p) * n + j];
                    v |= (uint32_t)((wd >> bo) & 1ULL) << p;
                    pv |= (uint32_t)((wd >> (bo - 1u)) & 1ULL) << p;
                }
                lts[h] = v;
                eqs[h] = (pv - v) & mask_h;
            } else {
                uint32_t prev_p0 = lay->block_plane_offsets[b_idx - 1u];
                uint32_t v = 0u;
                uint32_t pv = 0u;
                for (uint32_t p = 0; p < lh; ++p) {
                    uint64_t wd = cdf_u[(size_t)(p0 + p) * n + j];
                    uint64_t pwd = cdf_u[(size_t)(prev_p0 + p) * n + j];
                    v |= (uint32_t)(wd & 1ULL) << p;
                    pv |= (uint32_t)(pwd >> 63) << p;
                }
                lts[h] = v;
                eqs[h] = (pv - v) & mask_h;
            }
        }
        prev_ch[h] = ch;
        prev_lt[h] = lts[h];
        if (h >= 1u) prev_eq[h] = eqs[h];
    }

    uint32_t suffix_eq[PRIX_SUM_MAX_C];
    uint32_t acc_eq = 0u;
    for (int hh = (int)lay->C - 1; hh >= 0; --hh) {
        suffix_eq[hh] = acc_eq;
        if (hh > 0) acc_eq += eqs[hh];
    }

    uint32_t row_w = 0u;
    uint32_t slot_off = 0u;
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t ak = lay->a_ks[k];
        uint32_t bk = lay->b_ks[k];
        uint32_t lk = lay->l_ks[k];
        uint32_t span_k = bk - ak;
        uint32_t wk = suffix_eq[bk] << span_k;
        for (uint32_t m = 0; m <= span_k; ++m) wk += lts[ak + m] << m;
        for (uint32_t m = 1; m <= span_k; ++m) wk += eqs[ak + m] << (m - 1u);
        uint32_t sk = (wk + rho_slots[k]) & ((1u << lk) - 1u);
        if (sk_out) sk_out[k] = sk;
        if (!sk_out && slot_off < 32u) row_w |= (sk << slot_off);
        slot_off += lk;
    }
    return row_w;
}

static inline uint64_t step_sum_r1_elem_u64(uint64_t c_u, const uint64_t* cdf_u, size_t n, size_t j,
                                             const uint32_t* rho_slots, const prix_sum_layout_t* lay,
                                             uint32_t is_rank0) {
    uint32_t sk_arr[PRIX_SUM_MAX_M];
    (void)step_sum_r1_elem(c_u, cdf_u, n, j, rho_slots, lay, is_rank0, sk_arr);
    uint64_t row_w = 0ULL;
    uint32_t slot_off = 0u;
    for (uint32_t k = 0; k < lay->M; ++k) {
        row_w |= ((uint64_t)sk_arr[k] << slot_off);
        slot_off += lay->l_ks[k];
    }
    return row_w;
}

static inline uint64_t step_sum_r1_elem_u64_cached(
    uint64_t c_u, const uint64_t* cdf_u, size_t n, size_t j,
    const uint32_t* rho_slots, const prix_sum_layout_t* lay,
    uint32_t is_rank0, uint32_t* prev_ch, uint32_t* prev_lt, uint32_t* prev_eq) {
    uint32_t sk_arr[PRIX_SUM_MAX_M];
    (void)step_sum_r1_elem_cached(
        c_u, cdf_u, n, j, rho_slots, lay, is_rank0, sk_arr, prev_ch, prev_lt, prev_eq);
    uint64_t row_w = 0ULL;
    uint32_t slot_off = 0u;
    for (uint32_t k = 0; k < lay->M; ++k) {
        row_w |= ((uint64_t)sk_arr[k] << slot_off);
        slot_off += lay->l_ks[k];
    }
    return row_w;
}

static inline void step_sum_unpack_rho_elem(const uint64_t* rho_u, size_t rho_base, size_t packed_n, size_t j,
                                            const prix_sum_layout_t* lay, uint32_t* rho_slots) {
    if (lay->rho_lanes == 1u) {
        for (uint32_t k = 0; k < lay->M; ++k) {
            uint64_t rw = rho_u[rho_base + (size_t)lay->rho_slot_w[k] * packed_n + j];
            uint32_t lk = lay->l_ks[k];
            rho_slots[k] = (uint32_t)((rw >> lay->rho_slot_off[k]) & ((1ULL << lk) - 1ULL));
        }
    } else {
        uint64_t word = rho_u[rho_base + (j / lay->rho_lanes)];
        uint32_t lane_shift = (uint32_t)((j % lay->rho_lanes) * lay->rho_lane_bits);
        uint32_t elem = (uint32_t)(word >> lane_shift);
        for (uint32_t k = 0; k < lay->M; ++k) {
            uint32_t lk = lay->l_ks[k];
            rho_slots[k] = (elem >> lay->rho_slot_off[k]) & ((1u << lk) - 1u);
        }
    }
}

static void step_sum_pack_rows_range(const uint64_t* rows, size_t total_rows, uint32_t total_bits,
                                     size_t g_beg, size_t g_end, uint64_t* out_u64) {
    const size_t n_words = (total_rows * (size_t)total_bits + 63u) / 64u;
    for (size_t g = g_beg; g < g_end; ++g) {
        size_t r0 = g * 64u;
        size_t r1 = r0 + 64u;
        if (r1 > total_rows) r1 = total_rows;
        size_t w_lo = (r0 * (size_t)total_bits) >> 6;
        size_t w_hi = ((r1 * (size_t)total_bits) + 63u) >> 6;
        if (w_hi > n_words) w_hi = n_words;
        for (size_t w = w_lo; w < w_hi; ++w) out_u64[w] = 0ULL;
        size_t bit_pos = r0 * (size_t)total_bits;
        for (size_t r = r0; r < r1; ++r) {
            uint64_t v = rows[r];
            size_t wi = bit_pos >> 6;
            uint32_t bo = (uint32_t)(bit_pos & 63u);
            out_u64[wi] |= (v << bo);
            if (bo + total_bits > 64u) {
                out_u64[wi + 1u] |= (v >> (64u - bo));
            }
            bit_pos += (size_t)total_bits;
        }
    }
}

static void step_sum_pack_rows_u32_range(const uint32_t* rows, size_t total_rows, uint32_t total_bits,
                                         size_t g_beg, size_t g_end, uint64_t* out_u64) {
    const size_t n_words = (total_rows * (size_t)total_bits + 63u) / 64u;
    for (size_t g = g_beg; g < g_end; ++g) {
        size_t r0 = g * 64u;
        size_t r1 = r0 + 64u;
        if (r1 > total_rows) r1 = total_rows;
        size_t w_lo = (r0 * (size_t)total_bits) >> 6;
        size_t w_hi = ((r1 * (size_t)total_bits) + 63u) >> 6;
        if (w_hi > n_words) w_hi = n_words;
        for (size_t w = w_lo; w < w_hi; ++w) out_u64[w] = 0ULL;
        size_t bit_pos = r0 * (size_t)total_bits;
        for (size_t r = r0; r < r1; ++r) {
            uint64_t v = (uint64_t)rows[r];
            size_t wi = bit_pos >> 6;
            uint32_t bo = (uint32_t)(bit_pos & 63u);
            out_u64[wi] |= (v << bo);
            if (bo + total_bits > 64u) {
                out_u64[wi + 1u] |= (v >> (64u - bo));
            }
            bit_pos += (size_t)total_bits;
        }
    }
}

int prix_step_sum_sub_blocks_mod2l(const uint64_t* a, const uint64_t* b, uint64_t* out,
                                   size_t n, const int64_t* meta, size_t meta_len) {
    if (n == 0) return 0;
    if (!a || !b || !out) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const size_t n_blk = lay.n_blocks;
    const uint64_t work = (uint64_t)n * (uint64_t)lay.cdf_words;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, work >= 4096ULL) {
        size_t j0 = (size_t)_j_beg;
        size_t len = (size_t)(_j_end - _j_beg);
        for (size_t bi = 0; bi < n_blk; ++bi) {
            size_t p0 = (size_t)lay.block_plane_offsets[bi] * n + j0;
            step_sum_sub_planes_mod2l(out + p0, a + p0, b + p0, n, n, n, len, (uint32_t)lay.block_ls[bi]);
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_add_blocks_mod2l(const uint64_t* a, const uint64_t* b, uint64_t* out,
                                   size_t n, const int64_t* meta, size_t meta_len) {
    if (n == 0) return 0;
    if (!a || !b || !out) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const size_t n_blk = lay.n_blocks;
    const uint64_t work = (uint64_t)n * (uint64_t)lay.cdf_words;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, work >= 4096ULL) {
        size_t j0 = (size_t)_j_beg;
        size_t len = (size_t)(_j_end - _j_beg);
        for (size_t bi = 0; bi < n_blk; ++bi) {
            size_t p0 = (size_t)lay.block_plane_offsets[bi] * n + j0;
            step_sum_add_planes_mod2l(out + p0, a + p0, b + p0, n, n, n, len, (uint32_t)lay.block_ls[bi]);
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_r1(const int64_t* c, const int64_t* offsets, const int64_t* cdf_share,
                     const int64_t* rho_share, size_t n, size_t k_thresh, size_t packed_n,
                     int is_rank0, int c_is_stack, int pack_wire,
                     const int64_t* meta, size_t meta_len,
                     uint32_t* out_s, int64_t* out_wire) {
    if (n == 0 || k_thresh == 0) return 0;
    if (!c || !cdf_share || !rho_share) return -1;
    if (!c_is_stack && !offsets) return -1;
    if (pack_wire && !out_wire) return -1;
    if (!pack_wire && !out_s) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (pack_wire && lay.r2_bits > 64u) return -1;

    const uint64_t* cdf_u = (const uint64_t*)cdf_share;
    const uint64_t* rho_u = (const uint64_t*)rho_share;
    const size_t rho_per_k = (size_t)lay.rho_words * packed_n;
    const uint32_t r0 = is_rank0 ? 1u : 0u;
    const uint32_t r2_bits = lay.r2_bits;

    if (!pack_wire) {
        const uint64_t work = (uint64_t)k_thresh * (uint64_t)n;
        PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, work >= 2048ULL) {
            uint32_t rho_slots[PRIX_SUM_MAX_M];
            uint32_t sk_arr[PRIX_SUM_MAX_M];
            for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
                size_t j = (size_t)jj;
                uint64_t cj0 = (uint64_t)c[j];
                for (size_t t = 0; t < k_thresh; ++t) {
                    uint64_t c_u = c_is_stack ? (uint64_t)c[t * n + j] : (cj0 - (uint64_t)offsets[t]);
                    step_sum_unpack_rho_elem(rho_u, t * rho_per_k, packed_n, j, &lay, rho_slots);
                    (void)step_sum_r1_elem(c_u, cdf_u, n, j, rho_slots, &lay, r0, sk_arr);
                    uint32_t* dst = out_s + t * (size_t)lay.M * n + j;
                    for (uint32_t k = 0; k < lay.M; ++k) {
                        dst[(size_t)k * n] = sk_arr[k];
                    }
                }
            }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }

    uint64_t* out_u64 = (uint64_t*)out_wire;
    if (k_thresh == 1u) {
        const size_t g_per_t = (n + 63u) / 64u;
        const size_t n_words = (n * (size_t)r2_bits + 63u) / 64u;
        PRIX_PARALLEL_RANGE_BEGIN(_g_beg, _g_end, (ptrdiff_t)g_per_t, n >= 2048u && g_per_t > 1u) {
            uint32_t rho_slots[PRIX_SUM_MAX_M];
            for (ptrdiff_t gg = _g_beg; gg < _g_end; ++gg) {
                size_t g = (size_t)gg;
                size_t j0 = g * 64u;
                size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
                size_t bit_base = j0 * (size_t)r2_bits;
                size_t w_lo = bit_base >> 6;
                size_t w_hi = ((j0 + len) * (size_t)r2_bits + 63u) >> 6;
                if (w_hi > n_words) w_hi = n_words;
                for (size_t w = w_lo; w < w_hi; ++w) out_u64[w] = 0ULL;
                size_t bit_pos = bit_base;
                uint64_t off0 = c_is_stack ? 0ULL : (uint64_t)offsets[0];
                for (size_t k = 0; k < len; ++k) {
                    size_t j = j0 + k;
                    uint64_t c_u = c_is_stack ? (uint64_t)c[j] : ((uint64_t)c[j] - off0);
                    step_sum_unpack_rho_elem(rho_u, 0u, packed_n, j, &lay, rho_slots);
                    uint64_t rw = (r2_bits <= 32u)
                                      ? (uint64_t)step_sum_r1_elem(c_u, cdf_u, n, j, rho_slots, &lay, r0, NULL)
                                      : step_sum_r1_elem_u64(c_u, cdf_u, n, j, rho_slots, &lay, r0);
                    size_t wi = bit_pos >> 6;
                    uint32_t bo = (uint32_t)(bit_pos & 63u);
                    out_u64[wi] |= (rw << bo);
                    if (bo + r2_bits > 64u) {
                        out_u64[wi + 1u] |= (rw >> (64u - bo));
                    }
                    bit_pos += (size_t)r2_bits;
                }
            }
        } PRIX_PARALLEL_RANGE_END;
        return 0;
    }

    if ((n % 64u) == 0u) {
        const size_t g_per_t = n / 64u;
        const size_t n_words = (k_thresh * n * (size_t)r2_bits + 63u) / 64u;
        /* For shared c (!c_is_stack), loop j inner-outer across k_thresh inside each 64-elem tile
         * so upper chunk CDF lookups remain memoized across nearby shifted thresholds c - offsets[t]. */
        int oom = 0;
        int* oom_p = &oom;
        PRIX_PARALLEL_RANGE_BEGIN(_g_beg, _g_end, (ptrdiff_t)g_per_t, k_thresh * n >= 2048u && g_per_t > 1u) {
            uint32_t rho_slots[PRIX_SUM_MAX_M];
            uint32_t prev_ch[PRIX_SUM_MAX_C];
            uint32_t prev_lt[PRIX_SUM_MAX_C];
            uint32_t prev_eq[PRIX_SUM_MAX_C];
            uint64_t stack_rw[64u * 64u];
            uint64_t* rw_buf = stack_rw;
            if (!c_is_stack && k_thresh > 64u) {
                rw_buf = (uint64_t*)malloc(k_thresh * 64u * sizeof(uint64_t));
                if (!rw_buf) {
                    __atomic_store_n(oom_p, 1, __ATOMIC_RELAXED);
                }
            }
            if (rw_buf) {
                for (ptrdiff_t gg = _g_beg; gg < _g_end; ++gg) {
                    size_t g = (size_t)gg;
                    size_t j0 = g * 64u;
                    if (!c_is_stack) {
                        for (size_t k = 0; k < 64u; ++k) {
                            size_t j = j0 + k;
                            uint64_t cj = (uint64_t)c[j];
                            for (uint32_t h = 0; h < lay.C; ++h) prev_ch[h] = UINT32_MAX;
                            for (size_t t = 0; t < k_thresh; ++t) {
                                uint64_t c_u = cj - (uint64_t)offsets[t];
                                step_sum_unpack_rho_elem(rho_u, t * rho_per_k, packed_n, j, &lay, rho_slots);
                                rw_buf[t * 64u + k] =
                                    (r2_bits <= 32u)
                                        ? (uint64_t)step_sum_r1_elem_cached(
                                              c_u, cdf_u, n, j, rho_slots, &lay, r0, NULL,
                                              prev_ch, prev_lt, prev_eq)
                                        : step_sum_r1_elem_u64_cached(
                                              c_u, cdf_u, n, j, rho_slots, &lay, r0,
                                              prev_ch, prev_lt, prev_eq);
                            }
                        }
                        for (size_t t = 0; t < k_thresh; ++t) {
                            size_t row0 = t * n + j0;
                            size_t bit_base = row0 * (size_t)r2_bits;
                            size_t w_lo = bit_base >> 6;
                            size_t w_hi = ((row0 + 64u) * (size_t)r2_bits + 63u) >> 6;
                            if (w_hi > n_words) w_hi = n_words;
                            for (size_t w = w_lo; w < w_hi; ++w) out_u64[w] = 0ULL;
                            size_t bit_pos = bit_base;
                            const uint64_t* rwp = rw_buf + t * 64u;
                            for (size_t k = 0; k < 64u; ++k) {
                                uint64_t rw = rwp[k];
                                size_t wi = bit_pos >> 6;
                                uint32_t bo = (uint32_t)(bit_pos & 63u);
                                out_u64[wi] |= (rw << bo);
                                if (bo + r2_bits > 64u) {
                                    out_u64[wi + 1u] |= (rw >> (64u - bo));
                                }
                                bit_pos += (size_t)r2_bits;
                            }
                        }
                    } else {
                        for (size_t t = 0; t < k_thresh; ++t) {
                            size_t row0 = t * n + j0;
                            size_t bit_base = row0 * (size_t)r2_bits;
                            size_t w_lo = bit_base >> 6;
                            size_t w_hi = ((row0 + 64u) * (size_t)r2_bits + 63u) >> 6;
                            if (w_hi > n_words) w_hi = n_words;
                            for (size_t w = w_lo; w < w_hi; ++w) out_u64[w] = 0ULL;
                            size_t bit_pos = bit_base;
                            for (size_t k = 0; k < 64u; ++k) {
                                size_t j = j0 + k;
                                uint64_t c_u = (uint64_t)c[t * n + j];
                                step_sum_unpack_rho_elem(rho_u, t * rho_per_k, packed_n, j, &lay, rho_slots);
                                uint64_t rw = (r2_bits <= 32u)
                                                  ? (uint64_t)step_sum_r1_elem(c_u, cdf_u, n, j, rho_slots, &lay, r0, NULL)
                                                  : step_sum_r1_elem_u64(c_u, cdf_u, n, j, rho_slots, &lay, r0);
                                size_t wi = bit_pos >> 6;
                                uint32_t bo = (uint32_t)(bit_pos & 63u);
                                out_u64[wi] |= (rw << bo);
                                if (bo + r2_bits > 64u) {
                                    out_u64[wi + 1u] |= (rw >> (64u - bo));
                                }
                                bit_pos += (size_t)r2_bits;
                            }
                        }
                    }
                }
                if (rw_buf != stack_rw) free(rw_buf);
            }
        } PRIX_PARALLEL_RANGE_END;
        return oom ? -3 : 0;
    }

    const size_t total_rows = k_thresh * n;
    const size_t n_groups = (total_rows + 63u) / 64u;
    if (r2_bits <= 32u) {
        uint32_t* tmp_rows = (uint32_t*)malloc(total_rows * sizeof(uint32_t));
        if (!tmp_rows) return -3;
        PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, total_rows >= 2048u) {
            uint32_t rho_slots[PRIX_SUM_MAX_M];
            uint32_t prev_ch[PRIX_SUM_MAX_C];
            uint32_t prev_lt[PRIX_SUM_MAX_C];
            uint32_t prev_eq[PRIX_SUM_MAX_C];
            for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
                size_t j = (size_t)jj;
                uint64_t cj0 = (uint64_t)c[j];
                for (uint32_t h = 0; h < lay.C; ++h) prev_ch[h] = UINT32_MAX;
                for (size_t t = 0; t < k_thresh; ++t) {
                    uint64_t c_u = c_is_stack ? (uint64_t)c[t * n + j] : (cj0 - (uint64_t)offsets[t]);
                    step_sum_unpack_rho_elem(rho_u, t * rho_per_k, packed_n, j, &lay, rho_slots);
                    tmp_rows[t * n + j] = step_sum_r1_elem_cached(
                        c_u, cdf_u, n, j, rho_slots, &lay, r0, NULL, prev_ch, prev_lt, prev_eq);
                }
            }
        } PRIX_PARALLEL_RANGE_END;
        PRIX_PARALLEL_RANGE_BEGIN(_g_beg, _g_end, (ptrdiff_t)n_groups, total_rows >= 2048u && n_groups > 1u) {
            step_sum_pack_rows_u32_range(tmp_rows, total_rows, r2_bits, (size_t)_g_beg, (size_t)_g_end, out_u64);
        } PRIX_PARALLEL_RANGE_END;
        free(tmp_rows);
    } else {
        uint64_t* tmp_rows = (uint64_t*)malloc(total_rows * sizeof(uint64_t));
        if (!tmp_rows) return -3;
        PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, total_rows >= 2048u) {
            uint32_t rho_slots[PRIX_SUM_MAX_M];
            uint32_t prev_ch[PRIX_SUM_MAX_C];
            uint32_t prev_lt[PRIX_SUM_MAX_C];
            uint32_t prev_eq[PRIX_SUM_MAX_C];
            for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
                size_t j = (size_t)jj;
                uint64_t cj0 = (uint64_t)c[j];
                for (uint32_t h = 0; h < lay.C; ++h) prev_ch[h] = UINT32_MAX;
                for (size_t t = 0; t < k_thresh; ++t) {
                    uint64_t c_u = c_is_stack ? (uint64_t)c[t * n + j] : (cj0 - (uint64_t)offsets[t]);
                    step_sum_unpack_rho_elem(rho_u, t * rho_per_k, packed_n, j, &lay, rho_slots);
                    tmp_rows[t * n + j] = step_sum_r1_elem_u64_cached(
                        c_u, cdf_u, n, j, rho_slots, &lay, r0, prev_ch, prev_lt, prev_eq);
                }
            }
        } PRIX_PARALLEL_RANGE_END;
        PRIX_PARALLEL_RANGE_BEGIN(_g_beg, _g_end, (ptrdiff_t)n_groups, total_rows >= 2048u && n_groups > 1u) {
            step_sum_pack_rows_range(tmp_rows, total_rows, r2_bits, (size_t)_g_beg, (size_t)_g_end, out_u64);
        } PRIX_PARALLEL_RANGE_END;
        free(tmp_rows);
    }
    return 0;
}

int prix_unpack_summed_mod(const uint64_t* stacked, size_t ws, size_t n_words,
                           size_t batch, size_t n_inner, const int64_t* l_ks, size_t n_slots,
                           uint32_t* out_u32, int64_t* out_i64) {
    if (batch == 0 || n_inner == 0 || n_slots == 0) return 0;
    if (!stacked || !l_ks || ws == 0 || n_slots > PRIX_SUM_MAX_M) return -1;
    uint32_t off_arr[PRIX_SUM_MAX_M];
    uint64_t mask_arr[PRIX_SUM_MAX_M];
    uint32_t total_bits = 0u;
    for (size_t k = 0; k < n_slots; ++k) {
        int64_t lk = l_ks[k];
        if (lk < 1 || lk > 64) return -1;
        off_arr[k] = total_bits;
        mask_arr[k] = (lk == 64) ? ~0ULL : ((1ULL << (uint32_t)lk) - 1ULL);
        total_bits += (uint32_t)lk;
    }
    if (total_bits < 1u || total_bits > 64u) return -1;
    const size_t m_rows = batch * n_inner;
    const size_t need_words = (m_rows * (size_t)total_bits + 63u) / 64u;
    if (n_words < need_words) return -1;
    const int out_is_u32 = (total_bits <= 32u);
    if (out_is_u32 && !out_u32) return -1;
    if (!out_is_u32 && !out_i64) return -1;

    const uint32_t* off_p = off_arr;
    const uint64_t* mask_p = mask_arr;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_RANGE_BEGIN(_r_beg, _r_end, (ptrdiff_t)m_rows, m_rows >= 2048u) {
        uint64_t win_buf[16];
        uint64_t* wins = NULL;
        if (ws != 2u) {
            wins = (ws <= 16u) ? win_buf : (uint64_t*)malloc(ws * sizeof(uint64_t));
            if (!wins) {
                __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
            }
        }
        if (ws == 2u || wins) {
            for (ptrdiff_t rr = _r_beg; rr < _r_end; ++rr) {
                size_t row = (size_t)rr;
                size_t b_idx = row / n_inner;
                size_t j = row % n_inner;
                size_t out_base = b_idx * n_slots * n_inner + j;
                size_t bit_pos = row * (size_t)total_bits;
                size_t wi = bit_pos >> 6;
                uint32_t bo = (uint32_t)(bit_pos & 63u);
                if (ws == 2u) {
                    const uint64_t* s0 = stacked;
                    const uint64_t* s1 = stacked + n_words;
                    uint64_t w0 = s0[wi] >> bo;
                    uint64_t w1 = s1[wi] >> bo;
                    if (bo + total_bits > 64u) {
                        uint32_t rsh = 64u - bo;
                        w0 |= s0[wi + 1u] << rsh;
                        w1 |= s1[wi + 1u] << rsh;
                    }
                    for (size_t k = 0; k < n_slots; ++k) {
                        uint64_t m = mask_p[k];
                        uint32_t sh = off_p[k];
                        uint64_t sum = ((w0 >> sh) & m) + ((w1 >> sh) & m);
                        if (out_is_u32) {
                            out_u32[out_base + k * n_inner] = (uint32_t)(sum & m);
                        } else {
                            out_i64[out_base + k * n_inner] = (int64_t)(sum & m);
                        }
                    }
                } else {
                    for (size_t p = 0; p < ws; ++p) {
                        const uint64_t* sp = stacked + p * n_words;
                        uint64_t wp = sp[wi] >> bo;
                        if (bo + total_bits > 64u) wp |= sp[wi + 1u] << (64u - bo);
                        wins[p] = wp;
                    }
                    for (size_t k = 0; k < n_slots; ++k) {
                        uint64_t m = mask_p[k];
                        uint32_t sh = off_p[k];
                        uint64_t sum = 0ULL;
                        for (size_t p = 0; p < ws; ++p) sum += (wins[p] >> sh) & m;
                        if (out_is_u32) {
                            out_u32[out_base + k * n_inner] = (uint32_t)(sum & m);
                        } else {
                            out_i64[out_base + k * n_inner] = (int64_t)(sum & m);
                        }
                    }
                }
            }
        }
        if (wins && wins != win_buf) free(wins);
    } PRIX_PARALLEL_RANGE_END;
    return failed ? -3 : 0;
}

int prix_step_sum_r2_cmp(const int64_t* c, const void* s_ptr, int s_is_u32,
                         const int64_t* blk, const int64_t* q_opt, int has_q,
                         uint32_t lut_offset, size_t n, int is_rank0,
                         const int64_t* meta, size_t meta_len, int64_t* out) {
    if (n == 0) return 0;
    if (!c || !s_ptr || !blk || !out || (has_q && !q_opt)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, n >= 2048u) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            size_t j = (size_t)jj;
            if (lay.kind == 0u) {
                uint64_t q = (uint64_t)(has_q ? q_opt[j] : blk[(size_t)lay.cdf_words * n + j]);
                uint64_t q_coeff = r0 - 2ULL * q;
                uint64_t qb = q + step_sum_eval_lut_elem(s_u32, s_u64, s_is_u32, n, j, blk, n, lut_offset, &lay, q_coeff);
                uint64_t p = ((uint64_t)c[j] >> (lay.nbits - 1u)) & 1ULL;
                uint64_t z = (1ULL - 2ULL * p) * qb + (is_rank0 ? p : 0ULL);
                out[j] = (int64_t)z;
            } else {
                uint64_t res = step_sum_eval_lut_elem(s_u32, s_u64, s_is_u32, n, j, blk, n, lut_offset, &lay, r0);
                out[j] = (int64_t)res;
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_r2_ars(const int64_t* c, const void* s_ptr, int s_is_u32,
                         const int64_t* blk, int64_t shift, size_t n, int is_rank0,
                         const int64_t* meta, size_t meta_len, int64_t* out) {
    if (shift < 1 || shift > 62) return -1;
    if (n == 0) return 0;
    if (!c || !s_ptr || !blk || !out) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t sh = (uint32_t)shift;
    const uint64_t w_scale = 1ULL << (64u - sh);
    const uint64_t bias = is_rank0 ? (1ULL << (62u - sh)) : 0ULL;
    const uint32_t lut_off = lay.cdf_words;
    const int64_t* r_hi_row = blk + (size_t)(lut_off + lay.lut_words) * n;
    const int64_t* r_msb_row = blk + (size_t)(lut_off + lay.lut_words + 1u) * n;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, n >= 2048u) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            size_t j = (size_t)jj;
            uint64_t b_lo = step_sum_eval_lut_elem(s_u32, s_u64, s_is_u32, n, j, blk, n, lut_off, &lay, r0);
            uint64_t cu = (uint64_t)c[j];
            uint64_t not_msb = 1ULL - (cu >> 63);
            uint64_t y = (0ULL - (uint64_t)r_hi_row[j]) + (w_scale * not_msb * (uint64_t)r_msb_row[j]) - b_lo;
            if (is_rank0) y = y + (cu >> sh) - bias;
            out[j] = (int64_t)y;
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

#define PRIX_TELE_MAX_C 64

typedef struct {
    uint32_t shift;
    uint32_t C;
    uint32_t table_words;
    int32_t odd_mid_idx;
    uint32_t k_per;
    uint32_t n_u_words;
    int32_t b_word;
    uint32_t b_bit;
    int all_1bit;
    uint8_t chunks[PRIX_TELE_MAX_C];
    uint8_t shifts[PRIX_TELE_MAX_C];
    uint32_t row_offsets[PRIX_TELE_MAX_C];
    int8_t signs[PRIX_TELE_MAX_C];
} prix_tele_layout_t;

static int prix_parse_tele_layout(const int64_t* meta, size_t meta_len, prix_tele_layout_t* lay) {
    if (!meta || !lay || meta_len < 12) return -1;
    int64_t shift = meta[0];
    int64_t C = meta[1];
    int64_t table_words = meta[2];
    int64_t odd_mid_idx = meta[3];
    int64_t k_per = meta[4];
    int64_t n_u_words = meta[5];
    int64_t b_word = meta[6];
    int64_t b_bit = meta[7];
    if (shift < 1 || shift > 62) return -1;
    if (C < 1 || C > 62) return -1;
    if (table_words < 1 || k_per < 1 || n_u_words < 0 || n_u_words > PRIX_TELE_MAX_C) return -1;
    if (odd_mid_idx < -1 || odd_mid_idx >= C) return -1;
    if (odd_mid_idx >= 0 && (b_word < 0 || b_word >= n_u_words || b_bit < 0 || b_bit >= 64)) return -1;
    if (meta_len != (size_t)(8 + 4 * C)) return -1;

    lay->shift = (uint32_t)shift;
    lay->C = (uint32_t)C;
    lay->table_words = (uint32_t)table_words;
    lay->odd_mid_idx = (int32_t)odd_mid_idx;
    lay->k_per = (uint32_t)k_per;
    lay->n_u_words = (uint32_t)n_u_words;
    lay->b_word = (int32_t)b_word;
    lay->b_bit = (uint32_t)b_bit;
    lay->all_1bit = 1;

    const int64_t* p = meta + 8;
    uint32_t expected_rows = 0u;
    for (uint32_t h = 0; h < lay->C; ++h) {
        int64_t w = p[h];
        int64_t sh = p[C + h];
        int64_t ro = p[2 * C + h];
        int64_t sg = p[3 * C + h];
        if (w < 1 || w > 12 || sh < 0 || sh + w > shift) return -1;
        if (ro != (int64_t)expected_rows) return -1;
        if (sg != 1 && sg != -1) return -1;
        lay->chunks[h] = (uint8_t)w;
        lay->shifts[h] = (uint8_t)sh;
        lay->row_offsets[h] = (uint32_t)ro;
        lay->signs[h] = (int8_t)sg;
        if (w != 1) lay->all_1bit = 0;
        expected_rows += (1u << (uint32_t)w) - 1u;
    }
    if (expected_rows != lay->table_words) return -1;
    return 0;
}

static inline void step_tele_add_mod_s(int64_t* q, uint64_t* rem, uint64_t addend, uint64_t S) {
    uint64_t s = *rem + addend;
    uint64_t c = (s >= S) ? 1ULL : 0ULL;
    *rem = c ? (s - S) : s;
    *q += (int64_t)c;
}

static inline void step_tele_sub_mod_s(int64_t* q, uint64_t* rem, uint64_t subend, uint64_t mask) {
    uint64_t bor = (*rem < subend) ? 1ULL : 0ULL;
    *rem = (*rem - subend) & mask;
    *q -= (int64_t)bor;
}

static void step_tele_write_blk_tile(const uint64_t* r_buf, const uint64_t* u_tile,
                                     size_t u_stride, size_t len,
                                     const prix_tele_layout_t* lay,
                                     uint64_t* blk_tile, size_t dst_stride) {
    if (lay->shift == 1u) {
        uint64_t* rhi_row = blk_tile;
        uint64_t* rmsb_row = blk_tile + dst_stride;
        uint64_t* t_row = blk_tile + 2u * dst_stride;
        for (size_t i = 0; i < len; ++i) {
            uint64_t ru = r_buf[i];
            uint64_t r0 = ru & 1ULL;
            rhi_row[i] = (ru >> 1) + r0;
            rmsb_row[i] = ru >> 63;
            t_row[i] = 0ULL - r0;
        }
        return;
    }

    const uint32_t m = lay->shift;
    const uint64_t S = 1ULL << m;
    const uint64_t mask = S - 1ULL;
    uint64_t* rhi_row = blk_tile;
    uint64_t* rmsb_row = blk_tile + dst_stride;
    for (size_t i = 0; i < len; ++i) {
        uint64_t ru = r_buf[i];
        rhi_row[i] = ru >> m;
        rmsb_row[i] = ru >> 63;
    }

    for (uint32_t h = 0; h < lay->C; ++h) {
        const uint32_t w = lay->chunks[h];
        const uint32_t sh = lay->shifts[h];
        const int8_t sgn = lay->signs[h];
        const uint32_t n_vals = 1u << w;
        const uint64_t w_mask = (uint64_t)(n_vals - 1u);
        const int has_plus = (h + 1u < lay->C);
        const int has_minus = (h > 0u);
        const int is_odd_mid = ((int32_t)h == lay->odd_mid_idx);
        const uint32_t pw = has_plus ? (h / lay->k_per) : 0u;
        const uint32_t ps = has_plus ? ((h % lay->k_per) * m) : 0u;
        const uint32_t mw = has_minus ? ((h - 1u) / lay->k_per) : 0u;
        const uint32_t ms = has_minus ? (((h - 1u) % lay->k_per) * m) : 0u;
        uint64_t* dst_base = blk_tile + (size_t)(2u + lay->row_offsets[h]) * dst_stride;

        for (size_t i = 0; i < len; ++i) {
            uint64_t r_h = (r_buf[i] >> sh) & w_mask;
            uint64_t u_plus = has_plus ? ((u_tile[(size_t)pw * u_stride + i] >> ps) & mask) : 0ULL;
            uint64_t u_minus = has_minus ? ((u_tile[(size_t)mw * u_stride + i] >> ms) & mask) : 0ULL;
            uint64_t mid_off = 0ULL;
            if (is_odd_mid) {
                uint64_t b_bit = (u_tile[(size_t)lay->b_word * u_stride + i] >> lay->b_bit) & 1ULL;
                mid_off = (S >> 1) - b_bit;
            }
            int64_t q0 = 0;
            uint64_t rem0 = (r_h << sh) & mask;
            if (has_plus) step_tele_add_mod_s(&q0, &rem0, u_plus, S);
            if (has_minus) step_tele_sub_mod_s(&q0, &rem0, u_minus, mask);
            if (is_odd_mid) step_tele_add_mod_s(&q0, &rem0, mid_off, S);
            int64_t t0 = (sgn == 1) ? q0 : (q0 + (rem0 != 0ULL ? 1 : 0));
            rhi_row[i] += (uint64_t)t0;

            for (uint32_t v = 1u; v < n_vals; ++v) {
                int64_t q = (v > r_h) ? -1 : 0;
                uint64_t rem = ((r_h - (uint64_t)v) << sh) & mask;
                if (has_plus) step_tele_add_mod_s(&q, &rem, u_plus, S);
                if (has_minus) step_tele_sub_mod_s(&q, &rem, u_minus, mask);
                if (is_odd_mid) step_tele_add_mod_s(&q, &rem, mid_off, S);
                int64_t tv = (sgn == 1) ? q : (q + (rem != 0ULL ? 1 : 0));
                dst_base[(size_t)(v - 1u) * dst_stride + i] = (uint64_t)(tv - t0);
            }
        }
    }
}

int prix_step_tele_eval(const int64_t* c, const int64_t* blk, size_t n, int is_rank0,
                        const int64_t* meta, size_t meta_len, int64_t* out) {
    if (n == 0) return 0;
    if (!c || !blk || !out) return -1;
    prix_tele_layout_t lay;
    if (prix_parse_tele_layout(meta, meta_len, &lay) != 0) return -1;
    const uint32_t sh = lay.shift;
    const uint64_t w_scale = 1ULL << (64u - sh);
    const uint64_t bias = is_rank0 ? (1ULL << (62u - sh)) : 0ULL;
    const int64_t* r_hi_row = blk;
    const int64_t* r_msb_row = blk + n;
    const size_t n_tiles = (n + 63u) >> 6;
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, (ptrdiff_t)n_tiles, n >= 2048u && n_tiles > 1u) {
        uint64_t cu_t[64];
        uint64_t acc_t[64];
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt << 6;
            size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                uint64_t cu = (uint64_t)c[j];
                cu_t[i] = cu;
                uint64_t not_msb = 1ULL - (cu >> 63);
                uint64_t y = (0ULL - (uint64_t)r_hi_row[j]) + (w_scale * not_msb * (uint64_t)r_msb_row[j]);
                if (is_rank0) y += (cu >> sh) - bias;
                acc_t[i] = y;
            }
            if (lay.all_1bit) {
                for (uint32_t h = 0; h < lay.C; ++h) {
                    const uint64_t* row = (const uint64_t*)(blk + (size_t)(2u + h) * n + j0);
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t msk = 0ULL - ((cu_t[i] >> h) & 1ULL);
                        acc_t[i] -= (row[i] & msk);
                    }
                }
            } else {
                for (uint32_t h = 0; h < lay.C; ++h) {
                    uint32_t w = lay.chunks[h];
                    uint32_t sh_h = lay.shifts[h];
                    uint64_t mask_h = (1ULL << w) - 1ULL;
                    const int64_t* base_h = blk + (size_t)(2u + lay.row_offsets[h]) * n + j0;
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t c_h = (cu_t[i] >> sh_h) & mask_h;
                        if (c_h > 0ULL) {
                            acc_t[i] -= (uint64_t)base_h[(size_t)(c_h - 1u) * n + i];
                        }
                    }
                }
            }
            for (size_t i = 0; i < len; ++i) out[j0 + i] = (int64_t)acc_t[i];
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_r2_relu(const int64_t* c, const void* s_ptr, int s_is_u32,
                          const int64_t* blk, const int64_t* r_share,
                          const int64_t* x_opt, int has_x, size_t n, int is_rank0,
                          const int64_t* meta, size_t meta_len,
                          int64_t* out_z, int64_t* out_relu) {
    if (n == 0) return 0;
    if (!c || !s_ptr || !blk || !r_share || !out_z || !out_relu || (has_x && !x_opt)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0 || lay.kind != 0u) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t off = lay.cdf_words;
    const uint32_t tau_off = off + 1u;
    const uint32_t hq_idx = off + 1u + lay.lut_words;
    const uint32_t h_off = hq_idx + 1u;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, n >= 2048u) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            size_t j = (size_t)jj;
            uint64_t q = (uint64_t)blk[(size_t)off * n + j];
            uint64_t hq = (uint64_t)blk[(size_t)hq_idx * n + j];
            uint64_t rs = (uint64_t)r_share[j];
            uint64_t qb = q + step_sum_eval_lut_elem(s_u32, s_u64, s_is_u32, n, j, blk, n, tau_off, &lay, r0 - 2ULL * q);
            uint64_t rqb = hq + step_sum_eval_lut_elem(s_u32, s_u64, s_is_u32, n, j, blk, n, h_off, &lay, rs - 2ULL * hq);
            uint64_t cu = (uint64_t)c[j];
            uint64_t p = (cu >> (lay.nbits - 1u)) & 1ULL;
            uint64_t z = (1ULL - 2ULL * p) * qb + (is_rank0 ? p : 0ULL);
            uint64_t rz = p * rs + (1ULL - 2ULL * p) * rqb;
            uint64_t xz = cu * z - rz;
            uint64_t base_x = has_x ? (uint64_t)x_opt[j] : ((is_rank0 ? cu : 0ULL) - rs);
            out_z[j] = (int64_t)z;
            out_relu[j] = (int64_t)(base_x - xz);
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_r2_multi(const int64_t* c_in, const int64_t* offsets,
                           const void* s_ptr, int s_is_u32,
                           const int64_t* blk, size_t n, size_t k_thresh,
                           int is_rank0, int c_is_stack,
                           const int64_t* meta, size_t meta_len, int64_t* out) {
    if (n == 0 || k_thresh == 0) return 0;
    if (!c_in || !s_ptr || !blk || !out || (!c_is_stack && !offsets)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t lut_base = lay.cdf_words + ((lay.kind == 0u) ? 1u : 0u);
    const size_t s_stride = n;
    const size_t s_k_stride = (size_t)lay.M * n;
    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, k_thresh * n >= 2048u) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            size_t j = (size_t)jj;
            uint64_t c0 = (uint64_t)c_in[j];
            if (lay.kind == 0u) {
                uint64_t q = (uint64_t)blk[(size_t)lay.cdf_words * n + j];
                uint64_t q_coeff = r0 - 2ULL * q;
                for (size_t t = 0; t < k_thresh; ++t) {
                    const uint32_t* su32_t = s_u32 ? (s_u32 + t * s_k_stride) : NULL;
                    const uint64_t* su64_t = s_u64 ? (s_u64 + t * s_k_stride) : NULL;
                    uint64_t qb = q + step_sum_eval_lut_elem(su32_t, su64_t, s_is_u32, s_stride, j,
                                                              blk, n, lut_base + (uint32_t)t * lay.lut_words,
                                                              &lay, q_coeff);
                    uint64_t ct = c_is_stack ? (uint64_t)c_in[t * n + j] : (c0 - (uint64_t)offsets[t]);
                    uint64_t p = (ct >> (lay.nbits - 1u)) & 1ULL;
                    uint64_t z = (1ULL - 2ULL * p) * qb + (is_rank0 ? p : 0ULL);
                    out[t * n + j] = (int64_t)z;
                }
            } else {
                for (size_t t = 0; t < k_thresh; ++t) {
                    const uint32_t* su32_t = s_u32 ? (s_u32 + t * s_k_stride) : NULL;
                    const uint64_t* su64_t = s_u64 ? (s_u64 + t * s_k_stride) : NULL;
                    uint64_t z = step_sum_eval_lut_elem(su32_t, su64_t, s_is_u32, s_stride, j,
                                                        blk, n, lut_base + (uint32_t)t * lay.lut_words,
                                                        &lay, r0);
                    out[t * n + j] = (int64_t)z;
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_sum_r2_gate(const int64_t* c, const void* s_ptr, int s_is_u32,
                          const int64_t* blk, const int64_t* r_share,
                          int64_t w_int, size_t n, int is_rank0, int with_neg,
                          const int64_t* meta, size_t meta_len,
                          int64_t* out_z0, int64_t* out_check, int64_t* out_neg) {
    if (n == 0) return 0;
    if (!c || !s_ptr || !blk || !r_share || !out_z0 || !out_check || (with_neg && !out_neg)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0 || lay.kind != 0u) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint64_t w_u = (uint64_t)w_int;
    const uint64_t w_m1_u = (uint64_t)(w_int - 1);
    const uint32_t off = lay.cdf_words;
    const uint32_t tau0_off = off + 1u;
    const uint32_t tau1_off = tau0_off + lay.lut_words;
    const uint32_t tau2_off = tau0_off + 2u * lay.lut_words;
    const uint32_t hq_col = tau0_off + 3u * lay.lut_words;
    const uint32_t h_off = hq_col + 1u;
    const size_t s_k_stride = (size_t)lay.M * n;
    const uint32_t* s0_32 = s_u32;
    const uint32_t* s1_32 = s_u32 ? (s_u32 + s_k_stride) : NULL;
    const uint32_t* s2_32 = s_u32 ? (s_u32 + 2u * s_k_stride) : NULL;
    const uint64_t* s0_64 = s_u64;
    const uint64_t* s1_64 = s_u64 ? (s_u64 + s_k_stride) : NULL;
    const uint64_t* s2_64 = s_u64 ? (s_u64 + 2u * s_k_stride) : NULL;

    PRIX_PARALLEL_RANGE_BEGIN(_j_beg, _j_end, (ptrdiff_t)n, n >= 2048u) {
        for (ptrdiff_t jj = _j_beg; jj < _j_end; ++jj) {
            size_t j = (size_t)jj;
            uint64_t q = (uint64_t)blk[(size_t)off * n + j];
            uint64_t q_coeff = r0 - 2ULL * q;
            uint64_t c0 = (uint64_t)c[j];
            uint64_t c1 = c0 - w_u;
            uint64_t c2 = c0 + w_m1_u;

            uint64_t qb1 = q + step_sum_eval_lut_elem(s1_32, s1_64, s_is_u32, n, j, blk, n, tau1_off, &lay, q_coeff);
            uint64_t p1 = (c1 >> (lay.nbits - 1u)) & 1ULL;
            uint64_t z1 = (1ULL - 2ULL * p1) * qb1 + (is_rank0 ? p1 : 0ULL);

            uint64_t qb2 = q + step_sum_eval_lut_elem(s2_32, s2_64, s_is_u32, n, j, blk, n, tau2_off, &lay, q_coeff);
            uint64_t p2 = (c2 >> (lay.nbits - 1u)) & 1ULL;
            uint64_t z2 = (1ULL - 2ULL * p2) * qb2 + (is_rank0 ? p2 : 0ULL);

            out_check[j] = (int64_t)(z1 - z2);

            uint64_t qb0 = q + step_sum_eval_lut_elem(s0_32, s0_64, s_is_u32, n, j, blk, n, tau0_off, &lay, q_coeff);
            uint64_t p0 = (c0 >> (lay.nbits - 1u)) & 1ULL;
            uint64_t z0 = (1ULL - 2ULL * p0) * qb0 + (is_rank0 ? p0 : 0ULL);
            out_z0[j] = (int64_t)z0;

            if (with_neg) {
                uint64_t hq = (uint64_t)blk[(size_t)hq_col * n + j];
                uint64_t rs = (uint64_t)r_share[j];
                uint64_t rqb0 = hq + step_sum_eval_lut_elem(s0_32, s0_64, s_is_u32, n, j, blk, n, h_off, &lay, rs - 2ULL * hq);
                uint64_t rz0 = p0 * rs + (1ULL - 2ULL * p0) * rqb0;
                out_neg[j] = (int64_t)(c0 * z0 - rz0);
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

static inline void step_sum_eval_lut_tile(const uint32_t* s_u32, const uint64_t* s_u64, int s_is_u32,
                                            size_t s_stride, size_t j0, size_t len,
                                            const int64_t* blk, size_t n,
                                            uint32_t lut_offset, const prix_sum_layout_t* lay,
                                            const uint64_t* z_coeff, uint64_t* acc) {
    for (size_t i = 0; i < len; ++i) acc[i] = 0ULL;
    uint32_t off = lut_offset;
    uint32_t sk_t[64];
    uint64_t hit_t[64];
    uint64_t sum_t[64];
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t lk = lay->l_ks[k];
        uint32_t width_k = (1u << lk) - 1u;
        if (s_is_u32) {
            const uint32_t* sp = s_u32 + (size_t)k * s_stride + j0;
            for (size_t i = 0; i < len; ++i) sk_t[i] = sp[i] & width_k;
        } else {
            const uint64_t* sp = s_u64 + (size_t)k * s_stride + j0;
            for (size_t i = 0; i < len; ++i) sk_t[i] = (uint32_t)sp[i] & width_k;
        }
        for (size_t i = 0; i < len; ++i) {
            hit_t[i] = 0ULL;
            sum_t[i] = 0ULL;
        }
        for (uint32_t r = 0; r < width_k; ++r) {
            const uint64_t* row = (const uint64_t*)(blk + (size_t)(off + r) * n + j0);
            uint32_t target = r + 1u;
            for (size_t i = 0; i < len; ++i) {
                uint64_t v = row[i];
                sum_t[i] += v;
                if (sk_t[i] == target) hit_t[i] = v;
            }
        }
        uint64_t dk = lay->d_ks[k];
        for (size_t i = 0; i < len; ++i) {
            acc[i] += (sk_t[i] != 0u) ? hit_t[i] : ((dk * z_coeff[i]) - sum_t[i]);
        }
        off += width_k;
    }
}

static inline void step_sum_eval_lut_tile_k2(
    const uint32_t* s_u32, const uint64_t* s_u64, int s_is_u32,
    size_t s_stride, size_t j0, size_t len,
    const int64_t* blk, size_t n,
    uint32_t off0, uint32_t off1, const prix_sum_layout_t* lay,
    const uint64_t* z0, const uint64_t* z1, uint64_t* acc0, uint64_t* acc1) {
    for (size_t i = 0; i < len; ++i) {
        acc0[i] = 0ULL;
        acc1[i] = 0ULL;
    }
    uint32_t sk_t[64];
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t lk = lay->l_ks[k];
        uint32_t width_k = (1u << lk) - 1u;
        uint64_t dk = lay->d_ks[k];
        if (s_is_u32) {
            const uint32_t* sp = s_u32 + (size_t)k * s_stride + j0;
            for (size_t i = 0; i < len; ++i) sk_t[i] = sp[i] & width_k;
        } else {
            const uint64_t* sp = s_u64 + (size_t)k * s_stride + j0;
            for (size_t i = 0; i < len; ++i) sk_t[i] = (uint32_t)sp[i] & width_k;
        }
        if (width_k == 3u) {
            const uint64_t* a0 = (const uint64_t*)(blk + (size_t)off0 * n + j0);
            const uint64_t* a1 = (const uint64_t*)(blk + (size_t)(off0 + 1u) * n + j0);
            const uint64_t* a2 = (const uint64_t*)(blk + (size_t)(off0 + 2u) * n + j0);
            const uint64_t* b0 = (const uint64_t*)(blk + (size_t)off1 * n + j0);
            const uint64_t* b1 = (const uint64_t*)(blk + (size_t)(off1 + 1u) * n + j0);
            const uint64_t* b2 = (const uint64_t*)(blk + (size_t)(off1 + 2u) * n + j0);
            for (size_t i = 0; i < len; ++i) {
                uint32_t s = sk_t[i];
                uint64_t m1 = 0ULL - (uint64_t)(s == 1u);
                uint64_t m2 = 0ULL - (uint64_t)(s == 2u);
                uint64_t m3 = 0ULL - (uint64_t)(s == 3u);
                uint64_t u0 = a0[i], u1 = a1[i], u2 = a2[i];
                uint64_t v0 = b0[i], v1 = b1[i], v2 = b2[i];
                uint64_t hit0 = (u0 & m1) | (u1 & m2) | (u2 & m3);
                uint64_t hit1 = (v0 & m1) | (v1 & m2) | (v2 & m3);
                acc0[i] += (s != 0u) ? hit0 : (dk * z0[i] - (u0 + u1 + u2));
                acc1[i] += (s != 0u) ? hit1 : (dk * z1[i] - (v0 + v1 + v2));
            }
        } else {
            uint64_t hit0[64], sum0[64], hit1[64], sum1[64];
            for (size_t i = 0; i < len; ++i) {
                hit0[i] = 0ULL;
                sum0[i] = 0ULL;
                hit1[i] = 0ULL;
                sum1[i] = 0ULL;
            }
            for (uint32_t r = 0; r < width_k; ++r) {
                const uint64_t* r0p = (const uint64_t*)(blk + (size_t)(off0 + r) * n + j0);
                const uint64_t* r1p = (const uint64_t*)(blk + (size_t)(off1 + r) * n + j0);
                uint32_t target = r + 1u;
                for (size_t i = 0; i < len; ++i) {
                    uint64_t mr = 0ULL - (uint64_t)(sk_t[i] == target);
                    uint64_t u = r0p[i];
                    uint64_t v = r1p[i];
                    sum0[i] += u;
                    sum1[i] += v;
                    hit0[i] += (u & mr);
                    hit1[i] += (v & mr);
                }
            }
            for (size_t i = 0; i < len; ++i) {
                uint32_t nz = (sk_t[i] != 0u);
                acc0[i] += nz ? hit0[i] : ((dk * z0[i]) - sum0[i]);
                acc1[i] += nz ? hit1[i] : ((dk * z1[i]) - sum1[i]);
            }
        }
        off0 += width_k;
        off1 += width_k;
    }
}

int prix_step_bior2r_finish(const int64_t* a0, const int64_t* d_p,
                            const int64_t* d_q, const int64_t* d_r,
                            const void* s_ptr, int s_is_u32,
                            const int64_t* borrow_blk, size_t n, int is_rank0,
                            const int64_t* meta, size_t meta_len, int64_t* out) {
    if (n == 0) return 0;
    if (!a0 || !d_p || !d_q || !d_r || !s_ptr || !borrow_blk || !out) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t cdf_w = lay.cdf_words;
    const uint32_t lw = lay.lut_words;
    const int64_t* r_lo_row = borrow_blk + (size_t)(cdf_w + 3u * lw) * n;
    const int64_t* v_row = borrow_blk + (size_t)(cdf_w + 3u * lw + 1u) * n;
    const int64_t* u_pr_row = borrow_blk + (size_t)(cdf_w + 3u * lw + 2u) * n;
    const size_t n_tiles = (n + 63u) >> 6;

    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, (ptrdiff_t)n_tiles, n >= 2048u && n_tiles > 1u) {
        uint64_t r0_t[64], r_lo_t[64], v_t[64];
        uint64_t b_t[64], br_t[64], bv_t[64];
        for (size_t i = 0; i < 64u; ++i) r0_t[i] = r0;
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt << 6;
            size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
            for (size_t i = 0; i < len; ++i) {
                r_lo_t[i] = (uint64_t)r_lo_row[j0 + i];
                v_t[i] = (uint64_t)v_row[j0 + i];
            }
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, borrow_blk, n, cdf_w, &lay, r0_t, b_t);
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, borrow_blk, n, cdf_w + lw, &lay, r_lo_t, br_t);
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, borrow_blk, n, cdf_w + 2u * lw, &lay, v_t, bv_t);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                uint64_t y = (uint64_t)a0[j] - (uint64_t)d_p[j] * r_lo_t[i] - (uint64_t)u_pr_row[j]
                             + (uint64_t)d_q[j] * b_t[i] - (uint64_t)d_r[j] * br_t[i] + bv_t[i];
                out[j] = (int64_t)y;
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_y0_finish(const int64_t* c_f, const int64_t* offsets,
                        const int64_t* d_a, const int64_t* d_b, const int64_t* d_x,
                        const int64_t* x_sh,
                        const void* s_ptr, int s_is_u32,
                        const int64_t* cmp_blk, size_t n, size_t k_cmp,
                        int is_rank0, int one_sided, int with_x_mask,
                        int left_neg_one, int out_prec,
                        const int64_t* meta, size_t meta_len, int64_t* out) {
    size_t need_k = one_sided ? 1u : 2u;
    if (k_cmp != need_k || out_prec < 0 || out_prec >= 64) return -1;
    if (n == 0) return 0;
    if (!c_f || !offsets || !d_a || !d_b || !d_x || !x_sh || !s_ptr || !cmp_blk || !out) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.nbits == 0u || lay.nbits > 64u) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t cdf_w = lay.cdf_words;
    const uint32_t lw = lay.lut_words;
    const uint32_t nb_sh = lay.nbits - 1u;
    const uint32_t lut_base = cdf_w + (with_x_mask ? 7u : 5u);
    const size_t s_k_stride = (size_t)lay.M * n;
    const uint64_t off0 = (uint64_t)offsets[0];
    const uint64_t off1 = one_sided ? 0ULL : (uint64_t)offsets[1];
    const int64_t* q_row = cmp_blk + (size_t)cdf_w * n;
    const int64_t* r_lo_row = cmp_blk + (size_t)(cdf_w + 1u) * n;
    const int64_t* rq_row = cmp_blk + (size_t)(cdf_w + 2u) * n;
    const int64_t* v0_row = cmp_blk + (size_t)(cdf_w + 3u) * n;
    const int64_t* vq0_row = cmp_blk + (size_t)(cdf_w + 4u) * n;
    const int64_t* v1_row = with_x_mask ? (cmp_blk + (size_t)(cdf_w + 5u) * n) : v0_row;
    const int64_t* vq1_row = with_x_mask ? (cmp_blk + (size_t)(cdf_w + 6u) * n) : vq0_row;
    const size_t n_tiles = (n + 63u) >> 6;

    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, (ptrdiff_t)n_tiles, n >= 2048u && n_tiles > 1u) {
        uint64_t q_t[64], r_lo_t[64], rq_t[64], v0_t[64], vq0_t[64], v1_t[64], vq1_t[64];
        uint64_t zc_t[64], rc_t[64], v0c_t[64], v1c_t[64];
        uint64_t qb_t[64], rqb_t[64], vqb_t[64];
        uint64_t z0_t[64], rz0_t[64], vz0_t[64];
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt << 6;
            size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                q_t[i] = (uint64_t)q_row[j];
                r_lo_t[i] = (uint64_t)r_lo_row[j];
                rq_t[i] = (uint64_t)rq_row[j];
                v0_t[i] = (uint64_t)v0_row[j];
                vq0_t[i] = (uint64_t)vq0_row[j];
                zc_t[i] = r0 - 2ULL * q_t[i];
                rc_t[i] = r_lo_t[i] - 2ULL * rq_t[i];
                v0c_t[i] = v0_t[i] - 2ULL * vq0_t[i];
            }
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, cmp_blk, n, lut_base, &lay, zc_t, qb_t);
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, cmp_blk, n, lut_base + lw, &lay, rc_t, rqb_t);
            step_sum_eval_lut_tile(s_u32, s_u64, s_is_u32, n, j0, len, cmp_blk, n, lut_base + 2u * lw, &lay, v0c_t, vqb_t);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                uint64_t p0 = (((uint64_t)c_f[j] - off0) >> nb_sh) & 1ULL;
                uint64_t sgn0 = 1ULL - 2ULL * p0;
                z0_t[i] = p0 * r0 + sgn0 * (q_t[i] + qb_t[i]);
                rz0_t[i] = p0 * r_lo_t[i] + sgn0 * (rq_t[i] + rqb_t[i]);
                vz0_t[i] = p0 * v0_t[i] + sgn0 * (vq0_t[i] + vqb_t[i]);
            }
            if (one_sided) {
                for (size_t i = 0; i < len; ++i) {
                    size_t j = j0 + i;
                    out[j] = (int64_t)((uint64_t)d_a[j] * z0_t[i] - (uint64_t)d_b[j] * rz0_t[i] + vz0_t[i]);
                }
            } else {
                const uint32_t* s1_32 = s_u32 ? (s_u32 + s_k_stride) : NULL;
                const uint64_t* s1_64 = s_u64 ? (s_u64 + s_k_stride) : NULL;
                const uint32_t off_1 = lut_base + 3u * lw;
                const uint64_t* v1_ptr = v0c_t;
                if (with_x_mask) {
                    for (size_t i = 0; i < len; ++i) {
                        size_t j = j0 + i;
                        v1_t[i] = (uint64_t)v1_row[j];
                        vq1_t[i] = (uint64_t)vq1_row[j];
                        v1c_t[i] = v1_t[i] - 2ULL * vq1_t[i];
                    }
                    v1_ptr = v1c_t;
                }
                step_sum_eval_lut_tile(s1_32, s1_64, s_is_u32, n, j0, len, cmp_blk, n, off_1, &lay, zc_t, qb_t);
                step_sum_eval_lut_tile(s1_32, s1_64, s_is_u32, n, j0, len, cmp_blk, n, off_1 + lw, &lay, rc_t, rqb_t);
                step_sum_eval_lut_tile(s1_32, s1_64, s_is_u32, n, j0, len, cmp_blk, n, off_1 + 2u * lw, &lay, v1_ptr, vqb_t);
                for (size_t i = 0; i < len; ++i) {
                    size_t j = j0 + i;
                    uint64_t p1 = (((uint64_t)c_f[j] - off1) >> nb_sh) & 1ULL;
                    uint64_t sgn1 = 1ULL - 2ULL * p1;
                    uint64_t z1 = p1 * r0 + sgn1 * (q_t[i] + qb_t[i]);
                    uint64_t rz1 = p1 * r_lo_t[i] + sgn1 * (rq_t[i] + rqb_t[i]);
                    uint64_t v1_val = with_x_mask ? v1_t[i] : v0_t[i];
                    uint64_t vq1_val = with_x_mask ? vq1_t[i] : vq0_t[i];
                    uint64_t vz1 = p1 * v1_val + sgn1 * (vq1_val + vqb_t[i]);
                    uint64_t base = (uint64_t)d_a[j] * (z1 - z0_t[i]) - (uint64_t)d_b[j] * (rz1 - rz0_t[i]) + vz1 - vz0_t[i];
                    if (with_x_mask) {
                        out[j] = (int64_t)((uint64_t)x_sh[j] + base - (uint64_t)d_x[j] * z1);
                    } else {
                        uint64_t tail = r0 - z1 - (left_neg_one ? z0_t[i] : 0ULL);
                        out[j] = (int64_t)(base + (tail << (uint32_t)out_prec));
                    }
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_f2_xor_bits_packed(const int64_t* c6, const void* s6_ptr, int s_is_u32,
                                 const int64_t* f2_lut6, size_t n, size_t f2_w,
                                 int is_rank0, const int64_t* meta, size_t meta_len,
                                 int64_t* out_packed) {
    if (n == 0) return 0;
    if (!c6 || !s6_ptr || !f2_lut6 || !out_packed || f2_w == 0) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.nbits == 0u || lay.nbits > 64u) return -1;
    uint32_t total_f2_bits = 0u;
    for (uint32_t k = 0; k < lay.M; ++k) {
        total_f2_bits += (1u << lay.l_ks[k]);
    }
    if ((size_t)total_f2_bits > f2_w * 64u) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s6_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s6_ptr;
    const uint32_t nb_sh = lay.nbits - 1u;
    const size_t n_bits = 6u * n;
    const size_t n_words = (n_bits + 63u) / 64u;
    const size_t s_t_stride = (size_t)lay.M * n;
    const size_t lut_t_stride = f2_w * n;

    PRIX_PARALLEL_RANGE_BEGIN(_w_beg, _w_end, (ptrdiff_t)n_words, n_words >= 256u) {
        for (ptrdiff_t ww = _w_beg; ww < _w_end; ++ww) {
            size_t w = (size_t)ww;
            size_t g0 = w * 64u;
            size_t rem = n_bits - g0;
            size_t cnt = (rem < 64u) ? rem : 64u;
            size_t t = g0 / n;
            size_t j = g0 % n;
            uint64_t word = 0ULL;
            for (size_t b = 0; b < cnt; ++b) {
                uint64_t acc = is_rank0 ? (((uint64_t)c6[t * n + j] >> nb_sh) & 1ULL) : 0ULL;
                size_t s_base = t * s_t_stride + j;
                size_t lut_base = t * lut_t_stride + j;
                uint32_t bit_off = 0u;
                for (uint32_t k = 0; k < lay.M; ++k) {
                    uint32_t lk = lay.l_ks[k];
                    uint32_t raw_sk = s_is_u32
                        ? s_u32[s_base + (size_t)k * n]
                        : (uint32_t)s_u64[s_base + (size_t)k * n];
                    uint32_t sk = raw_sk & ((1u << lk) - 1u);
                    uint32_t gb = bit_off + sk;
                    uint64_t wd = (uint64_t)f2_lut6[lut_base + (size_t)(gb >> 6) * n];
                    acc ^= (wd >> (gb & 63u)) & 1ULL;
                    bit_off += (1u << lk);
                }
                word |= (acc & 1ULL) << (uint32_t)b;
                if (++j == n) {
                    j = 0;
                    ++t;
                }
            }
            out_packed[w] = (int64_t)word;
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_spline_f2_r2_wire(const int64_t* c, const int64_t* tau,
                                const void* s_ptr, int s_is_u32,
                                const int64_t* f2_packed, size_t n,
                                size_t k_thresh, uint32_t f2_b, uint32_t f2_w1,
                                uint32_t per_w, size_t n_f2w, int is_rank0,
                                const int64_t* meta, size_t meta_len,
                                int64_t* out_packed) {
    if (n == 0) return 0;
    if (!c || !tau || !s_ptr || !f2_packed || !out_packed || k_thresh == 0u ||
        f2_b == 0u || f2_w1 == 0u || per_w == 0u || n_f2w == 0u) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.nbits == 0u || lay.nbits > 64u) return -1;
    uint32_t total_f2_bits = 0u;
    for (uint32_t k = 0; k < lay.M; ++k) {
        total_f2_bits += (1u << lay.l_ks[k]);
    }
    if (total_f2_bits != f2_b || (size_t)total_f2_bits > (size_t)f2_w1 * 64u) {
        return -1;
    }
    if (f2_w1 == 1u && per_w > 1u) {
        if (f2_b * per_w > 64u || n_f2w != (k_thresh + per_w - 1u) / per_w) {
            return -1;
        }
    } else if (n_f2w != k_thresh * (size_t)f2_w1) {
        return -1;
    }

    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint32_t nb_sh = lay.nbits - 1u;
    const size_t n_bits = k_thresh * n;
    const size_t n_words = (n_bits + 63u) / 64u;
    const size_t s_t_stride = (size_t)lay.M * n;
    const size_t lut_t_stride = (size_t)f2_w1 * n;
    const int packed_words = (f2_w1 == 1u && per_w > 1u);

    PRIX_PARALLEL_RANGE_BEGIN(_w_beg, _w_end, (ptrdiff_t)n_words, n_words >= 128u) {
        for (ptrdiff_t ww = _w_beg; ww < _w_end; ++ww) {
            size_t w = (size_t)ww;
            size_t g0 = w * 64u;
            size_t rem = n_bits - g0;
            size_t cnt = (rem < 64u) ? rem : 64u;
            size_t t = g0 / n;
            size_t j = g0 % n;
            uint64_t word = 0ULL;
            for (size_t b = 0; b < cnt; ++b) {
                uint64_t acc = is_rank0
                    ? ((((uint64_t)c[j] - (uint64_t)tau[t]) >> nb_sh) & 1ULL)
                    : 0ULL;
                size_t s_base = t * s_t_stride + j;
                if (packed_words) {
                    size_t pw = t / (size_t)per_w;
                    uint32_t slot_sh = (uint32_t)(t % (size_t)per_w) * f2_b;
                    uint64_t lut_word = ((uint64_t)f2_packed[pw * n + j]) >> slot_sh;
                    uint32_t bit_off = 0u;
                    for (uint32_t k = 0; k < lay.M; ++k) {
                        uint32_t lk = lay.l_ks[k];
                        uint32_t raw_sk = s_is_u32
                            ? s_u32[s_base + (size_t)k * n]
                            : (uint32_t)s_u64[s_base + (size_t)k * n];
                        uint32_t sk = raw_sk & ((1u << lk) - 1u);
                        acc ^= (lut_word >> (bit_off + sk)) & 1ULL;
                        bit_off += (1u << lk);
                    }
                } else {
                    size_t lut_base = t * lut_t_stride + j;
                    uint32_t bit_off = 0u;
                    for (uint32_t k = 0; k < lay.M; ++k) {
                        uint32_t lk = lay.l_ks[k];
                        uint32_t raw_sk = s_is_u32
                            ? s_u32[s_base + (size_t)k * n]
                            : (uint32_t)s_u64[s_base + (size_t)k * n];
                        uint32_t sk = raw_sk & ((1u << lk) - 1u);
                        uint32_t gb = bit_off + sk;
                        uint64_t wd = (uint64_t)f2_packed[lut_base + (size_t)(gb >> 6) * n];
                        acc ^= (wd >> (gb & 63u)) & 1ULL;
                        bit_off += (1u << lk);
                    }
                }
                word |= (acc & 1ULL) << (uint32_t)b;
                if (++j == n) {
                    j = 0u;
                    ++t;
                }
            }
            out_packed[w] = (int64_t)word;
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_spline_f2_assemble(const int64_t* x_flat, const int64_t* c,
                                 const int64_t* r_sh, const int64_t* m_sh,
                                 const int64_t* rm_sh, const int64_t* z_packed,
                                 const int64_t* da0, const int64_t* da1,
                                 size_t n, size_t k_thresh,
                                 int64_t a_last_0, int64_t a_last_1,
                                 int is_rank0, int return_deriv,
                                 int64_t* y_out, int64_t* dy_out) {
    if (n == 0) return 0;
    if (!x_flat || !c || !r_sh || !m_sh || !rm_sh || !z_packed || !da0 || !da1 ||
        !y_out || k_thresh == 0u || (return_deriv && !dy_out)) {
        return -1;
    }
    const size_t n_tiles = (n + 63u) >> 6;
    const uint64_t al0 = (uint64_t)a_last_0;
    const uint64_t al1 = (uint64_t)a_last_1;
    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, (ptrdiff_t)n_tiles, n >= 2048u && n_tiles > 1u) {
        uint64_t y_t[64], zd_t[64], dy_t[64], c_t[64];
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt << 6;
            size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                c_t[i] = (uint64_t)c[j];
                y_t[i] = al1 * (uint64_t)x_flat[j] + (is_rank0 ? al0 : 0ULL);
                zd_t[i] = 0ULL;
                dy_t[i] = 0ULL;
            }
            for (size_t t = 0; t < k_thresh; ++t) {
                uint64_t d0 = (uint64_t)da0[t];
                uint64_t d1 = (uint64_t)da1[t];
                const int64_t* m_row = m_sh + t * n + j0;
                const int64_t* rm_row = rm_sh + t * n + j0;
                size_t g0 = t * n + j0;
                size_t w_idx = g0 >> 6;
                uint32_t bit = (uint32_t)(g0 & 63u);
                uint64_t w0 = (uint64_t)z_packed[w_idx];
                uint64_t w1 = (bit + len > 64u) ? (uint64_t)z_packed[w_idx + 1u] : 0ULL;
                uint64_t z_bits = (bit == 0u)
                    ? w0
                    : ((w0 >> bit) | (w1 << (64u - bit)));
                for (size_t i = 0; i < len; ++i) {
                    uint64_t z = (z_bits >> (uint32_t)i) & 1ULL;
                    uint64_t sgn = 1ULL - 2ULL * z;
                    uint64_t ct0 = d0 + d1 * c_t[i];
                    uint64_t m_v = (uint64_t)m_row[i];
                    uint64_t rm_v = (uint64_t)rm_row[i];
                    zd_t[i] += d1 * z;
                    y_t[i] += ct0 * sgn * m_v + d1 * sgn * rm_v + (is_rank0 ? (ct0 * z) : 0ULL);
                    if (return_deriv) dy_t[i] += d1 * sgn * m_v;
                }
            }
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                y_out[j] = (int64_t)(y_t[i] - zd_t[i] * (uint64_t)r_sh[j]);
                if (return_deriv) {
                    dy_out[j] = (int64_t)(dy_t[i] + (is_rank0 ? (al1 + zd_t[i]) : 0ULL));
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_step_spline_2r_assemble(const int64_t* c_eff, const int64_t* c_idx,
                                 const int64_t* c_pl, const int64_t* x_f_sh,
                                 const int64_t* neg_r_sh, const int64_t* bw_scaled_sh,
                                 const void* s_ptr, int s_is_u32,
                                 const int64_t* blk_sh, const int64_t* tau_c,
                                 const int64_t* da0, const int64_t* da1,
                                 size_t n, size_t k_thresh, uint32_t k_scales,
                                 int64_t a_last_0, int64_t a_last_1, int is_rank0,
                                 const int64_t* meta, size_t meta_len,
                                 int64_t* out) {
    if (n == 0) return 0;
    if (!c_eff || !c_idx || !c_pl || !x_f_sh || !neg_r_sh || !s_ptr || !blk_sh ||
        !tau_c || !da0 || !da1 || !out || k_thresh == 0u ||
        (k_scales != 2u && k_scales != 3u) || (k_scales == 3u && !bw_scaled_sh)) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.nbits == 0u || lay.nbits > 64u) return -1;
    const uint32_t* s_u32 = s_is_u32 ? (const uint32_t*)s_ptr : NULL;
    const uint64_t* s_u64 = s_is_u32 ? NULL : (const uint64_t*)s_ptr;
    const uint64_t r0 = is_rank0 ? 1ULL : 0ULL;
    const uint32_t cdf_w = lay.cdf_words;
    const uint32_t lw = lay.lut_words;
    const uint32_t nb_sh = lay.nbits - 1u;
    const uint32_t lut_base = cdf_w + k_scales;
    const size_t s_k_stride = (size_t)lay.M * n;
    const int64_t* q_row = blk_sh + (size_t)cdf_w * n;
    const int64_t* nrq_row = blk_sh + (size_t)(cdf_w + 1u) * n;
    const int64_t* bwq_row = (k_scales == 3u) ? (blk_sh + (size_t)(cdf_w + 2u) * n) : NULL;
    const uint64_t al0 = (uint64_t)a_last_0;
    const uint64_t al1 = (uint64_t)a_last_1;
    const size_t n_tiles = (n + 63u) >> 6;

    PRIX_PARALLEL_RANGE_BEGIN(_t_beg, _t_end, (ptrdiff_t)n_tiles, n >= 1024u && n_tiles > 1u) {
        uint64_t q_t[64], nr_t[64], nrq_t[64], bw_t[64], bwq_t[64], spl_t[64];
        uint64_t zc0_t[64], zc1_t[64], zc2_t[64];
        uint64_t qb0_t[64], qb1_t[64], qb2_t[64];
        uint64_t ce_t[64], ci_t[64], acc_t[64];
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt << 6;
            size_t len = (j0 + 64u <= n) ? 64u : (n - j0);
            for (size_t i = 0; i < len; ++i) {
                size_t j = j0 + i;
                q_t[i] = (uint64_t)q_row[j];
                nr_t[i] = (uint64_t)neg_r_sh[j];
                nrq_t[i] = (uint64_t)nrq_row[j];
                zc0_t[i] = r0 - 2ULL * q_t[i];
                zc1_t[i] = nr_t[i] - 2ULL * nrq_t[i];
                ce_t[i] = (uint64_t)c_eff[j];
                ci_t[i] = (uint64_t)c_idx[j];
                acc_t[i] = al1 * (uint64_t)x_f_sh[j] + (is_rank0 ? al0 : 0ULL);
                if (k_scales == 3u) {
                    bw_t[i] = (uint64_t)bw_scaled_sh[j];
                    bwq_t[i] = (uint64_t)bwq_row[j];
                    zc2_t[i] = bw_t[i] - 2ULL * bwq_t[i];
                    spl_t[i] = 1ULL - 2ULL * (uint64_t)c_pl[j];
                }
            }
            for (size_t t = 0; t < k_thresh; ++t) {
                const uint32_t* st_32 = s_u32 ? (s_u32 + t * s_k_stride) : NULL;
                const uint64_t* st_64 = s_u64 ? (s_u64 + t * s_k_stride) : NULL;
                const uint32_t off_t = lut_base + (uint32_t)t * k_scales * lw;
                if (k_scales == 2u) {
                    step_sum_eval_lut_tile_k2(
                        st_32, st_64, s_is_u32, n, j0, len, blk_sh, n, off_t, off_t + lw, &lay,
                        zc0_t, zc1_t, qb0_t, qb1_t);
                } else {
                    step_sum_eval_lut_tile(st_32, st_64, s_is_u32, n, j0, len, blk_sh, n, off_t, &lay, zc0_t, qb0_t);
                    step_sum_eval_lut_tile(st_32, st_64, s_is_u32, n, j0, len, blk_sh, n, off_t + lw, &lay, zc1_t, qb1_t);
                    step_sum_eval_lut_tile(st_32, st_64, s_is_u32, n, j0, len, blk_sh, n, off_t + 2u * lw, &lay, zc2_t, qb2_t);
                }
                const uint64_t tau_t = (uint64_t)tau_c[t];
                const uint64_t d0 = (uint64_t)da0[t];
                const uint64_t d1 = (uint64_t)da1[t];
                for (size_t i = 0; i < len; ++i) {
                    uint64_t p_t = ((ci_t[i] - tau_t) >> nb_sh) & 1ULL;
                    uint64_t sgn = 1ULL - 2ULL * p_t;
                    uint64_t v0 = p_t * r0 + sgn * (q_t[i] + qb0_t[i]);
                    uint64_t v1 = p_t * nr_t[i] + sgn * (nrq_t[i] + qb1_t[i]);
                    uint64_t ct0 = d0 + d1 * ce_t[i];
                    acc_t[i] += ct0 * v0 + d1 * v1;
                    if (k_scales == 3u) {
                        uint64_t v2 = p_t * bw_t[i] + sgn * (bwq_t[i] + qb2_t[i]);
                        acc_t[i] += (spl_t[i] * d1) * v2;
                    }
                }
            }
            for (size_t i = 0; i < len; ++i) out[j0 + i] = (int64_t)acc_t[i];
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_gather_copy_u8(const uint64_t* ptrs, const uint64_t* lens,
                        size_t n_chunks, uint8_t* dst, size_t total_len) {
    if (total_len == 0) {
        for (size_t c = 0; c < n_chunks; ++c) {
            if (!lens || lens[c] != 0ULL) return -1;
        }
        return 0;
    }
    if (!ptrs || !lens || !dst || n_chunks == 0) return -1;
    uint64_t stack_offs[256];
    uint64_t* offs = (n_chunks <= 256u)
                         ? stack_offs
                         : (uint64_t*)malloc(n_chunks * sizeof(uint64_t));
    if (!offs) return -3;
    uint64_t acc = 0ULL;
    for (size_t c = 0; c < n_chunks; ++c) {
        offs[c] = acc;
        uint64_t lc = lens[c];
        if (lc > (uint64_t)total_len - acc) {
            if (offs != stack_offs) free(offs);
            return -1;
        }
        if (lc > 0ULL && ptrs[c] == 0ULL) {
            if (offs != stack_offs) free(offs);
            return -1;
        }
        acc += lc;
    }
    if (acc != (uint64_t)total_len) {
        if (offs != stack_offs) free(offs);
        return -1;
    }
    size_t n_pages = (total_len + 4095u) >> 12;
    PRIX_PARALLEL_RANGE_BEGIN(_p_beg, _p_end, (ptrdiff_t)n_pages,
                              total_len >= (1u << 20) && n_pages > 1u) {
        size_t lo = (size_t)_p_beg << 12;
        size_t hi = (size_t)_p_end << 12;
        if (hi > total_len) hi = total_len;
        for (size_t c = 0; c < n_chunks && lo < hi; ++c) {
            size_t c0 = (size_t)offs[c];
            size_t lc = (size_t)lens[c];
            size_t c1 = c0 + lc;
            if (c1 <= lo) continue;
            if (c0 >= hi) break;
            size_t s_lo = (lo > c0) ? lo : c0;
            size_t s_hi = (hi < c1) ? hi : c1;
            if (s_lo < s_hi) {
                const uint8_t* src_c = (const uint8_t*)(uintptr_t)ptrs[c];
                memcpy(dst + s_lo, src_c + (s_lo - c0), s_hi - s_lo);
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    if (offs != stack_offs) free(offs);
    return 0;
}

static uint32_t step_sum_arith_words(const prix_sum_layout_t* lay, size_t k_masks, int with_neg) {
    if (lay->kind == 0u) {
        return 1u + (uint32_t)k_masks * lay->lut_words + (with_neg ? (1u + lay->lut_words) : 0u);
    }
    if (lay->kind == 1u) {
        return (uint32_t)k_masks * lay->lut_words;
    }
    return lay->lut_words + 2u;
}

#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))

static inline void step_sum_write_arith_tile(const uint64_t* r_buf, const uint32_t* rho_t, size_t len,
                                             const prix_sum_layout_t* lay, size_t k_masks, int with_neg,
                                             uint64_t* arith_dst, size_t dst_stride) {
    if (lay->kind == 0u) {
        uint64_t* q_row = arith_dst;
        const uint32_t sh_sign = lay->nbits - 1u;
        for (size_t i = 0; i < len; ++i) q_row[i] = (r_buf[i] >> sh_sign) & 1ULL;
        uint32_t row_off = 1u;
        const uint32_t tau0_off = 1u;
        for (size_t t = 0; t < k_masks; ++t) {
            for (uint32_t k = 0; k < lay->M; ++k) {
                uint32_t lk = lay->l_ks[k];
                uint32_t mk = 1u << lk;
                uint32_t mask_k = mk - 1u;
                uint32_t theta = lay->theta_ks[k];
                const uint32_t* rk_arr = rho_t + (t * lay->M + k) * PRIX_SUM_TILE;
                for (uint32_t z = 1u; z < mk; ++z) {
                    uint64_t* out_r = arith_dst + (size_t)row_off * dst_stride;
                    for (size_t i = 0; i < len; ++i) {
                        uint32_t diff = (z - rk_arr[i]) & mask_k;
                        uint64_t cond = (diff >= theta) ? 1ULL : 0ULL;
                        uint64_t sq = 1ULL - 2ULL * q_row[i];
                        out_r[i] = cond * sq;
                    }
                    row_off += 1u;
                }
            }
        }
        if (with_neg) {
            uint64_t* rq_row = arith_dst + (size_t)row_off * dst_stride;
            for (size_t i = 0; i < len; ++i) rq_row[i] = r_buf[i] * q_row[i];
            row_off += 1u;
            for (uint32_t lr = 0; lr < lay->lut_words; ++lr) {
                const uint64_t* t0_r = arith_dst + (size_t)(tau0_off + lr) * dst_stride;
                uint64_t* hr = arith_dst + (size_t)(row_off + lr) * dst_stride;
                for (size_t i = 0; i < len; ++i) hr[i] = t0_r[i] * r_buf[i];
            }
        }
    } else if (lay->kind == 1u) {
        uint32_t row_off = 0u;
        uint32_t lk = lay->l_ks[0];
        uint32_t mk = 1u << lk;
        uint32_t mask_k = mk - 1u;
        uint32_t theta = lay->theta_ks[0];
        for (size_t t = 0; t < k_masks; ++t) {
            const uint32_t* rk_arr = rho_t + t * lay->M * PRIX_SUM_TILE;
            for (uint32_t z = 1u; z < mk; ++z) {
                uint64_t* out_r = arith_dst + (size_t)row_off * dst_stride;
                for (size_t i = 0; i < len; ++i) {
                    uint32_t diff = (z - rk_arr[i]) & mask_k;
                    out_r[i] = (diff == theta) ? 1ULL : 0ULL;
                }
                row_off += 1u;
            }
        }
    } else {
        uint32_t row_off = 0u;
        for (uint32_t k = 0; k < lay->M; ++k) {
            uint32_t lk = lay->l_ks[k];
            uint32_t mk = 1u << lk;
            uint32_t mask_k = mk - 1u;
            uint32_t theta = lay->theta_ks[k];
            const uint32_t* rk_arr = rho_t + k * PRIX_SUM_TILE;
            for (uint32_t z = 1u; z < mk; ++z) {
                uint64_t* out_r = arith_dst + (size_t)row_off * dst_stride;
                for (size_t i = 0; i < len; ++i) {
                    uint32_t diff = (z - rk_arr[i]) & mask_k;
                    out_r[i] = (diff >= theta) ? 1ULL : 0ULL;
                }
                row_off += 1u;
            }
        }
        uint64_t* rhi_row = arith_dst + (size_t)row_off * dst_stride;
        uint64_t* rmsb_row = arith_dst + (size_t)(row_off + 1u) * dst_stride;
        if (lay->span == 64u) {
            for (size_t i = 0; i < len; ++i) {
                rhi_row[i] = 0ULL;
                rmsb_row[i] = r_buf[i] >> 63;
            }
        } else {
            uint32_t sp = lay->span;
            for (size_t i = 0; i < len; ++i) {
                rhi_row[i] = r_buf[i] >> sp;
                rmsb_row[i] = r_buf[i] >> 63;
            }
        }
    }
}

typedef struct {
    __m128i rk[11];
    uint32_t cc_kw[4];
} prix_stream_key_t;

static inline int prix_stream_resolve_mode(int prg_id) {
    if (prg_id == 0) return prix_aes_vaes();
    if (prg_id == 1) return -1 - chacha12_active_isa();
    return -99;
}

static inline void prix_stream_init_key(prix_stream_key_t* sk, int prg_id, uint64_t lo, uint64_t hi) {
    if (prg_id == 0) {
        aes128_expand_key(_mm_set_epi64x((long long)hi, (long long)lo), sk->rk);
    } else {
        sk->cc_kw[0] = (uint32_t)lo;
        sk->cc_kw[1] = (uint32_t)(lo >> 32);
        sk->cc_kw[2] = (uint32_t)hi;
        sk->cc_kw[3] = (uint32_t)(hi >> 32);
    }
}

static inline void prix_stream_fill(const prix_stream_key_t* sk, int mode, uint64_t off, uint64_t* dst, size_t len) {
    if (mode >= 0) {
        aes128_ctr_fill(sk->rk, mode, off, dst, len);
    } else {
        chacha12_ctr_fill(sk->cc_kw, -1 - mode, off, dst, len);
    }
}

int prix_step_sum_dealer_prg(const uint64_t* keys, const uint64_t* r_offs,
                             const uint64_t* rho_offs, const uint64_t* blk_offs,
                             size_t ws, size_t n, size_t k_masks, int with_neg,
                             const int64_t* meta, size_t meta_len, int64_t* out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !rho_offs || !blk_offs || !out || ws < 2 || k_masks < 1) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const uint32_t arith_w = step_sum_arith_words(&lay, k_masks, with_neg);
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    const uint64_t total_ops = (uint64_t)n * (uint64_t)width;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, total_ops >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc(k_masks * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* arith_tile = (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !arith_tile) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE];
            uint64_t tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE];
            uint64_t acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                }

                for (size_t i = 0; i < len; ++i) {
                    step_sum_build_plane0_elem(r_buf[i], &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                        p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b];
                    uint32_t p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = blk_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = blk_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(out + (size_t)(p_off + pl) * n + j0,
                               acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_masks; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[0], smode,
                                            rho_offs[0] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                            rho_raw + (size_t)w * len, len);
                        }
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t rw = lay.rho_slot_w[k];
                            uint32_t ro = lay.rho_slot_off[k];
                            uint32_t lk = lay.l_ks[k];
                            uint64_t mk = (1ULL << lk) - 1ULL;
                            uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                            const uint64_t* src = rho_raw + (size_t)rw * len;
                            for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((src[i] >> ro) & mk);
                        }
                        for (size_t p = 1; p < ws; ++p) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk[p], smode,
                                                rho_offs[p] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                                rho_raw + (size_t)w * len, len);
                            }
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t rw = lay.rho_slot_w[k];
                                uint32_t ro = lay.rho_slot_off[k];
                                uint32_t lk = lay.l_ks[k];
                                uint32_t mk = (1u << lk) - 1u;
                                uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                const uint64_t* src = rho_raw + (size_t)rw * len;
                                for (size_t i = 0; i < len; ++i) {
                                    rdst[i] = (rdst[i] + (uint32_t)(src[i] >> ro)) & mk;
                                }
                            }
                        }
                    } else {
                        for (size_t p = 0; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode,
                                            rho_offs[p] + (uint64_t)(t * rho_k_words + pj0),
                                            rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                uint64_t wd = rho_raw[i / lay.rho_lanes];
                                uint32_t lsh = (uint32_t)((i % lay.rho_lanes) * lay.rho_lane_bits);
                                uint32_t elem = (uint32_t)(wd >> lsh);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k];
                                    uint32_t lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    uint32_t val = (elem >> ro) & mk;
                                    uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                                }
                            }
                        }
                    }
                }

                step_sum_write_arith_tile(r_buf, rho_t, len, &lay, k_masks, with_neg, arith_tile, len);
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint64_t* a_row = arith_tile + (size_t)ar * len;
                    uint32_t row_idx = lay.cdf_words + ar;
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t offp = blk_offs[p - 1u] + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[p], smode, offp, tmp, len);
                        for (size_t i = 0; i < len; ++i) a_row[i] -= tmp[i];
                    }
                    memcpy(out + (size_t)row_idx * n + j0, a_row, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
        free(arith_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_sum_sim_prg(const uint64_t* s_loc, uint64_t c_loc,
                          const uint64_t* s0, uint64_t c0,
                          const uint64_t* s1, uint64_t c1,
                          int is_rank0, size_t n, size_t k_masks, int with_neg,
                          const int64_t* meta, size_t meta_len,
                          int64_t* r_out, int64_t* rho_out, int64_t* blk_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !r_out || !rho_out || !blk_out || k_masks < 1) return -1;
    if (is_rank0 && !s_loc) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const uint32_t arith_w = step_sum_arith_words(&lay, k_masks, with_neg);
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const uint64_t n_rho = (uint64_t)k_masks * (uint64_t)rho_k_words;
    const uint64_t prefix_n = (uint64_t)n + n_rho;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    const uint64_t total_ops = (uint64_t)n * (uint64_t)width;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, total_ops >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc(k_masks * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        uint64_t* arith_tile = is_rank0 ? (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t || !arith_tile))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE];
            uint64_t rho_out_w[32 * PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk0, smode, c0 + (uint64_t)j0, u0, len);
                prix_stream_fill(&sk1, smode, c1 + (uint64_t)j0, u1, len);
                if (is_rank0) {
                    prix_stream_fill(&sk_loc, smode, c_loc + (uint64_t)j0, rloc, len);
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rloc[i]);
                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rloc[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                            p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                        }
                    }
                } else {
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_masks; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            for (size_t i = 0; i < len; ++i) rho_out_w[(size_t)w * len + i] = 0ULL;
                        }
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            uint64_t rw_off = (uint64_t)n + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0);
                            prix_stream_fill(&sk0, smode, c0 + rw_off, r0_w, len);
                            prix_stream_fill(&sk1, smode, c1 + rw_off, r1_w, len);
                            if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + rw_off, rloc_w, len);
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                if (lay.rho_slot_w[k] != w) continue;
                                uint32_t ro = lay.rho_slot_off[k];
                                uint32_t lk = lay.l_ks[k];
                                uint64_t mk = (1ULL << lk) - 1ULL;
                                uint64_t* dst = rho_out_w + (size_t)w * len;
                                if (is_rank0) {
                                    uint32_t* ldst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) {
                                        uint64_t vloc = (rloc_w[i] >> ro) & mk;
                                        ldst[i] = (uint32_t)vloc;
                                        uint64_t diff = ((r0_w[i] >> ro) - (r1_w[i] >> ro) + vloc) & mk;
                                        dst[i] |= (diff << ro);
                                    }
                                } else {
                                    for (size_t i = 0; i < len; ++i) {
                                        uint64_t diff = ((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk;
                                        dst[i] |= (diff << ro);
                                    }
                                }
                            }
                            memcpy(rho_u + t * rho_k_words + (size_t)w * packed_n + pj0,
                                   rho_out_w + (size_t)w * len, len * sizeof(uint64_t));
                        }
                    } else {
                        uint64_t rw_off = (uint64_t)n + (uint64_t)(t * rho_k_words + pj0);
                        prix_stream_fill(&sk0, smode, c0 + rw_off, r0_w, plen);
                        prix_stream_fill(&sk1, smode, c1 + rw_off, r1_w, plen);
                        if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + rw_off, rloc_w, plen);
                        for (size_t wi = 0; wi < plen; ++wi) rho_out_w[wi] = 0ULL;
                        for (size_t i = 0; i < len; ++i) {
                            size_t wi = i / (size_t)lay.rho_lanes;
                            uint32_t lsh = (uint32_t)((i % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                            uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh);
                            uint32_t e1 = (uint32_t)(r1_w[wi] >> lsh);
                            uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
                            uint64_t packed_elem = 0ULL;
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t ro = lay.rho_slot_off[k];
                                uint32_t lk = lay.l_ks[k];
                                uint32_t mk = (1u << lk) - 1u;
                                uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                                if (is_rank0) {
                                    uint32_t vloc = (el >> ro) & mk;
                                    rho_t[(t * lay.M + k) * PRIX_SUM_TILE + i] = vloc;
                                    val = (val + vloc) & mk;
                                }
                                packed_elem |= ((uint64_t)val << ro);
                            }
                            rho_out_w[wi] |= (packed_elem << lsh);
                        }
                        memcpy(rho_u + t * rho_k_words + pj0, rho_out_w, plen * sizeof(uint64_t));
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b];
                    uint32_t p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = prefix_n + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk0, smode, c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(&sk1, smode, c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                       len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0,
                               a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                if (is_rank0) {
                    step_sum_write_arith_tile(rloc, rho_t, len, &lay, k_masks, with_neg, arith_tile, len);
                }
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint32_t row_idx = lay.cdf_words + ar;
                    uint64_t boff = prefix_n + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk0, smode, c0 + boff, u0, len);
                    prix_stream_fill(&sk1, smode, c1 + boff, u1, len);
                    int64_t* dst = blk_out + (size_t)row_idx * n + j0;
                    if (is_rank0) {
                        const uint64_t* a_row = arith_tile + (size_t)ar * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + a_row[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (arith_tile) free(arith_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

int prix_step_tele_dealer_prg(const uint64_t* keys, const uint64_t* r_offs,
                              const uint64_t* blk_offs, const uint64_t* u_key,
                              uint64_t u_off, size_t ws, size_t n,
                              const int64_t* meta, size_t meta_len,
                              int64_t* out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !blk_offs || !out || ws < 2) return -1;
    prix_tele_layout_t lay;
    if (prix_parse_tele_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.n_u_words > 0u && !u_key) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    const uint32_t width = 2u + lay.table_words;
    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }
    prix_stream_key_t sk_u;
    if (lay.n_u_words > 0u) {
        prix_stream_init_key(&sk_u, prg_id, u_key[0], u_key[1]);
    } else {
        memset(&sk_u, 0, sizeof(sk_u));
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    const uint64_t total_ops = (uint64_t)n * (uint64_t)width;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, total_ops >= 4096ULL && n_tiles > 1u) {
        uint64_t* u_tile = (lay.n_u_words > 0u) ? (uint64_t*)malloc((size_t)lay.n_u_words * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint64_t* blk_tile = (uint64_t*)malloc((size_t)width * PRIX_SUM_TILE * sizeof(uint64_t));
        if ((lay.n_u_words > 0u && !u_tile) || !blk_tile) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE];
            uint64_t tmp[PRIX_SUM_TILE];
            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                }
                for (uint32_t uw = 0; uw < lay.n_u_words; ++uw) {
                    uint64_t offu = u_off + (uint64_t)uw * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk_u, smode, offu, u_tile + (size_t)uw * len, len);
                }
                step_tele_write_blk_tile(r_buf, u_tile, len, len, &lay, blk_tile, len);
                for (uint32_t rw = 0; rw < width; ++rw) {
                    uint64_t* row_p = blk_tile + (size_t)rw * len;
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t offp = blk_offs[p - 1u] + (uint64_t)rw * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[p], smode, offp, tmp, len);
                        for (size_t i = 0; i < len; ++i) row_p[i] -= tmp[i];
                    }
                    memcpy(out + (size_t)rw * n + j0, row_p, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (u_tile) free(u_tile);
        if (blk_tile) free(blk_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    prix_secure_zero(&sk_u, sizeof(sk_u));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_tele_sim_prg(const uint64_t* s_loc, uint64_t c_loc,
                           const uint64_t* s0, uint64_t c0,
                           const uint64_t* s1, uint64_t c1,
                           int is_rank0, size_t n,
                           const int64_t* meta, size_t meta_len,
                           int64_t* r_out, int64_t* blk_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !r_out || !blk_out) return -1;
    if (is_rank0 && !s_loc) return -1;
    prix_tele_layout_t lay;
    if (prix_parse_tele_layout(meta, meta_len, &lay) != 0) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    const uint32_t width = 2u + lay.table_words;
    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    } else {
        memset(&sk_loc, 0, sizeof(sk_loc));
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    const uint64_t total_ops = (uint64_t)n * (uint64_t)width;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, total_ops >= 4096ULL && n_tiles > 1u) {
        uint64_t* u_tile = (is_rank0 && lay.n_u_words > 0u) ? (uint64_t*)malloc((size_t)lay.n_u_words * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint64_t* blk_tile = is_rank0 ? (uint64_t*)malloc((size_t)width * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        if (is_rank0 && ((lay.n_u_words > 0u && !u_tile) || !blk_tile)) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE];
            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk0, smode, c0 + (uint64_t)j0, u0, len);
                prix_stream_fill(&sk1, smode, c1 + (uint64_t)j0, u1, len);
                if (is_rank0) {
                    prix_stream_fill(&sk_loc, smode, c_loc + (uint64_t)j0, rloc, len);
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rloc[i]);
                    for (uint32_t uw = 0; uw < lay.n_u_words; ++uw) {
                        uint64_t uoff = (uint64_t)n + (uint64_t)uw * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk_loc, smode, c_loc + uoff, u_tile + (size_t)uw * len, len);
                    }
                    step_tele_write_blk_tile(rloc, u_tile, len, len, &lay, blk_tile, len);
                } else {
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                }

                for (uint32_t rw = 0; rw < width; ++rw) {
                    uint64_t boff = (uint64_t)n + (uint64_t)rw * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk0, smode, c0 + boff, u0, len);
                    prix_stream_fill(&sk1, smode, c1 + boff, u1, len);
                    int64_t* dst = blk_out + (size_t)rw * n + j0;
                    if (is_rank0) {
                        const uint64_t* brow = blk_tile + (size_t)rw * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + brow[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }
            }
            }
        }
        if (u_tile) free(u_tile);
        if (blk_tile) free(blk_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

static inline size_t prix_floor_mod_u64_i64(uint64_t r_u, size_t lut_sz, int is_pow2, uint64_t mask) {
    if (is_pow2) return (size_t)(r_u & mask);
    int64_t m = (int64_t)r_u % (int64_t)lut_sz;
    if (m < 0) m += (int64_t)lut_sz;
    return (size_t)m;
}

int prix_one_hot_dealer_prg(const uint64_t* keys, const uint64_t* r_offs,
                            const uint64_t* oh_offs, size_t ws,
                            size_t n_elem, size_t lut_sz, int64_t* out, int prg_id) {
    if (n_elem == 0 || lut_sz == 0) return 0;
    if (!keys || !r_offs || !oh_offs || !out || ws < 2) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t mask = (uint64_t)(lut_sz - 1u);

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t rows_per_blk = (lut_sz <= 4096u) ? (4096u / lut_sz) : 1u;
    const size_t n_row_blks = (n_elem + rows_per_blk - 1u) / rows_per_blk;
    const uint64_t total_words = (uint64_t)n_elem * (uint64_t)lut_sz;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_row_blks, total_words >= 4096ULL && n_row_blks > 1u) {
        uint64_t r_buf[4096];
        uint64_t tmp[4096];
        PRIX_PARALLEL_NEXT_CHUNK(_b_beg, _b_end) {
        for (ptrdiff_t bb = _b_beg; bb < _b_end; ++bb) {
            size_t i0 = (size_t)bb * rows_per_blk;
            size_t r_len = (i0 + rows_per_blk <= n_elem) ? rows_per_blk : (n_elem - i0);
            prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)i0, r_buf, r_len);
            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)i0, tmp, r_len);
                for (size_t i = 0; i < r_len; ++i) r_buf[i] += tmp[i];
            }
            if (lut_sz <= 4096u) {
                size_t w_len = r_len * lut_sz;
                uint64_t oh_base = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(out + i0 * lut_sz);
                prix_stream_fill(&sk[1], smode, oh_offs[0] + oh_base, dst, w_len);
                for (size_t k = 0; k < w_len; ++k) dst[k] = 0ULL - dst[k];
                for (size_t p = 2; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, oh_offs[p - 1u] + oh_base, tmp, w_len);
                    for (size_t k = 0; k < w_len; ++k) dst[k] -= tmp[k];
                }
                for (size_t i = 0; i < r_len; ++i) {
                    size_t rc = prix_floor_mod_u64_i64(r_buf[i], lut_sz, is_pow2, mask);
                    dst[i * lut_sz + rc] += 1ULL;
                }
            } else {
                uint64_t oh_base = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(out + i0 * lut_sz);
                for (size_t c0 = 0; c0 < lut_sz; c0 += 4096u) {
                    size_t clen = (c0 + 4096u <= lut_sz) ? 4096u : (lut_sz - c0);
                    prix_stream_fill(&sk[1], smode, oh_offs[0] + oh_base + (uint64_t)c0, dst + c0, clen);
                    for (size_t k = 0; k < clen; ++k) dst[c0 + k] = 0ULL - dst[c0 + k];
                    for (size_t p = 2; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, oh_offs[p - 1u] + oh_base + (uint64_t)c0, tmp, clen);
                        for (size_t k = 0; k < clen; ++k) dst[c0 + k] -= tmp[k];
                    }
                }
                size_t rc = prix_floor_mod_u64_i64(r_buf[0], lut_sz, is_pow2, mask);
                dst[rc] += 1ULL;
            }
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return 0;
}

int prix_one_hot_sim_prg(const uint64_t* s_loc, uint64_t c_loc,
                         const uint64_t* s0, uint64_t c0,
                         const uint64_t* s1, uint64_t c1,
                         int is_rank0, size_t n_elem, size_t lut_sz,
                         int64_t* r_out, int64_t* oh_out, int prg_id) {
    if (n_elem == 0 || lut_sz == 0) return 0;
    if (!s0 || !s1 || !r_out || !oh_out) return -1;
    if (is_rank0 && !s_loc) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t mask = (uint64_t)(lut_sz - 1u);

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t rows_per_blk = (lut_sz <= 4096u) ? (4096u / lut_sz) : 1u;
    const size_t n_row_blks = (n_elem + rows_per_blk - 1u) / rows_per_blk;
    const uint64_t total_words = (uint64_t)n_elem * (uint64_t)lut_sz;
    const uint64_t oh_c0 = c0 + (uint64_t)n_elem;
    const uint64_t oh_c1 = c1 + (uint64_t)n_elem;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_row_blks, total_words >= 4096ULL && n_row_blks > 1u) {
        uint64_t tmp0[4096], tmp1[4096], rloc[4096];
        PRIX_PARALLEL_NEXT_CHUNK(_b_beg, _b_end) {
        for (ptrdiff_t bb = _b_beg; bb < _b_end; ++bb) {
            size_t i0 = (size_t)bb * rows_per_blk;
            size_t r_len = (i0 + rows_per_blk <= n_elem) ? rows_per_blk : (n_elem - i0);
            prix_stream_fill(&sk0, smode, c0 + (uint64_t)i0, tmp0, r_len);
            prix_stream_fill(&sk1, smode, c1 + (uint64_t)i0, tmp1, r_len);
            if (is_rank0) {
                prix_stream_fill(&sk_loc, smode, c_loc + (uint64_t)i0, rloc, r_len);
                for (size_t i = 0; i < r_len; ++i) r_out[i0 + i] = (int64_t)((tmp0[i] - tmp1[i]) + rloc[i]);
            } else {
                for (size_t i = 0; i < r_len; ++i) r_out[i0 + i] = (int64_t)(tmp0[i] - tmp1[i]);
            }

            if (lut_sz <= 4096u) {
                size_t w_len = r_len * lut_sz;
                uint64_t oh_off = (uint64_t)i0 * (uint64_t)lut_sz;
                prix_stream_fill(&sk0, smode, oh_c0 + oh_off, tmp0, w_len);
                prix_stream_fill(&sk1, smode, oh_c1 + oh_off, tmp1, w_len);
                uint64_t* dst = (uint64_t*)(oh_out + i0 * lut_sz);
                for (size_t k = 0; k < w_len; ++k) dst[k] = tmp0[k] - tmp1[k];
                if (is_rank0) {
                    for (size_t i = 0; i < r_len; ++i) {
                        size_t rc = prix_floor_mod_u64_i64(rloc[i], lut_sz, is_pow2, mask);
                        dst[i * lut_sz + rc] += 1ULL;
                    }
                }
            } else {
                uint64_t oh_off = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(oh_out + i0 * lut_sz);
                for (size_t col = 0; col < lut_sz; col += 4096u) {
                    size_t clen = (col + 4096u <= lut_sz) ? 4096u : (lut_sz - col);
                    prix_stream_fill(&sk0, smode, oh_c0 + oh_off + (uint64_t)col, tmp0, clen);
                    prix_stream_fill(&sk1, smode, oh_c1 + oh_off + (uint64_t)col, tmp1, clen);
                    for (size_t k = 0; k < clen; ++k) dst[col + k] = tmp0[k] - tmp1[k];
                }
                if (is_rank0) {
                    size_t rc = prix_floor_mod_u64_i64(rloc[0], lut_sz, is_pow2, mask);
                    dst[rc] += 1ULL;
                }
            }
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return 0;
}

int prix_step_radix4_dealer_prg(const uint64_t* keys, const uint64_t* r_offs,
                                const uint64_t* rho_offs, const uint64_t* m_key,
                                uint64_t m_off, const uint64_t* cdf_offs,
                                const uint64_t* f2_offs, const uint64_t* e7_offs,
                                const uint64_t* re7_offs, size_t ws, size_t n,
                                size_t f2_w, const int64_t* meta, size_t meta_len,
                                int64_t* cdf_out, int64_t* f2_out,
                                int64_t* e7_out, int64_t* re7_out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !rho_offs || !m_key || !cdf_offs || !f2_offs ||
        !e7_offs || !re7_offs || !cdf_out || !f2_out || !e7_out || !re7_out ||
        ws < 2 || f2_w == 0 || f2_w > 4) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;
    uint32_t need_f2_w = (lay.lut_words + lay.M + 63u) / 64u;
    if (need_f2_w == 0u || need_f2_w > f2_w) return -1;

    const size_t n6 = 6u * n;
    const size_t packed_6n = (n6 + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_w_stride = packed_6n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }
    prix_stream_key_t sk_m;
    prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)lay.cdf_words * 6ULL >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        if (!p0_tiles || !p0_all || !rho_t) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r3[3 * PRIX_SUM_TILE];
            uint64_t r6[6 * PRIX_SUM_TILE];
            uint64_t m6[6 * PRIX_SUM_TILE];
            uint64_t tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE];
            uint64_t acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[PRIX_SUM_TILE + 4];
            uint64_t f2_words[4 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                for (size_t q = 0; q < 3u; ++q) {
                    uint64_t* rb = r3 + q * PRIX_SUM_TILE;
                    prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)(q * n + j0), rb, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)(q * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) rb[i] += tmp[i];
                    }
                }
                for (size_t i = 0; i < len; ++i) {
                    uint64_t r0 = r3[i];
                    uint64_t r1 = r3[PRIX_SUM_TILE + i];
                    uint64_t r2 = r3[2u * PRIX_SUM_TILE + i];
                    r6[0u * PRIX_SUM_TILE + i] = r0;
                    r6[1u * PRIX_SUM_TILE + i] = r1;
                    r6[2u * PRIX_SUM_TILE + i] = r2;
                    r6[3u * PRIX_SUM_TILE + i] = r0 - r1;
                    r6[4u * PRIX_SUM_TILE + i] = r0 - r2;
                    r6[5u * PRIX_SUM_TILE + i] = r1 - r2;
                }
                for (size_t j = 0; j < 6u; ++j) {
                    uint64_t* mj = m6 + j * PRIX_SUM_TILE;
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(j * n + j0), mj, len);
                    for (size_t i = 0; i < len; ++i) mj[i] &= 1ULL;
                }

                // e7 and re7: shapes (3, 7, n)
                for (size_t i = 0; i < len; ++i) {
                    uint32_t trips[3];
                    trips[0] = (uint32_t)(m6[0u * PRIX_SUM_TILE + i] + (m6[3u * PRIX_SUM_TILE + i] << 1) + (m6[4u * PRIX_SUM_TILE + i] << 2));
                    trips[1] = (uint32_t)(m6[1u * PRIX_SUM_TILE + i] + (m6[3u * PRIX_SUM_TILE + i] << 1) + (m6[5u * PRIX_SUM_TILE + i] << 2));
                    trips[2] = (uint32_t)(m6[2u * PRIX_SUM_TILE + i] + (m6[4u * PRIX_SUM_TILE + i] << 1) + (m6[5u * PRIX_SUM_TILE + i] << 2));
                    for (size_t q = 0; q < 3u; ++q) {
                        uint64_t rq = r3[q * PRIX_SUM_TILE + i];
                        for (uint32_t u = 0; u < 7u; ++u) {
                            uint64_t ev = (trips[q] == u) ? 1ULL : 0ULL;
                            size_t idx = (q * 7u + (size_t)u) * n + j0 + i;
                            e7_out[idx] = (int64_t)ev;
                            re7_out[idx] = (int64_t)(ev * rq);
                        }
                    }
                }
                for (size_t row = 0; row < 21u; ++row) {
                    uint64_t* e_dst = (uint64_t*)(e7_out + row * n + j0);
                    uint64_t* re_dst = (uint64_t*)(re7_out + row * n + j0);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, e7_offs[p - 1u] + (uint64_t)(row * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) e_dst[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, re7_offs[p - 1u] + (uint64_t)(row * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) re_dst[i] -= tmp[i];
                    }
                }

                // cdf and f2_lut per comparison j in 0..5
                for (size_t j = 0; j < 6u; ++j) {
                    const uint64_t* rj = r6 + j * PRIX_SUM_TILE;
                    const uint64_t* mj = m6 + j * PRIX_SUM_TILE;
                    const size_t col_base = j * n + j0;

                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rj[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                            p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                        }
                    }
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                        uint32_t lb = lay.block_ls[b];
                        uint32_t p_off = lay.block_plane_offsets[b];
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t off1 = cdf_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n6 + (uint64_t)col_base;
                            prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                      u_planes, len, len, len, lb);
                        for (size_t p = 2; p < ws; ++p) {
                            for (uint32_t pl = 0; pl < lb; ++pl) {
                                uint64_t offp = cdf_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n6 + (uint64_t)col_base;
                                prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                            }
                            step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                        }
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            memcpy(cdf_out + (size_t)(p_off + pl) * n6 + col_base,
                                   acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                        }
                    }

                    // Unpack rho for elements [col_base .. col_base + len)
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[0], smode,
                                            rho_offs[0] + (uint64_t)((size_t)w * rho_w_stride + col_base),
                                            rho_raw, len);
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                if (lay.rho_slot_w[k] != w) continue;
                                uint32_t ro = lay.rho_slot_off[k];
                                uint32_t lk = lay.l_ks[k];
                                uint64_t mk = (1ULL << lk) - 1ULL;
                                uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((rho_raw[i] >> ro) & mk);
                            }
                        }
                        for (size_t p = 1; p < ws; ++p) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk[p], smode,
                                                rho_offs[p] + (uint64_t)((size_t)w * rho_w_stride + col_base),
                                                rho_raw, len);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    if (lay.rho_slot_w[k] != w) continue;
                                    uint32_t ro = lay.rho_slot_off[k];
                                    uint32_t lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) {
                                        rdst[i] = (rdst[i] + (uint32_t)(rho_raw[i] >> ro)) & mk;
                                    }
                                }
                            }
                        }
                    } else {
                        size_t w_start = col_base / (size_t)lay.rho_lanes;
                        size_t w_end = (col_base + len - 1u) / (size_t)lay.rho_lanes + 1u;
                        size_t plen = w_end - w_start;
                        for (size_t p = 0; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)w_start, rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                size_t eidx = col_base + i;
                                uint64_t wd = rho_raw[eidx / (size_t)lay.rho_lanes - w_start];
                                uint32_t lsh = (uint32_t)((eidx % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                                uint32_t elem = (uint32_t)(wd >> lsh);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k];
                                    uint32_t lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    uint32_t val = (elem >> ro) & mk;
                                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                                }
                            }
                        }
                    }

                    // Build 1-bit F2 LUT words per element
                    for (size_t w = 0; w < f2_w; ++w) {
                        for (size_t i = 0; i < len; ++i) f2_words[w * PRIX_SUM_TILE + i] = 0ULL;
                    }
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t qm = ((rj[i] >> (lay.nbits - 1u)) & 1ULL) ^ mj[i];
                        uint32_t bit_off = 0u;
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t lk = lay.l_ks[k];
                            uint32_t mk = 1u << lk;
                            uint32_t mask_k = mk - 1u;
                            uint32_t rk_val = rho_t[(size_t)k * PRIX_SUM_TILE + i];
                            uint32_t theta = lay.theta_ks[k];
                            uint64_t flip = (k == 0u) ? qm : 0ULL;
                            for (uint32_t z = 0; z < mk; ++z) {
                                uint32_t diff = (z - rk_val) & mask_k;
                                uint64_t bit = ((diff >= theta) ? 1ULL : 0ULL) ^ flip;
                                uint32_t gb = bit_off + z;
                                f2_words[(size_t)(gb >> 6) * PRIX_SUM_TILE + i] |= (bit << (gb & 63u));
                            }
                            bit_off += mk;
                        }
                    }
                    for (size_t w = 0; w < f2_w; ++w) {
                        uint64_t* dst = (uint64_t*)f2_out + (j * f2_w + w) * n + j0;
                        const uint64_t* src = f2_words + w * PRIX_SUM_TILE;
                        for (size_t i = 0; i < len; ++i) dst[i] = src[i];
                        for (size_t p = 1; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode,
                                            f2_offs[p - 1u] + (uint64_t)((j * f2_w + w) * n + j0),
                                            tmp, len);
                            for (size_t i = 0; i < len; ++i) dst[i] ^= tmp[i];
                        }
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_radix4_sim_prg(
    const uint64_t* s_loc, uint64_t c_loc,
    const uint64_t* s0, uint64_t c0,
    const uint64_t* s1, uint64_t c1,
    int is_rank0, size_t n, size_t f2_w,
    const int64_t* meta, size_t meta_len,
    int64_t* r_out, int64_t* rho_out, int64_t* cdf_out,
    int64_t* f2_out, int64_t* e7_out, int64_t* re7_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !r_out || !rho_out || !cdf_out || !f2_out || !e7_out || !re7_out ||
        f2_w == 0 || f2_w > 4) {
        return -1;
    }
    if (is_rank0 && !s_loc) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;
    uint32_t need_f2_w = (lay.lut_words + lay.M + 63u) / 64u;
    if (need_f2_w == 0u || need_f2_w > f2_w) return -1;

    const size_t n6 = 6u * n;
    const size_t packed_6n = (n6 + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t n_rho = (size_t)lay.rho_words * packed_6n;
    const size_t n_cdf = (size_t)lay.cdf_words * n6;
    const size_t n_f2 = 6u * f2_w * n;
    const size_t n_e7 = 21u * n;
    const uint64_t off_rho = (uint64_t)(3u * n);
    const uint64_t off_cdf = off_rho + (uint64_t)n_rho;
    const uint64_t off_f2 = off_cdf + (uint64_t)n_cdf;
    const uint64_t off_e7 = off_f2 + (uint64_t)n_f2;
    const uint64_t off_re7 = off_e7 + (uint64_t)n_e7;
    const uint64_t loc_rho = (uint64_t)(3u * n);
    const uint64_t loc_m6 = loc_rho + (uint64_t)n_rho;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    // Pass 1: race-free parallel computation of packed rho_out across word tiles.
    const size_t n_rho_tiles = (packed_6n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    uint64_t* rho_u = (uint64_t*)rho_out;
    PRIX_PARALLEL_RANGE_BEGIN(_pt_beg, _pt_end, (ptrdiff_t)n_rho_tiles,
                              (uint64_t)n_rho >= 1024ULL && n_rho_tiles > 1u) {
        uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE], out_w[PRIX_SUM_TILE];
        for (ptrdiff_t pt = _pt_beg; pt < _pt_end; ++pt) {
            size_t pj0 = (size_t)pt * PRIX_SUM_TILE;
            size_t plen = (pj0 + PRIX_SUM_TILE <= packed_6n) ? PRIX_SUM_TILE : (packed_6n - pj0);
            if (lay.rho_lanes == 1u) {
                for (uint32_t w = 0; w < lay.rho_words; ++w) {
                    size_t woff = (size_t)w * packed_6n + pj0;
                    prix_stream_fill(&sk0, smode, c0 + off_rho + (uint64_t)woff, r0_w, plen);
                    prix_stream_fill(&sk1, smode, c1 + off_rho + (uint64_t)woff, r1_w, plen);
                    if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + loc_rho + (uint64_t)woff, rloc_w, plen);
                    for (size_t i = 0; i < plen; ++i) out_w[i] = 0ULL;
                    for (uint32_t k = 0; k < lay.M; ++k) {
                        if (lay.rho_slot_w[k] != w) continue;
                        uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                        uint64_t mk = (1ULL << lk) - 1ULL;
                        if (is_rank0) {
                            for (size_t i = 0; i < plen; ++i) {
                                uint64_t val = (((r0_w[i] >> ro) - (r1_w[i] >> ro)) + (rloc_w[i] >> ro)) & mk;
                                out_w[i] |= (val << ro);
                            }
                        } else {
                            for (size_t i = 0; i < plen; ++i) {
                                uint64_t val = ((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk;
                                out_w[i] |= (val << ro);
                            }
                        }
                    }
                    memcpy(rho_u + woff, out_w, plen * sizeof(uint64_t));
                }
            } else {
                prix_stream_fill(&sk0, smode, c0 + off_rho + (uint64_t)pj0, r0_w, plen);
                prix_stream_fill(&sk1, smode, c1 + off_rho + (uint64_t)pj0, r1_w, plen);
                if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + loc_rho + (uint64_t)pj0, rloc_w, plen);
                for (size_t wi = 0; wi < plen; ++wi) {
                    size_t global_w = pj0 + wi;
                    size_t col_start = global_w * (size_t)lay.rho_lanes;
                    size_t active_lanes = (col_start + (size_t)lay.rho_lanes <= n6)
                                          ? (size_t)lay.rho_lanes
                                          : (n6 - col_start);
                    uint64_t packed_word = 0ULL;
                    for (size_t li = 0; li < active_lanes; ++li) {
                        uint32_t lsh = (uint32_t)(li * (size_t)lay.rho_lane_bits);
                        uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh);
                        uint32_t e1 = (uint32_t)(r1_w[wi] >> lsh);
                        uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
                        uint64_t elem = 0ULL;
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                            uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                            if (is_rank0) val = (val + ((el >> ro) & mk)) & mk;
                            elem |= ((uint64_t)val << ro);
                        }
                        packed_word |= (elem << lsh);
                    }
                    rho_u[global_w] = packed_word;
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;

    // Pass 2: parallel tiles over elements [0..n).
    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles,
                               (uint64_t)n * (uint64_t)(45u + 6u * (lay.cdf_words + f2_w)) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE];
            uint64_t r3[3 * PRIX_SUM_TILE];
            uint64_t r6[6 * PRIX_SUM_TILE];
            uint64_t m6[6 * PRIX_SUM_TILE];
            uint64_t u0_planes[8 * PRIX_SUM_TILE];
            uint64_t u1_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[PRIX_SUM_TILE + 4];
            uint64_t f2_words[4 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                for (size_t q = 0; q < 3u; ++q) {
                    uint64_t off_q = (uint64_t)(q * n + j0);
                    prix_stream_fill(&sk0, smode, c0 + off_q, u0, len);
                    prix_stream_fill(&sk1, smode, c1 + off_q, u1, len);
                    int64_t* r_dst = r_out + q * n + j0;
                    if (is_rank0) {
                        uint64_t* rloc_q = r3 + q * PRIX_SUM_TILE;
                        prix_stream_fill(&sk_loc, smode, c_loc + off_q, rloc_q, len);
                        for (size_t i = 0; i < len; ++i) r_dst[i] = (int64_t)((u0[i] - u1[i]) + rloc_q[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) r_dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                if (is_rank0) {
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t a = r3[0u * PRIX_SUM_TILE + i];
                        uint64_t b = r3[1u * PRIX_SUM_TILE + i];
                        uint64_t c = r3[2u * PRIX_SUM_TILE + i];
                        r6[0u * PRIX_SUM_TILE + i] = a;
                        r6[1u * PRIX_SUM_TILE + i] = b;
                        r6[2u * PRIX_SUM_TILE + i] = c;
                        r6[3u * PRIX_SUM_TILE + i] = a - b;
                        r6[4u * PRIX_SUM_TILE + i] = a - c;
                        r6[5u * PRIX_SUM_TILE + i] = b - c;
                    }
                    for (size_t j = 0; j < 6u; ++j) {
                        uint64_t* mj = m6 + j * PRIX_SUM_TILE;
                        prix_stream_fill(&sk_loc, smode, c_loc + loc_m6 + (uint64_t)(j * n + j0), mj, len);
                        for (size_t i = 0; i < len; ++i) mj[i] &= 1ULL;
                    }
                }

                // e7 and re7: (3, 7, n)
                if (is_rank0) {
                    for (size_t q = 0; q < 3u; ++q) {
                        for (uint32_t u = 0; u < 7u; ++u) {
                            size_t row = q * 7u + (size_t)u;
                            uint64_t erow_off = (uint64_t)(row * n + j0);
                            prix_stream_fill(&sk0, smode, c0 + off_e7 + erow_off, u0, len);
                            prix_stream_fill(&sk1, smode, c1 + off_e7 + erow_off, u1, len);
                            int64_t* edst = e7_out + row * n + j0;
                            for (size_t i = 0; i < len; ++i) edst[i] = (int64_t)(u0[i] - u1[i]);
                            prix_stream_fill(&sk0, smode, c0 + off_re7 + erow_off, u0, len);
                            prix_stream_fill(&sk1, smode, c1 + off_re7 + erow_off, u1, len);
                            int64_t* redst = re7_out + row * n + j0;
                            for (size_t i = 0; i < len; ++i) redst[i] = (int64_t)(u0[i] - u1[i]);
                        }
                    }
                    for (size_t i = 0; i < len; ++i) {
                        uint32_t trips[3];
                        trips[0] = (uint32_t)(m6[0u * PRIX_SUM_TILE + i] + (m6[3u * PRIX_SUM_TILE + i] << 1) + (m6[4u * PRIX_SUM_TILE + i] << 2));
                        trips[1] = (uint32_t)(m6[1u * PRIX_SUM_TILE + i] + (m6[3u * PRIX_SUM_TILE + i] << 1) + (m6[5u * PRIX_SUM_TILE + i] << 2));
                        trips[2] = (uint32_t)(m6[2u * PRIX_SUM_TILE + i] + (m6[4u * PRIX_SUM_TILE + i] << 1) + (m6[5u * PRIX_SUM_TILE + i] << 2));
                        for (size_t q = 0; q < 3u; ++q) {
                            uint32_t t = trips[q];
                            if (t < 7u) {
                                size_t idx = (q * 7u + (size_t)t) * n + j0 + i;
                                ((uint64_t*)e7_out)[idx] += 1ULL;
                                ((uint64_t*)re7_out)[idx] += r3[q * PRIX_SUM_TILE + i];
                            }
                        }
                    }
                } else {
                    for (size_t row = 0; row < 21u; ++row) {
                        uint64_t erow_off = (uint64_t)(row * n + j0);
                        prix_stream_fill(&sk0, smode, c0 + off_e7 + erow_off, u0, len);
                        prix_stream_fill(&sk1, smode, c1 + off_e7 + erow_off, u1, len);
                        int64_t* edst = e7_out + row * n + j0;
                        for (size_t i = 0; i < len; ++i) edst[i] = (int64_t)(u0[i] - u1[i]);
                        prix_stream_fill(&sk0, smode, c0 + off_re7 + erow_off, u0, len);
                        prix_stream_fill(&sk1, smode, c1 + off_re7 + erow_off, u1, len);
                        int64_t* redst = re7_out + row * n + j0;
                        for (size_t i = 0; i < len; ++i) redst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                // cdf and f2_lut per comparison j in 0..5
                for (size_t j = 0; j < 6u; ++j) {
                    const size_t col_base = j * n + j0;
                    if (is_rank0) {
                        const uint64_t* rj = r6 + j * PRIX_SUM_TILE;
                        for (size_t i = 0; i < len; ++i) {
                            step_sum_build_plane0_elem(rj[i], &lay, p0_tiles);
                            for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                                p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                            }
                        }
                    }
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                        uint32_t lb = lay.block_ls[b];
                        uint32_t p_off = lay.block_plane_offsets[b];
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t coff = off_cdf + (uint64_t)(p_off + pl) * (uint64_t)n6 + (uint64_t)col_base;
                            prix_stream_fill(&sk0, smode, c0 + coff, u0_planes + (size_t)pl * len, len);
                            prix_stream_fill(&sk1, smode, c1 + coff, u1_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(u0_planes, u0_planes, u1_planes, len, len, len, len, lb);
                        if (is_rank0) {
                            step_sum_half_add_plane0_mod2l(u0_planes, u0_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                           len, len, lb);
                        }
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            memcpy(cdf_out + (size_t)(p_off + pl) * n6 + col_base,
                                   u0_planes + (size_t)pl * len, len * sizeof(uint64_t));
                        }
                    }

                    if (is_rank0) {
                        if (lay.rho_lanes == 1u) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk_loc, smode,
                                                c_loc + loc_rho + (uint64_t)((size_t)w * packed_6n + col_base),
                                                rho_raw, len);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    if (lay.rho_slot_w[k] != w) continue;
                                    uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                    uint64_t mk = (1ULL << lk) - 1ULL;
                                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((rho_raw[i] >> ro) & mk);
                                }
                            }
                        } else {
                            size_t w_start = col_base / (size_t)lay.rho_lanes;
                            size_t w_end = (col_base + len - 1u) / (size_t)lay.rho_lanes + 1u;
                            size_t plen = w_end - w_start;
                            prix_stream_fill(&sk_loc, smode, c_loc + loc_rho + (uint64_t)w_start, rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                size_t eidx = col_base + i;
                                uint64_t wd = rho_raw[eidx / (size_t)lay.rho_lanes - w_start];
                                uint32_t lsh = (uint32_t)((eidx % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                                uint32_t elem = (uint32_t)(wd >> lsh);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    rho_t[(size_t)k * PRIX_SUM_TILE + i] = (elem >> ro) & mk;
                                }
                            }
                        }
                        const uint64_t* rj = r6 + j * PRIX_SUM_TILE;
                        const uint64_t* mj = m6 + j * PRIX_SUM_TILE;
                        for (size_t w = 0; w < f2_w; ++w) {
                            for (size_t i = 0; i < len; ++i) f2_words[w * PRIX_SUM_TILE + i] = 0ULL;
                        }
                        for (size_t i = 0; i < len; ++i) {
                            uint64_t qm = ((rj[i] >> (lay.nbits - 1u)) & 1ULL) ^ mj[i];
                            uint32_t bit_off = 0u;
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t lk = lay.l_ks[k], mk = 1u << lk, mask_k = mk - 1u;
                                uint32_t rk_val = rho_t[(size_t)k * PRIX_SUM_TILE + i];
                                uint32_t theta = lay.theta_ks[k];
                                uint64_t flip = (k == 0u) ? qm : 0ULL;
                                for (uint32_t z = 0; z < mk; ++z) {
                                    uint32_t diff = (z - rk_val) & mask_k;
                                    uint64_t bit = ((diff >= theta) ? 1ULL : 0ULL) ^ flip;
                                    uint32_t gb = bit_off + z;
                                    f2_words[(size_t)(gb >> 6) * PRIX_SUM_TILE + i] |= (bit << (gb & 63u));
                                }
                                bit_off += mk;
                            }
                        }
                    }

                    for (size_t w = 0; w < f2_w; ++w) {
                        uint64_t foff = off_f2 + (uint64_t)((j * f2_w + w) * n + j0);
                        prix_stream_fill(&sk0, smode, c0 + foff, u0, len);
                        prix_stream_fill(&sk1, smode, c1 + foff, u1, len);
                        uint64_t* dst = (uint64_t*)f2_out + (j * f2_w + w) * n + j0;
                        if (is_rank0) {
                            const uint64_t* src = f2_words + w * PRIX_SUM_TILE;
                            for (size_t i = 0; i < len; ++i) dst[i] = u0[i] ^ u1[i] ^ src[i];
                        } else {
                            for (size_t i = 0; i < len; ++i) dst[i] = u0[i] ^ u1[i];
                        }
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

static inline size_t step_shifted_neg_rc(uint64_t r_u, uint32_t j_shift, size_t lut_sz, int is_pow2, uint64_t mask) {
    uint64_t r_hi = (j_shift >= 64u) ? 0ULL : (r_u >> j_shift);
    if (is_pow2) {
        return (size_t)((0ULL - r_hi) & mask);
    }
    size_t rem = (size_t)(r_hi % (uint64_t)lut_sz);
    return (rem == 0u) ? 0u : (lut_sz - rem);
}

int prix_one_hot_shifted_dealer_prg(const uint64_t* keys, const uint64_t* r_offs,
                                    const uint64_t* oh_offs, size_t ws,
                                    size_t n_elem, size_t lut_sz,
                                    uint32_t j_shift, int64_t* out, int prg_id) {
    if (n_elem == 0 || lut_sz == 0) return 0;
    if (!keys || !r_offs || !oh_offs || !out || ws < 2) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t mask = (uint64_t)(lut_sz - 1u);

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t rows_per_blk = (lut_sz <= 4096u) ? (4096u / lut_sz) : 1u;
    const size_t n_row_blks = (n_elem + rows_per_blk - 1u) / rows_per_blk;
    const uint64_t total_words = (uint64_t)n_elem * (uint64_t)lut_sz;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_row_blks, total_words >= 4096ULL && n_row_blks > 1u) {
        uint64_t r_buf[4096];
        uint64_t tmp[4096];
        PRIX_PARALLEL_NEXT_CHUNK(_b_beg, _b_end) {
        for (ptrdiff_t bb = _b_beg; bb < _b_end; ++bb) {
            size_t i0 = (size_t)bb * rows_per_blk;
            size_t r_len = (i0 + rows_per_blk <= n_elem) ? rows_per_blk : (n_elem - i0);
            prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)i0, r_buf, r_len);
            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)i0, tmp, r_len);
                for (size_t i = 0; i < r_len; ++i) r_buf[i] += tmp[i];
            }
            if (lut_sz <= 4096u) {
                size_t w_len = r_len * lut_sz;
                uint64_t oh_base = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(out + i0 * lut_sz);
                prix_stream_fill(&sk[1], smode, oh_offs[0] + oh_base, dst, w_len);
                for (size_t k = 0; k < w_len; ++k) dst[k] = 0ULL - dst[k];
                for (size_t p = 2; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, oh_offs[p - 1u] + oh_base, tmp, w_len);
                    for (size_t k = 0; k < w_len; ++k) dst[k] -= tmp[k];
                }
                for (size_t i = 0; i < r_len; ++i) {
                    size_t rc = step_shifted_neg_rc(r_buf[i], j_shift, lut_sz, is_pow2, mask);
                    dst[i * lut_sz + rc] += 1ULL;
                }
            } else {
                uint64_t oh_base = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(out + i0 * lut_sz);
                for (size_t c0 = 0; c0 < lut_sz; c0 += 4096u) {
                    size_t clen = (c0 + 4096u <= lut_sz) ? 4096u : (lut_sz - c0);
                    prix_stream_fill(&sk[1], smode, oh_offs[0] + oh_base + (uint64_t)c0, dst + c0, clen);
                    for (size_t k = 0; k < clen; ++k) dst[c0 + k] = 0ULL - dst[c0 + k];
                    for (size_t p = 2; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, oh_offs[p - 1u] + oh_base + (uint64_t)c0, tmp, clen);
                        for (size_t k = 0; k < clen; ++k) dst[c0 + k] -= tmp[k];
                    }
                }
                size_t rc = step_shifted_neg_rc(r_buf[0], j_shift, lut_sz, is_pow2, mask);
                dst[rc] += 1ULL;
            }
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return 0;
}

int prix_one_hot_shifted_sim_prg(const uint64_t* s_loc, uint64_t r_c_loc,
                                 const uint64_t* s0, uint64_t oh_c0,
                                 const uint64_t* s1, uint64_t oh_c1,
                                 int is_rank0, size_t n_elem, size_t lut_sz,
                                 uint32_t j_shift, int64_t* oh_out, int prg_id) {
    if (n_elem == 0 || lut_sz == 0) return 0;
    if (!s0 || !s1 || !oh_out) return -1;
    if (is_rank0 && !s_loc) return -1;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t mask = (uint64_t)(lut_sz - 1u);

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t rows_per_blk = (lut_sz <= 4096u) ? (4096u / lut_sz) : 1u;
    const size_t n_row_blks = (n_elem + rows_per_blk - 1u) / rows_per_blk;
    const uint64_t total_words = (uint64_t)n_elem * (uint64_t)lut_sz;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_row_blks, total_words >= 4096ULL && n_row_blks > 1u) {
        uint64_t tmp0[4096], tmp1[4096], rloc[4096];
        PRIX_PARALLEL_NEXT_CHUNK(_b_beg, _b_end) {
        for (ptrdiff_t bb = _b_beg; bb < _b_end; ++bb) {
            size_t i0 = (size_t)bb * rows_per_blk;
            size_t r_len = (i0 + rows_per_blk <= n_elem) ? rows_per_blk : (n_elem - i0);
            if (is_rank0) {
                prix_stream_fill(&sk_loc, smode, r_c_loc + (uint64_t)i0, rloc, r_len);
            }
            if (lut_sz <= 4096u) {
                size_t w_len = r_len * lut_sz;
                uint64_t oh_off = (uint64_t)i0 * (uint64_t)lut_sz;
                prix_stream_fill(&sk0, smode, oh_c0 + oh_off, tmp0, w_len);
                prix_stream_fill(&sk1, smode, oh_c1 + oh_off, tmp1, w_len);
                uint64_t* dst = (uint64_t*)(oh_out + i0 * lut_sz);
                for (size_t k = 0; k < w_len; ++k) dst[k] = tmp0[k] - tmp1[k];
                if (is_rank0) {
                    for (size_t i = 0; i < r_len; ++i) {
                        size_t rc = step_shifted_neg_rc(rloc[i], j_shift, lut_sz, is_pow2, mask);
                        dst[i * lut_sz + rc] += 1ULL;
                    }
                }
            } else {
                uint64_t oh_off = (uint64_t)i0 * (uint64_t)lut_sz;
                uint64_t* dst = (uint64_t*)(oh_out + i0 * lut_sz);
                for (size_t col = 0; col < lut_sz; col += 4096u) {
                    size_t clen = (col + 4096u <= lut_sz) ? 4096u : (lut_sz - col);
                    prix_stream_fill(&sk0, smode, oh_c0 + oh_off + (uint64_t)col, tmp0, clen);
                    prix_stream_fill(&sk1, smode, oh_c1 + oh_off + (uint64_t)col, tmp1, clen);
                    for (size_t k = 0; k < clen; ++k) dst[col + k] = tmp0[k] - tmp1[k];
                }
                if (is_rank0) {
                    size_t rc = step_shifted_neg_rc(rloc[0], j_shift, lut_sz, is_pow2, mask);
                    dst[rc] += 1ULL;
                }
            }
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return 0;
}

static inline void step_bior2r_write_arith_tile(
    const uint64_t* r_buf, const uint64_t* up, const uint64_t* uq, const uint64_t* ur,
    const uint32_t* rho_t, size_t len, const prix_sum_layout_t* lay,
    uint32_t j_bits, uint64_t* arith_dst) {
    const uint64_t mask_j = (j_bits >= 64u) ? ~0ULL : ((1ULL << j_bits) - 1ULL);
    uint64_t r_lo_arr[PRIX_SUM_TILE];
    uint64_t v_arr[PRIX_SUM_TILE];
    uint64_t upr_arr[PRIX_SUM_TILE];
    for (size_t i = 0; i < len; ++i) {
        uint64_t rlo = r_buf[i] & mask_j;
        r_lo_arr[i] = rlo;
        v_arr[i] = uq[i] - ur[i] * rlo;
        upr_arr[i] = up[i] * rlo;
    }
    const uint32_t lw = lay->lut_words;
    uint32_t row_off = 0u;
    for (uint32_t k = 0; k < lay->M; ++k) {
        uint32_t lk = lay->l_ks[k];
        uint32_t mk = 1u << lk;
        uint32_t mask_k = mk - 1u;
        uint32_t theta = lay->theta_ks[k];
        const uint32_t* rk_arr = rho_t + (size_t)k * PRIX_SUM_TILE;
        for (uint32_t z = 1u; z < mk; ++z) {
            uint64_t* o0 = arith_dst + (size_t)row_off * len;
            uint64_t* o1 = arith_dst + (size_t)(lw + row_off) * len;
            uint64_t* o2 = arith_dst + (size_t)(2u * lw + row_off) * len;
            for (size_t i = 0; i < len; ++i) {
                uint32_t diff = (z - rk_arr[i]) & mask_k;
                if (diff >= theta) {
                    o0[i] = 1ULL;
                    o1[i] = r_lo_arr[i];
                    o2[i] = v_arr[i];
                } else {
                    o0[i] = 0ULL;
                    o1[i] = 0ULL;
                    o2[i] = 0ULL;
                }
            }
            row_off += 1u;
        }
    }
    memcpy(arith_dst + (size_t)(3u * lw) * len, r_lo_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + (size_t)(3u * lw + 1u) * len, v_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + (size_t)(3u * lw + 2u) * len, upr_arr, len * sizeof(uint64_t));
}

int prix_step_bior2r_borrow_dealer_prg(
    const uint64_t* keys, const uint64_t* r_offs,
    const uint64_t* u_pqr_offs, const uint64_t* rho_offs,
    const uint64_t* blk_offs, size_t ws, size_t n, uint32_t j_bits,
    const int64_t* meta, size_t meta_len, int64_t* out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !u_pqr_offs || !rho_offs || !blk_offs || !out || ws < 2) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const uint32_t arith_w = 3u * lay.lut_words + 3u;
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)width >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* arith_tile = (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !arith_tile) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE], up[PRIX_SUM_TILE], uq[PRIX_SUM_TILE], ur[PRIX_SUM_TILE], tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE], acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                prix_stream_fill(&sk[0], smode, u_pqr_offs[0] + (uint64_t)j0, up, len);
                prix_stream_fill(&sk[0], smode, u_pqr_offs[0] + (uint64_t)(n + j0), uq, len);
                prix_stream_fill(&sk[0], smode, u_pqr_offs[0] + (uint64_t)(2u * n + j0), ur, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                    prix_stream_fill(&sk[p], smode, u_pqr_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) up[i] += tmp[i];
                    prix_stream_fill(&sk[p], smode, u_pqr_offs[p] + (uint64_t)(n + j0), tmp, len);
                    for (size_t i = 0; i < len; ++i) uq[i] += tmp[i];
                    prix_stream_fill(&sk[p], smode, u_pqr_offs[p] + (uint64_t)(2u * n + j0), tmp, len);
                    for (size_t i = 0; i < len; ++i) ur[i] += tmp[i];
                }

                for (size_t i = 0; i < len; ++i) {
                    step_sum_build_plane0_elem(r_buf[i], &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                        p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                    }
                }
                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b];
                    uint32_t p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = blk_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = blk_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(out + (size_t)(p_off + pl) * n + j0,
                               acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                if (lay.rho_lanes == 1u) {
                    for (uint32_t w = 0; w < lay.rho_words; ++w) {
                        prix_stream_fill(&sk[0], smode, rho_offs[0] + (uint64_t)((size_t)w * packed_n + pj0),
                                        rho_raw + (size_t)w * len, len);
                    }
                    for (uint32_t k = 0; k < lay.M; ++k) {
                        uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                        uint64_t mk = (1ULL << lk) - 1ULL;
                        uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                        const uint64_t* src = rho_raw + (size_t)rw * len;
                        for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((src[i] >> ro) & mk);
                    }
                    for (size_t p = 1; p < ws; ++p) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)((size_t)w * packed_n + pj0),
                                            rho_raw + (size_t)w * len, len);
                        }
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                            uint32_t mk = (1u << lk) - 1u;
                            uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                            const uint64_t* src = rho_raw + (size_t)rw * len;
                            for (size_t i = 0; i < len; ++i) rdst[i] = (rdst[i] + (uint32_t)(src[i] >> ro)) & mk;
                        }
                    }
                } else {
                    for (size_t p = 0; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)pj0, rho_raw, plen);
                        for (size_t i = 0; i < len; ++i) {
                            uint32_t elem = (uint32_t)(rho_raw[i / lay.rho_lanes] >> ((i % lay.rho_lanes) * lay.rho_lane_bits));
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                                uint32_t val = (elem >> ro) & mk;
                                uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                            }
                        }
                    }
                }

                step_bior2r_write_arith_tile(r_buf, up, uq, ur, rho_t, len, &lay, j_bits, arith_tile);
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint64_t* a_row = arith_tile + (size_t)ar * len;
                    uint32_t row_idx = lay.cdf_words + ar;
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t offp = blk_offs[p - 1u] + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[p], smode, offp, tmp, len);
                        for (size_t i = 0; i < len; ++i) a_row[i] -= tmp[i];
                    }
                    memcpy(out + (size_t)row_idx * n + j0, a_row, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
        free(arith_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_bior2r_borrow_sim_prg(
    const uint64_t* s_loc, uint64_t r_c_loc, uint64_t u_c_loc, uint64_t rho_c_loc,
    const uint64_t* s0, uint64_t rho_c0, uint64_t blk_c0,
    const uint64_t* s1, uint64_t rho_c1, uint64_t blk_c1,
    int is_rank0, size_t n, uint32_t j_bits,
    const int64_t* meta, size_t meta_len,
    int64_t* rho_out, int64_t* blk_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !rho_out || !blk_out) return -1;
    if (is_rank0 && !s_loc) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const uint32_t arith_w = 3u * lay.lut_words + 3u;
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)width >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        uint64_t* arith_tile = is_rank0 ? (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t || !arith_tile))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE];
            uint64_t up[PRIX_SUM_TILE], uq[PRIX_SUM_TILE], ur[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE];
            uint64_t rho_out_w[32 * PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                if (is_rank0) {
                    prix_stream_fill(&sk_loc, smode, r_c_loc + (uint64_t)j0, rloc, len);
                    prix_stream_fill(&sk_loc, smode, u_c_loc + (uint64_t)j0, up, len);
                    prix_stream_fill(&sk_loc, smode, u_c_loc + (uint64_t)(n + j0), uq, len);
                    prix_stream_fill(&sk_loc, smode, u_c_loc + (uint64_t)(2u * n + j0), ur, len);
                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rloc[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                            p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                        }
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                if (lay.rho_lanes == 1u) {
                    for (uint32_t w = 0; w < lay.rho_words; ++w) {
                        for (size_t i = 0; i < len; ++i) rho_out_w[(size_t)w * len + i] = 0ULL;
                        prix_stream_fill(&sk0, smode, rho_c0 + (uint64_t)((size_t)w * packed_n + pj0), r0_w, len);
                        prix_stream_fill(&sk1, smode, rho_c1 + (uint64_t)((size_t)w * packed_n + pj0), r1_w, len);
                        if (is_rank0) prix_stream_fill(&sk_loc, smode, rho_c_loc + (uint64_t)((size_t)w * packed_n + pj0), rloc_w, len);
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            if (lay.rho_slot_w[k] != w) continue;
                            uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                            uint64_t mk = (1ULL << lk) - 1ULL;
                            uint64_t* dst = rho_out_w + (size_t)w * len;
                            if (is_rank0) {
                                uint32_t* ldst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                for (size_t i = 0; i < len; ++i) {
                                    uint64_t vloc = (rloc_w[i] >> ro) & mk;
                                    ldst[i] = (uint32_t)vloc;
                                    dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro) + vloc) & mk) << ro;
                                }
                            } else {
                                for (size_t i = 0; i < len; ++i) {
                                    dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk) << ro;
                                }
                            }
                        }
                        memcpy(rho_u + (size_t)w * packed_n + pj0, rho_out_w + (size_t)w * len, len * sizeof(uint64_t));
                    }
                } else {
                    prix_stream_fill(&sk0, smode, rho_c0 + (uint64_t)pj0, r0_w, plen);
                    prix_stream_fill(&sk1, smode, rho_c1 + (uint64_t)pj0, r1_w, plen);
                    if (is_rank0) prix_stream_fill(&sk_loc, smode, rho_c_loc + (uint64_t)pj0, rloc_w, plen);
                    for (size_t wi = 0; wi < plen; ++wi) rho_out_w[wi] = 0ULL;
                    for (size_t i = 0; i < len; ++i) {
                        size_t wi = i / (size_t)lay.rho_lanes;
                        uint32_t lsh = (uint32_t)((i % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                        uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh), e1 = (uint32_t)(r1_w[wi] >> lsh);
                        uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
                        uint64_t pe = 0ULL;
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                            uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                            if (is_rank0) {
                                uint32_t vloc = (el >> ro) & mk;
                                rho_t[(size_t)k * PRIX_SUM_TILE + i] = vloc;
                                val = (val + vloc) & mk;
                            }
                            pe |= ((uint64_t)val << ro);
                        }
                        rho_out_w[wi] |= (pe << lsh);
                    }
                    memcpy(rho_u + pj0, rho_out_w, plen * sizeof(uint64_t));
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk0, smode, blk_c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(&sk1, smode, blk_c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * PRIX_SUM_TILE, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                if (is_rank0) {
                    step_bior2r_write_arith_tile(rloc, up, uq, ur, rho_t, len, &lay, j_bits, arith_tile);
                }
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint32_t row_idx = lay.cdf_words + ar;
                    uint64_t boff = (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk0, smode, blk_c0 + boff, u0, len);
                    prix_stream_fill(&sk1, smode, blk_c1 + boff, u1, len);
                    int64_t* dst = blk_out + (size_t)row_idx * n + j0;
                    if (is_rank0) {
                        const uint64_t* a_row = arith_tile + (size_t)ar * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + a_row[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (arith_tile) free(arith_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

int prix_step_sum_split_sim_prg(
    const uint64_t* s_loc, uint64_t r_c_loc, uint64_t rho_c_loc,
    const uint64_t* s0, uint64_t rho_c0, uint64_t blk_c0,
    const uint64_t* s1, uint64_t rho_c1, uint64_t blk_c1,
    int is_rank0, size_t n, size_t k_masks, int with_neg,
    const int64_t* meta, size_t meta_len,
    int64_t* rho_out, int64_t* blk_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !rho_out || !blk_out || k_masks < 1) return -1;
    if (is_rank0 && !s_loc) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const uint32_t arith_w = step_sum_arith_words(&lay, k_masks, with_neg);
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)width >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc(k_masks * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        uint64_t* arith_tile = is_rank0 ? (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t || !arith_tile))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE];
            uint64_t rho_out_w[32 * PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                if (is_rank0) {
                    prix_stream_fill(&sk_loc, smode, r_c_loc + (uint64_t)j0, rloc, len);
                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rloc[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                            p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                        }
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_masks; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            for (size_t i = 0; i < len; ++i) rho_out_w[(size_t)w * len + i] = 0ULL;
                        }
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            uint64_t rw_off = (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0);
                            prix_stream_fill(&sk0, smode, rho_c0 + rw_off, r0_w, len);
                            prix_stream_fill(&sk1, smode, rho_c1 + rw_off, r1_w, len);
                            if (is_rank0) prix_stream_fill(&sk_loc, smode, rho_c_loc + rw_off, rloc_w, len);
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                if (lay.rho_slot_w[k] != w) continue;
                                uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                uint64_t mk = (1ULL << lk) - 1ULL;
                                uint64_t* dst = rho_out_w + (size_t)w * len;
                                if (is_rank0) {
                                    uint32_t* ldst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) {
                                        uint64_t vloc = (rloc_w[i] >> ro) & mk;
                                        ldst[i] = (uint32_t)vloc;
                                        dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro) + vloc) & mk) << ro;
                                    }
                                } else {
                                    for (size_t i = 0; i < len; ++i) {
                                        dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk) << ro;
                                    }
                                }
                            }
                            memcpy(rho_u + t * rho_k_words + (size_t)w * packed_n + pj0,
                                   rho_out_w + (size_t)w * len, len * sizeof(uint64_t));
                        }
                    } else {
                        uint64_t rw_off = (uint64_t)(t * rho_k_words + pj0);
                        prix_stream_fill(&sk0, smode, rho_c0 + rw_off, r0_w, plen);
                        prix_stream_fill(&sk1, smode, rho_c1 + rw_off, r1_w, plen);
                        if (is_rank0) prix_stream_fill(&sk_loc, smode, rho_c_loc + rw_off, rloc_w, plen);
                        for (size_t wi = 0; wi < plen; ++wi) rho_out_w[wi] = 0ULL;
                        for (size_t i = 0; i < len; ++i) {
                            size_t wi = i / (size_t)lay.rho_lanes;
                            uint32_t lsh = (uint32_t)((i % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                            uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh), e1 = (uint32_t)(r1_w[wi] >> lsh);
                            uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
                            uint64_t packed_elem = 0ULL;
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                                uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                                if (is_rank0) {
                                    uint32_t vloc = (el >> ro) & mk;
                                    rho_t[(t * lay.M + k) * PRIX_SUM_TILE + i] = vloc;
                                    val = (val + vloc) & mk;
                                }
                                packed_elem |= ((uint64_t)val << ro);
                            }
                            rho_out_w[wi] |= (packed_elem << lsh);
                        }
                        memcpy(rho_u + t * rho_k_words + pj0, rho_out_w, plen * sizeof(uint64_t));
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk0, smode, blk_c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(&sk1, smode, blk_c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * PRIX_SUM_TILE, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                if (is_rank0) {
                    step_sum_write_arith_tile(rloc, rho_t, len, &lay, k_masks, with_neg, arith_tile, len);
                }
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint32_t row_idx = lay.cdf_words + ar;
                    uint64_t boff = (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk0, smode, blk_c0 + boff, u0, len);
                    prix_stream_fill(&sk1, smode, blk_c1 + boff, u1, len);
                    int64_t* dst = blk_out + (size_t)row_idx * n + j0;
                    if (is_rank0) {
                        const uint64_t* a_row = arith_tile + (size_t)ar * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + a_row[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (arith_tile) free(arith_tile);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

static inline void step_y0_write_arith_tile(
    const uint64_t* r_buf, const uint64_t* ua, const uint64_t* ub, const uint64_t* ux,
    const uint32_t* rho_t, size_t len, const prix_sum_layout_t* lay,
    uint32_t j_bits, size_t k_cmp, int with_x_mask, uint64_t* arith_dst) {
    const uint64_t mask_j = (j_bits >= 64u) ? ~0ULL : ((1ULL << j_bits) - 1ULL);
    const uint64_t msb_mask = 1ULL;
    const uint32_t nb_sh = lay->nbits - 1u;
    uint64_t q_arr[PRIX_SUM_TILE], rlo_arr[PRIX_SUM_TILE], rq_arr[PRIX_SUM_TILE];
    uint64_t v0_arr[PRIX_SUM_TILE], vq0_arr[PRIX_SUM_TILE];
    uint64_t v1_arr[PRIX_SUM_TILE], vq1_arr[PRIX_SUM_TILE];
    for (size_t i = 0; i < len; ++i) {
        uint64_t q = (r_buf[i] >> nb_sh) & msb_mask;
        uint64_t rlo = r_buf[i] & mask_j;
        uint64_t v0 = ua[i] - ub[i] * rlo;
        q_arr[i] = q;
        rlo_arr[i] = rlo;
        rq_arr[i] = rlo * q;
        v0_arr[i] = v0;
        vq0_arr[i] = v0 * q;
        if (with_x_mask) {
            uint64_t v1 = v0 - ux[i];
            v1_arr[i] = v1;
            vq1_arr[i] = v1 * q;
        }
    }
    const uint32_t n_sc = with_x_mask ? 7u : 5u;
    memcpy(arith_dst + 0u * len, q_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + 1u * len, rlo_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + 2u * len, rq_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + 3u * len, v0_arr, len * sizeof(uint64_t));
    memcpy(arith_dst + 4u * len, vq0_arr, len * sizeof(uint64_t));
    if (with_x_mask) {
        memcpy(arith_dst + 5u * len, v1_arr, len * sizeof(uint64_t));
        memcpy(arith_dst + 6u * len, vq1_arr, len * sizeof(uint64_t));
    }

    uint32_t row_off = n_sc;
    for (size_t t = 0; t < k_cmp; ++t) {
        const uint64_t* vt_arr = (with_x_mask && t == 1u) ? v1_arr : v0_arr;
        for (size_t m = 0; m < 3u; ++m) {
            const uint64_t* sc = (m == 0u) ? NULL : ((m == 1u) ? rlo_arr : vt_arr);
            for (uint32_t k = 0; k < lay->M; ++k) {
                uint32_t lk = lay->l_ks[k], mk = 1u << lk, mask_k = mk - 1u, theta = lay->theta_ks[k];
                const uint32_t* rk_arr = rho_t + (t * lay->M + k) * PRIX_SUM_TILE;
                for (uint32_t z = 1u; z < mk; ++z) {
                    uint64_t* dst = arith_dst + (size_t)row_off * len;
                    for (size_t i = 0; i < len; ++i) {
                        uint32_t diff = (z - rk_arr[i]) & mask_k;
                        if (diff >= theta) {
                            uint64_t sq = 1ULL - 2ULL * q_arr[i];
                            dst[i] = (m == 0u) ? sq : (sc[i] * sq);
                        } else {
                            dst[i] = 0ULL;
                        }
                    }
                    row_off += 1u;
                }
            }
        }
    }
}

int prix_step_y0_gate_dealer_prg(
    const uint64_t* keys, const uint64_t* u_offs, const uint64_t* rho_offs,
    const uint64_t* r_offs, const uint64_t* m_key, uint64_t m_off,
    const uint64_t* e_offs, const uint64_t* blk_offs,
    const uint64_t* r_out_offs, const uint64_t* rmask_offs, const uint64_t* bwrap_offs,
    size_t ws, size_t n, size_t lut_sz, uint32_t j_bits, size_t k_cmp,
    uint32_t s_in, int with_x_mask, const int64_t* meta, size_t meta_len,
    int64_t* e_out, int64_t* blk_out, int64_t* r_out, int64_t* rmask_out, int64_t* bwrap_out, int prg_id) {
    if (n == 0 || lut_sz == 0) return 0;
    if (!keys || !u_offs || !rho_offs || !e_offs || !blk_offs || !e_out || !blk_out || ws < 2 ||
        k_cmp == 0 || s_in >= 62u || lut_sz > SIZE_MAX / (PRIX_SUM_TILE * sizeof(uint64_t))) {
        return -1;
    }
    if (s_in == 0u && !r_offs) return -1;
    if (s_in > 0u && (!m_key || !r_out_offs || !rmask_offs || !bwrap_offs || !r_out || !rmask_out || !bwrap_out)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;

    const uint32_t n_sc = with_x_mask ? 7u : 5u;
    const uint32_t arith_w = n_sc + (uint32_t)(3u * k_cmp) * lay.lut_words;
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t lmask = (uint64_t)(lut_sz - 1u);
    const uint64_t rhi_mask = (s_in > 0u) ? ((1ULL << (62u - s_in)) - 1ULL) : ~0ULL;
    const uint64_t rlo_in_mask = (s_in > 0u) ? ((1ULL << s_in) - 1ULL) : 0ULL;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }
    prix_stream_key_t sk_m;
    if (s_in > 0u) prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)(width + lut_sz) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc(k_cmp * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* arith_tile = (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t));
        uint64_t* oh_buf = (uint64_t*)malloc(PRIX_SUM_TILE * lut_sz * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !arith_tile || !oh_buf) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE], b_buf[PRIX_SUM_TILE], rlo_in[PRIX_SUM_TILE], rm_buf[PRIX_SUM_TILE];
            uint64_t ua[PRIX_SUM_TILE], ub[PRIX_SUM_TILE], ux[PRIX_SUM_TILE], tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE], acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                if (s_in == 0u) {
                    prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                    }
                } else {
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)j0, r_buf, len);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(n + j0), b_buf, len);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(2u * n + j0), rlo_in, len);
                    for (size_t i = 0; i < len; ++i) {
                        r_buf[i] &= rhi_mask;
                        b_buf[i] &= 1ULL;
                        rlo_in[i] &= rlo_in_mask;
                        rm_buf[i] = (b_buf[i] << 62u) + (r_buf[i] << s_in) + rlo_in[i];
                    }
                    uint64_t ro_tmp[PRIX_SUM_TILE], bw_tmp[PRIX_SUM_TILE];
                    memcpy(ro_tmp, r_buf, len * sizeof(uint64_t));
                    memcpy(bw_tmp, b_buf, len * sizeof(uint64_t));
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_out_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) ro_tmp[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, rmask_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) rm_buf[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, bwrap_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) bw_tmp[i] -= tmp[i];
                    }
                    memcpy(r_out + j0, ro_tmp, len * sizeof(uint64_t));
                    memcpy(rmask_out + j0, rm_buf, len * sizeof(uint64_t));
                    memcpy(bwrap_out + j0, bw_tmp, len * sizeof(uint64_t));
                }

                // E: one_hot((-r_hi) mod S)
                for (size_t k = 0; k < len * lut_sz; ++k) oh_buf[k] = 0ULL;
                for (size_t p = 1; p < ws; ++p) {
                    size_t wlen = len * lut_sz;
                    for (size_t off_k = 0; off_k < wlen; off_k += 4096u) {
                        size_t cl = (off_k + 4096u <= wlen) ? 4096u : (wlen - off_k);
                        if (p == 1u) {
                            prix_stream_fill(&sk[1], smode, e_offs[0] + (uint64_t)(j0 * lut_sz + off_k), oh_buf + off_k, cl);
                            for (size_t k = 0; k < cl; ++k) oh_buf[off_k + k] = 0ULL - oh_buf[off_k + k];
                        } else {
                            uint64_t tmp_oh[4096];
                            prix_stream_fill(&sk[p], smode, e_offs[p - 1u] + (uint64_t)(j0 * lut_sz + off_k), tmp_oh, cl);
                            for (size_t k = 0; k < cl; ++k) oh_buf[off_k + k] -= tmp_oh[k];
                        }
                    }
                }
                for (size_t i = 0; i < len; ++i) {
                    size_t rc = step_shifted_neg_rc(r_buf[i], j_bits, lut_sz, is_pow2, lmask);
                    oh_buf[i * lut_sz + rc] += 1ULL;
                }
                memcpy(e_out + j0 * lut_sz, oh_buf, len * lut_sz * sizeof(uint64_t));

                // u_A, u_B (, u_X)
                prix_stream_fill(&sk[0], smode, u_offs[0] + (uint64_t)j0, ua, len);
                prix_stream_fill(&sk[0], smode, u_offs[0] + (uint64_t)(n + j0), ub, len);
                if (with_x_mask) prix_stream_fill(&sk[0], smode, u_offs[0] + (uint64_t)(2u * n + j0), ux, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, u_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) ua[i] += tmp[i];
                    prix_stream_fill(&sk[p], smode, u_offs[p] + (uint64_t)(n + j0), tmp, len);
                    for (size_t i = 0; i < len; ++i) ub[i] += tmp[i];
                    if (with_x_mask) {
                        prix_stream_fill(&sk[p], smode, u_offs[p] + (uint64_t)(2u * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) ux[i] += tmp[i];
                    }
                }

                for (size_t i = 0; i < len; ++i) {
                    step_sum_build_plane0_elem(r_buf[i], &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                }
                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = blk_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = blk_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_cmp; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[0], smode, rho_offs[0] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                            rho_raw + (size_t)w * len, len);
                        }
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                            uint64_t mk = (1ULL << lk) - 1ULL;
                            uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                            const uint64_t* src = rho_raw + (size_t)rw * len;
                            for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((src[i] >> ro) & mk);
                        }
                        for (size_t p = 1; p < ws; ++p) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                                rho_raw + (size_t)w * len, len);
                            }
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                uint32_t mk = (1u << lk) - 1u;
                                uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                const uint64_t* src = rho_raw + (size_t)rw * len;
                                for (size_t i = 0; i < len; ++i) rdst[i] = (rdst[i] + (uint32_t)(src[i] >> ro)) & mk;
                            }
                        }
                    } else {
                        for (size_t p = 0; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)(t * rho_k_words + pj0), rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                uint32_t elem = (uint32_t)(rho_raw[i / lay.rho_lanes] >> ((i % lay.rho_lanes) * lay.rho_lane_bits));
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                                    uint32_t val = (elem >> ro) & mk;
                                    uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                                }
                            }
                        }
                    }
                }

                step_y0_write_arith_tile(r_buf, ua, ub, ux, rho_t, len, &lay, j_bits, k_cmp, with_x_mask, arith_tile);
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint64_t* a_row = arith_tile + (size_t)ar * len;
                    uint32_t row_idx = lay.cdf_words + ar;
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t offp = blk_offs[p - 1u] + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[p], smode, offp, tmp, len);
                        for (size_t i = 0; i < len; ++i) a_row[i] -= tmp[i];
                    }
                    memcpy(blk_out + (size_t)row_idx * n + j0, a_row, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
        free(arith_tile);
        free(oh_buf);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (s_in > 0u) prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_y0_gate_sim_prg(
    const uint64_t* s_loc, uint64_t c_loc,
    const uint64_t* s0, uint64_t c0,
    const uint64_t* s1, uint64_t c1,
    int is_rank0, size_t n, size_t lut_sz, uint32_t j_bits, size_t k_cmp,
    uint32_t s_in, int with_x_mask, const int64_t* meta, size_t meta_len,
    int64_t* r_out, int64_t* e_out, int64_t* u_out, int64_t* rho_out, int64_t* blk_out,
    int64_t* rmask_out, int64_t* bwrap_out, int prg_id) {
    if (n == 0 || lut_sz == 0) return 0;
    if (!s0 || !s1 || !r_out || !e_out || !u_out || !rho_out || !blk_out ||
        k_cmp == 0 || s_in >= 62u || lut_sz > SIZE_MAX / (PRIX_SUM_TILE * sizeof(uint64_t))) {
        return -1;
    }
    if (is_rank0 && !s_loc) return -1;
    if (s_in > 0u && (!rmask_out || !bwrap_out)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;

    const size_t n_u = with_x_mask ? 3u : 2u;
    const uint32_t n_sc = with_x_mask ? 7u : 5u;
    const uint32_t arith_w = n_sc + (uint32_t)(3u * k_cmp) * lay.lut_words;
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const uint64_t n_rho = (uint64_t)k_cmp * (uint64_t)rho_k_words;
    const uint64_t e_off_b = (uint64_t)n;
    const uint64_t u_off_b = e_off_b + (uint64_t)n * (uint64_t)lut_sz;
    const uint64_t rho_off_b = u_off_b + (uint64_t)n_u * (uint64_t)n;
    const uint64_t blk_off_b = rho_off_b + n_rho;
    const uint64_t extra_off_b = blk_off_b + (uint64_t)width * (uint64_t)n;
    const uint64_t u_loc_b = (uint64_t)n;
    const uint64_t rho_loc_b = u_loc_b + (uint64_t)n_u * (uint64_t)n;
    const uint64_t extra_loc_b = rho_loc_b + n_rho;

    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t lmask = (uint64_t)(lut_sz - 1u);
    const uint64_t rhi_mask = (s_in > 0u) ? ((1ULL << (62u - s_in)) - 1ULL) : ~0ULL;
    const uint64_t rlo_in_mask = (s_in > 0u) ? ((1ULL << s_in) - 1ULL) : 0ULL;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) {
        prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    }

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)(width + lut_sz) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc(k_cmp * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        uint64_t* arith_tile = is_rank0 ? (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t)) : NULL;
        uint64_t* oh_0 = (uint64_t*)malloc(PRIX_SUM_TILE * lut_sz * sizeof(uint64_t));
        uint64_t* oh_1 = (uint64_t*)malloc(PRIX_SUM_TILE * lut_sz * sizeof(uint64_t));
        if (!p0_tiles || !oh_0 || !oh_1 || (is_rank0 && (!p0_all || !rho_t || !arith_tile))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE];
            uint64_t bloc[PRIX_SUM_TILE], rlo_loc[PRIX_SUM_TILE];
            uint64_t ua[PRIX_SUM_TILE], ub[PRIX_SUM_TILE], ux[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE];
            uint64_t rho_out_w[32 * PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                prix_stream_fill(&sk0, smode, c0 + (uint64_t)j0, u0, len);
                prix_stream_fill(&sk1, smode, c1 + (uint64_t)j0, u1, len);
                if (is_rank0) {
                    prix_stream_fill(&sk_loc, smode, c_loc + (uint64_t)j0, rloc, len);
                    if (s_in > 0u) {
                        for (size_t i = 0; i < len; ++i) rloc[i] &= rhi_mask;
                    }
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rloc[i]);
                } else {
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                }

                if (s_in > 0u) {
                    prix_stream_fill(&sk0, smode, c0 + extra_off_b + (uint64_t)j0, u0, len);
                    prix_stream_fill(&sk1, smode, c1 + extra_off_b + (uint64_t)j0, u1, len);
                    if (is_rank0) {
                        prix_stream_fill(&sk_loc, smode, c_loc + extra_loc_b + (uint64_t)j0, bloc, len);
                        prix_stream_fill(&sk_loc, smode, c_loc + extra_loc_b + (uint64_t)(n + j0), rlo_loc, len);
                        for (size_t i = 0; i < len; ++i) {
                            bloc[i] &= 1ULL;
                            rlo_loc[i] &= rlo_in_mask;
                            uint64_t rm = (bloc[i] << 62u) + (rloc[i] << s_in) + rlo_loc[i];
                            rmask_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rm);
                        }
                    } else {
                        for (size_t i = 0; i < len; ++i) rmask_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                    prix_stream_fill(&sk0, smode, c0 + extra_off_b + (uint64_t)(n + j0), u0, len);
                    prix_stream_fill(&sk1, smode, c1 + extra_off_b + (uint64_t)(n + j0), u1, len);
                    if (is_rank0) {
                        for (size_t i = 0; i < len; ++i) bwrap_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + bloc[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) bwrap_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                // E
                size_t wlen = len * lut_sz;
                prix_stream_fill(&sk0, smode, c0 + e_off_b + (uint64_t)(j0 * lut_sz), oh_0, wlen);
                prix_stream_fill(&sk1, smode, c1 + e_off_b + (uint64_t)(j0 * lut_sz), oh_1, wlen);
                uint64_t* edst = (uint64_t*)(e_out + j0 * lut_sz);
                for (size_t k = 0; k < wlen; ++k) edst[k] = oh_0[k] - oh_1[k];
                if (is_rank0) {
                    for (size_t i = 0; i < len; ++i) {
                        size_t rc = step_shifted_neg_rc(rloc[i], j_bits, lut_sz, is_pow2, lmask);
                        edst[i * lut_sz + rc] += 1ULL;
                    }
                }

                // u_mask
                for (size_t ui = 0; ui < n_u; ++ui) {
                    uint64_t* ud_arr = (ui == 0u) ? ua : ((ui == 1u) ? ub : ux);
                    prix_stream_fill(&sk0, smode, c0 + u_off_b + (uint64_t)(ui * n + j0), u0, len);
                    prix_stream_fill(&sk1, smode, c1 + u_off_b + (uint64_t)(ui * n + j0), u1, len);
                    int64_t* udst = u_out + ui * n + j0;
                    if (is_rank0) {
                        prix_stream_fill(&sk_loc, smode, c_loc + u_loc_b + (uint64_t)(ui * n + j0), ud_arr, len);
                        for (size_t i = 0; i < len; ++i) udst[i] = (int64_t)((u0[i] - u1[i]) + ud_arr[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) udst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                if (is_rank0) {
                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rloc[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_cmp; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            for (size_t i = 0; i < len; ++i) rho_out_w[(size_t)w * len + i] = 0ULL;
                        }
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            uint64_t rw_off = rho_off_b + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0);
                            prix_stream_fill(&sk0, smode, c0 + rw_off, r0_w, len);
                            prix_stream_fill(&sk1, smode, c1 + rw_off, r1_w, len);
                            if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + rho_loc_b + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0), rloc_w, len);
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                if (lay.rho_slot_w[k] != w) continue;
                                uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                uint64_t mk = (1ULL << lk) - 1ULL;
                                uint64_t* dst = rho_out_w + (size_t)w * len;
                                if (is_rank0) {
                                    uint32_t* ldst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) {
                                        uint64_t vloc = (rloc_w[i] >> ro) & mk;
                                        ldst[i] = (uint32_t)vloc;
                                        dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro) + vloc) & mk) << ro;
                                    }
                                } else {
                                    for (size_t i = 0; i < len; ++i) dst[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk) << ro;
                                }
                            }
                            memcpy(rho_u + t * rho_k_words + (size_t)w * packed_n + pj0, rho_out_w + (size_t)w * len, len * sizeof(uint64_t));
                        }
                    } else {
                        uint64_t rw_off = rho_off_b + (uint64_t)(t * rho_k_words + pj0);
                        prix_stream_fill(&sk0, smode, c0 + rw_off, r0_w, plen);
                        prix_stream_fill(&sk1, smode, c1 + rw_off, r1_w, plen);
                        if (is_rank0) prix_stream_fill(&sk_loc, smode, c_loc + rho_loc_b + (uint64_t)(t * rho_k_words + pj0), rloc_w, plen);
                        for (size_t wi = 0; wi < plen; ++wi) rho_out_w[wi] = 0ULL;
                        for (size_t i = 0; i < len; ++i) {
                            size_t wi = i / (size_t)lay.rho_lanes;
                            uint32_t lsh = (uint32_t)((i % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                            uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh), e1 = (uint32_t)(r1_w[wi] >> lsh);
                            uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
                            uint64_t pe = 0ULL;
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                                uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                                if (is_rank0) {
                                    uint32_t vloc = (el >> ro) & mk;
                                    rho_t[(t * lay.M + k) * PRIX_SUM_TILE + i] = vloc;
                                    val = (val + vloc) & mk;
                                }
                                pe |= ((uint64_t)val << ro);
                            }
                            rho_out_w[wi] |= (pe << lsh);
                        }
                        memcpy(rho_u + t * rho_k_words + pj0, rho_out_w, plen * sizeof(uint64_t));
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = blk_off_b + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk0, smode, c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(&sk1, smode, c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * PRIX_SUM_TILE, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                if (is_rank0) {
                    step_y0_write_arith_tile(rloc, ua, ub, ux, rho_t, len, &lay, j_bits, k_cmp, with_x_mask, arith_tile);
                }
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint32_t row_idx = lay.cdf_words + ar;
                    uint64_t boff = blk_off_b + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                    prix_stream_fill(&sk0, smode, c0 + boff, u0, len);
                    prix_stream_fill(&sk1, smode, c1 + boff, u1, len);
                    int64_t* dst = blk_out + (size_t)row_idx * n + j0;
                    if (is_rank0) {
                        const uint64_t* a_row = arith_tile + (size_t)ar * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + a_row[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (arith_tile) free(arith_tile);
        free(oh_0);
        free(oh_1);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

static inline void step_y0_multi_write_arith_tile(
    const uint64_t* r_buf, const uint64_t* const* ua, const uint64_t* const* ub,
    const uint32_t* rho_t, size_t len, const prix_sum_layout_t* lay,
    size_t k_wins, const uint32_t* d_shifts, const uint32_t* w_los,
    size_t k_cmp, int saturate, uint64_t* arith_dst) {
    const uint32_t nb_sh = lay->nbits - 1u;
    uint64_t q_arr[PRIX_SUM_TILE];
    uint64_t rlo_arr[16][PRIX_SUM_TILE];
    uint64_t rq_arr[16][PRIX_SUM_TILE];
    uint64_t v_arr[17][PRIX_SUM_TILE];
    uint64_t vq_arr[17][PRIX_SUM_TILE];
    uint64_t ub0_rlo0[PRIX_SUM_TILE];

    uint64_t wlo_mask[16];
    for (size_t k = 0; k < k_wins; ++k) {
        wlo_mask[k] = (w_los[k] == 0u) ? 0ULL : ((w_los[k] >= 64u) ? ~0ULL : ((1ULL << w_los[k]) - 1ULL));
    }
    const size_t n_v = saturate ? (k_wins + 1u) : (k_wins - 1u);

    for (size_t i = 0; i < len; ++i) {
        uint64_t r_val = r_buf[i];
        uint64_t q = (r_val >> nb_sh) & 1ULL;
        q_arr[i] = q;
        uint64_t uvals[16];
        for (size_t k = 0; k < k_wins; ++k) {
            uint64_t rl = (w_los[k] == 0u || d_shifts[k] >= 64u) ? 0ULL : ((r_val >> d_shifts[k]) & wlo_mask[k]);
            rlo_arr[k][i] = rl;
            rq_arr[k][i] = rl * q;
            uvals[k] = ua[k][i] - ub[k][i] * rl;
        }
        for (size_t t = 0; t + 1u < k_wins; ++t) {
            uint64_t vt = uvals[t + 1u] - uvals[t];
            v_arr[t][i] = vt;
            vq_arr[t][i] = vt * q;
        }
        if (saturate) {
            uint64_t vh = uvals[0];
            uint64_t vl = 0ULL - uvals[k_wins - 1u];
            v_arr[k_wins - 1u][i] = vh;
            vq_arr[k_wins - 1u][i] = vh * q;
            v_arr[k_wins][i] = vl;
            vq_arr[k_wins][i] = vl * q;
        } else {
            ub0_rlo0[i] = ub[0][i] * rlo_arr[0][i];
        }
    }

    size_t row_idx = 0u;
    memcpy(arith_dst + row_idx++ * len, q_arr, len * sizeof(uint64_t));
    for (size_t k = 0; k < k_wins; ++k) {
        memcpy(arith_dst + row_idx++ * len, rlo_arr[k], len * sizeof(uint64_t));
        memcpy(arith_dst + row_idx++ * len, rq_arr[k], len * sizeof(uint64_t));
    }
    for (size_t t = 0; t < n_v; ++t) {
        memcpy(arith_dst + row_idx++ * len, v_arr[t], len * sizeof(uint64_t));
        memcpy(arith_dst + row_idx++ * len, vq_arr[t], len * sizeof(uint64_t));
    }
    if (!saturate) {
        memcpy(arith_dst + row_idx++ * len, ub0_rlo0, len * sizeof(uint64_t));
    }

    uint32_t row_off = (uint32_t)row_idx;
    for (size_t blk_t = 0; blk_t < k_cmp; ++blk_t) {
        const uint64_t* sc_ptrs[4];
        size_t n_sc_blk = 0u;
        if (blk_t + 1u < k_wins) {
            sc_ptrs[0] = NULL;
            sc_ptrs[1] = rlo_arr[blk_t + 1u];
            sc_ptrs[2] = rlo_arr[blk_t];
            sc_ptrs[3] = v_arr[blk_t];
            n_sc_blk = 4u;
        } else if (blk_t == k_wins - 1u) {
            sc_ptrs[0] = NULL;
            sc_ptrs[1] = rlo_arr[0];
            sc_ptrs[2] = v_arr[k_wins - 1u];
            n_sc_blk = 3u;
        } else {
            sc_ptrs[0] = NULL;
            sc_ptrs[1] = rlo_arr[k_wins - 1u];
            sc_ptrs[2] = v_arr[k_wins];
            n_sc_blk = 3u;
        }
        for (size_t m = 0; m < n_sc_blk; ++m) {
            const uint64_t* sc = sc_ptrs[m];
            for (uint32_t k = 0; k < lay->M; ++k) {
                uint32_t lk = lay->l_ks[k], mk = 1u << lk, mask_k = mk - 1u, theta = lay->theta_ks[k];
                const uint32_t* rk_arr = rho_t + (blk_t * lay->M + k) * PRIX_SUM_TILE;
                for (uint32_t z = 1u; z < mk; ++z) {
                    uint64_t* dst = arith_dst + (size_t)row_off * len;
                    for (size_t i = 0; i < len; ++i) {
                        uint32_t diff = (z - rk_arr[i]) & mask_k;
                        if (diff >= theta) {
                            uint64_t sq = 1ULL - 2ULL * q_arr[i];
                            dst[i] = (sc == NULL) ? sq : (sc[i] * sq);
                        } else {
                            dst[i] = 0ULL;
                        }
                    }
                    row_off += 1u;
                }
            }
        }
    }
}

int prix_step_y0_multi_gate_dealer_prg(
    const uint64_t* keys, const uint64_t* u_offs, const uint64_t* rho_offs,
    const uint64_t* r_offs, const uint64_t* m_key, uint64_t m_off,
    const uint64_t* e_offs, const uint64_t* blk_offs, const uint64_t* rmask_offs,
    size_t ws, size_t n, size_t k_wins, size_t lut_sz,
    const uint32_t* j_depths, const uint32_t* d_shifts, const uint32_t* w_los,
    size_t k_cmp, int saturate, uint32_t s_in,
    const int64_t* meta, size_t meta_len,
    int64_t* e_out, int64_t* blk_out, int64_t* rmask_out, int prg_id) {
    if (n == 0 || lut_sz == 0) return 0;
    if (!keys || !u_offs || !rho_offs || !e_offs || !blk_offs || !j_depths ||
        !d_shifts || !w_los || !e_out || !blk_out || ws < 2 ||
        k_wins == 0 || k_wins > 16u || k_cmp == 0 || k_cmp > 16u ||
        lut_sz > SIZE_MAX / (PRIX_SUM_TILE * sizeof(uint64_t))) {
        return -1;
    }
    size_t exp_k_cmp = (k_wins - 1u) + (saturate ? 2u : 0u);
    if (k_cmp != exp_k_cmp) return -1;
    if (s_in == 0u && !r_offs) return -1;
    if (s_in > 0u && (s_in >= 62u || !m_key || !rmask_offs || !rmask_out)) return -1;

    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u) return -1;

    const size_t n_lut_blocks = 4u * (k_wins - 1u) + (saturate ? 6u : 0u);
    const uint32_t n_sc = (uint32_t)(1u + 2u * k_wins + 2u * k_cmp + (saturate ? 0u : 1u));
    const uint32_t arith_w = n_sc + (uint32_t)n_lut_blocks * lay.lut_words;
    const uint32_t width = lay.cdf_words + arith_w;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int is_pow2 = (lut_sz & (lut_sz - 1u)) == 0u;
    const uint64_t lmask = (uint64_t)(lut_sz - 1u);
    const uint64_t rhi_mask = (s_in > 0u) ? ((1ULL << (62u - s_in)) - 1ULL) : ~0ULL;
    const uint64_t rlo_in_mask = (s_in > 0u) ? ((1ULL << s_in) - 1ULL) : 0ULL;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }
    prix_stream_key_t sk_m;
    if (s_in > 0u) prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)(width + k_wins * lut_sz) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc(k_cmp * (size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* arith_tile = (uint64_t*)malloc((size_t)arith_w * PRIX_SUM_TILE * sizeof(uint64_t));
        uint64_t* oh_buf = (uint64_t*)malloc(PRIX_SUM_TILE * lut_sz * sizeof(uint64_t));
        uint64_t* ua_all = (uint64_t*)malloc(k_wins * PRIX_SUM_TILE * sizeof(uint64_t));
        uint64_t* ub_all = (uint64_t*)malloc(k_wins * PRIX_SUM_TILE * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !arith_tile || !oh_buf || !ua_all || !ub_all) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE], rlo_in[PRIX_SUM_TILE], rm_buf[PRIX_SUM_TILE], tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE], acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];
            const uint64_t* ua_ptrs[16];
            const uint64_t* ub_ptrs[16];
            for (size_t k = 0; k < k_wins; ++k) {
                ua_ptrs[k] = ua_all + k * PRIX_SUM_TILE;
                ub_ptrs[k] = ub_all + k * PRIX_SUM_TILE;
            }

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                for (size_t k = 0; k < k_wins; ++k) {
                    uint64_t* uak = ua_all + k * PRIX_SUM_TILE;
                    uint64_t* ubk = ub_all + k * PRIX_SUM_TILE;
                    size_t row_a = 2u * k, row_b = 2u * k + 1u;
                    prix_stream_fill(&sk[0], smode, u_offs[0] + (uint64_t)(row_a * n + j0), uak, len);
                    prix_stream_fill(&sk[0], smode, u_offs[0] + (uint64_t)(row_b * n + j0), ubk, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, u_offs[p] + (uint64_t)(row_a * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) uak[i] += tmp[i];
                        prix_stream_fill(&sk[p], smode, u_offs[p] + (uint64_t)(row_b * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) ubk[i] += tmp[i];
                    }
                }

                size_t pj0 = j0 / (size_t)lay.rho_lanes;
                size_t plen = (len + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
                for (size_t t = 0; t < k_cmp; ++t) {
                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[0], smode, rho_offs[0] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                            rho_raw + (size_t)w * len, len);
                        }
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                            uint64_t mk = (1ULL << lk) - 1ULL;
                            uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                            const uint64_t* src = rho_raw + (size_t)rw * len;
                            for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((src[i] >> ro) & mk);
                        }
                        for (size_t p = 1; p < ws; ++p) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                                rho_raw + (size_t)w * len, len);
                            }
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t rw = lay.rho_slot_w[k], ro = lay.rho_slot_off[k], lk = lay.l_ks[k];
                                uint32_t mk = (1u << lk) - 1u;
                                uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                const uint64_t* src = rho_raw + (size_t)rw * len;
                                for (size_t i = 0; i < len; ++i) rdst[i] = (rdst[i] + (uint32_t)(src[i] >> ro)) & mk;
                            }
                        }
                    } else {
                        for (size_t p = 0; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)(t * rho_k_words + pj0), rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                uint32_t elem = (uint32_t)(rho_raw[i / lay.rho_lanes] >> ((i % lay.rho_lanes) * lay.rho_lane_bits));
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k], lk = lay.l_ks[k], mk = (1u << lk) - 1u;
                                    uint32_t val = (elem >> ro) & mk;
                                    uint32_t* rdst = rho_t + (t * lay.M + k) * PRIX_SUM_TILE;
                                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                                }
                            }
                        }
                    }
                }

                if (s_in == 0u) {
                    prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                    }
                } else {
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)j0, r_buf, len);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(n + j0), rlo_in, len);
                    for (size_t i = 0; i < len; ++i) {
                        r_buf[i] &= rhi_mask;
                        rlo_in[i] &= rlo_in_mask;
                        rm_buf[i] = (r_buf[i] << s_in) + rlo_in[i];
                    }
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, rmask_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) rm_buf[i] -= tmp[i];
                    }
                    memcpy(rmask_out + j0, rm_buf, len * sizeof(uint64_t));
                }

                for (size_t wk = 0; wk < k_wins; ++wk) {
                    size_t wlen = len * lut_sz;
                    for (size_t k = 0; k < wlen; ++k) oh_buf[k] = 0ULL;
                    uint64_t win_base = (uint64_t)((wk * n + j0) * lut_sz);
                    for (size_t p = 1; p < ws; ++p) {
                        for (size_t off_k = 0; off_k < wlen; off_k += 4096u) {
                            size_t cl = (off_k + 4096u <= wlen) ? 4096u : (wlen - off_k);
                            if (p == 1u) {
                                prix_stream_fill(&sk[1], smode, e_offs[0] + win_base + (uint64_t)off_k, oh_buf + off_k, cl);
                                for (size_t k = 0; k < cl; ++k) oh_buf[off_k + k] = 0ULL - oh_buf[off_k + k];
                            } else {
                                uint64_t tmp_oh[4096];
                                prix_stream_fill(&sk[p], smode, e_offs[p - 1u] + win_base + (uint64_t)off_k, tmp_oh, cl);
                                for (size_t k = 0; k < cl; ++k) oh_buf[off_k + k] -= tmp_oh[k];
                            }
                        }
                    }
                    uint32_t j_wk = j_depths[wk];
                    for (size_t i = 0; i < len; ++i) {
                        size_t rc = (j_wk >= 64u) ? 0u : step_shifted_neg_rc(r_buf[i], j_wk, lut_sz, is_pow2, lmask);
                        oh_buf[i * lut_sz + rc] += 1ULL;
                    }
                    memcpy(e_out + (wk * n + j0) * lut_sz, oh_buf, wlen * sizeof(uint64_t));
                }

                for (size_t i = 0; i < len; ++i) {
                    step_sum_build_plane0_elem(r_buf[i], &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                }
                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = blk_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = blk_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                step_y0_multi_write_arith_tile(
                    r_buf, ua_ptrs, ub_ptrs, rho_t, len, &lay,
                    k_wins, d_shifts, w_los, k_cmp, saturate, arith_tile);
                for (uint32_t ar = 0; ar < arith_w; ++ar) {
                    uint64_t* a_row = arith_tile + (size_t)ar * len;
                    uint32_t row_idx = lay.cdf_words + ar;
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t offp = blk_offs[p - 1u] + (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[p], smode, offp, tmp, len);
                        for (size_t i = 0; i < len; ++i) a_row[i] -= tmp[i];
                    }
                    memcpy(blk_out + (size_t)row_idx * n + j0, a_row, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
        free(arith_tile);
        free(oh_buf);
        free(ua_all);
        free(ub_all);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (s_in > 0u) prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_radix8_dealer_prg(
    const uint64_t* keys, const uint64_t* r_offs,
    const uint64_t* rho_offs, const uint64_t* m_key, uint64_t m_off,
    const uint64_t* cdf_offs, const uint64_t* f2_offs,
    const uint64_t* e127_offs, const uint64_t* re127_offs,
    size_t ws, size_t n, size_t f2_w, const int64_t* meta, size_t meta_len,
    int64_t* cdf_out, int64_t* f2_out, int64_t* e127_out, int64_t* re127_out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !rho_offs || !m_key || !cdf_offs || !f2_offs ||
        !e127_offs || !re127_offs || !cdf_out || !f2_out || !e127_out || !re127_out ||
        ws < 2 || f2_w == 0 || f2_w > 4) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;
    uint32_t need_f2_w = (lay.lut_words + lay.M + 63u) / 64u;
    if (need_f2_w == 0u || need_f2_w > f2_w) return -1;

    static const uint8_t win_pairs[7][7] = {
        {0, 7, 8, 9, 10, 11, 12},
        {1, 7, 13, 14, 15, 16, 17},
        {2, 8, 13, 18, 19, 20, 21},
        {3, 9, 14, 18, 22, 23, 24},
        {4, 10, 15, 19, 22, 25, 26},
        {5, 11, 16, 20, 23, 25, 27},
        {6, 12, 17, 21, 24, 26, 27},
    };
    const size_t n28 = 28u * n;
    const size_t packed_28n = (n28 + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_w_stride = packed_28n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }
    prix_stream_key_t sk_m;
    prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t n_tiles = (n + PRIX_SUM_TILE - 1u) / PRIX_SUM_TILE;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, (uint64_t)n * (uint64_t)(889u + 28u * lay.cdf_words) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * PRIX_SUM_TILE * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* r7 = (uint64_t*)malloc(7u * PRIX_SUM_TILE * sizeof(uint64_t));
        uint64_t* m28 = (uint64_t*)malloc(28u * PRIX_SUM_TILE * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !r7 || !m28) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t rj[PRIX_SUM_TILE];
            uint64_t tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE];
            uint64_t acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[PRIX_SUM_TILE + 4];
            uint64_t f2_words[4 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t tile = (size_t)tt;
                size_t j0 = tile * PRIX_SUM_TILE;
                size_t len = (j0 + PRIX_SUM_TILE <= n) ? PRIX_SUM_TILE : (n - j0);

                for (size_t q = 0; q < 7u; ++q) {
                    uint64_t* rb = r7 + q * PRIX_SUM_TILE;
                    prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)(q * n + j0), rb, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)(q * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) rb[i] += tmp[i];
                    }
                }
                for (size_t j = 0; j < 28u; ++j) {
                    uint64_t* mj = m28 + j * PRIX_SUM_TILE;
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(j * n + j0), mj, len);
                    for (size_t i = 0; i < len; ++i) mj[i] &= 1ULL;
                }

                // e127 and re127: fill negative PRSS shares row-by-row, then add secret sparse entry
                uint64_t* e127_u = (uint64_t*)e127_out;
                uint64_t* re127_u = (uint64_t*)re127_out;
                for (size_t row = 0; row < 889u; ++row) {
                    uint64_t* e_dst = e127_u + row * n + j0;
                    uint64_t* re_dst = re127_u + row * n + j0;
                    prix_stream_fill(&sk[1], smode, e127_offs[0] + (uint64_t)(row * n + j0), tmp, len);
                    for (size_t i = 0; i < len; ++i) e_dst[i] = 0ULL - tmp[i];
                    prix_stream_fill(&sk[1], smode, re127_offs[0] + (uint64_t)(row * n + j0), tmp, len);
                    for (size_t i = 0; i < len; ++i) re_dst[i] = 0ULL - tmp[i];
                    for (size_t p = 2; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, e127_offs[p - 1u] + (uint64_t)(row * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) e_dst[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, re127_offs[p - 1u] + (uint64_t)(row * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) re_dst[i] -= tmp[i];
                    }
                }
                for (size_t i = 0; i < len; ++i) {
                    for (size_t q = 0; q < 7u; ++q) {
                        uint32_t priv = 0u;
                        for (uint32_t bp = 0; bp < 7u; ++bp) {
                            size_t pidx = (size_t)win_pairs[q][bp];
                            priv |= (uint32_t)(m28[pidx * PRIX_SUM_TILE + i] << bp);
                        }
                        if (priv < 127u) {
                            size_t ridx = (q * 127u + (size_t)priv) * n + j0 + i;
                            e127_u[ridx] += 1ULL;
                            re127_u[ridx] += r7[q * PRIX_SUM_TILE + i];
                        }
                    }
                }

                // cdf and f2_lut per comparison j in 0..27
                for (size_t j = 0; j < 28u; ++j) {
                    if (j < 7u) {
                        const uint64_t* src = r7 + j * PRIX_SUM_TILE;
                        for (size_t i = 0; i < len; ++i) rj[i] = 0ULL - src[i];
                    } else {
                        size_t rem = j - 7u;
                        size_t a = 0u;
                        while (rem >= (6u - a)) {
                            rem -= (6u - a);
                            a += 1u;
                        }
                        size_t b = a + 1u + rem;
                        const uint64_t* ra = r7 + a * PRIX_SUM_TILE;
                        const uint64_t* rb = r7 + b * PRIX_SUM_TILE;
                        for (size_t i = 0; i < len; ++i) rj[i] = ra[i] - rb[i];
                    }
                    const uint64_t* mj = m28 + j * PRIX_SUM_TILE;
                    const size_t col_base = j * n + j0;

                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rj[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                            p0_all[(size_t)b * PRIX_SUM_TILE + i] = p0_tiles[b];
                        }
                    }
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                        uint32_t lb = lay.block_ls[b];
                        uint32_t p_off = lay.block_plane_offsets[b];
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t off1 = cdf_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n28 + (uint64_t)col_base;
                            prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * PRIX_SUM_TILE,
                                                      u_planes, len, len, len, lb);
                        for (size_t p = 2; p < ws; ++p) {
                            for (uint32_t pl = 0; pl < lb; ++pl) {
                                uint64_t offp = cdf_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n28 + (uint64_t)col_base;
                                prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                            }
                            step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                        }
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            memcpy(cdf_out + (size_t)(p_off + pl) * n28 + col_base,
                                   acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                        }
                    }

                    if (lay.rho_lanes == 1u) {
                        for (uint32_t w = 0; w < lay.rho_words; ++w) {
                            prix_stream_fill(&sk[0], smode,
                                            rho_offs[0] + (uint64_t)((size_t)w * rho_w_stride + col_base),
                                            rho_raw, len);
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                if (lay.rho_slot_w[k] != w) continue;
                                uint32_t ro = lay.rho_slot_off[k];
                                uint32_t lk = lay.l_ks[k];
                                uint64_t mk = (1ULL << lk) - 1ULL;
                                uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((rho_raw[i] >> ro) & mk);
                            }
                        }
                        for (size_t p = 1; p < ws; ++p) {
                            for (uint32_t w = 0; w < lay.rho_words; ++w) {
                                prix_stream_fill(&sk[p], smode,
                                                rho_offs[p] + (uint64_t)((size_t)w * rho_w_stride + col_base),
                                                rho_raw, len);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    if (lay.rho_slot_w[k] != w) continue;
                                    uint32_t ro = lay.rho_slot_off[k];
                                    uint32_t lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                    for (size_t i = 0; i < len; ++i) {
                                        rdst[i] = (rdst[i] + (uint32_t)(rho_raw[i] >> ro)) & mk;
                                    }
                                }
                            }
                        }
                    } else {
                        size_t w_start = col_base / (size_t)lay.rho_lanes;
                        size_t w_end = (col_base + len - 1u) / (size_t)lay.rho_lanes + 1u;
                        size_t plen = w_end - w_start;
                        for (size_t p = 0; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)w_start, rho_raw, plen);
                            for (size_t i = 0; i < len; ++i) {
                                size_t eidx = col_base + i;
                                uint64_t wd = rho_raw[eidx / (size_t)lay.rho_lanes - w_start];
                                uint32_t lsh = (uint32_t)((eidx % (size_t)lay.rho_lanes) * lay.rho_lane_bits);
                                uint32_t elem = (uint32_t)(wd >> lsh);
                                for (uint32_t k = 0; k < lay.M; ++k) {
                                    uint32_t ro = lay.rho_slot_off[k];
                                    uint32_t lk = lay.l_ks[k];
                                    uint32_t mk = (1u << lk) - 1u;
                                    uint32_t val = (elem >> ro) & mk;
                                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                                }
                            }
                        }
                    }

                    for (size_t w = 0; w < f2_w; ++w) {
                        for (size_t i = 0; i < len; ++i) f2_words[w * PRIX_SUM_TILE + i] = 0ULL;
                    }
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t qm = ((rj[i] >> (lay.nbits - 1u)) & 1ULL) ^ mj[i];
                        uint32_t bit_off = 0u;
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t lk = lay.l_ks[k];
                            uint32_t mk = 1u << lk;
                            uint32_t mask_k = mk - 1u;
                            uint32_t rk_val = rho_t[(size_t)k * PRIX_SUM_TILE + i];
                            uint32_t theta = lay.theta_ks[k];
                            uint64_t flip = (k == 0u) ? qm : 0ULL;
                            for (uint32_t z = 0; z < mk; ++z) {
                                uint32_t diff = (z - rk_val) & mask_k;
                                uint64_t bit = ((diff >= theta) ? 1ULL : 0ULL) ^ flip;
                                uint32_t gb = bit_off + z;
                                f2_words[(size_t)(gb >> 6) * PRIX_SUM_TILE + i] |= (bit << (gb & 63u));
                            }
                            bit_off += mk;
                        }
                    }
                    for (size_t w = 0; w < f2_w; ++w) {
                        uint64_t* dst = (uint64_t*)f2_out + (j * f2_w + w) * n + j0;
                        const uint64_t* src = f2_words + w * PRIX_SUM_TILE;
                        for (size_t i = 0; i < len; ++i) dst[i] = src[i];
                        for (size_t p = 1; p < ws; ++p) {
                            prix_stream_fill(&sk[p], smode,
                                            f2_offs[p - 1u] + (uint64_t)((j * f2_w + w) * n + j0),
                                            tmp, len);
                            for (size_t i = 0; i < len; ++i) dst[i] ^= tmp[i];
                        }
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        free(p0_all);
        free(rho_t);
        free(r7);
        free(m28);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_prob_trunc_dealer_prg(
    const uint64_t* m_key, uint64_t m_off_r, uint64_t m_off_rp, uint64_t m_off_b,
    const uint64_t* keys_rem, const uint64_t* r0_offs, const uint64_t* rp0_offs,
    const uint64_t* b0_offs, size_t ws, size_t n, int l_minus_m, int m_bits,
    int64_t* r0_out, int64_t* rp0_out, int64_t* b0_out, int prg_id) {
    if (n == 0) return 0;
    if (!m_key || !keys_rem || !r0_offs || !rp0_offs || !b0_offs ||
        !r0_out || !rp0_out || !b0_out || ws < 2) {
        return -1;
    }
    const size_t n_rem = ws - 1u;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const uint64_t mask_r = (l_minus_m <= 0) ? 0ULL : ((l_minus_m >= 64) ? ~0ULL : ((1ULL << l_minus_m) - 1ULL));
    const uint64_t mask_rp = (m_bits <= 0) ? 0ULL : ((m_bits >= 64) ? ~0ULL : ((1ULL << m_bits) - 1ULL));

    prix_stream_key_t sk_m;
    prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);
    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (n_rem <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(n_rem * sizeof(prix_stream_key_t));
    if (!sk) {
        prix_secure_zero(&sk_m, sizeof(sk_m));
        return -3;
    }
    for (size_t p = 0; p < n_rem; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys_rem[2 * p], keys_rem[2 * p + 1]);
    }

    const size_t tile = 2048u;
    const size_t n_tiles = (n + tile - 1u) / tile;
    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, n >= 4096u && n_tiles > 1u) {
        uint64_t b0[2048], b1[2048], b2[2048], tmp[2048];
        PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt * tile;
            size_t len = (j0 + tile <= n) ? tile : (n - j0);
            if (l_minus_m > 0) {
                prix_stream_fill(&sk_m, smode, m_off_r + (uint64_t)j0, b0, len);
                if (l_minus_m < 64) {
                    for (size_t i = 0; i < len; ++i) b0[i] &= mask_r;
                }
            } else {
                memset(b0, 0, len * sizeof(uint64_t));
            }
            if (m_bits > 0) {
                prix_stream_fill(&sk_m, smode, m_off_rp + (uint64_t)j0, b1, len);
                if (m_bits < 64) {
                    for (size_t i = 0; i < len; ++i) b1[i] &= mask_rp;
                }
            } else {
                memset(b1, 0, len * sizeof(uint64_t));
            }
            prix_stream_fill(&sk_m, smode, m_off_b + (uint64_t)j0, b2, len);
            for (size_t i = 0; i < len; ++i) b2[i] &= 1ULL;

            for (size_t p = 0; p < n_rem; ++p) {
                prix_stream_fill(&sk[p], smode, r0_offs[p] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) b0[i] -= tmp[i];
                prix_stream_fill(&sk[p], smode, rp0_offs[p] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) b1[i] -= tmp[i];
                prix_stream_fill(&sk[p], smode, b0_offs[p] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) b2[i] -= tmp[i];
            }
            memcpy(r0_out + j0, b0, len * sizeof(uint64_t));
            memcpy(rp0_out + j0, b1, len * sizeof(uint64_t));
            memcpy(b0_out + j0, b2, len * sizeof(uint64_t));
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk_m, sizeof(sk_m));
    prix_secure_zero(sk, n_rem * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return 0;
}

int prix_bit_mul_dealer_prg(
    const uint64_t* m_key, uint64_t m_off, const uint64_t* keys,
    const uint64_t* rx_offs, const uint64_t* rb0_offs, const uint64_t* w0_offs,
    size_t ws, size_t n, int64_t* rb0_out, int64_t* w0_out, int prg_id) {
    if (n == 0) return 0;
    if (!m_key || !keys || !rx_offs || !rb0_offs || !w0_offs || !rb0_out || !w0_out || ws < 2) {
        return -1;
    }
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    prix_stream_key_t sk_m;
    prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);
    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) {
        prix_secure_zero(&sk_m, sizeof(sk_m));
        return -3;
    }
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t tile = 2048u;
    const size_t n_tiles = (n + tile - 1u) / tile;
    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, n >= 4096u && n_tiles > 1u) {
        uint64_t rb[2048], rx[2048], w[2048], tmp[2048];
        PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt * tile;
            size_t len = (j0 + tile <= n) ? tile : (n - j0);
            prix_stream_fill(&sk_m, smode, m_off + (uint64_t)j0, rb, len);
            for (size_t i = 0; i < len; ++i) rb[i] &= 1ULL;

            prix_stream_fill(&sk[0], smode, rx_offs[0] + (uint64_t)j0, rx, len);
            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, rx_offs[p] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) rx[i] += tmp[i];
            }
            for (size_t i = 0; i < len; ++i) w[i] = rb[i] * rx[i];

            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, rb0_offs[p - 1u] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) rb[i] -= tmp[i];
                prix_stream_fill(&sk[p], smode, w0_offs[p - 1u] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) w[i] -= tmp[i];
            }
            memcpy(rb0_out + j0, rb, len * sizeof(uint64_t));
            memcpy(w0_out + j0, w, len * sizeof(uint64_t));
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk_m, sizeof(sk_m));
    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return 0;
}

int prix_beaver_elemwise_dealer_prg(
    int op_mode, const uint64_t* keys,
    const uint64_t* a_offs, const uint64_t* b_offs,
    const uint64_t* out0_offs, const uint64_t* out1_offs,
    size_t ws, size_t n, int64_t* out0, int64_t* out1, int prg_id) {
    if (n == 0) return 0;
    if (op_mode < 0 || op_mode > 2 || !keys || !a_offs || !out0_offs || !out0 || ws < 2) {
        return -1;
    }
    if (op_mode >= 1 && !b_offs) return -1;
    if (op_mode == 2 && (!out1_offs || !out1)) return -1;

    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2 * p], keys[2 * p + 1]);
    }

    const size_t tile = 2048u;
    const size_t n_tiles = (n + tile - 1u) / tile;
    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles, n >= 4096u && n_tiles > 1u) {
        uint64_t a[2048], b[2048], o0[2048], o1[2048], tmp[2048];
        PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
        for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
            size_t j0 = (size_t)tt * tile;
            size_t len = (j0 + tile <= n) ? tile : (n - j0);

            prix_stream_fill(&sk[0], smode, a_offs[0] + (uint64_t)j0, a, len);
            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, a_offs[p] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) a[i] += tmp[i];
            }
            if (op_mode >= 1) {
                prix_stream_fill(&sk[0], smode, b_offs[0] + (uint64_t)j0, b, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, b_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) b[i] += tmp[i];
                }
            }
            if (op_mode == 0) {
                for (size_t i = 0; i < len; ++i) o0[i] = a[i] * a[i];
            } else if (op_mode == 1) {
                for (size_t i = 0; i < len; ++i) o0[i] = a[i] * b[i];
            } else {
                for (size_t i = 0; i < len; ++i) {
                    o0[i] = a[i] * a[i];
                    o1[i] = a[i] * b[i];
                }
            }
            for (size_t p = 1; p < ws; ++p) {
                prix_stream_fill(&sk[p], smode, out0_offs[p - 1u] + (uint64_t)j0, tmp, len);
                for (size_t i = 0; i < len; ++i) o0[i] -= tmp[i];
                if (op_mode == 2) {
                    prix_stream_fill(&sk[p], smode, out1_offs[p - 1u] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) o1[i] -= tmp[i];
                }
            }
            memcpy(out0 + j0, o0, len * sizeof(uint64_t));
            if (op_mode == 2) memcpy(out1 + j0, o1, len * sizeof(uint64_t));
        }
        }
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (sk != sk_stack) free(sk);
    return 0;
}

static inline void step_spline_unpack_rho_dealer_t(
    prix_stream_key_t* sk, size_t ws, int smode, const uint64_t* rho_offs,
    const prix_sum_layout_t* lay, size_t t, size_t rho_k_words, size_t packed_n,
    size_t j0, size_t len, uint64_t* rho_raw, uint32_t* rho_t) {
    if (lay->rho_lanes == 1u) {
        size_t pj0 = j0;
        for (uint32_t w = 0; w < lay->rho_words; ++w) {
            prix_stream_fill(&sk[0], smode,
                             rho_offs[0] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                             rho_raw + (size_t)w * len, len);
        }
        for (uint32_t k = 0; k < lay->M; ++k) {
            uint32_t rw = lay->rho_slot_w[k], ro = lay->rho_slot_off[k], lk = lay->l_ks[k];
            uint64_t mk = (1ULL << lk) - 1ULL;
            uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
            const uint64_t* src = rho_raw + (size_t)rw * len;
            for (size_t i = 0; i < len; ++i) rdst[i] = (uint32_t)((src[i] >> ro) & mk);
        }
        for (size_t p = 1; p < ws; ++p) {
            for (uint32_t w = 0; w < lay->rho_words; ++w) {
                prix_stream_fill(&sk[p], smode,
                                 rho_offs[p] + (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0),
                                 rho_raw + (size_t)w * len, len);
            }
            for (uint32_t k = 0; k < lay->M; ++k) {
                uint32_t rw = lay->rho_slot_w[k], ro = lay->rho_slot_off[k], lk = lay->l_ks[k];
                uint32_t mk = (1u << lk) - 1u;
                uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                const uint64_t* src = rho_raw + (size_t)rw * len;
                for (size_t i = 0; i < len; ++i) rdst[i] = (rdst[i] + (uint32_t)(src[i] >> ro)) & mk;
            }
        }
    } else {
        size_t pj0 = j0 / (size_t)lay->rho_lanes;
        size_t plen = (len + (size_t)lay->rho_lanes - 1u) / (size_t)lay->rho_lanes;
        for (size_t p = 0; p < ws; ++p) {
            prix_stream_fill(&sk[p], smode, rho_offs[p] + (uint64_t)(t * rho_k_words + pj0), rho_raw, plen);
            for (size_t i = 0; i < len; ++i) {
                uint32_t elem = (uint32_t)(rho_raw[i / (size_t)lay->rho_lanes] >> ((i % (size_t)lay->rho_lanes) * lay->rho_lane_bits));
                for (uint32_t k = 0; k < lay->M; ++k) {
                    uint32_t ro = lay->rho_slot_off[k], lk = lay->l_ks[k], mk = (1u << lk) - 1u;
                    uint32_t val = (elem >> ro) & mk;
                    uint32_t* rdst = rho_t + (size_t)k * PRIX_SUM_TILE;
                    rdst[i] = (p == 0u) ? val : ((rdst[i] + val) & mk);
                }
            }
        }
    }
}

static inline void step_spline_rho_sim_t(
    const prix_stream_key_t* sk0, const prix_stream_key_t* sk1, const prix_stream_key_t* sk_loc,
    int smode, uint64_t c0_rho, uint64_t c1_rho, uint64_t cloc_rho,
    int is_rank0, int write_rho_out, const prix_sum_layout_t* lay,
    size_t t, size_t rho_k_words, size_t packed_n, size_t j0, size_t len,
    uint64_t* r0_w, uint64_t* r1_w, uint64_t* rloc_w, uint64_t* rho_out_w,
    uint32_t* rho_t, uint64_t* rho_u) {
    if (lay->rho_lanes == 1u) {
        size_t pj0 = j0;
        for (uint32_t w = 0; w < lay->rho_words; ++w) {
            uint64_t rw_off = (uint64_t)(t * rho_k_words + (size_t)w * packed_n + pj0);
            prix_stream_fill(sk0, smode, c0_rho + rw_off, r0_w, len);
            prix_stream_fill(sk1, smode, c1_rho + rw_off, r1_w, len);
            if (is_rank0) prix_stream_fill(sk_loc, smode, cloc_rho + rw_off, rloc_w, len);
            if (write_rho_out) {
                for (size_t i = 0; i < len; ++i) rho_out_w[i] = 0ULL;
            }
            for (uint32_t k = 0; k < lay->M; ++k) {
                if (lay->rho_slot_w[k] != w) continue;
                uint32_t ro = lay->rho_slot_off[k], lk = lay->l_ks[k];
                uint64_t mk = (1ULL << lk) - 1ULL;
                if (is_rank0) {
                    uint32_t* ldst = rho_t + (size_t)k * PRIX_SUM_TILE;
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t vloc = (rloc_w[i] >> ro) & mk;
                        ldst[i] = (uint32_t)vloc;
                        if (write_rho_out) {
                            rho_out_w[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro) + vloc) & mk) << ro;
                        }
                    }
                } else if (write_rho_out) {
                    for (size_t i = 0; i < len; ++i) {
                        rho_out_w[i] |= (((r0_w[i] >> ro) - (r1_w[i] >> ro)) & mk) << ro;
                    }
                }
            }
            if (write_rho_out) {
                memcpy(rho_u + t * rho_k_words + (size_t)w * packed_n + pj0, rho_out_w, len * sizeof(uint64_t));
            }
        }
    } else {
        size_t pj0 = j0 / (size_t)lay->rho_lanes;
        size_t plen = (len + (size_t)lay->rho_lanes - 1u) / (size_t)lay->rho_lanes;
        uint64_t rw_off = (uint64_t)(t * rho_k_words + pj0);
        prix_stream_fill(sk0, smode, c0_rho + rw_off, r0_w, plen);
        prix_stream_fill(sk1, smode, c1_rho + rw_off, r1_w, plen);
        if (is_rank0) prix_stream_fill(sk_loc, smode, cloc_rho + rw_off, rloc_w, plen);
        if (write_rho_out) {
            for (size_t wi = 0; wi < plen; ++wi) rho_out_w[wi] = 0ULL;
        }
        for (size_t i = 0; i < len; ++i) {
            size_t wi = i / (size_t)lay->rho_lanes;
            uint32_t lsh = (uint32_t)((i % (size_t)lay->rho_lanes) * lay->rho_lane_bits);
            uint32_t e0 = (uint32_t)(r0_w[wi] >> lsh), e1 = (uint32_t)(r1_w[wi] >> lsh);
            uint32_t el = is_rank0 ? (uint32_t)(rloc_w[wi] >> lsh) : 0u;
            uint64_t pe = 0ULL;
            for (uint32_t k = 0; k < lay->M; ++k) {
                uint32_t ro = lay->rho_slot_off[k], lk = lay->l_ks[k], mk = (1u << lk) - 1u;
                uint32_t val = ((e0 >> ro) - (e1 >> ro)) & mk;
                if (is_rank0) {
                    uint32_t vloc = (el >> ro) & mk;
                    rho_t[(size_t)k * PRIX_SUM_TILE + i] = vloc;
                    val = (val + vloc) & mk;
                }
                pe |= ((uint64_t)val << ro);
            }
            if (write_rho_out) rho_out_w[wi] |= (pe << lsh);
        }
        if (write_rho_out) {
            memcpy(rho_u + t * rho_k_words + pj0, rho_out_w, plen * sizeof(uint64_t));
        }
    }
}

int prix_step_spline_f2_dealer_prg(
    const uint64_t* keys, const uint64_t* r_offs, const uint64_t* rho_offs,
    const uint64_t* m_key, uint64_t m_off,
    const uint64_t* cdf_offs, const uint64_t* f2_offs,
    const uint64_t* m_out_offs, const uint64_t* rm_out_offs,
    size_t ws, size_t n, size_t k_thresh,
    uint32_t f2_b, uint32_t f2_w1, uint32_t per_w, size_t n_f2w,
    const int64_t* meta, size_t meta_len,
    int64_t* cdf_out, int64_t* f2_out, int64_t* m_out, int64_t* rm_out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !r_offs || !rho_offs || !m_key || !cdf_offs || !f2_offs ||
        !m_out_offs || !rm_out_offs || !cdf_out || !f2_out || !m_out || !rm_out ||
        ws < 2u || k_thresh == 0u || f2_b == 0u || f2_w1 == 0u || per_w == 0u || n_f2w == 0u) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;
    if (lay.lut_words + lay.M != f2_b || (uint64_t)f2_b > (uint64_t)f2_w1 * 64ULL) return -1;
    if (f2_w1 == 1u && per_w > 1u) {
        if ((uint64_t)f2_b * (uint64_t)per_w > 64ULL || n_f2w != (k_thresh + per_w - 1u) / per_w) return -1;
    } else if (n_f2w != k_thresh * (size_t)f2_w1) {
        return -1;
    }
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int packed_words = (f2_w1 == 1u && per_w > 1u);

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2u * p], keys[2u * p + 1u]);
    }
    prix_stream_key_t sk_m;
    prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t tile_step = (lay.rho_lanes <= 1u)
        ? (size_t)PRIX_SUM_TILE
        : ((size_t)(PRIX_SUM_TILE / lay.rho_lanes) * (size_t)lay.rho_lanes);
    const size_t n_tiles = (n + tile_step - 1u) / tile_step;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles,
        (uint64_t)n * (uint64_t)(lay.cdf_words + n_f2w + 2u * k_thresh) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * tile_step * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        uint64_t* f2_tile = (uint64_t*)malloc(n_f2w * tile_step * sizeof(uint64_t));
        uint64_t* f2_1thr = (uint64_t*)malloc((size_t)f2_w1 * tile_step * sizeof(uint64_t));
        if (!p0_tiles || !p0_all || !rho_t || !f2_tile || !f2_1thr) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE], m_buf[PRIX_SUM_TILE], mo_buf[PRIX_SUM_TILE], rmo_buf[PRIX_SUM_TILE], tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE], acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t j0 = (size_t)tt * tile_step;
                size_t len = (j0 + tile_step <= n) ? tile_step : (n - j0);

                prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                for (size_t p = 1; p < ws; ++p) {
                    prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                    for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                }

                for (size_t i = 0; i < len; ++i) {
                    step_sum_build_plane0_elem(r_buf[i], &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * tile_step + i] = p0_tiles[b];
                }
                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = cdf_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * tile_step,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = cdf_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(cdf_out + (size_t)(p_off + pl) * n + j0, acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                for (size_t k = 0; k < n_f2w * len; ++k) f2_tile[k] = 0ULL;
                for (size_t t = 0; t < k_thresh; ++t) {
                    step_spline_unpack_rho_dealer_t(sk, ws, smode, rho_offs, &lay, t, rho_k_words, packed_n, j0, len, rho_raw, rho_t);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(t * n + j0), m_buf, len);
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t mv = m_buf[i] & 1ULL;
                        m_buf[i] = mv;
                        mo_buf[i] = mv;
                        rmo_buf[i] = (0ULL - r_buf[i]) * mv;
                    }
                    for (size_t p = 1; p < ws; ++p) {
                        uint64_t off_t = (uint64_t)(t * n + j0);
                        prix_stream_fill(&sk[p], smode, m_out_offs[p - 1u] + off_t, tmp, len);
                        for (size_t i = 0; i < len; ++i) mo_buf[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, rm_out_offs[p - 1u] + off_t, tmp, len);
                        for (size_t i = 0; i < len; ++i) rmo_buf[i] -= tmp[i];
                    }
                    memcpy(m_out + t * n + j0, mo_buf, len * sizeof(uint64_t));
                    memcpy(rm_out + t * n + j0, rmo_buf, len * sizeof(uint64_t));

                    for (size_t k = 0; k < (size_t)f2_w1 * len; ++k) f2_1thr[k] = 0ULL;
                    for (size_t i = 0; i < len; ++i) {
                        uint64_t qm = ((r_buf[i] >> (lay.nbits - 1u)) & 1ULL) ^ m_buf[i];
                        uint32_t bit_off = 0u;
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t lk = lay.l_ks[k], mk = 1u << lk, mask_k = mk - 1u;
                            uint32_t rk_val = rho_t[(size_t)k * PRIX_SUM_TILE + i];
                            uint32_t theta = lay.theta_ks[k];
                            uint64_t flip = (k == 0u) ? qm : 0ULL;
                            for (uint32_t z = 0; z < mk; ++z) {
                                uint32_t diff = (z - rk_val) & mask_k;
                                uint64_t bit = ((diff >= theta) ? 1ULL : 0ULL) ^ flip;
                                uint32_t gb = bit_off + z;
                                f2_1thr[(size_t)(gb >> 6) * len + i] |= (bit << (gb & 63u));
                            }
                            bit_off += mk;
                        }
                    }
                    if (packed_words) {
                        size_t w_idx = t / (size_t)per_w;
                        uint32_t slot_sh = (uint32_t)(t % (size_t)per_w) * f2_b;
                        uint64_t* dst = f2_tile + w_idx * len;
                        for (size_t i = 0; i < len; ++i) dst[i] |= f2_1thr[i] << slot_sh;
                    } else {
                        memcpy(f2_tile + t * (size_t)f2_w1 * len, f2_1thr, (size_t)f2_w1 * len * sizeof(uint64_t));
                    }
                }

                for (size_t w = 0; w < n_f2w; ++w) {
                    uint64_t* row = f2_tile + w * len;
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, f2_offs[p - 1u] + (uint64_t)(w * n + j0), tmp, len);
                        for (size_t i = 0; i < len; ++i) row[i] ^= tmp[i];
                    }
                    memcpy(f2_out + w * n + j0, row, len * sizeof(uint64_t));
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (f2_tile) free(f2_tile);
        if (f2_1thr) free(f2_1thr);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

int prix_step_spline_f2_sim_prg(
    const uint64_t* s_loc, uint64_t c_loc,
    const uint64_t* s0, uint64_t c0,
    const uint64_t* s1, uint64_t c1,
    int is_rank0, size_t n, size_t k_thresh,
    uint32_t f2_b, uint32_t f2_w1, uint32_t per_w, size_t n_f2w,
    const int64_t* meta, size_t meta_len,
    int64_t* r_out, int64_t* cdf_out, int64_t* rho_out,
    int64_t* f2_out, int64_t* m_out, int64_t* rm_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !r_out || !cdf_out || !rho_out || !f2_out || !m_out || !rm_out ||
        k_thresh == 0u || f2_b == 0u || f2_w1 == 0u || per_w == 0u || n_f2w == 0u) {
        return -1;
    }
    if (is_rank0 && !s_loc) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u) return -1;
    if (lay.lut_words + lay.M != f2_b || (uint64_t)f2_b > (uint64_t)f2_w1 * 64ULL) return -1;
    if (f2_w1 == 1u && per_w > 1u) {
        if ((uint64_t)f2_b * (uint64_t)per_w > 64ULL || n_f2w != (k_thresh + per_w - 1u) / per_w) return -1;
    } else if (n_f2w != k_thresh * (size_t)f2_w1) {
        return -1;
    }

    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const uint64_t n_rho = (uint64_t)k_thresh * (uint64_t)rho_k_words;
    const uint64_t cdf_off_b = (uint64_t)n + n_rho;
    const uint64_t f2_off_b = cdf_off_b + (uint64_t)lay.cdf_words * (uint64_t)n;
    const uint64_t m_off_b = f2_off_b + (uint64_t)n_f2w * (uint64_t)n;
    const uint64_t rm_off_b = m_off_b + (uint64_t)k_thresh * (uint64_t)n;
    const uint64_t m_loc_b = (uint64_t)n + n_rho;

    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const int packed_words = (f2_w1 == 1u && per_w > 1u);

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    const prix_stream_key_t* sk0_p = &sk0;
    const prix_stream_key_t* sk1_p = &sk1;
    const prix_stream_key_t* sk_loc_p = &sk_loc;

    const size_t tile_step = (lay.rho_lanes <= 1u)
        ? (size_t)PRIX_SUM_TILE
        : ((size_t)(PRIX_SUM_TILE / lay.rho_lanes) * (size_t)lay.rho_lanes);
    const size_t n_tiles = (n + tile_step - 1u) / tile_step;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles,
        (uint64_t)n * (uint64_t)(lay.cdf_words + n_f2w + 2u * k_thresh) >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * tile_step * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        uint64_t* f2_tile = is_rank0 ? (uint64_t*)malloc(n_f2w * tile_step * sizeof(uint64_t)) : NULL;
        uint64_t* f2_1thr = is_rank0 ? (uint64_t*)malloc((size_t)f2_w1 * tile_step * sizeof(uint64_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t || !f2_tile || !f2_1thr))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE], mloc[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE], rho_out_w[PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t j0 = (size_t)tt * tile_step;
                size_t len = (j0 + tile_step <= n) ? tile_step : (n - j0);

                prix_stream_fill(sk0_p, smode, c0 + (uint64_t)j0, u0, len);
                prix_stream_fill(sk1_p, smode, c1 + (uint64_t)j0, u1, len);
                if (is_rank0) {
                    prix_stream_fill(sk_loc_p, smode, c_loc + (uint64_t)j0, rloc, len);
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rloc[i]);
                    for (size_t i = 0; i < len; ++i) {
                        step_sum_build_plane0_elem(rloc[i], &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * tile_step + i] = p0_tiles[b];
                    }
                    for (size_t k = 0; k < n_f2w * len; ++k) f2_tile[k] = 0ULL;
                } else {
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                }

                for (size_t t = 0; t < k_thresh; ++t) {
                    step_spline_rho_sim_t(sk0_p, sk1_p, sk_loc_p, smode,
                                          c0 + (uint64_t)n, c1 + (uint64_t)n, c_loc + (uint64_t)n,
                                          is_rank0, 1, &lay, t, rho_k_words, packed_n, j0, len,
                                          r0_w, r1_w, rloc_w, rho_out_w, rho_t, rho_u);
                    uint64_t m_off_t = (uint64_t)(t * n + j0);
                    prix_stream_fill(sk0_p, smode, c0 + m_off_b + m_off_t, u0, len);
                    prix_stream_fill(sk1_p, smode, c1 + m_off_b + m_off_t, u1, len);
                    if (is_rank0) {
                        prix_stream_fill(sk_loc_p, smode, c_loc + m_loc_b + m_off_t, mloc, len);
                        for (size_t i = 0; i < len; ++i) {
                            mloc[i] &= 1ULL;
                            m_out[t * n + j0 + i] = (int64_t)((u0[i] - u1[i]) + mloc[i]);
                        }
                    } else {
                        for (size_t i = 0; i < len; ++i) m_out[t * n + j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                    prix_stream_fill(sk0_p, smode, c0 + rm_off_b + m_off_t, u0, len);
                    prix_stream_fill(sk1_p, smode, c1 + rm_off_b + m_off_t, u1, len);
                    if (is_rank0) {
                        for (size_t i = 0; i < len; ++i) {
                            rm_out[t * n + j0 + i] = (int64_t)((u0[i] - u1[i]) - rloc[i] * mloc[i]);
                        }
                        for (size_t k = 0; k < (size_t)f2_w1 * len; ++k) f2_1thr[k] = 0ULL;
                        for (size_t i = 0; i < len; ++i) {
                            uint64_t qm = ((rloc[i] >> (lay.nbits - 1u)) & 1ULL) ^ mloc[i];
                            uint32_t bit_off = 0u;
                            for (uint32_t k = 0; k < lay.M; ++k) {
                                uint32_t lk = lay.l_ks[k], mk = 1u << lk, mask_k = mk - 1u;
                                uint32_t rk_val = rho_t[(size_t)k * PRIX_SUM_TILE + i];
                                uint32_t theta = lay.theta_ks[k];
                                uint64_t flip = (k == 0u) ? qm : 0ULL;
                                for (uint32_t z = 0; z < mk; ++z) {
                                    uint32_t diff = (z - rk_val) & mask_k;
                                    uint64_t bit = ((diff >= theta) ? 1ULL : 0ULL) ^ flip;
                                    uint32_t gb = bit_off + z;
                                    f2_1thr[(size_t)(gb >> 6) * len + i] |= (bit << (gb & 63u));
                                }
                                bit_off += mk;
                            }
                        }
                        if (packed_words) {
                            size_t w_idx = t / (size_t)per_w;
                            uint32_t slot_sh = (uint32_t)(t % (size_t)per_w) * f2_b;
                            uint64_t* dst = f2_tile + w_idx * len;
                            for (size_t i = 0; i < len; ++i) dst[i] |= f2_1thr[i] << slot_sh;
                        } else {
                            memcpy(f2_tile + t * (size_t)f2_w1 * len, f2_1thr, (size_t)f2_w1 * len * sizeof(uint64_t));
                        }
                    } else {
                        for (size_t i = 0; i < len; ++i) rm_out[t * n + j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = cdf_off_b + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(sk0_p, smode, c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(sk1_p, smode, c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * tile_step, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(cdf_out + (size_t)(p_off + pl) * n + j0, a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                for (size_t w = 0; w < n_f2w; ++w) {
                    uint64_t foff = f2_off_b + (uint64_t)(w * n + j0);
                    prix_stream_fill(sk0_p, smode, c0 + foff, u0, len);
                    prix_stream_fill(sk1_p, smode, c1 + foff, u1, len);
                    int64_t* dst = f2_out + w * n + j0;
                    if (is_rank0) {
                        const uint64_t* f_row = f2_tile + w * len;
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] ^ u1[i]) ^ f_row[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] ^ u1[i]);
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
        if (f2_tile) free(f2_tile);
        if (f2_1thr) free(f2_1thr);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

static inline void step_spline_2r_emit_arith_row(
    prix_stream_key_t* sk, size_t ws, int smode, const uint64_t* blk_offs,
    size_t width_row, size_t n, size_t j0, size_t len, uint64_t* a_row,
    uint64_t* tmp, int64_t* blk_out) {
    for (size_t p = 1; p < ws; ++p) {
        uint64_t offp = blk_offs[p - 1u] + (uint64_t)width_row * (uint64_t)n + (uint64_t)j0;
        prix_stream_fill(&sk[p], smode, offp, tmp, len);
        for (size_t i = 0; i < len; ++i) a_row[i] -= tmp[i];
    }
    memcpy(blk_out + width_row * n + j0, a_row, len * sizeof(uint64_t));
}

int prix_step_spline_2r_dealer_prg(
    const uint64_t* keys, const uint64_t* rho_offs,
    const uint64_t* r_offs, const uint64_t* m_key, uint64_t m_off,
    const uint64_t* blk_offs,
    const uint64_t* r_out_offs, const uint64_t* rmask_offs, const uint64_t* bwrap_offs,
    size_t ws, size_t n, uint32_t shift_idx, size_t k_thresh, uint32_t s_in,
    const int64_t* meta, size_t meta_len,
    int64_t* blk_out, int64_t* r_out, int64_t* rmask_out, int64_t* bwrap_out, int prg_id) {
    if (n == 0) return 0;
    if (!keys || !rho_offs || !blk_offs || !blk_out || ws < 2u || k_thresh == 0u || s_in >= 62u) {
        return -1;
    }
    if (s_in == 0u && !r_offs) return -1;
    if (s_in > 0u && (!m_key || !r_out_offs || !rmask_offs || !bwrap_offs ||
                      !r_out || !rmask_out || !bwrap_out)) {
        return -1;
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u || lay.nbits == 0u || lay.nbits > 62u) return -1;
    if (shift_idx + lay.nbits > 64u) return -1;

    const uint32_t k_scales = (s_in > 0u) ? 3u : 2u;
    const uint32_t width_c = lay.cdf_words + k_scales + (uint32_t)k_thresh * k_scales * lay.lut_words;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const uint64_t c_mask = (1ULL << lay.nbits) - 1ULL;
    const uint32_t nb_sh = lay.nbits - 1u;
    const uint64_t rhi_mask = (s_in > 0u) ? ((1ULL << (62u - s_in)) - 1ULL) : ~0ULL;
    const uint64_t rlo_in_mask = (s_in > 0u) ? ((1ULL << s_in) - 1ULL) : 0ULL;

    prix_stream_key_t sk_stack[8];
    prix_stream_key_t* sk = (ws <= 8u) ? sk_stack : (prix_stream_key_t*)malloc(ws * sizeof(prix_stream_key_t));
    if (!sk) return -3;
    for (size_t p = 0; p < ws; ++p) {
        prix_stream_init_key(&sk[p], prg_id, keys[2u * p], keys[2u * p + 1u]);
    }
    prix_stream_key_t sk_m;
    if (s_in > 0u) prix_stream_init_key(&sk_m, prg_id, m_key[0], m_key[1]);

    const size_t tile_step = (lay.rho_lanes <= 1u)
        ? (size_t)PRIX_SUM_TILE
        : ((size_t)(PRIX_SUM_TILE / lay.rho_lanes) * (size_t)lay.rho_lanes);
    const size_t n_tiles = (n + tile_step - 1u) / tile_step;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles,
        (uint64_t)n * (uint64_t)width_c >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = (uint64_t*)malloc((size_t)lay.n_blocks * tile_step * sizeof(uint64_t));
        uint32_t* rho_t = (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t));
        if (!p0_tiles || !p0_all || !rho_t) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t r_buf[PRIX_SUM_TILE], b_buf[PRIX_SUM_TILE], rlo_in[PRIX_SUM_TILE], rm_buf[PRIX_SUM_TILE];
            uint64_t q_buf[PRIX_SUM_TILE], neg_r_buf[PRIX_SUM_TILE], bw_v_buf[PRIX_SUM_TILE];
            uint64_t row_buf[PRIX_SUM_TILE], tmp[PRIX_SUM_TILE];
            uint64_t u_planes[8 * PRIX_SUM_TILE], acc_planes[8 * PRIX_SUM_TILE];
            uint64_t rho_raw[32 * PRIX_SUM_TILE];

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t j0 = (size_t)tt * tile_step;
                size_t len = (j0 + tile_step <= n) ? tile_step : (n - j0);

                if (s_in == 0u) {
                    prix_stream_fill(&sk[0], smode, r_offs[0] + (uint64_t)j0, r_buf, len);
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_offs[p] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) r_buf[i] += tmp[i];
                    }
                } else {
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)j0, r_buf, len);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(n + j0), b_buf, len);
                    prix_stream_fill(&sk_m, smode, m_off + (uint64_t)(2u * n + j0), rlo_in, len);
                    for (size_t i = 0; i < len; ++i) {
                        r_buf[i] &= rhi_mask;
                        b_buf[i] &= 1ULL;
                        rlo_in[i] &= rlo_in_mask;
                        rm_buf[i] = (b_buf[i] << 62u) + (r_buf[i] << s_in) + rlo_in[i];
                        bw_v_buf[i] = b_buf[i] << (62u - s_in);
                    }
                    uint64_t ro_tmp[PRIX_SUM_TILE], bw_tmp[PRIX_SUM_TILE];
                    memcpy(ro_tmp, r_buf, len * sizeof(uint64_t));
                    memcpy(bw_tmp, b_buf, len * sizeof(uint64_t));
                    for (size_t p = 1; p < ws; ++p) {
                        prix_stream_fill(&sk[p], smode, r_out_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) ro_tmp[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, rmask_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) rm_buf[i] -= tmp[i];
                        prix_stream_fill(&sk[p], smode, bwrap_offs[p - 1u] + (uint64_t)j0, tmp, len);
                        for (size_t i = 0; i < len; ++i) bw_tmp[i] -= tmp[i];
                    }
                    memcpy(r_out + j0, ro_tmp, len * sizeof(uint64_t));
                    memcpy(rmask_out + j0, rm_buf, len * sizeof(uint64_t));
                    memcpy(bwrap_out + j0, bw_tmp, len * sizeof(uint64_t));
                }

                for (size_t i = 0; i < len; ++i) {
                    uint64_t r_idx = (r_buf[i] >> shift_idx) & c_mask;
                    step_sum_build_plane0_elem(r_idx, &lay, p0_tiles);
                    for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * tile_step + i] = p0_tiles[b];
                    q_buf[i] = (r_idx >> nb_sh) & 1ULL;
                    neg_r_buf[i] = 0ULL - r_buf[i];
                }
                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t off1 = blk_offs[0] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(&sk[1], smode, off1, u_planes + (size_t)pl * len, len);
                    }
                    step_sum_plane0_minus_u_mod2l(acc_planes, p0_all + (size_t)b * tile_step,
                                                  u_planes, len, len, len, lb);
                    for (size_t p = 2; p < ws; ++p) {
                        for (uint32_t pl = 0; pl < lb; ++pl) {
                            uint64_t offp = blk_offs[p - 1u] + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                            prix_stream_fill(&sk[p], smode, offp, u_planes + (size_t)pl * len, len);
                        }
                        step_sum_sub_planes_mod2l(acc_planes, acc_planes, u_planes, len, len, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, acc_planes + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                size_t ar_row = lay.cdf_words;
                memcpy(row_buf, q_buf, len * sizeof(uint64_t));
                step_spline_2r_emit_arith_row(sk, ws, smode, blk_offs, ar_row++, n, j0, len, row_buf, tmp, blk_out);
                for (size_t i = 0; i < len; ++i) row_buf[i] = neg_r_buf[i] * q_buf[i];
                step_spline_2r_emit_arith_row(sk, ws, smode, blk_offs, ar_row++, n, j0, len, row_buf, tmp, blk_out);
                if (k_scales == 3u) {
                    for (size_t i = 0; i < len; ++i) row_buf[i] = bw_v_buf[i] * q_buf[i];
                    step_spline_2r_emit_arith_row(sk, ws, smode, blk_offs, ar_row++, n, j0, len, row_buf, tmp, blk_out);
                }

                for (size_t t = 0; t < k_thresh; ++t) {
                    step_spline_unpack_rho_dealer_t(sk, ws, smode, rho_offs, &lay, t, rho_k_words, packed_n, j0, len, rho_raw, rho_t);
                    for (uint32_t sc_i = 0; sc_i < k_scales; ++sc_i) {
                        const uint64_t* sc_ptr = (sc_i == 0u) ? NULL : ((sc_i == 1u) ? neg_r_buf : bw_v_buf);
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t lk = lay.l_ks[k], mk = 1u << lk, mask_k = mk - 1u, theta = lay.theta_ks[k];
                            const uint32_t* rk_arr = rho_t + (size_t)k * PRIX_SUM_TILE;
                            for (uint32_t z = 1u; z < mk; ++z) {
                                for (size_t i = 0; i < len; ++i) {
                                    uint32_t diff = (z - rk_arr[i]) & mask_k;
                                    if (diff >= theta) {
                                        uint64_t sq = 1ULL - 2ULL * q_buf[i];
                                        row_buf[i] = sc_ptr ? (sc_ptr[i] * sq) : sq;
                                    } else {
                                        row_buf[i] = 0ULL;
                                    }
                                }
                                step_spline_2r_emit_arith_row(sk, ws, smode, blk_offs, ar_row++, n, j0, len, row_buf, tmp, blk_out);
                            }
                        }
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(sk, ws * sizeof(prix_stream_key_t));
    if (s_in > 0u) prix_secure_zero(&sk_m, sizeof(sk_m));
    if (sk != sk_stack) free(sk);
    return failed ? -3 : 0;
}

static inline void step_spline_2r_sim_arith_row(
    const prix_stream_key_t* sk0, const prix_stream_key_t* sk1, int smode,
    uint64_t c0_blk, uint64_t c1_blk, size_t row_idx, size_t n, size_t j0,
    size_t len, int is_rank0, const uint64_t* a_row, uint64_t* u0, uint64_t* u1,
    int64_t* blk_out) {
    uint64_t boff = (uint64_t)row_idx * (uint64_t)n + (uint64_t)j0;
    prix_stream_fill(sk0, smode, c0_blk + boff, u0, len);
    prix_stream_fill(sk1, smode, c1_blk + boff, u1, len);
    int64_t* dst = blk_out + row_idx * n + j0;
    if (is_rank0) {
        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)((u0[i] - u1[i]) + a_row[i]);
    } else {
        for (size_t i = 0; i < len; ++i) dst[i] = (int64_t)(u0[i] - u1[i]);
    }
}

int prix_step_spline_2r_sim_prg(
    const uint64_t* s_loc, uint64_t c_loc,
    const uint64_t* s0, uint64_t c0,
    const uint64_t* s1, uint64_t c1,
    int is_rank0, size_t n, uint32_t shift_idx, size_t k_thresh, uint32_t s_in,
    const int64_t* meta, size_t meta_len,
    int64_t* r_out, int64_t* rho_out, int64_t* blk_out,
    int64_t* rmask_out, int64_t* bwrap_out, int prg_id) {
    if (n == 0) return 0;
    if (!s0 || !s1 || !r_out || !rho_out || !blk_out || k_thresh == 0u || s_in >= 62u) {
        return -1;
    }
    if (is_rank0 && !s_loc) return -1;
    if (s_in > 0u && (!rmask_out || !bwrap_out)) return -1;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout(meta, meta_len, &lay) != 0) return -1;
    if (lay.l_max > 8u || lay.kind != 0u || lay.nbits == 0u || lay.nbits > 62u) return -1;
    if (shift_idx + lay.nbits > 64u) return -1;

    const uint32_t k_scales = (s_in > 0u) ? 3u : 2u;
    const uint32_t width_c = lay.cdf_words + k_scales + (uint32_t)k_thresh * k_scales * lay.lut_words;
    const size_t packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    const size_t rho_k_words = (size_t)lay.rho_words * packed_n;
    const uint64_t n_rho = (uint64_t)k_thresh * (uint64_t)rho_k_words;
    const uint64_t rho_off_b = (uint64_t)n;
    const uint64_t blk_off_b = rho_off_b + n_rho;
    const uint64_t extra_off_b = blk_off_b + (uint64_t)width_c * (uint64_t)n;
    const uint64_t extra_loc_b = (uint64_t)n + n_rho;

    const int smode = prix_stream_resolve_mode(prg_id);
    if (smode == -99) return -1;
    const uint64_t c_mask = (1ULL << lay.nbits) - 1ULL;
    const uint32_t nb_sh = lay.nbits - 1u;
    const uint64_t rhi_mask = (s_in > 0u) ? ((1ULL << (62u - s_in)) - 1ULL) : ~0ULL;
    const uint64_t rlo_in_mask = (s_in > 0u) ? ((1ULL << s_in) - 1ULL) : 0ULL;

    prix_stream_key_t sk0, sk1, sk_loc;
    prix_stream_init_key(&sk0, prg_id, s0[0], s0[1]);
    prix_stream_init_key(&sk1, prg_id, s1[0], s1[1]);
    if (is_rank0) prix_stream_init_key(&sk_loc, prg_id, s_loc[0], s_loc[1]);
    const prix_stream_key_t* sk0_p = &sk0;
    const prix_stream_key_t* sk1_p = &sk1;
    const prix_stream_key_t* sk_loc_p = &sk_loc;

    const size_t tile_step = (lay.rho_lanes <= 1u)
        ? (size_t)PRIX_SUM_TILE
        : ((size_t)(PRIX_SUM_TILE / lay.rho_lanes) * (size_t)lay.rho_lanes);
    const size_t n_tiles = (n + tile_step - 1u) / tile_step;
    int failed = 0;
    int* failed_p = &failed;

    PRIX_PARALLEL_THREAD_BEGIN((ptrdiff_t)n_tiles,
        (uint64_t)n * (uint64_t)width_c >= 4096ULL && n_tiles > 1u) {
        uint64_t p0_stack[64];
        uint64_t* p0_tiles = (lay.n_blocks <= 64u) ? p0_stack : (uint64_t*)malloc((size_t)lay.n_blocks * sizeof(uint64_t));
        uint64_t* p0_all = is_rank0 ? (uint64_t*)malloc((size_t)lay.n_blocks * tile_step * sizeof(uint64_t)) : NULL;
        uint32_t* rho_t = is_rank0 ? (uint32_t*)malloc((size_t)lay.M * PRIX_SUM_TILE * sizeof(uint32_t)) : NULL;
        if (!p0_tiles || (is_rank0 && (!p0_all || !rho_t))) {
            __atomic_store_n(failed_p, 1, __ATOMIC_RELAXED);
        } else {
            uint64_t u0[PRIX_SUM_TILE], u1[PRIX_SUM_TILE], rloc[PRIX_SUM_TILE], bloc[PRIX_SUM_TILE], rlo_loc[PRIX_SUM_TILE];
            uint64_t q_buf[PRIX_SUM_TILE], neg_r_buf[PRIX_SUM_TILE], bw_v_buf[PRIX_SUM_TILE], row_buf[PRIX_SUM_TILE];
            uint64_t a0_p[8 * PRIX_SUM_TILE], a1_p[8 * PRIX_SUM_TILE];
            uint64_t r0_w[PRIX_SUM_TILE], r1_w[PRIX_SUM_TILE], rloc_w[PRIX_SUM_TILE], rho_out_w[PRIX_SUM_TILE];
            uint64_t* rho_u = (uint64_t*)rho_out;

            PRIX_PARALLEL_NEXT_CHUNK(_t_beg, _t_end) {
            for (ptrdiff_t tt = _t_beg; tt < _t_end; ++tt) {
                size_t j0 = (size_t)tt * tile_step;
                size_t len = (j0 + tile_step <= n) ? tile_step : (n - j0);

                prix_stream_fill(sk0_p, smode, c0 + (uint64_t)j0, u0, len);
                prix_stream_fill(sk1_p, smode, c1 + (uint64_t)j0, u1, len);
                if (is_rank0) {
                    prix_stream_fill(sk_loc_p, smode, c_loc + (uint64_t)j0, rloc, len);
                    if (s_in > 0u) {
                        for (size_t i = 0; i < len; ++i) rloc[i] &= rhi_mask;
                    }
                    for (size_t i = 0; i < len; ++i) {
                        r_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rloc[i]);
                        uint64_t ridx = (rloc[i] >> shift_idx) & c_mask;
                        step_sum_build_plane0_elem(ridx, &lay, p0_tiles);
                        for (uint32_t b = 0; b < lay.n_blocks; ++b) p0_all[(size_t)b * tile_step + i] = p0_tiles[b];
                        q_buf[i] = (ridx >> nb_sh) & 1ULL;
                        neg_r_buf[i] = 0ULL - rloc[i];
                    }
                } else {
                    for (size_t i = 0; i < len; ++i) r_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                }

                if (s_in > 0u) {
                    prix_stream_fill(sk0_p, smode, c0 + extra_off_b + (uint64_t)j0, u0, len);
                    prix_stream_fill(sk1_p, smode, c1 + extra_off_b + (uint64_t)j0, u1, len);
                    if (is_rank0) {
                        prix_stream_fill(sk_loc_p, smode, c_loc + extra_loc_b + (uint64_t)j0, bloc, len);
                        prix_stream_fill(sk_loc_p, smode, c_loc + extra_loc_b + (uint64_t)(n + j0), rlo_loc, len);
                        for (size_t i = 0; i < len; ++i) {
                            bloc[i] &= 1ULL;
                            rlo_loc[i] &= rlo_in_mask;
                            bw_v_buf[i] = bloc[i] << (62u - s_in);
                            uint64_t rm = (bloc[i] << 62u) + (rloc[i] << s_in) + rlo_loc[i];
                            rmask_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + rm);
                        }
                    } else {
                        for (size_t i = 0; i < len; ++i) rmask_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                    prix_stream_fill(sk0_p, smode, c0 + extra_off_b + (uint64_t)(n + j0), u0, len);
                    prix_stream_fill(sk1_p, smode, c1 + extra_off_b + (uint64_t)(n + j0), u1, len);
                    if (is_rank0) {
                        for (size_t i = 0; i < len; ++i) bwrap_out[j0 + i] = (int64_t)((u0[i] - u1[i]) + bloc[i]);
                    } else {
                        for (size_t i = 0; i < len; ++i) bwrap_out[j0 + i] = (int64_t)(u0[i] - u1[i]);
                    }
                }

                for (uint32_t b = 0; b < lay.n_blocks; ++b) {
                    uint32_t lb = lay.block_ls[b], p_off = lay.block_plane_offsets[b];
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        uint64_t boff = blk_off_b + (uint64_t)(p_off + pl) * (uint64_t)n + (uint64_t)j0;
                        prix_stream_fill(sk0_p, smode, c0 + boff, a0_p + (size_t)pl * len, len);
                        prix_stream_fill(sk1_p, smode, c1 + boff, a1_p + (size_t)pl * len, len);
                    }
                    step_sum_sub_planes_mod2l(a0_p, a0_p, a1_p, len, len, len, len, lb);
                    if (is_rank0) {
                        step_sum_half_add_plane0_mod2l(a0_p, a0_p, p0_all + (size_t)b * tile_step, len, len, lb);
                    }
                    for (uint32_t pl = 0; pl < lb; ++pl) {
                        memcpy(blk_out + (size_t)(p_off + pl) * n + j0, a0_p + (size_t)pl * len, len * sizeof(uint64_t));
                    }
                }

                size_t ar_row = lay.cdf_words;
                const uint64_t c0b = c0 + blk_off_b;
                const uint64_t c1b = c1 + blk_off_b;
                step_spline_2r_sim_arith_row(sk0_p, sk1_p, smode, c0b, c1b, ar_row++, n, j0, len, is_rank0, q_buf, u0, u1, blk_out);
                if (is_rank0) {
                    for (size_t i = 0; i < len; ++i) row_buf[i] = neg_r_buf[i] * q_buf[i];
                }
                step_spline_2r_sim_arith_row(sk0_p, sk1_p, smode, c0b, c1b, ar_row++, n, j0, len, is_rank0, row_buf, u0, u1, blk_out);
                if (k_scales == 3u) {
                    if (is_rank0) {
                        for (size_t i = 0; i < len; ++i) row_buf[i] = bw_v_buf[i] * q_buf[i];
                    }
                    step_spline_2r_sim_arith_row(sk0_p, sk1_p, smode, c0b, c1b, ar_row++, n, j0, len, is_rank0, row_buf, u0, u1, blk_out);
                }

                for (size_t t = 0; t < k_thresh; ++t) {
                    step_spline_rho_sim_t(sk0_p, sk1_p, sk_loc_p, smode,
                                          c0 + rho_off_b, c1 + rho_off_b, c_loc + (uint64_t)n,
                                          is_rank0, 1, &lay, t, rho_k_words, packed_n, j0, len,
                                          r0_w, r1_w, rloc_w, rho_out_w, rho_t, rho_u);
                    for (uint32_t sc_i = 0; sc_i < k_scales; ++sc_i) {
                        const uint64_t* sc_ptr = (sc_i == 0u) ? NULL : ((sc_i == 1u) ? neg_r_buf : bw_v_buf);
                        for (uint32_t k = 0; k < lay.M; ++k) {
                            uint32_t lk = lay.l_ks[k], mk = 1u << lk, mask_k = mk - 1u, theta = lay.theta_ks[k];
                            const uint32_t* rk_arr = is_rank0 ? (rho_t + (size_t)k * PRIX_SUM_TILE) : NULL;
                            for (uint32_t z = 1u; z < mk; ++z) {
                                if (is_rank0) {
                                    for (size_t i = 0; i < len; ++i) {
                                        uint32_t diff = (z - rk_arr[i]) & mask_k;
                                        if (diff >= theta) {
                                            uint64_t sq = 1ULL - 2ULL * q_buf[i];
                                            row_buf[i] = sc_ptr ? (sc_ptr[i] * sq) : sq;
                                        } else {
                                            row_buf[i] = 0ULL;
                                        }
                                    }
                                }
                                step_spline_2r_sim_arith_row(sk0_p, sk1_p, smode, c0b, c1b, ar_row++, n, j0, len, is_rank0, row_buf, u0, u1, blk_out);
                            }
                        }
                    }
                }
            }
            }
        }
        if (p0_tiles != p0_stack) free(p0_tiles);
        if (p0_all) free(p0_all);
        if (rho_t) free(rho_t);
    } PRIX_PARALLEL_THREAD_END;

    prix_secure_zero(&sk0, sizeof(sk0));
    prix_secure_zero(&sk1, sizeof(sk1));
    if (is_rank0) prix_secure_zero(&sk_loc, sizeof(sk_loc));
    return failed ? -3 : 0;
}

#endif

// ------------------------------------------------------------------------------------------
// Portable multi-threaded int64 one-hot LUT dot product (Haar / Bior non-FSS LUTs on CPU)
// ------------------------------------------------------------------------------------------

int prix_cpu_matmul_isa(void);

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
__attribute__((target("avx2")))
static inline uint64_t lut_dot1_seg_avx2(const uint64_t* a, const uint64_t* b0, size_t len) {
    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    size_t p = 0;
    for (; p + 4 <= len; p += 4) {
        __m256i av = _mm256_loadu_si256((const __m256i*)(a + p));
        __m256i bv = _mm256_loadu_si256((const __m256i*)(b0 + p));
        __m256i ahi = _mm256_srli_epi64(av, 32);
        __m256i bhi = _mm256_srli_epi64(bv, 32);
        lo = _mm256_add_epi64(lo, _mm256_mul_epu32(av, bv));
        hi = _mm256_add_epi64(hi, _mm256_mul_epu32(av, bhi));
        hi = _mm256_add_epi64(hi, _mm256_mul_epu32(ahi, bv));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(lo, _mm256_slli_epi64(hi, 32)));
    uint64_t acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; p < len; ++p) acc += a[p] * b0[p];
    return acc;
}

__attribute__((target("avx2")))
static inline void lut_dot2_seg_avx2(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                     size_t len, uint64_t* acc0, uint64_t* acc1) {
    __m256i l0 = _mm256_setzero_si256(), h0 = _mm256_setzero_si256();
    __m256i l1 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
    size_t p = 0;
    for (; p + 4 <= len; p += 4) {
        __m256i av = _mm256_loadu_si256((const __m256i*)(a + p));
        __m256i ahi = _mm256_srli_epi64(av, 32);
        __m256i bv0 = _mm256_loadu_si256((const __m256i*)(b0 + p));
        __m256i bv1 = _mm256_loadu_si256((const __m256i*)(b1 + p));
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(av, bv0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(av, _mm256_srli_epi64(bv0, 32)));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(ahi, bv0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(av, bv1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(av, _mm256_srli_epi64(bv1, 32)));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(ahi, bv1));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l0, _mm256_slli_epi64(h0, 32)));
    uint64_t a0 = *acc0 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l1, _mm256_slli_epi64(h1, 32)));
    uint64_t a1 = *acc1 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
    }
    *acc0 = a0;
    *acc1 = a1;
}

__attribute__((target("avx2")))
static inline void lut_dot4_seg_avx2(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                     const uint64_t* b2, const uint64_t* b3, size_t len,
                                     uint64_t* acc0, uint64_t* acc1, uint64_t* acc2, uint64_t* acc3) {
    __m256i l0 = _mm256_setzero_si256(), h0 = _mm256_setzero_si256();
    __m256i l1 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
    __m256i l2 = _mm256_setzero_si256(), h2 = _mm256_setzero_si256();
    __m256i l3 = _mm256_setzero_si256(), h3 = _mm256_setzero_si256();
    size_t p = 0;
    for (; p + 4 <= len; p += 4) {
        __m256i av = _mm256_loadu_si256((const __m256i*)(a + p));
        __m256i ahi = _mm256_srli_epi64(av, 32);
        __m256i bv0 = _mm256_loadu_si256((const __m256i*)(b0 + p));
        __m256i bv1 = _mm256_loadu_si256((const __m256i*)(b1 + p));
        __m256i bv2 = _mm256_loadu_si256((const __m256i*)(b2 + p));
        __m256i bv3 = _mm256_loadu_si256((const __m256i*)(b3 + p));
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(av, bv0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(av, _mm256_srli_epi64(bv0, 32)));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(ahi, bv0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(av, bv1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(av, _mm256_srli_epi64(bv1, 32)));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(ahi, bv1));
        l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(av, bv2));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(av, _mm256_srli_epi64(bv2, 32)));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(ahi, bv2));
        l3 = _mm256_add_epi64(l3, _mm256_mul_epu32(av, bv3));
        h3 = _mm256_add_epi64(h3, _mm256_mul_epu32(av, _mm256_srli_epi64(bv3, 32)));
        h3 = _mm256_add_epi64(h3, _mm256_mul_epu32(ahi, bv3));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l0, _mm256_slli_epi64(h0, 32)));
    uint64_t a0 = *acc0 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l1, _mm256_slli_epi64(h1, 32)));
    uint64_t a1 = *acc1 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l2, _mm256_slli_epi64(h2, 32)));
    uint64_t a2 = *acc2 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    _mm256_storeu_si256((__m256i*)tmp, _mm256_add_epi64(l3, _mm256_slli_epi64(h3, 32)));
    uint64_t a3 = *acc3 + tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
        a2 += o * b2[p];
        a3 += o * b3[p];
    }
    *acc0 = a0;
    *acc1 = a1;
    *acc2 = a2;
    *acc3 = a3;
}

__attribute__((target("avx512f,avx512dq")))
static inline uint64_t lut_dot1_seg_avx512(const uint64_t* a, const uint64_t* b0, size_t len) {
    __m512i c0 = _mm512_setzero_si512();
    size_t p = 0;
    for (; p + 8 <= len; p += 8) {
        c0 = _mm512_add_epi64(
            c0, _mm512_mullo_epi64(_mm512_loadu_si512((const __m512i*)(a + p)),
                                   _mm512_loadu_si512((const __m512i*)(b0 + p))));
    }
    uint64_t tmp[8];
    _mm512_storeu_si512((__m512i*)tmp, c0);
    uint64_t acc = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; p < len; ++p) acc += a[p] * b0[p];
    return acc;
}

__attribute__((target("avx512f,avx512dq")))
static inline void lut_dot2_seg_avx512(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                       size_t len, uint64_t* acc0, uint64_t* acc1) {
    __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512();
    size_t p = 0;
    for (; p + 8 <= len; p += 8) {
        __m512i av = _mm512_loadu_si512((const __m512i*)(a + p));
        c0 = _mm512_add_epi64(c0, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b0 + p))));
        c1 = _mm512_add_epi64(c1, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b1 + p))));
    }
    uint64_t tmp[8];
    _mm512_storeu_si512((__m512i*)tmp, c0);
    uint64_t a0 = *acc0 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    _mm512_storeu_si512((__m512i*)tmp, c1);
    uint64_t a1 = *acc1 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
    }
    *acc0 = a0;
    *acc1 = a1;
}

__attribute__((target("avx512f,avx512dq")))
static inline void lut_dot4_seg_avx512(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                       const uint64_t* b2, const uint64_t* b3, size_t len,
                                       uint64_t* acc0, uint64_t* acc1, uint64_t* acc2, uint64_t* acc3) {
    __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512();
    __m512i c2 = _mm512_setzero_si512(), c3 = _mm512_setzero_si512();
    size_t p = 0;
    for (; p + 8 <= len; p += 8) {
        __m512i av = _mm512_loadu_si512((const __m512i*)(a + p));
        c0 = _mm512_add_epi64(c0, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b0 + p))));
        c1 = _mm512_add_epi64(c1, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b1 + p))));
        c2 = _mm512_add_epi64(c2, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b2 + p))));
        c3 = _mm512_add_epi64(c3, _mm512_mullo_epi64(av, _mm512_loadu_si512((const __m512i*)(b3 + p))));
    }
    uint64_t tmp[8];
    _mm512_storeu_si512((__m512i*)tmp, c0);
    uint64_t a0 = *acc0 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    _mm512_storeu_si512((__m512i*)tmp, c1);
    uint64_t a1 = *acc1 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    _mm512_storeu_si512((__m512i*)tmp, c2);
    uint64_t a2 = *acc2 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    _mm512_storeu_si512((__m512i*)tmp, c3);
    uint64_t a3 = *acc3 + tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
        a2 += o * b2[p];
        a3 += o * b3[p];
    }
    *acc0 = a0;
    *acc1 = a1;
    *acc2 = a2;
    *acc3 = a3;
}
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

static inline uint64_t lut_dot1_seg_neon(const uint64_t* a, const uint64_t* b0, size_t len) {
    uint64x2_t lo = vdupq_n_u64(0), hi = vdupq_n_u64(0);
    size_t p = 0;
    for (; p + 2 <= len; p += 2) {
        uint64x2_t av = vld1q_u64(a + p);
        uint64x2_t bv = vld1q_u64(b0 + p);
        uint32x2_t alo = vmovn_u64(av), ahi = vshrn_n_u64(av, 32);
        uint32x2_t blo = vmovn_u64(bv), bhi = vshrn_n_u64(bv, 32);
        lo = vmlal_u32(lo, alo, blo);
        hi = vmlal_u32(hi, alo, bhi);
        hi = vmlal_u32(hi, ahi, blo);
    }
    uint64x2_t sum = vaddq_u64(lo, vshlq_n_u64(hi, 32));
    uint64_t acc = vgetq_lane_u64(sum, 0) + vgetq_lane_u64(sum, 1);
    for (; p < len; ++p) acc += a[p] * b0[p];
    return acc;
}

static inline void lut_dot2_seg_neon(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                     size_t len, uint64_t* acc0, uint64_t* acc1) {
    uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
    uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
    size_t p = 0;
    for (; p + 2 <= len; p += 2) {
        uint64x2_t av = vld1q_u64(a + p);
        uint64x2_t bv0 = vld1q_u64(b0 + p), bv1 = vld1q_u64(b1 + p);
        uint32x2_t alo = vmovn_u64(av), ahi = vshrn_n_u64(av, 32);
        uint32x2_t b0l = vmovn_u64(bv0), b0h = vshrn_n_u64(bv0, 32);
        uint32x2_t b1l = vmovn_u64(bv1), b1h = vshrn_n_u64(bv1, 32);
        l0 = vmlal_u32(l0, alo, b0l);
        h0 = vmlal_u32(h0, alo, b0h);
        h0 = vmlal_u32(h0, ahi, b0l);
        l1 = vmlal_u32(l1, alo, b1l);
        h1 = vmlal_u32(h1, alo, b1h);
        h1 = vmlal_u32(h1, ahi, b1l);
    }
    uint64x2_t s0 = vaddq_u64(l0, vshlq_n_u64(h0, 32));
    uint64x2_t s1 = vaddq_u64(l1, vshlq_n_u64(h1, 32));
    uint64_t a0 = *acc0 + vgetq_lane_u64(s0, 0) + vgetq_lane_u64(s0, 1);
    uint64_t a1 = *acc1 + vgetq_lane_u64(s1, 0) + vgetq_lane_u64(s1, 1);
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
    }
    *acc0 = a0;
    *acc1 = a1;
}

static inline void lut_dot4_seg_neon(const uint64_t* a, const uint64_t* b0, const uint64_t* b1,
                                     const uint64_t* b2, const uint64_t* b3, size_t len,
                                     uint64_t* acc0, uint64_t* acc1, uint64_t* acc2, uint64_t* acc3) {
    uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
    uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
    uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
    uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
    size_t p = 0;
    for (; p + 2 <= len; p += 2) {
        uint64x2_t av = vld1q_u64(a + p);
        uint64x2_t bv0 = vld1q_u64(b0 + p), bv1 = vld1q_u64(b1 + p);
        uint64x2_t bv2 = vld1q_u64(b2 + p), bv3 = vld1q_u64(b3 + p);
        uint32x2_t alo = vmovn_u64(av), ahi = vshrn_n_u64(av, 32);
        uint32x2_t b0l = vmovn_u64(bv0), b0h = vshrn_n_u64(bv0, 32);
        uint32x2_t b1l = vmovn_u64(bv1), b1h = vshrn_n_u64(bv1, 32);
        uint32x2_t b2l = vmovn_u64(bv2), b2h = vshrn_n_u64(bv2, 32);
        uint32x2_t b3l = vmovn_u64(bv3), b3h = vshrn_n_u64(bv3, 32);
        l0 = vmlal_u32(l0, alo, b0l);
        h0 = vmlal_u32(h0, alo, b0h);
        h0 = vmlal_u32(h0, ahi, b0l);
        l1 = vmlal_u32(l1, alo, b1l);
        h1 = vmlal_u32(h1, alo, b1h);
        h1 = vmlal_u32(h1, ahi, b1l);
        l2 = vmlal_u32(l2, alo, b2l);
        h2 = vmlal_u32(h2, alo, b2h);
        h2 = vmlal_u32(h2, ahi, b2l);
        l3 = vmlal_u32(l3, alo, b3l);
        h3 = vmlal_u32(h3, alo, b3h);
        h3 = vmlal_u32(h3, ahi, b3l);
    }
    uint64x2_t s0 = vaddq_u64(l0, vshlq_n_u64(h0, 32));
    uint64x2_t s1 = vaddq_u64(l1, vshlq_n_u64(h1, 32));
    uint64x2_t s2 = vaddq_u64(l2, vshlq_n_u64(h2, 32));
    uint64x2_t s3 = vaddq_u64(l3, vshlq_n_u64(h3, 32));
    uint64_t a0 = *acc0 + vgetq_lane_u64(s0, 0) + vgetq_lane_u64(s0, 1);
    uint64_t a1 = *acc1 + vgetq_lane_u64(s1, 0) + vgetq_lane_u64(s1, 1);
    uint64_t a2 = *acc2 + vgetq_lane_u64(s2, 0) + vgetq_lane_u64(s2, 1);
    uint64_t a3 = *acc3 + vgetq_lane_u64(s3, 0) + vgetq_lane_u64(s3, 1);
    for (; p < len; ++p) {
        uint64_t o = a[p];
        a0 += o * b0[p];
        a1 += o * b1[p];
        a2 += o * b2[p];
        a3 += o * b3[p];
    }
    *acc0 = a0;
    *acc1 = a1;
    *acc2 = a2;
    *acc3 = a3;
}
#endif

int prix_lut_dot_i64(const int64_t* oh, const int64_t* z_rev, const int64_t* tbls,
                     int64_t* out, size_t n_rows, size_t k_wins, size_t m_tables, size_t size) {
    if (n_rows == 0) return 0;
    if (!oh || !z_rev || !tbls || !out || k_wins == 0 || m_tables == 0 || size == 0) return -1;
    if (n_rows % k_wins != 0) return -2;
    const size_t w_rows = n_rows / k_wins;
    const int is_pow2 = (size & (size - 1)) == 0;
    const uint64_t mask = (uint64_t)(size - 1);
    const int64_t s_i64 = (int64_t)size;
    const int isa = prix_cpu_matmul_isa();

    PRIX_PARALLEL_RANGE_BEGIN(_i_beg, _i_end, (ptrdiff_t)n_rows, n_rows * size >= 4096) {
        for (ptrdiff_t ii = _i_beg; ii < _i_end; ++ii) {
            const size_t i = (size_t)ii;
            const size_t win = (k_wins == 1) ? 0 : (i / w_rows);
            size_t sh;
            if (is_pow2) {
                sh = (size_t)((uint64_t)z_rev[i] & mask);
            } else {
                int64_t r = z_rev[i] % s_i64;
                if (r < 0) r += s_i64;
                sh = (size_t)r;
            }
            const size_t split = size - sh;
            const uint64_t* oh_row = (const uint64_t*)(oh + i * size);
            const uint64_t* oh_hi = oh_row + split;
            const uint64_t* win_tbl = (const uint64_t*)(tbls + win * m_tables * size);

            if (m_tables == 2) {
                const uint64_t* t0 = win_tbl;
                const uint64_t* t1 = win_tbl + size;
                uint64_t acc0 = 0ULL, acc1 = 0ULL;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                if (isa == 2) {
                    lut_dot2_seg_avx512(oh_row, t0 + sh, t1 + sh, split, &acc0, &acc1);
                    lut_dot2_seg_avx512(oh_hi, t0, t1, sh, &acc0, &acc1);
                } else if (isa == 1) {
                    lut_dot2_seg_avx2(oh_row, t0 + sh, t1 + sh, split, &acc0, &acc1);
                    lut_dot2_seg_avx2(oh_hi, t0, t1, sh, &acc0, &acc1);
                } else
#elif defined(__aarch64__) || defined(_M_ARM64)
                if (isa == 1) {
                    lut_dot2_seg_neon(oh_row, t0 + sh, t1 + sh, split, &acc0, &acc1);
                    lut_dot2_seg_neon(oh_hi, t0, t1, sh, &acc0, &acc1);
                } else
#endif
                {
                    for (size_t j = 0; j < split; ++j) {
                        uint64_t o = oh_row[j];
                        acc0 += o * t0[j + sh];
                        acc1 += o * t1[j + sh];
                    }
                    for (size_t j = 0; j < sh; ++j) {
                        uint64_t o = oh_hi[j];
                        acc0 += o * t0[j];
                        acc1 += o * t1[j];
                    }
                }
                out[i] = (int64_t)acc0;
                out[n_rows + i] = (int64_t)acc1;
            } else if (m_tables == 1) {
                const uint64_t* t0 = win_tbl;
                uint64_t acc0 = 0ULL;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                if (isa == 2) {
                    acc0 = lut_dot1_seg_avx512(oh_row, t0 + sh, split) + lut_dot1_seg_avx512(oh_hi, t0, sh);
                } else if (isa == 1) {
                    acc0 = lut_dot1_seg_avx2(oh_row, t0 + sh, split) + lut_dot1_seg_avx2(oh_hi, t0, sh);
                } else
#elif defined(__aarch64__) || defined(_M_ARM64)
                if (isa == 1) {
                    acc0 = lut_dot1_seg_neon(oh_row, t0 + sh, split) + lut_dot1_seg_neon(oh_hi, t0, sh);
                } else
#endif
                {
                    for (size_t j = 0; j < split; ++j) acc0 += oh_row[j] * t0[j + sh];
                    for (size_t j = 0; j < sh; ++j) acc0 += oh_hi[j] * t0[j];
                }
                out[i] = (int64_t)acc0;
            } else if (m_tables == 4) {
                const uint64_t* t0 = win_tbl;
                const uint64_t* t1 = win_tbl + size;
                const uint64_t* t2 = win_tbl + 2u * size;
                const uint64_t* t3 = win_tbl + 3u * size;
                uint64_t acc0 = 0ULL, acc1 = 0ULL, acc2 = 0ULL, acc3 = 0ULL;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
                if (isa == 2) {
                    lut_dot4_seg_avx512(oh_row, t0 + sh, t1 + sh, t2 + sh, t3 + sh, split, &acc0, &acc1, &acc2, &acc3);
                    lut_dot4_seg_avx512(oh_hi, t0, t1, t2, t3, sh, &acc0, &acc1, &acc2, &acc3);
                } else if (isa == 1) {
                    lut_dot4_seg_avx2(oh_row, t0 + sh, t1 + sh, t2 + sh, t3 + sh, split, &acc0, &acc1, &acc2, &acc3);
                    lut_dot4_seg_avx2(oh_hi, t0, t1, t2, t3, sh, &acc0, &acc1, &acc2, &acc3);
                } else
#elif defined(__aarch64__) || defined(_M_ARM64)
                if (isa == 1) {
                    lut_dot4_seg_neon(oh_row, t0 + sh, t1 + sh, t2 + sh, t3 + sh, split, &acc0, &acc1, &acc2, &acc3);
                    lut_dot4_seg_neon(oh_hi, t0, t1, t2, t3, sh, &acc0, &acc1, &acc2, &acc3);
                } else
#endif
                {
                    for (size_t j = 0; j < split; ++j) {
                        uint64_t o = oh_row[j];
                        acc0 += o * t0[j + sh];
                        acc1 += o * t1[j + sh];
                        acc2 += o * t2[j + sh];
                        acc3 += o * t3[j + sh];
                    }
                    for (size_t j = 0; j < sh; ++j) {
                        uint64_t o = oh_hi[j];
                        acc0 += o * t0[j];
                        acc1 += o * t1[j];
                        acc2 += o * t2[j];
                        acc3 += o * t3[j];
                    }
                }
                out[i] = (int64_t)acc0;
                out[n_rows + i] = (int64_t)acc1;
                out[2u * n_rows + i] = (int64_t)acc2;
                out[3u * n_rows + i] = (int64_t)acc3;
            } else {
                for (size_t m = 0; m < m_tables; ++m) {
                    const uint64_t* tm = win_tbl + m * size;
                    uint64_t acc = 0ULL;
                    for (size_t j = 0; j < split; ++j) acc += oh_row[j] * tm[j + sh];
                    for (size_t j = 0; j < sh; ++j) acc += oh_hi[j] * tm[j];
                    out[m * n_rows + i] = (int64_t)acc;
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_f2_embed_xor_dot_u32(const uint64_t* oh_bits, const uint32_t* table,
                              uint32_t* out, size_t n_tokens, size_t vocab_size,
                              size_t w_v, size_t embed_dim) {
    if (n_tokens == 0 || embed_dim == 0) return 0;
    const size_t expect_wv = (vocab_size + 63u) / 64u;
    if (!out || w_v != expect_wv) return -1;
    if (vocab_size == 0) {
        memset(out, 0, n_tokens * embed_dim * sizeof(uint32_t));
        return 0;
    }
    if (!oh_bits || !table) return -1;
    enum { D_TILE = 64 };
    const size_t n_tiles = (embed_dim + D_TILE - 1u) / D_TILE;
    const size_t r4_end = vocab_size & ~(size_t)3u;

    PRIX_PARALLEL_RANGE_BEGIN(_dt_beg, _dt_end, (ptrdiff_t)n_tiles,
                              n_tokens * vocab_size * embed_dim >= 32768u) {
        uint32_t lut[16][D_TILE];
        memset(lut[0], 0, sizeof(lut[0]));
        for (ptrdiff_t dt = _dt_beg; dt < _dt_end; ++dt) {
            const size_t d0 = (size_t)dt * D_TILE;
            const size_t dlen = (d0 + D_TILE <= embed_dim) ? D_TILE : (embed_dim - d0);
            for (size_t t = 0; t < n_tokens; ++t) {
                memset(out + t * embed_dim + d0, 0, dlen * sizeof(uint32_t));
            }
            if (n_tokens < 4u) {
                for (size_t r = 0; r < vocab_size; ++r) {
                    const size_t w_idx = r >> 6;
                    const unsigned b_off = (unsigned)(r & 63u);
                    const uint32_t* row = table + r * embed_dim + d0;
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const uint32_t mask = (uint32_t)0 -
                            (uint32_t)((oh_bits[t * w_v + w_idx] >> b_off) & 1ULL);
                        uint32_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= row[j] & mask;
                        }
                    }
                }
            } else {
                for (size_t r0 = 0; r0 < r4_end; r0 += 4u) {
                    const uint32_t* row0 = table + r0 * embed_dim + d0;
                    const uint32_t* row1 = row0 + embed_dim;
                    const uint32_t* row2 = row1 + embed_dim;
                    const uint32_t* row3 = row2 + embed_dim;
                    memcpy(lut[1], row0, dlen * sizeof(uint32_t));
                    memcpy(lut[2], row1, dlen * sizeof(uint32_t));
                    memcpy(lut[4], row2, dlen * sizeof(uint32_t));
                    memcpy(lut[8], row3, dlen * sizeof(uint32_t));
                    for (unsigned m = 3u; m < 16u; ++m) {
                        const unsigned lsb = m & (unsigned)(-(int)m);
                        const unsigned prev = m ^ lsb;
                        if (prev != 0u) {
                            const uint32_t* p = lut[prev];
                            const uint32_t* q = lut[lsb];
                            uint32_t* dst = lut[m];
                            for (size_t j = 0; j < dlen; ++j) {
                                dst[j] = p[j] ^ q[j];
                            }
                        }
                    }
                    const size_t w_idx = r0 >> 6;
                    const unsigned b_off = (unsigned)(r0 & 63u);
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const size_t nib = (size_t)(
                            (oh_bits[t * w_v + w_idx] >> b_off) & 0xFULL);
                        const uint32_t* src = lut[nib];
                        uint32_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= src[j];
                        }
                    }
                }
                for (size_t r = r4_end; r < vocab_size; ++r) {
                    const size_t w_idx = r >> 6;
                    const unsigned b_off = (unsigned)(r & 63u);
                    const uint32_t* row = table + r * embed_dim + d0;
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const uint32_t mask = (uint32_t)0 -
                            (uint32_t)((oh_bits[t * w_v + w_idx] >> b_off) & 1ULL);
                        uint32_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= row[j] & mask;
                        }
                    }
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

int prix_f2_embed_xor_dot_u64(const uint64_t* oh_bits, const uint64_t* table,
                              uint64_t* out, size_t n_tokens, size_t vocab_size,
                              size_t w_v, size_t embed_dim) {
    if (n_tokens == 0 || embed_dim == 0) return 0;
    const size_t expect_wv = (vocab_size + 63u) / 64u;
    if (!out || w_v != expect_wv) return -1;
    if (vocab_size == 0) {
        memset(out, 0, n_tokens * embed_dim * sizeof(uint64_t));
        return 0;
    }
    if (!oh_bits || !table) return -1;
    enum { D_TILE = 32 };
    const size_t n_tiles = (embed_dim + D_TILE - 1u) / D_TILE;
    const size_t r4_end = vocab_size & ~(size_t)3u;

    PRIX_PARALLEL_RANGE_BEGIN(_dt_beg, _dt_end, (ptrdiff_t)n_tiles,
                              n_tokens * vocab_size * embed_dim >= 32768u) {
        uint64_t lut[16][D_TILE];
        memset(lut[0], 0, sizeof(lut[0]));
        for (ptrdiff_t dt = _dt_beg; dt < _dt_end; ++dt) {
            const size_t d0 = (size_t)dt * D_TILE;
            const size_t dlen = (d0 + D_TILE <= embed_dim) ? D_TILE : (embed_dim - d0);
            for (size_t t = 0; t < n_tokens; ++t) {
                memset(out + t * embed_dim + d0, 0, dlen * sizeof(uint64_t));
            }
            if (n_tokens < 4u) {
                for (size_t r = 0; r < vocab_size; ++r) {
                    const size_t w_idx = r >> 6;
                    const unsigned b_off = (unsigned)(r & 63u);
                    const uint64_t* row = table + r * embed_dim + d0;
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const uint64_t mask = (uint64_t)0 -
                            ((oh_bits[t * w_v + w_idx] >> b_off) & 1ULL);
                        uint64_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= row[j] & mask;
                        }
                    }
                }
            } else {
                for (size_t r0 = 0; r0 < r4_end; r0 += 4u) {
                    const uint64_t* row0 = table + r0 * embed_dim + d0;
                    const uint64_t* row1 = row0 + embed_dim;
                    const uint64_t* row2 = row1 + embed_dim;
                    const uint64_t* row3 = row2 + embed_dim;
                    memcpy(lut[1], row0, dlen * sizeof(uint64_t));
                    memcpy(lut[2], row1, dlen * sizeof(uint64_t));
                    memcpy(lut[4], row2, dlen * sizeof(uint64_t));
                    memcpy(lut[8], row3, dlen * sizeof(uint64_t));
                    for (unsigned m = 3u; m < 16u; ++m) {
                        const unsigned lsb = m & (unsigned)(-(int)m);
                        const unsigned prev = m ^ lsb;
                        if (prev != 0u) {
                            const uint64_t* p = lut[prev];
                            const uint64_t* q = lut[lsb];
                            uint64_t* dst = lut[m];
                            for (size_t j = 0; j < dlen; ++j) {
                                dst[j] = p[j] ^ q[j];
                            }
                        }
                    }
                    const size_t w_idx = r0 >> 6;
                    const unsigned b_off = (unsigned)(r0 & 63u);
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const size_t nib = (size_t)(
                            (oh_bits[t * w_v + w_idx] >> b_off) & 0xFULL);
                        const uint64_t* src = lut[nib];
                        uint64_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= src[j];
                        }
                    }
                }
                for (size_t r = r4_end; r < vocab_size; ++r) {
                    const size_t w_idx = r >> 6;
                    const unsigned b_off = (unsigned)(r & 63u);
                    const uint64_t* row = table + r * embed_dim + d0;
                    for (size_t t = 0; t < n_tokens; ++t) {
                        const uint64_t mask = (uint64_t)0 -
                            ((oh_bits[t * w_v + w_idx] >> b_off) & 1ULL);
                        uint64_t* dst = out + t * embed_dim + d0;
                        for (size_t j = 0; j < dlen; ++j) {
                            dst[j] ^= row[j] & mask;
                        }
                    }
                }
            }
        }
    } PRIX_PARALLEL_RANGE_END;
    return 0;
}

// ------------------------------------------------------------------------------------------
// Exact mod-2^64 CPU SIMD matrix multiplication (AVX-512DQ vpmullq / AVX2 vpmuludq / NEON / scalar)
// ------------------------------------------------------------------------------------------

static int g_matmul_isa = -1;
static int g_matmul_threads = 0;

void prix_cpu_matmul_set_threads(int threads) {
    int v = threads > 0 ? threads : 1;
    __atomic_store_n(&g_matmul_threads, v, __ATOMIC_RELAXED);
}

int prix_cpu_matmul_isa(void) {
    int cached = __atomic_load_n(&g_matmul_isa, __ATOMIC_RELAXED);
    if (cached >= 0) return cached;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    __builtin_cpu_init();
    int isa = 0;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) {
        isa = 2;
    } else if (__builtin_cpu_supports("avx2")) {
        isa = 1;
    }
    __atomic_store_n(&g_matmul_isa, isa, __ATOMIC_RELAXED);
    return isa;
#elif defined(__aarch64__) || defined(_M_ARM64)
    __atomic_store_n(&g_matmul_isa, 1, __ATOMIC_RELAXED);
    return 1;
#else
    __atomic_store_n(&g_matmul_isa, 0, __ATOMIC_RELAXED);
    return 0;
#endif
}

static inline void prix_pack_b_u64(const uint64_t* B, uint64_t* Bp, size_t N,
                                   size_t k0, size_t kc, size_t j0, size_t nr, size_t NR) {
    const uint64_t* src = B + k0 * N + j0;
    if (nr == NR) {
        for (size_t p = 0; p < kc; ++p) {
            memcpy(Bp + p * NR, src + p * N, NR * sizeof(uint64_t));
        }
    } else {
        for (size_t p = 0; p < kc; ++p) {
            memcpy(Bp + p * NR, src + p * N, nr * sizeof(uint64_t));
            memset(Bp + p * NR + nr, 0, (NR - nr) * sizeof(uint64_t));
        }
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)

__attribute__((target("avx512f,avx512dq")))
static void micro_1x16_avx512(size_t kc, const uint64_t* A, const uint64_t* Bp,
                              uint64_t* C, size_t nr, int first_k) {
    __m512i c0 = _mm512_setzero_si512();
    __m512i c1 = _mm512_setzero_si512();
    for (size_t p = 0; p < kc; ++p) {
        __m512i av = _mm512_set1_epi64((long long)A[p]);
        __m512i b0 = _mm512_load_si512((const __m512i*)(Bp + p * 16));
        __m512i b1 = _mm512_load_si512((const __m512i*)(Bp + p * 16 + 8));
        c0 = _mm512_add_epi64(c0, _mm512_mullo_epi64(av, b0));
        c1 = _mm512_add_epi64(c1, _mm512_mullo_epi64(av, b1));
    }
    if (nr == 16) {
        if (first_k) {
            _mm512_storeu_si512((__m512i*)C, c0);
            _mm512_storeu_si512((__m512i*)(C + 8), c1);
        } else {
            _mm512_storeu_si512((__m512i*)C, _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)C), c0));
            _mm512_storeu_si512((__m512i*)(C + 8), _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)(C + 8)), c1));
        }
    } else {
        uint64_t tmp[16];
        _mm512_storeu_si512((__m512i*)tmp, c0);
        _mm512_storeu_si512((__m512i*)(tmp + 8), c1);
        if (first_k) {
            for (size_t c = 0; c < nr; ++c) C[c] = tmp[c];
        } else {
            for (size_t c = 0; c < nr; ++c) C[c] += tmp[c];
        }
    }
}

__attribute__((target("avx512f,avx512dq")))
static void micro_8x16_avx512(size_t kc, const uint64_t* A, size_t lda,
                              const uint64_t* Bp, uint64_t* C, size_t ldc,
                              size_t mr, size_t nr, int first_k) {
    if (mr == 1) {
        micro_1x16_avx512(kc, A, Bp, C, nr, first_k);
        return;
    }
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    const uint64_t* a0 = A;
    const uint64_t* a1 = (mr > 1) ? A + 1 * lda : A;
    const uint64_t* a2 = (mr > 2) ? A + 2 * lda : A;
    const uint64_t* a3 = (mr > 3) ? A + 3 * lda : A;
    const uint64_t* a4 = (mr > 4) ? A + 4 * lda : A;
    const uint64_t* a5 = (mr > 5) ? A + 5 * lda : A;
    const uint64_t* a6 = (mr > 6) ? A + 6 * lda : A;
    const uint64_t* a7 = (mr > 7) ? A + 7 * lda : A;

    for (size_t p = 0; p < kc; ++p) {
        __m512i b0 = _mm512_load_si512((const __m512i*)(Bp + p * 16));
        __m512i b1 = _mm512_load_si512((const __m512i*)(Bp + p * 16 + 8));

        __m512i av;
        av = _mm512_set1_epi64((long long)a0[p]);
        c00 = _mm512_add_epi64(c00, _mm512_mullo_epi64(av, b0));
        c01 = _mm512_add_epi64(c01, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a1[p]);
        c10 = _mm512_add_epi64(c10, _mm512_mullo_epi64(av, b0));
        c11 = _mm512_add_epi64(c11, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a2[p]);
        c20 = _mm512_add_epi64(c20, _mm512_mullo_epi64(av, b0));
        c21 = _mm512_add_epi64(c21, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a3[p]);
        c30 = _mm512_add_epi64(c30, _mm512_mullo_epi64(av, b0));
        c31 = _mm512_add_epi64(c31, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a4[p]);
        c40 = _mm512_add_epi64(c40, _mm512_mullo_epi64(av, b0));
        c41 = _mm512_add_epi64(c41, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a5[p]);
        c50 = _mm512_add_epi64(c50, _mm512_mullo_epi64(av, b0));
        c51 = _mm512_add_epi64(c51, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a6[p]);
        c60 = _mm512_add_epi64(c60, _mm512_mullo_epi64(av, b0));
        c61 = _mm512_add_epi64(c61, _mm512_mullo_epi64(av, b1));

        av = _mm512_set1_epi64((long long)a7[p]);
        c70 = _mm512_add_epi64(c70, _mm512_mullo_epi64(av, b0));
        c71 = _mm512_add_epi64(c71, _mm512_mullo_epi64(av, b1));
    }

    __m512i rows0[8] = {c00, c10, c20, c30, c40, c50, c60, c70};
    __m512i rows1[8] = {c01, c11, c21, c31, c41, c51, c61, c71};
    if (nr == 16) {
        for (size_t r = 0; r < mr; ++r) {
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                _mm512_storeu_si512((__m512i*)cr, rows0[r]);
                _mm512_storeu_si512((__m512i*)(cr + 8), rows1[r]);
            } else {
                _mm512_storeu_si512((__m512i*)cr, _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)cr), rows0[r]));
                _mm512_storeu_si512((__m512i*)(cr + 8), _mm512_add_epi64(_mm512_loadu_si512((const __m512i*)(cr + 8)), rows1[r]));
            }
        }
    } else {
        uint64_t tmp[16];
        for (size_t r = 0; r < mr; ++r) {
            _mm512_storeu_si512((__m512i*)tmp, rows0[r]);
            _mm512_storeu_si512((__m512i*)(tmp + 8), rows1[r]);
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                for (size_t c = 0; c < nr; ++c) cr[c] = tmp[c];
            } else {
                for (size_t c = 0; c < nr; ++c) cr[c] += tmp[c];
            }
        }
    }
}

__attribute__((target("avx512f,avx512dq")))
static void gemm_u64_avx512(const uint64_t* ua, const uint64_t* ub, uint64_t* uo,
                            size_t B_a, size_t eff_B, size_t eff_M, size_t K, size_t N,
                            int nthreads) {
    const size_t KC = 256;
    const size_t NR = 16;
    const size_t MR = 8;
    const size_t MC = (eff_M >= 64) ? 64 : eff_M;
    const size_t n_panels = (N + NR - 1) / NR;
    const size_t m_tiles = (eff_M + MC - 1) / MC;
    const size_t tiles_per_b = m_tiles * n_panels;
    const ptrdiff_t total_jobs = (ptrdiff_t)(eff_B * tiles_per_b);
    const int nt = (nthreads > 1 && total_jobs > 1) ? nthreads : 1;

#if defined(_OPENMP)
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        uint64_t Bp[256 * 16] __attribute__((aligned(64)));
        #pragma omp for schedule(static)
        for (ptrdiff_t job = 0; job < total_jobs; ++job) {
#else
    (void)nt;
    {
        uint64_t Bp[256 * 16] __attribute__((aligned(64)));
        for (ptrdiff_t job = 0; job < total_jobs; ++job) {
#endif
            size_t bi = (size_t)job / tiles_per_b;
            size_t rem = (size_t)job % tiles_per_b;
            size_t mt = rem / n_panels;
            size_t np = rem % n_panels;
            size_t i0 = mt * MC;
            size_t mc = (i0 + MC <= eff_M) ? MC : (eff_M - i0);
            size_t j0 = np * NR;
            size_t nr = (j0 + NR <= N) ? NR : (N - j0);
            const uint64_t* A = (B_a == 1 && eff_B > 1) ? ua : (ua + bi * eff_M * K);
            const uint64_t* B = ub + bi * K * N;
            uint64_t* C = uo + bi * eff_M * N;
            for (size_t k0 = 0; k0 < K; k0 += KC) {
                size_t kc = (k0 + KC <= K) ? KC : (K - k0);
                prix_pack_b_u64(B, Bp, N, k0, kc, j0, nr, NR);
                for (size_t i = 0; i < mc; i += MR) {
                    size_t mr = (i + MR <= mc) ? MR : (mc - i);
                    micro_8x16_avx512(kc, A + (i0 + i) * K + k0, K, Bp,
                                      C + (i0 + i) * N + j0, N, mr, nr, k0 == 0);
                }
            }
        }
    }
}

__attribute__((target("avx2")))
static void micro_1x8_avx2(size_t kc, const uint64_t* A, const uint64_t* Bp,
                           uint64_t* C, size_t nr, int first_k) {
    __m256i l0 = _mm256_setzero_si256(), h0 = _mm256_setzero_si256();
    __m256i l1 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
    for (size_t p = 0; p < kc; ++p) {
        uint64_t v = A[p];
        __m256i alo = _mm256_set1_epi64x((long long)v);
        __m256i ahi = _mm256_set1_epi64x((long long)(v >> 32));
        __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + p * 8));
        __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + p * 8 + 4));
        __m256i b0hi = _mm256_srli_epi64(b0, 32);
        __m256i b1hi = _mm256_srli_epi64(b1, 32);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(alo, b0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(alo, b0hi));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(ahi, b0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(alo, b1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(alo, b1hi));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(ahi, b1));
    }
    __m256i r0 = _mm256_add_epi64(l0, _mm256_slli_epi64(h0, 32));
    __m256i r1 = _mm256_add_epi64(l1, _mm256_slli_epi64(h1, 32));
    if (nr == 8) {
        if (first_k) {
            _mm256_storeu_si256((__m256i*)C, r0);
            _mm256_storeu_si256((__m256i*)(C + 4), r1);
        } else {
            _mm256_storeu_si256((__m256i*)C, _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)C), r0));
            _mm256_storeu_si256((__m256i*)(C + 4), _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(C + 4)), r1));
        }
    } else {
        uint64_t tmp[8];
        _mm256_storeu_si256((__m256i*)tmp, r0);
        _mm256_storeu_si256((__m256i*)(tmp + 4), r1);
        if (first_k) {
            for (size_t c = 0; c < nr; ++c) C[c] = tmp[c];
        } else {
            for (size_t c = 0; c < nr; ++c) C[c] += tmp[c];
        }
    }
}

__attribute__((target("avx2")))
static void micro_4x4_avx2(size_t kc, const uint64_t* A, size_t lda,
                           const uint64_t* Bp, uint64_t* C, size_t ldc,
                           size_t mr, size_t nr, int first_k) {
    __m256i l0 = _mm256_setzero_si256(), h0 = _mm256_setzero_si256();
    __m256i l1 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
    __m256i l2 = _mm256_setzero_si256(), h2 = _mm256_setzero_si256();
    __m256i l3 = _mm256_setzero_si256(), h3 = _mm256_setzero_si256();

    const uint64_t* a0 = A;
    const uint64_t* a1 = (mr > 1) ? A + 1 * lda : A;
    const uint64_t* a2 = (mr > 2) ? A + 2 * lda : A;
    const uint64_t* a3 = (mr > 3) ? A + 3 * lda : A;

    for (size_t p = 0; p < kc; ++p) {
        __m256i b = _mm256_load_si256((const __m256i*)(Bp + p * 4));
        __m256i bhi = _mm256_srli_epi64(b, 32);

        uint64_t v;
        __m256i alo, ahi;

        v = a0[p];
        alo = _mm256_set1_epi64x((long long)v);
        ahi = _mm256_set1_epi64x((long long)(v >> 32));
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(alo, b));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(alo, bhi));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(ahi, b));

        v = a1[p];
        alo = _mm256_set1_epi64x((long long)v);
        ahi = _mm256_set1_epi64x((long long)(v >> 32));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(alo, b));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(alo, bhi));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(ahi, b));

        v = a2[p];
        alo = _mm256_set1_epi64x((long long)v);
        ahi = _mm256_set1_epi64x((long long)(v >> 32));
        l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(alo, b));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(alo, bhi));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(ahi, b));

        v = a3[p];
        alo = _mm256_set1_epi64x((long long)v);
        ahi = _mm256_set1_epi64x((long long)(v >> 32));
        l3 = _mm256_add_epi64(l3, _mm256_mul_epu32(alo, b));
        h3 = _mm256_add_epi64(h3, _mm256_mul_epu32(alo, bhi));
        h3 = _mm256_add_epi64(h3, _mm256_mul_epu32(ahi, b));
    }

    __m256i rows[4] = {
        _mm256_add_epi64(l0, _mm256_slli_epi64(h0, 32)),
        _mm256_add_epi64(l1, _mm256_slli_epi64(h1, 32)),
        _mm256_add_epi64(l2, _mm256_slli_epi64(h2, 32)),
        _mm256_add_epi64(l3, _mm256_slli_epi64(h3, 32)),
    };
    if (nr == 4) {
        for (size_t r = 0; r < mr; ++r) {
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                _mm256_storeu_si256((__m256i*)cr, rows[r]);
            } else {
                _mm256_storeu_si256((__m256i*)cr, _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)cr), rows[r]));
            }
        }
    } else {
        uint64_t tmp[4];
        for (size_t r = 0; r < mr; ++r) {
            _mm256_storeu_si256((__m256i*)tmp, rows[r]);
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                for (size_t c = 0; c < nr; ++c) cr[c] = tmp[c];
            } else {
                for (size_t c = 0; c < nr; ++c) cr[c] += tmp[c];
            }
        }
    }
}

__attribute__((target("avx2")))
static void gemm_u64_avx2(const uint64_t* ua, const uint64_t* ub, uint64_t* uo,
                          size_t B_a, size_t eff_B, size_t eff_M, size_t K, size_t N,
                          int nthreads) {
    const size_t KC = 256;
    const size_t NR = (eff_M == 1) ? 8 : 4;
    const size_t MR = 4;
    const size_t MC = (eff_M >= 64) ? 64 : eff_M;
    const size_t n_panels = (N + NR - 1) / NR;
    const size_t m_tiles = (eff_M + MC - 1) / MC;
    const size_t tiles_per_b = m_tiles * n_panels;
    const ptrdiff_t total_jobs = (ptrdiff_t)(eff_B * tiles_per_b);
    const int nt = (nthreads > 1 && total_jobs > 1) ? nthreads : 1;

#if defined(_OPENMP)
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        uint64_t Bp[256 * 8] __attribute__((aligned(32)));
        #pragma omp for schedule(static)
        for (ptrdiff_t job = 0; job < total_jobs; ++job) {
#else
    (void)nt;
    {
        uint64_t Bp[256 * 8] __attribute__((aligned(32)));
        for (ptrdiff_t job = 0; job < total_jobs; ++job) {
#endif
            size_t bi = (size_t)job / tiles_per_b;
            size_t rem = (size_t)job % tiles_per_b;
            size_t mt = rem / n_panels;
            size_t np = rem % n_panels;
            size_t i0 = mt * MC;
            size_t mc = (i0 + MC <= eff_M) ? MC : (eff_M - i0);
            size_t j0 = np * NR;
            size_t nr = (j0 + NR <= N) ? NR : (N - j0);
            const uint64_t* A = (B_a == 1 && eff_B > 1) ? ua : (ua + bi * eff_M * K);
            const uint64_t* B = ub + bi * K * N;
            uint64_t* C = uo + bi * eff_M * N;
            for (size_t k0 = 0; k0 < K; k0 += KC) {
                size_t kc = (k0 + KC <= K) ? KC : (K - k0);
                prix_pack_b_u64(B, Bp, N, k0, kc, j0, nr, NR);
                if (eff_M == 1) {
                    micro_1x8_avx2(kc, A + k0, Bp, C + j0, nr, k0 == 0);
                } else {
                    for (size_t i = 0; i < mc; i += MR) {
                        size_t mr = (i + MR <= mc) ? MR : (mc - i);
                        micro_4x4_avx2(kc, A + (i0 + i) * K + k0, K, Bp,
                                       C + (i0 + i) * N + j0, N, mr, nr, k0 == 0);
                    }
                }
            }
        }
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)

static void micro_1x8_neon(size_t kc, const uint64_t* A, const uint64_t* Bp,
                           uint64_t* C, size_t nr, int first_k) {
    uint64x2_t l0 = vdupq_n_u64(0), h0 = vdupq_n_u64(0);
    uint64x2_t l1 = vdupq_n_u64(0), h1 = vdupq_n_u64(0);
    uint64x2_t l2 = vdupq_n_u64(0), h2 = vdupq_n_u64(0);
    uint64x2_t l3 = vdupq_n_u64(0), h3 = vdupq_n_u64(0);
    for (size_t p = 0; p < kc; ++p) {
        uint64_t v = A[p];
        uint32x2_t alo = vdup_n_u32((uint32_t)v);
        uint32x2_t ahi = vdup_n_u32((uint32_t)(v >> 32));
        const uint64_t* bp = Bp + p * 8;
        uint64x2_t b0 = vld1q_u64(bp + 0), b1 = vld1q_u64(bp + 2);
        uint64x2_t b2 = vld1q_u64(bp + 4), b3 = vld1q_u64(bp + 6);
        uint32x2_t b0l = vmovn_u64(b0), b0h = vshrn_n_u64(b0, 32);
        uint32x2_t b1l = vmovn_u64(b1), b1h = vshrn_n_u64(b1, 32);
        uint32x2_t b2l = vmovn_u64(b2), b2h = vshrn_n_u64(b2, 32);
        uint32x2_t b3l = vmovn_u64(b3), b3h = vshrn_n_u64(b3, 32);
        l0 = vmlal_u32(l0, alo, b0l);
        h0 = vmlal_u32(h0, alo, b0h);
        h0 = vmlal_u32(h0, ahi, b0l);
        l1 = vmlal_u32(l1, alo, b1l);
        h1 = vmlal_u32(h1, alo, b1h);
        h1 = vmlal_u32(h1, ahi, b1l);
        l2 = vmlal_u32(l2, alo, b2l);
        h2 = vmlal_u32(h2, alo, b2h);
        h2 = vmlal_u32(h2, ahi, b2l);
        l3 = vmlal_u32(l3, alo, b3l);
        h3 = vmlal_u32(h3, alo, b3h);
        h3 = vmlal_u32(h3, ahi, b3l);
    }
    uint64x2_t c0 = vaddq_u64(l0, vshlq_n_u64(h0, 32));
    uint64x2_t c1 = vaddq_u64(l1, vshlq_n_u64(h1, 32));
    uint64x2_t c2 = vaddq_u64(l2, vshlq_n_u64(h2, 32));
    uint64x2_t c3 = vaddq_u64(l3, vshlq_n_u64(h3, 32));
    if (nr == 8) {
        if (first_k) {
            vst1q_u64(C + 0, c0);
            vst1q_u64(C + 2, c1);
            vst1q_u64(C + 4, c2);
            vst1q_u64(C + 6, c3);
        } else {
            vst1q_u64(C + 0, vaddq_u64(vld1q_u64(C + 0), c0));
            vst1q_u64(C + 2, vaddq_u64(vld1q_u64(C + 2), c1));
            vst1q_u64(C + 4, vaddq_u64(vld1q_u64(C + 4), c2));
            vst1q_u64(C + 6, vaddq_u64(vld1q_u64(C + 6), c3));
        }
    } else {
        uint64_t tmp[8];
        vst1q_u64(tmp + 0, c0);
        vst1q_u64(tmp + 2, c1);
        vst1q_u64(tmp + 4, c2);
        vst1q_u64(tmp + 6, c3);
        if (first_k) {
            for (size_t c = 0; c < nr; ++c) C[c] = tmp[c];
        } else {
            for (size_t c = 0; c < nr; ++c) C[c] += tmp[c];
        }
    }
}

static void micro_4x4_neon(size_t kc, const uint64_t* A, size_t lda,
                           const uint64_t* Bp, uint64_t* C, size_t ldc,
                           size_t mr, size_t nr, int first_k) {
    uint64x2_t l00 = vdupq_n_u64(0), h00 = vdupq_n_u64(0), l01 = vdupq_n_u64(0), h01 = vdupq_n_u64(0);
    uint64x2_t l10 = vdupq_n_u64(0), h10 = vdupq_n_u64(0), l11 = vdupq_n_u64(0), h11 = vdupq_n_u64(0);
    uint64x2_t l20 = vdupq_n_u64(0), h20 = vdupq_n_u64(0), l21 = vdupq_n_u64(0), h21 = vdupq_n_u64(0);
    uint64x2_t l30 = vdupq_n_u64(0), h30 = vdupq_n_u64(0), l31 = vdupq_n_u64(0), h31 = vdupq_n_u64(0);
    const uint64_t* a0 = A;
    const uint64_t* a1 = (mr > 1) ? (A + lda) : a0;
    const uint64_t* a2 = (mr > 2) ? (A + 2 * lda) : a0;
    const uint64_t* a3 = (mr > 3) ? (A + 3 * lda) : a0;

    for (size_t p = 0; p < kc; ++p) {
        uint64x2_t b0 = vld1q_u64(Bp + p * 4 + 0);
        uint64x2_t b1 = vld1q_u64(Bp + p * 4 + 2);
        uint32x2_t b0l = vmovn_u64(b0), b0h = vshrn_n_u64(b0, 32);
        uint32x2_t b1l = vmovn_u64(b1), b1h = vshrn_n_u64(b1, 32);
        uint64_t v;
        uint32x2_t alo, ahi;

        v = a0[p]; alo = vdup_n_u32((uint32_t)v); ahi = vdup_n_u32((uint32_t)(v >> 32));
        l00 = vmlal_u32(l00, alo, b0l); h00 = vmlal_u32(h00, alo, b0h); h00 = vmlal_u32(h00, ahi, b0l);
        l01 = vmlal_u32(l01, alo, b1l); h01 = vmlal_u32(h01, alo, b1h); h01 = vmlal_u32(h01, ahi, b1l);

        v = a1[p]; alo = vdup_n_u32((uint32_t)v); ahi = vdup_n_u32((uint32_t)(v >> 32));
        l10 = vmlal_u32(l10, alo, b0l); h10 = vmlal_u32(h10, alo, b0h); h10 = vmlal_u32(h10, ahi, b0l);
        l11 = vmlal_u32(l11, alo, b1l); h11 = vmlal_u32(h11, alo, b1h); h11 = vmlal_u32(h11, ahi, b1l);

        v = a2[p]; alo = vdup_n_u32((uint32_t)v); ahi = vdup_n_u32((uint32_t)(v >> 32));
        l20 = vmlal_u32(l20, alo, b0l); h20 = vmlal_u32(h20, alo, b0h); h20 = vmlal_u32(h20, ahi, b0l);
        l21 = vmlal_u32(l21, alo, b1l); h21 = vmlal_u32(h21, alo, b1h); h21 = vmlal_u32(h21, ahi, b1l);

        v = a3[p]; alo = vdup_n_u32((uint32_t)v); ahi = vdup_n_u32((uint32_t)(v >> 32));
        l30 = vmlal_u32(l30, alo, b0l); h30 = vmlal_u32(h30, alo, b0h); h30 = vmlal_u32(h30, ahi, b0l);
        l31 = vmlal_u32(l31, alo, b1l); h31 = vmlal_u32(h31, alo, b1h); h31 = vmlal_u32(h31, ahi, b1l);
    }

    uint64x2_t rows[4][2] = {
        {vaddq_u64(l00, vshlq_n_u64(h00, 32)), vaddq_u64(l01, vshlq_n_u64(h01, 32))},
        {vaddq_u64(l10, vshlq_n_u64(h10, 32)), vaddq_u64(l11, vshlq_n_u64(h11, 32))},
        {vaddq_u64(l20, vshlq_n_u64(h20, 32)), vaddq_u64(l21, vshlq_n_u64(h21, 32))},
        {vaddq_u64(l30, vshlq_n_u64(h30, 32)), vaddq_u64(l31, vshlq_n_u64(h31, 32))},
    };
    if (nr == 4) {
        for (size_t r = 0; r < mr; ++r) {
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                vst1q_u64(cr + 0, rows[r][0]);
                vst1q_u64(cr + 2, rows[r][1]);
            } else {
                vst1q_u64(cr + 0, vaddq_u64(vld1q_u64(cr + 0), rows[r][0]));
                vst1q_u64(cr + 2, vaddq_u64(vld1q_u64(cr + 2), rows[r][1]));
            }
        }
    } else {
        uint64_t tmp[4];
        for (size_t r = 0; r < mr; ++r) {
            vst1q_u64(tmp + 0, rows[r][0]);
            vst1q_u64(tmp + 2, rows[r][1]);
            uint64_t* cr = C + r * ldc;
            if (first_k) {
                for (size_t c = 0; c < nr; ++c) cr[c] = tmp[c];
            } else {
                for (size_t c = 0; c < nr; ++c) cr[c] += tmp[c];
            }
        }
    }
}

static void gemm_u64_neon(const uint64_t* ua, const uint64_t* ub, uint64_t* uo,
                          size_t B_a, size_t eff_B, size_t eff_M, size_t K, size_t N,
                          int nthreads) {
    const size_t KC = 256;
    const size_t NR = (eff_M == 1) ? 8 : 4;
    const size_t MR = 4;
    const size_t MC = (eff_M >= 64) ? 64 : eff_M;
    const size_t n_panels = (N + NR - 1) / NR;
    const size_t m_tiles = (eff_M + MC - 1) / MC;
    const size_t tiles_per_b = m_tiles * n_panels;
    const ptrdiff_t total_jobs = (ptrdiff_t)(eff_B * tiles_per_b);
    const int nt = (nthreads > 1 && total_jobs > 1) ? nthreads : 1;

    PRIX_PARALLEL_RANGE_NT_BEGIN(_job_beg, _job_end, total_jobs, nt) {
        uint64_t Bp[256 * 8] __attribute__((aligned(16)));
        for (ptrdiff_t job = _job_beg; job < _job_end; ++job) {
            size_t bi = (size_t)job / tiles_per_b;
            size_t rem = (size_t)job % tiles_per_b;
            size_t mt = rem / n_panels;
            size_t np = rem % n_panels;
            size_t i0 = mt * MC;
            size_t mc = (i0 + MC <= eff_M) ? MC : (eff_M - i0);
            size_t j0 = np * NR;
            size_t nr = (j0 + NR <= N) ? NR : (N - j0);
            const uint64_t* A = (B_a == 1 && eff_B > 1) ? ua : (ua + bi * eff_M * K);
            const uint64_t* B = ub + bi * K * N;
            uint64_t* C = uo + bi * eff_M * N;
            for (size_t k0 = 0; k0 < K; k0 += KC) {
                size_t kc = (k0 + KC <= K) ? KC : (K - k0);
                prix_pack_b_u64(B, Bp, N, k0, kc, j0, nr, NR);
                if (eff_M == 1) {
                    micro_1x8_neon(kc, A + k0, Bp, C + j0, nr, k0 == 0);
                } else {
                    for (size_t i = 0; i < mc; i += MR) {
                        size_t mr = (i + MR <= mc) ? MR : (mc - i);
                        micro_4x4_neon(kc, A + (i0 + i) * K + k0, K, Bp,
                                       C + (i0 + i) * N + j0, N, mr, nr, k0 == 0);
                    }
                }
            }
        }
    } PRIX_PARALLEL_RANGE_NT_END;
}
#endif

static void gemm_u64_scalar(const uint64_t* ua, const uint64_t* ub, uint64_t* uo,
                            size_t B_a, size_t eff_B, size_t eff_M, size_t K, size_t N,
                            int nt) {
    const ptrdiff_t total_rows = (ptrdiff_t)(eff_B * eff_M);
    const int use_nt = (nt > 1 && total_rows > 1 && total_rows * (ptrdiff_t)K >= 4096) ? nt : 1;
    PRIX_PARALLEL_RANGE_NT_BEGIN(_rr_beg, _rr_end, total_rows, use_nt) {
        for (ptrdiff_t rr = _rr_beg; rr < _rr_end; ++rr) {
            size_t bi = (size_t)rr / eff_M;
            size_t i = (size_t)rr % eff_M;
            const uint64_t* a_row = ((B_a == 1 && eff_B > 1) ? ua : (ua + bi * eff_M * K)) + i * K;
            const uint64_t* B = ub + bi * K * N;
            uint64_t* c_row = uo + (bi * eff_M + i) * N;
            memset(c_row, 0, N * sizeof(uint64_t));
            for (size_t k = 0; k < K; ++k) {
                uint64_t av = a_row[k];
                const uint64_t* b_row = B + k * N;
                for (size_t j = 0; j < N; ++j) {
                    c_row[j] += av * b_row[j];
                }
            }
        }
    } PRIX_PARALLEL_RANGE_NT_END;
}

int prix_cpu_int64_matmul(const int64_t* a, const int64_t* b, int64_t* out,
                          size_t B_a, size_t B_b, size_t M, size_t K, size_t N,
                          int isa_override, int max_threads) {
    if (B_a != B_b && B_a != 1 && B_b != 1) return -1;
    if (B_a == 0 || B_b == 0 || M == 0 || N == 0) return 0;
    size_t eff_B = (B_a > B_b) ? B_a : B_b;
    size_t eff_M = M;
    if (B_b == 1) {
        eff_M = B_a * M;
        eff_B = 1;
    }
    if (K == 0) {
        if (!out) return -2;
        memset(out, 0, eff_B * eff_M * N * sizeof(int64_t));
        return 0;
    }
    if (!a || !b || !out) return -2;

    int avail_isa = prix_cpu_matmul_isa();
    int isa = (isa_override == 0) ? avail_isa
              : ((isa_override < 0) ? 0 : (isa_override <= avail_isa ? isa_override : avail_isa));

    int nt = max_threads;
    if (nt <= 0) nt = __atomic_load_n(&g_matmul_threads, __ATOMIC_RELAXED);
    if (nt <= 0) nt = __atomic_load_n(&g_prix_threads, __ATOMIC_RELAXED);
    if (nt < 1) nt = 1;
    // Scale thread count down for small matmuls / GEMVs to avoid OpenMP barrier overhead.
    uint64_t ops = (uint64_t)eff_B * (uint64_t)eff_M * (uint64_t)K * (uint64_t)N;
    if (ops < (1ULL << 18)) {
        nt = 1;
    } else if (ops < (1ULL << 22) && nt > 4) {
        nt = 4;
    } else if (eff_M == 1 && ops < (1ULL << 24) && nt > 8) {
        nt = 8;
    }

    const uint64_t* ua = (const uint64_t*)a;
    const uint64_t* ub = (const uint64_t*)b;
    uint64_t* uo = (uint64_t*)out;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (isa == 2) {
        gemm_u64_avx512(ua, ub, uo, B_a, eff_B, eff_M, K, N, nt);
        return 0;
    }
    if (isa == 1) {
        gemm_u64_avx2(ua, ub, uo, B_a, eff_B, eff_M, K, N, nt);
        return 0;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (isa >= 1) {
        gemm_u64_neon(ua, ub, uo, B_a, eff_B, eff_M, K, N, nt);
        return 0;
    }
#endif
    gemm_u64_scalar(ua, ub, uo, B_a, eff_B, eff_M, K, N, nt);
    return 0;
}

#ifdef PRIX_HAS_XLA_FFI
#include <xla/ffi/api/c_api.h>

static XLA_FFI_Error* prix_ffi_make_error(XLA_FFI_CallFrame* cf,
                                          XLA_FFI_Error_Code errc,
                                          const char* message) {
    if (!cf || !cf->api || !cf->api->XLA_FFI_Error_Create) return NULL;
    XLA_FFI_Error_Create_Args args;
    args.struct_size = XLA_FFI_Error_Create_Args_STRUCT_SIZE;
    args.extension_start = NULL;
    args.message = message;
    args.errc = errc;
    return cf->api->XLA_FFI_Error_Create(&args);
}

static inline int prix_ffi_is_i64(XLA_FFI_DataType dt) {
    return dt == XLA_FFI_DataType_S64 || dt == XLA_FFI_DataType_U64;
}

static inline int prix_ffi_handle_metadata(XLA_FFI_CallFrame* cf) {
    for (XLA_FFI_InternalExtension* ext = cf->extension_start; ext != NULL; ext = ext->next) {
        if (ext->type == XLA_FFI_Extension_Metadata) {
            XLA_FFI_Metadata_Extension* mext = (XLA_FFI_Metadata_Extension*)ext;
            mext->metadata->api_version.major_version = XLA_FFI_API_MAJOR;
            mext->metadata->api_version.minor_version = XLA_FFI_API_MINOR;
            mext->metadata->traits = 0;
            return 1;
        }
    }
    return 0;
}

static XLA_FFI_Error* prix_cpu_int64_matmul_ffi_dispatch(XLA_FFI_CallFrame* cf, int isa_override) {
    for (XLA_FFI_InternalExtension* ext = cf->extension_start; ext != NULL; ext = ext->next) {
        if (ext->type == XLA_FFI_Extension_Metadata) {
            XLA_FFI_Metadata_Extension* mext = (XLA_FFI_Metadata_Extension*)ext;
            mext->metadata->api_version.major_version = XLA_FFI_API_MAJOR;
            mext->metadata->api_version.minor_version = XLA_FFI_API_MINOR;
            mext->metadata->traits = 0;
            return NULL;
        }
    }
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 2 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_cpu_int64_matmul expects 2 buffer args and 1 buffer ret");
    }
    const XLA_FFI_Buffer* a = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* b = (const XLA_FFI_Buffer*)cf->args.args[1];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!a || !b || !out || a->rank != 3 || b->rank != 3 || out->rank != 3 ||
        !prix_ffi_is_i64(a->dtype) || !prix_ffi_is_i64(b->dtype) ||
        !prix_ffi_is_i64(out->dtype)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_cpu_int64_matmul expects rank-3 S64/U64 buffers");
    }
    if (a->dims[2] != b->dims[1] || out->dims[1] != a->dims[1] ||
        out->dims[2] != b->dims[2]) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_cpu_int64_matmul dimension mismatch");
    }
    size_t B_a = (size_t)a->dims[0];
    size_t M = (size_t)a->dims[1];
    size_t K = (size_t)a->dims[2];
    size_t B_b = (size_t)b->dims[0];
    size_t N = (size_t)b->dims[2];
    size_t B_out = (B_a == 0 || B_b == 0) ? 0 : ((B_a > B_b) ? B_a : B_b);
    if ((B_a != B_b && B_a != 1 && B_b != 1) || (size_t)out->dims[0] != B_out) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_cpu_int64_matmul batch dimension mismatch");
    }
    if (B_out == 0 || M == 0 || N == 0) return NULL;
    int rc = prix_cpu_int64_matmul((const int64_t*)a->data, (const int64_t*)b->data,
                                   (int64_t*)out->data, B_a, B_b, M, K, N, isa_override, 0);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_cpu_int64_matmul failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_cpu_int64_matmul_ffi_auto(XLA_FFI_CallFrame* cf) {
    return prix_cpu_int64_matmul_ffi_dispatch(cf, 0);
}

XLA_FFI_Error* prix_cpu_int64_matmul_ffi_avx2(XLA_FFI_CallFrame* cf) {
    return prix_cpu_int64_matmul_ffi_dispatch(cf, 1);
}

XLA_FFI_Error* prix_cpu_int64_matmul_ffi_avx512(XLA_FFI_CallFrame* cf) {
    return prix_cpu_int64_matmul_ffi_dispatch(cf, 2);
}

int prix_cpu_matmul_has_ffi(void) { return 1; }

static XLA_FFI_Error* prix_step_sum_r1_ffi_common(XLA_FFI_CallFrame* cf, int pack_wire) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 expects 8 args and 1 ret");
    }
    const XLA_FFI_Buffer* c_buf = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* off_buf = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* cdf_buf = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* rho_buf = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* meta_buf = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* r0_buf = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* k_buf = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* st_buf = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_buf || !off_buf || !cdf_buf || !rho_buf || !meta_buf || !r0_buf || !k_buf || !st_buf || !out ||
        off_buf->rank != 1 || cdf_buf->rank != 2 || rho_buf->rank != 3 || meta_buf->rank != 1 ||
        r0_buf->rank != 0 || k_buf->rank != 0 || st_buf->rank != 0 ||
        !prix_ffi_is_i64(c_buf->dtype) || !prix_ffi_is_i64(off_buf->dtype) ||
        !prix_ffi_is_i64(cdf_buf->dtype) || !prix_ffi_is_i64(rho_buf->dtype) ||
        meta_buf->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(r0_buf->dtype) ||
        !prix_ffi_is_i64(k_buf->dtype) || !prix_ffi_is_i64(st_buf->dtype) ||
        !r0_buf->data || !k_buf->data || !st_buf->data || !meta_buf->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 invalid buffer ranks/dtypes");
    }
    int is_rank0 = (int)(*(const int64_t*)r0_buf->data != 0);
    int64_t k_thresh_i64 = *(const int64_t*)k_buf->data;
    if (k_thresh_i64 < 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 negative k_thresh");
    }
    size_t k_thresh = (size_t)k_thresh_i64;
    int c_is_stack = (int)(*(const int64_t*)st_buf->data != 0);
    size_t n = c_is_stack ? (c_buf->rank == 2 ? (size_t)c_buf->dims[1] : 0)
                          : (c_buf->rank == 1 ? (size_t)c_buf->dims[0] : 0);
    if ((c_is_stack && (c_buf->rank != 2 || (size_t)c_buf->dims[0] != k_thresh)) ||
        (!c_is_stack && c_buf->rank != 1)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 invalid c shape");
    }
    if (n == 0 || k_thresh == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_buf->data, (size_t)meta_buf->dims[0], &lay) != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 invalid layout meta");
    }
    const size_t exp_packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    if ((size_t)cdf_buf->dims[0] < (size_t)lay.cdf_words || (size_t)cdf_buf->dims[1] != n ||
        (size_t)rho_buf->dims[0] < k_thresh || (size_t)rho_buf->dims[1] < (size_t)lay.rho_words ||
        (size_t)rho_buf->dims[2] < exp_packed_n ||
        (!c_is_stack && (size_t)off_buf->dims[0] < k_thresh)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 buffer dimension mismatch");
    }
    if (pack_wire) {
        const size_t total_rows = k_thresh * n;
        const size_t need_words = (total_rows * (size_t)lay.r2_bits + 63u) / 64u;
        if (out->rank != 1 || !prix_ffi_is_i64(out->dtype) || (size_t)out->dims[0] < need_words) {
            return prix_ffi_make_error(
                cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                "prix_step_sum_r1_wire invalid out buffer");
        }
    } else {
        if (out->rank != 3 || out->dtype != XLA_FFI_DataType_U32 ||
            (size_t)out->dims[0] != k_thresh || (size_t)out->dims[1] != (size_t)lay.M ||
            (size_t)out->dims[2] != n) {
            return prix_ffi_make_error(
                cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
                "prix_step_sum_r1_raw invalid out buffer");
        }
    }
    if (!c_buf->data || !off_buf->data || !cdf_buf->data || !rho_buf->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_sum_r1 null buffer data");
    }
    int rc = prix_step_sum_r1(
        (const int64_t*)c_buf->data, (const int64_t*)off_buf->data,
        (const int64_t*)cdf_buf->data, (const int64_t*)rho_buf->data,
        n, k_thresh, (size_t)rho_buf->dims[2],
        is_rank0, c_is_stack, pack_wire,
        (const int64_t*)meta_buf->data, (size_t)meta_buf->dims[0],
        pack_wire ? NULL : (uint32_t*)out->data,
        pack_wire ? (int64_t*)out->data : NULL);
    if (rc != 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r1 failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_sum_r1_raw_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_sum_r1_ffi_common(cf, 0);
}

XLA_FFI_Error* prix_step_sum_r1_wire_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_sum_r1_ffi_common(cf, 1);
}

static XLA_FFI_Error* prix_unpack_summed_mod_ffi_common(XLA_FFI_CallFrame* cf, int out_is_u32) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 2 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_unpack_summed_mod expects 2 args (stacked, l_ks) and 1 ret");
    }
    const XLA_FFI_Buffer* st = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* lks = (const XLA_FFI_Buffer*)cf->args.args[1];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!st || !lks || !out || st->rank != 2 || lks->rank != 1 || out->rank != 3 ||
        !prix_ffi_is_i64(st->dtype) || lks->dtype != XLA_FFI_DataType_S64 ||
        (out_is_u32 && out->dtype != XLA_FFI_DataType_U32) ||
        (!out_is_u32 && !prix_ffi_is_i64(out->dtype))) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_unpack_summed_mod invalid buffer ranks/dtypes");
    }
    size_t batch = (size_t)out->dims[0];
    size_t n_slots = (size_t)out->dims[1];
    size_t n_inner = (size_t)out->dims[2];
    if ((size_t)lks->dims[0] != n_slots) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_unpack_summed_mod n_slots mismatch");
    }
    if (batch == 0 || n_inner == 0 || n_slots == 0) return NULL;
    if (!st->data || !lks->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_unpack_summed_mod null buffer data");
    }
    int rc = prix_unpack_summed_mod(
        (const uint64_t*)st->data, (size_t)st->dims[0], (size_t)st->dims[1],
        batch, n_inner, (const int64_t*)lks->data, n_slots,
        out_is_u32 ? (uint32_t*)out->data : NULL,
        out_is_u32 ? NULL : (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_unpack_summed_mod failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_unpack_summed_mod_u32_ffi(XLA_FFI_CallFrame* cf) {
    return prix_unpack_summed_mod_ffi_common(cf, 1);
}

XLA_FFI_Error* prix_unpack_summed_mod_i64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_unpack_summed_mod_ffi_common(cf, 0);
}

static inline int prix_ffi_s_is_u32(XLA_FFI_DataType dt) {
    return dt == XLA_FFI_DataType_U32 || dt == XLA_FFI_DataType_S32;
}

static inline int prix_ffi_valid_s_dtype(XLA_FFI_DataType dt) {
    return dt == XLA_FFI_DataType_U32 || dt == XLA_FFI_DataType_S32 ||
           dt == XLA_FFI_DataType_S64 || dt == XLA_FFI_DataType_U64;
}

XLA_FFI_Error* prix_step_sum_r2_cmp_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* q_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* hq_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* lo_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_b || !s_b || !blk_b || !q_b || !hq_b || !lo_b || !r0_b || !meta_b || !out ||
        c_b->rank != 1 || s_b->rank != 2 || blk_b->rank != 2 || q_b->rank != 1 ||
        hq_b->rank != 0 || lo_b->rank != 0 || r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_valid_s_dtype(s_b->dtype) ||
        !prix_ffi_is_i64(blk_b->dtype) || !prix_ffi_is_i64(q_b->dtype) ||
        !prix_ffi_is_i64(hq_b->dtype) || !prix_ffi_is_i64(lo_b->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !hq_b->data || !lo_b->data || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    if ((size_t)s_b->dims[1] != n || (size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp dim mismatch");
    }
    if (n == 0) return NULL;
    int64_t lut_off_i64 = *(const int64_t*)lo_b->data;
    if (lut_off_i64 < 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp negative lut_offset");
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp invalid layout");
    }
    int has_q = (int)(*(const int64_t*)hq_b->data != 0);
    size_t need_blk = (size_t)lut_off_i64 + (size_t)lay.lut_words;
    if (lay.kind == 0u && !has_q && (size_t)lay.cdf_words + 1u > need_blk) {
        need_blk = (size_t)lay.cdf_words + 1u;
    }
    if ((size_t)s_b->dims[0] != (size_t)lay.M || (size_t)blk_b->dims[0] < need_blk) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp layout dim mismatch");
    }
    if (!c_b->data || !s_b->data || !blk_b->data || !out->data || (has_q && (!q_b->data || (size_t)q_b->dims[0] != n))) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp null data");
    }
    int rc = prix_step_sum_r2_cmp(
        (const int64_t*)c_b->data, s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, has_q ? (const int64_t*)q_b->data : NULL, has_q,
        (uint32_t)lut_off_i64, n, (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0], (int64_t*)out->data);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_cmp failed");
    return NULL;
}

XLA_FFI_Error* prix_step_sum_r2_ars_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 6 || cf->rets.size != 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* sh_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_b || !s_b || !blk_b || !sh_b || !r0_b || !meta_b || !out ||
        c_b->rank != 1 || s_b->rank != 2 || blk_b->rank != 2 || sh_b->rank != 0 ||
        r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_valid_s_dtype(s_b->dtype) ||
        !prix_ffi_is_i64(blk_b->dtype) || !prix_ffi_is_i64(sh_b->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !sh_b->data || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    if ((size_t)s_b->dims[1] != n || (size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s_b->dims[0] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)lay.cdf_words + (size_t)lay.lut_words + 2u) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars layout dim mismatch");
    }
    if (!c_b->data || !s_b->data || !blk_b->data || !out->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars null data");
    }
    int rc = prix_step_sum_r2_ars(
        (const int64_t*)c_b->data, s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, *(const int64_t*)sh_b->data,
        n, (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0], (int64_t*)out->data);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_ars failed");
    return NULL;
}

XLA_FFI_Error* prix_step_tele_eval_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 4 || cf->rets.size != 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_b || !blk_b || !r0_b || !meta_b || !out ||
        c_b->rank != 1 || blk_b->rank != 2 || r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_is_i64(blk_b->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    if ((size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval dim mismatch");
    }
    if (n == 0) return NULL;
    prix_tele_layout_t lay;
    if (prix_parse_tele_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)blk_b->dims[0] < (size_t)(2u + lay.table_words)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval layout dim mismatch");
    }
    if (!c_b->data || !blk_b->data || !out->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval null data");
    }
    int rc = prix_step_tele_eval(
        (const int64_t*)c_b->data,
        (const int64_t*)blk_b->data,
        n,
        (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data,
        (size_t)meta_b->dims[0],
        (int64_t*)out->data);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_eval failed");
    return NULL;
}

XLA_FFI_Error* prix_step_sum_r2_relu_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 2) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* r_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* x_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* hx_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* out_z = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* out_relu = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!c_b || !s_b || !blk_b || !r_b || !x_b || !hx_b || !r0_b || !meta_b || !out_z || !out_relu ||
        c_b->rank != 1 || s_b->rank != 2 || blk_b->rank != 2 || r_b->rank != 1 || x_b->rank != 1 ||
        hx_b->rank != 0 || r0_b->rank != 0 || meta_b->rank != 1 || out_z->rank != 1 || out_relu->rank != 1 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_valid_s_dtype(s_b->dtype) ||
        !prix_ffi_is_i64(blk_b->dtype) || !prix_ffi_is_i64(r_b->dtype) || !prix_ffi_is_i64(x_b->dtype) ||
        !prix_ffi_is_i64(hx_b->dtype) || !prix_ffi_is_i64(r0_b->dtype) ||
        meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out_z->dtype) || !prix_ffi_is_i64(out_relu->dtype) ||
        !hx_b->data || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    if ((size_t)s_b->dims[1] != n || (size_t)blk_b->dims[1] != n || (size_t)r_b->dims[0] != n ||
        (size_t)out_z->dims[0] != n || (size_t)out_relu->dims[0] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s_b->dims[0] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)lay.cdf_words + 2u + 2u * (size_t)lay.lut_words) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu layout dim mismatch");
    }
    int has_x = (int)(*(const int64_t*)hx_b->data != 0);
    if (!c_b->data || !s_b->data || !blk_b->data || !r_b->data || !out_z->data || !out_relu->data ||
        (has_x && (!x_b->data || (size_t)x_b->dims[0] != n))) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu null data");
    }
    int rc = prix_step_sum_r2_relu(
        (const int64_t*)c_b->data, s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, (const int64_t*)r_b->data,
        has_x ? (const int64_t*)x_b->data : NULL, has_x,
        n, (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)out_z->data, (int64_t*)out_relu->data);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_relu failed");
    return NULL;
}

XLA_FFI_Error* prix_step_sum_r2_multi_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 7 || cf->rets.size != 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* off_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* st_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_b || !off_b || !s_b || !blk_b || !st_b || !r0_b || !meta_b || !out ||
        off_b->rank != 1 || s_b->rank != 3 || blk_b->rank != 2 || st_b->rank != 0 ||
        r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 2 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_is_i64(off_b->dtype) ||
        !prix_ffi_valid_s_dtype(s_b->dtype) || !prix_ffi_is_i64(blk_b->dtype) ||
        !prix_ffi_is_i64(st_b->dtype) || !prix_ffi_is_i64(r0_b->dtype) ||
        meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !st_b->data || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi invalid args");
    }
    int c_is_stack = (int)(*(const int64_t*)st_b->data != 0);
    size_t k_thresh = (size_t)s_b->dims[0];
    size_t n = (size_t)s_b->dims[2];
    if ((c_is_stack && (c_b->rank != 2 || (size_t)c_b->dims[0] != k_thresh || (size_t)c_b->dims[1] != n)) ||
        (!c_is_stack && (c_b->rank != 1 || (size_t)c_b->dims[0] != n || (size_t)off_b->dims[0] != k_thresh)) ||
        (size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != k_thresh || (size_t)out->dims[1] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi dim mismatch");
    }
    if (n == 0 || k_thresh == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi invalid layout");
    }
    size_t need_blk = (size_t)lay.cdf_words + ((lay.kind == 0u) ? 1u : 0u) + k_thresh * (size_t)lay.lut_words;
    if ((size_t)s_b->dims[1] != (size_t)lay.M || (size_t)blk_b->dims[0] < need_blk) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi layout dim mismatch");
    }
    if (!c_b->data || !s_b->data || !blk_b->data || !out->data || (!c_is_stack && !off_b->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi null data");
    }
    int rc = prix_step_sum_r2_multi(
        (const int64_t*)c_b->data, (const int64_t*)off_b->data,
        s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, n, k_thresh,
        (int)(*(const int64_t*)r0_b->data != 0), c_is_stack,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0], (int64_t*)out->data);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_multi failed");
    return NULL;
}

static XLA_FFI_Error* prix_step_sum_r2_gate_ffi_common(XLA_FFI_CallFrame* cf, int with_neg) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const int64_t expected_rets = with_neg ? 3 : 2;
    if (cf->args.size != 7 || cf->rets.size != expected_rets) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate wrong arg count");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* w_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* r_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    XLA_FFI_Buffer* out_z0 = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* out_chk = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* out_neg = with_neg ? (XLA_FFI_Buffer*)cf->rets.rets[2] : NULL;
    if (!c_b || !w_b || !s_b || !blk_b || !r_b || !r0_b || !meta_b || !out_z0 || !out_chk ||
        (with_neg && !out_neg) ||
        c_b->rank != 1 || w_b->rank != 0 || s_b->rank != 3 || blk_b->rank != 2 || r_b->rank != 1 ||
        r0_b->rank != 0 || meta_b->rank != 1 || out_z0->rank != 1 || out_chk->rank != 1 ||
        (with_neg && out_neg->rank != 1) ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_is_i64(w_b->dtype) || !prix_ffi_valid_s_dtype(s_b->dtype) ||
        !prix_ffi_is_i64(blk_b->dtype) || !prix_ffi_is_i64(r_b->dtype) || !prix_ffi_is_i64(r0_b->dtype) ||
        meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out_z0->dtype) || !prix_ffi_is_i64(out_chk->dtype) ||
        (with_neg && !prix_ffi_is_i64(out_neg->dtype)) ||
        !w_b->data || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    if (s_b->dims[0] != 3 || (size_t)s_b->dims[2] != n || (size_t)blk_b->dims[1] != n ||
        (size_t)r_b->dims[0] != n || (size_t)out_z0->dims[0] != n || (size_t)out_chk->dims[0] != n ||
        (with_neg && (size_t)out_neg->dims[0] != n)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u ||
        (size_t)s_b->dims[1] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)lay.cdf_words + (size_t)step_sum_arith_words(&lay, 3u, with_neg)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate layout dim mismatch");
    }
    if (!c_b->data || !s_b->data || !blk_b->data || !r_b->data || !out_z0->data || !out_chk->data ||
        (with_neg && !out_neg->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate null data");
    }
    int rc = prix_step_sum_r2_gate(
        (const int64_t*)c_b->data, s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, (const int64_t*)r_b->data,
        *(const int64_t*)w_b->data, n, (int)(*(const int64_t*)r0_b->data != 0), with_neg,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)out_z0->data, (int64_t*)out_chk->data,
        with_neg ? (int64_t*)out_neg->data : NULL);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_r2_gate failed");
    return NULL;
}

XLA_FFI_Error* prix_step_sum_r2_gate2_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_sum_r2_gate_ffi_common(cf, 0);
}

XLA_FFI_Error* prix_step_sum_r2_gate3_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_sum_r2_gate_ffi_common(cf, 1);
}

XLA_FFI_Error* prix_step_bior2r_finish_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish expects 8 args and 1 ret");
    }
    const XLA_FFI_Buffer* a0_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* dp_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* dq_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* dr_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!a0_b || !dp_b || !dq_b || !dr_b || !s_b || !blk_b || !r0_b || !meta_b || !out ||
        a0_b->rank != 1 || dp_b->rank != 1 || dq_b->rank != 1 || dr_b->rank != 1 ||
        s_b->rank != 2 || blk_b->rank != 2 || r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(a0_b->dtype) || !prix_ffi_is_i64(dp_b->dtype) ||
        !prix_ffi_is_i64(dq_b->dtype) || !prix_ffi_is_i64(dr_b->dtype) ||
        !prix_ffi_valid_s_dtype(s_b->dtype) || !prix_ffi_is_i64(blk_b->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(out->dtype) || !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish invalid args");
    }
    size_t n = (size_t)a0_b->dims[0];
    if ((size_t)dp_b->dims[0] != n || (size_t)dq_b->dims[0] != n || (size_t)dr_b->dims[0] != n ||
        (size_t)s_b->dims[1] != n || (size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish dim mismatch");
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s_b->dims[0] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)(lay.cdf_words + 3u * lay.lut_words + 3u)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish layout mismatch");
    }
    if (n == 0) return NULL;
    if (!a0_b->data || !dp_b->data || !dq_b->data || !dr_b->data || !s_b->data || !blk_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish null data");
    }
    int rc = prix_step_bior2r_finish(
        (const int64_t*)a0_b->data, (const int64_t*)dp_b->data,
        (const int64_t*)dq_b->data, (const int64_t*)dr_b->data,
        s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, n, (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0], (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_bior2r_finish failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_y0_finish_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 10 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish expects 10 args and 1 ret");
    }
    const XLA_FFI_Buffer* cf_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* off_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* da_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* db_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* dx_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* x_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* flg_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[9];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!cf_b || !off_b || !da_b || !db_b || !dx_b || !x_b || !s_b || !blk_b || !flg_b || !meta_b || !out ||
        cf_b->rank != 1 || off_b->rank != 1 || da_b->rank != 1 || db_b->rank != 1 ||
        dx_b->rank != 1 || x_b->rank != 1 || s_b->rank != 3 || blk_b->rank != 2 ||
        flg_b->rank != 1 || flg_b->dims[0] != 5 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(cf_b->dtype) || !prix_ffi_is_i64(off_b->dtype) ||
        !prix_ffi_is_i64(da_b->dtype) || !prix_ffi_is_i64(db_b->dtype) ||
        !prix_ffi_is_i64(dx_b->dtype) || !prix_ffi_is_i64(x_b->dtype) ||
        !prix_ffi_valid_s_dtype(s_b->dtype) || !prix_ffi_is_i64(blk_b->dtype) ||
        !prix_ffi_is_i64(flg_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(out->dtype) || !flg_b->data || !meta_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish invalid args");
    }
    const int64_t* flags = (const int64_t*)flg_b->data;
    int is_rank0 = (int)(flags[0] != 0);
    int one_sided = (int)(flags[1] != 0);
    int with_x_mask = (int)(flags[2] != 0);
    int left_neg_one = (int)(flags[3] != 0);
    int out_prec = (int)flags[4];
    size_t k_cmp = one_sided ? 1u : 2u;
    size_t n = (size_t)cf_b->dims[0];
    if ((size_t)off_b->dims[0] != k_cmp || (size_t)da_b->dims[0] != n || (size_t)db_b->dims[0] != n ||
        (size_t)dx_b->dims[0] != n || (size_t)x_b->dims[0] != n || (size_t)s_b->dims[0] != k_cmp ||
        (size_t)s_b->dims[2] != n || (size_t)blk_b->dims[1] != n || (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish dim mismatch");
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s_b->dims[1] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)(lay.cdf_words + (with_x_mask ? 7u : 5u) + 3u * k_cmp * lay.lut_words)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish layout mismatch");
    }
    if (n == 0) return NULL;
    if (!cf_b->data || !off_b->data || !da_b->data || !db_b->data || !dx_b->data ||
        !x_b->data || !s_b->data || !blk_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish null data");
    }
    int rc = prix_step_y0_finish(
        (const int64_t*)cf_b->data, (const int64_t*)off_b->data,
        (const int64_t*)da_b->data, (const int64_t*)db_b->data,
        (const int64_t*)dx_b->data, (const int64_t*)x_b->data,
        s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, n, k_cmp,
        is_rank0, one_sided, with_x_mask, left_neg_one, out_prec,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0], (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_y0_finish failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_f2_xor_bits_packed_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 5 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed expects 5 args and 1 ret");
    }
    const XLA_FFI_Buffer* c6_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* s6_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* lut_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c6_b || !s6_b || !lut_b || !r0_b || !meta_b || !out ||
        c6_b->rank != 2 || s6_b->rank != 3 || lut_b->rank != 3 ||
        r0_b->rank != 0 || meta_b->rank != 1 || out->rank != 1 ||
        c6_b->dims[0] != 6 || s6_b->dims[0] != 6 || lut_b->dims[0] != 6 ||
        !prix_ffi_is_i64(c6_b->dtype) || !prix_ffi_valid_s_dtype(s6_b->dtype) ||
        !prix_ffi_is_i64(lut_b->dtype) || !prix_ffi_is_i64(r0_b->dtype) ||
        meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !r0_b->data || !meta_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed invalid args");
    }
    size_t n = (size_t)c6_b->dims[1];
    size_t f2_w = (size_t)lut_b->dims[1];
    size_t expect_words = (6u * n + 63u) / 64u;
    if ((size_t)s6_b->dims[2] != n || (size_t)lut_b->dims[2] != n ||
        (size_t)out->dims[0] != expect_words) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed dim mismatch");
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s6_b->dims[1] != (size_t)lay.M) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed layout mismatch");
    }
    if (n == 0) return NULL;
    if (!c6_b->data || !s6_b->data || !lut_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed null data");
    }
    int rc = prix_step_f2_xor_bits_packed(
        (const int64_t*)c6_b->data, s6_b->data, prix_ffi_s_is_u32(s6_b->dtype),
        (const int64_t*)lut_b->data, n, f2_w,
        (int)(*(const int64_t*)r0_b->data != 0),
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_f2_xor_bits_packed failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_spline_f2_r2_wire_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 6 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire expects 6 args and 1 ret");
    }
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* tau_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* f2_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!c_b || !tau_b || !s_b || !f2_b || !fl_b || !meta_b || !out ||
        c_b->rank != 1 || tau_b->rank != 1 || s_b->rank != 3 ||
        f2_b->rank != 2 || fl_b->rank != 1 || fl_b->dims[0] != 4 ||
        meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(c_b->dtype) || !prix_ffi_is_i64(tau_b->dtype) ||
        !prix_ffi_valid_s_dtype(s_b->dtype) || !prix_ffi_is_i64(f2_b->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(out->dtype) || !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire invalid args");
    }
    size_t n = (size_t)c_b->dims[0];
    size_t k_t = (size_t)tau_b->dims[0];
    size_t n_f2w = (size_t)f2_b->dims[0];
    const int64_t* fl = (const int64_t*)fl_b->data;
    uint32_t f2_bits = (uint32_t)fl[0];
    uint32_t f2_w1 = (uint32_t)fl[1];
    uint32_t per_w = (uint32_t)fl[2];
    int is_rank0 = (int)(fl[3] != 0);
    if ((size_t)s_b->dims[0] != k_t || (size_t)s_b->dims[2] != n ||
        (size_t)f2_b->dims[1] != n || k_t == 0u ||
        (size_t)out->dims[0] != (k_t * n + 63u) / 64u) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u || (size_t)s_b->dims[1] != (size_t)lay.M) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire layout dim mismatch");
    }
    if (!c_b->data || !tau_b->data || !s_b->data || !f2_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire null data");
    }
    int rc = prix_step_spline_f2_r2_wire(
        (const int64_t*)c_b->data, (const int64_t*)tau_b->data,
        s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)f2_b->data, n, k_t, f2_bits, f2_w1, per_w, n_f2w,
        is_rank0, (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_r2_wire failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_spline_f2_assemble_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 9 || cf->rets.size != 2) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_assemble expects 9 args and 2 rets");
    }
    const XLA_FFI_Buffer* x_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* r_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* m_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* rm_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* zp_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* da0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* da1_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    XLA_FFI_Buffer* y_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* dy_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!x_b || !c_b || !r_b || !m_b || !rm_b || !zp_b || !da0_b || !da1_b ||
        !fl_b || !y_out || !dy_out ||
        x_b->rank != 1 || c_b->rank != 1 || r_b->rank != 1 ||
        m_b->rank != 2 || rm_b->rank != 2 || zp_b->rank != 1 ||
        da0_b->rank != 1 || da1_b->rank != 1 || fl_b->rank != 1 || fl_b->dims[0] != 4 ||
        y_out->rank != 1 || dy_out->rank != 1 ||
        !prix_ffi_is_i64(x_b->dtype) || !prix_ffi_is_i64(c_b->dtype) ||
        !prix_ffi_is_i64(r_b->dtype) || !prix_ffi_is_i64(m_b->dtype) ||
        !prix_ffi_is_i64(rm_b->dtype) || !prix_ffi_is_i64(zp_b->dtype) ||
        !prix_ffi_is_i64(da0_b->dtype) || !prix_ffi_is_i64(da1_b->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(y_out->dtype) ||
        !prix_ffi_is_i64(dy_out->dtype) || !fl_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_assemble invalid args");
    }
    const int64_t* fl = (const int64_t*)fl_b->data;
    int64_t al0 = fl[0];
    int64_t al1 = fl[1];
    int is_rank0 = (int)(fl[2] != 0);
    int return_deriv = (int)(fl[3] != 0);
    size_t n = (size_t)x_b->dims[0];
    size_t k_t = (size_t)da0_b->dims[0];
    if ((size_t)c_b->dims[0] != n || (size_t)r_b->dims[0] != n ||
        (size_t)m_b->dims[0] != k_t || (size_t)m_b->dims[1] != n ||
        (size_t)rm_b->dims[0] != k_t || (size_t)rm_b->dims[1] != n ||
        (size_t)da1_b->dims[0] != k_t || k_t == 0u ||
        (size_t)zp_b->dims[0] < (k_t * n + 63u) / 64u ||
        (size_t)y_out->dims[0] != n ||
        (size_t)dy_out->dims[0] != (return_deriv ? n : 0u)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_assemble dim mismatch");
    }
    if (n == 0) return NULL;
    if (!x_b->data || !c_b->data || !r_b->data || !m_b->data || !rm_b->data ||
        !zp_b->data || !da0_b->data || !da1_b->data || !y_out->data ||
        (return_deriv && !dy_out->data)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_assemble null data");
    }
    int rc = prix_step_spline_f2_assemble(
        (const int64_t*)x_b->data, (const int64_t*)c_b->data,
        (const int64_t*)r_b->data, (const int64_t*)m_b->data,
        (const int64_t*)rm_b->data, (const int64_t*)zp_b->data,
        (const int64_t*)da0_b->data, (const int64_t*)da1_b->data,
        n, k_t, al0, al1, is_rank0, return_deriv,
        (int64_t*)y_out->data, return_deriv ? (int64_t*)dy_out->data : NULL);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_f2_assemble failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_step_spline_2r_assemble_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 13 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble expects 13 args and 1 ret");
    }
    const XLA_FFI_Buffer* ce_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* ci_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* cpl_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* xf_b = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* nr_b = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* bws_b = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* s_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* blk_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* tau_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    const XLA_FFI_Buffer* da0_b = (const XLA_FFI_Buffer*)cf->args.args[9];
    const XLA_FFI_Buffer* da1_b = (const XLA_FFI_Buffer*)cf->args.args[10];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[11];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[12];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!ce_b || !ci_b || !cpl_b || !xf_b || !nr_b || !bws_b || !s_b || !blk_b ||
        !tau_b || !da0_b || !da1_b || !fl_b || !meta_b || !out ||
        ce_b->rank != 1 || ci_b->rank != 1 || cpl_b->rank != 1 || xf_b->rank != 1 ||
        nr_b->rank != 1 || bws_b->rank != 1 || s_b->rank != 3 || blk_b->rank != 2 ||
        tau_b->rank != 1 || da0_b->rank != 1 || da1_b->rank != 1 ||
        fl_b->rank != 1 || fl_b->dims[0] != 4 || meta_b->rank != 1 || out->rank != 1 ||
        !prix_ffi_is_i64(ce_b->dtype) || !prix_ffi_is_i64(ci_b->dtype) ||
        !prix_ffi_is_i64(cpl_b->dtype) || !prix_ffi_is_i64(xf_b->dtype) ||
        !prix_ffi_is_i64(nr_b->dtype) || !prix_ffi_is_i64(bws_b->dtype) ||
        !prix_ffi_valid_s_dtype(s_b->dtype) || !prix_ffi_is_i64(blk_b->dtype) ||
        !prix_ffi_is_i64(tau_b->dtype) || !prix_ffi_is_i64(da0_b->dtype) ||
        !prix_ffi_is_i64(da1_b->dtype) || fl_b->dtype != XLA_FFI_DataType_S64 ||
        meta_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(out->dtype) ||
        !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble invalid args");
    }
    const int64_t* fl = (const int64_t*)fl_b->data;
    uint32_t k_scales = (uint32_t)fl[0];
    int64_t al0 = fl[1];
    int64_t al1 = fl[2];
    int is_rank0 = (int)(fl[3] != 0);
    size_t n = (size_t)ci_b->dims[0];
    size_t k_t = (size_t)tau_b->dims[0];
    if ((k_scales != 2u && k_scales != 3u) || k_t == 0u ||
        (size_t)ce_b->dims[0] != n || (size_t)cpl_b->dims[0] != n ||
        (size_t)xf_b->dims[0] != n || (size_t)nr_b->dims[0] != n ||
        (size_t)bws_b->dims[0] != n || (size_t)s_b->dims[0] != k_t ||
        (size_t)s_b->dims[2] != n || (size_t)blk_b->dims[1] != n ||
        (size_t)da0_b->dims[0] != k_t || (size_t)da1_b->dims[0] != k_t ||
        (size_t)out->dims[0] != n) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble dim mismatch");
    }
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)s_b->dims[1] != (size_t)lay.M ||
        (size_t)blk_b->dims[0] < (size_t)lay.cdf_words + (size_t)k_scales + k_t * (size_t)k_scales * (size_t)lay.lut_words) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble layout mismatch");
    }
    if (n == 0) return NULL;
    if (!ce_b->data || !ci_b->data || !cpl_b->data || !xf_b->data || !nr_b->data ||
        !bws_b->data || !s_b->data || !blk_b->data || !tau_b->data || !da0_b->data ||
        !da1_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble null data");
    }
    int rc = prix_step_spline_2r_assemble(
        (const int64_t*)ce_b->data, (const int64_t*)ci_b->data,
        (const int64_t*)cpl_b->data, (const int64_t*)xf_b->data,
        (const int64_t*)nr_b->data, (const int64_t*)bws_b->data,
        s_b->data, prix_ffi_s_is_u32(s_b->dtype),
        (const int64_t*)blk_b->data, (const int64_t*)tau_b->data,
        (const int64_t*)da0_b->data, (const int64_t*)da1_b->data,
        n, k_t, k_scales, al0, al1, is_rank0,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)out->data);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_step_spline_2r_assemble failed");
    }
    return NULL;
}

static size_t prix_ffi_dtype_bytes(XLA_FFI_DataType dt) {
    switch (dt) {
        case XLA_FFI_DataType_PRED:
        case XLA_FFI_DataType_S8:
        case XLA_FFI_DataType_U8:
            return 1u;
        case XLA_FFI_DataType_S16:
        case XLA_FFI_DataType_U16:
        case XLA_FFI_DataType_F16:
        case XLA_FFI_DataType_BF16:
            return 2u;
        case XLA_FFI_DataType_S32:
        case XLA_FFI_DataType_U32:
        case XLA_FFI_DataType_F32:
            return 4u;
        case XLA_FFI_DataType_S64:
        case XLA_FFI_DataType_U64:
        case XLA_FFI_DataType_F64:
            return 8u;
        default:
            return 0u;
    }
}

XLA_FFI_Error* prix_copy_from_ptr_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 2 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_copy_from_ptr expects 2 args (src_ptr, nbytes) and 1 ret");
    }
    const XLA_FFI_Buffer* ptr_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* nb_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!ptr_b || !nb_b || !out ||
        ptr_b->rank != 0 || nb_b->rank != 0 || out->rank != 1 ||
        !prix_ffi_is_i64(ptr_b->dtype) || !prix_ffi_is_i64(nb_b->dtype) ||
        !ptr_b->data || !nb_b->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_copy_from_ptr invalid args");
    }
    size_t elem_sz = prix_ffi_dtype_bytes(out->dtype);
    uint64_t nbytes_u = *(const uint64_t*)nb_b->data;
    if (elem_sz == 0u || out->dims[0] < 0 ||
        (uint64_t)out->dims[0] > UINT64_MAX / (uint64_t)elem_sz ||
        (uint64_t)out->dims[0] * (uint64_t)elem_sz != nbytes_u) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_copy_from_ptr size mismatch");
    }
    if (nbytes_u == 0ULL) return NULL;
    uint64_t src_addr = *(const uint64_t*)ptr_b->data;
    if (src_addr == 0ULL || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_copy_from_ptr null pointer");
    }
    const uint8_t* src = (const uint8_t*)(uintptr_t)src_addr;
    uint8_t* dst = (uint8_t*)out->data;
    size_t total = (size_t)nbytes_u;
    size_t n_pages = (total + 4095u) >> 12;
    PRIX_PARALLEL_RANGE_BEGIN(_p_beg, _p_end, (ptrdiff_t)n_pages,
                              total >= (1u << 20) && n_pages > 1u) {
        size_t lo = (size_t)_p_beg << 12;
        size_t hi = (size_t)_p_end << 12;
        if (hi > total) hi = total;
        if (lo < hi) memcpy(dst + lo, src + lo, hi - lo);
    } PRIX_PARALLEL_RANGE_END;
    return NULL;
}

XLA_FFI_Error* prix_lut_dot_i64_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 3 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_lut_dot_i64 expects 3 args (oh, z_rev, tbls) and 1 ret");
    }
    const XLA_FFI_Buffer* oh_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* zr_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* tb_b = (const XLA_FFI_Buffer*)cf->args.args[2];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!oh_b || !zr_b || !tb_b || !out ||
        oh_b->rank != 2 || zr_b->rank != 1 || tb_b->rank != 3 || out->rank != 2 ||
        !prix_ffi_is_i64(oh_b->dtype) || !prix_ffi_is_i64(zr_b->dtype) ||
        !prix_ffi_is_i64(tb_b->dtype) || !prix_ffi_is_i64(out->dtype)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_lut_dot_i64 invalid buffer ranks/dtypes");
    }
    size_t n_rows = (size_t)oh_b->dims[0];
    size_t lut_sz = (size_t)oh_b->dims[1];
    size_t k_wins = (size_t)tb_b->dims[0];
    size_t m_tables = (size_t)tb_b->dims[1];
    if ((size_t)zr_b->dims[0] != n_rows || (size_t)tb_b->dims[2] != lut_sz ||
        (size_t)out->dims[0] != m_tables || (size_t)out->dims[1] != n_rows ||
        k_wins == 0 || m_tables == 0 || lut_sz == 0 || (n_rows % k_wins) != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_lut_dot_i64 dimension mismatch");
    }
    if (n_rows == 0) return NULL;
    if (!oh_b->data || !zr_b->data || !tb_b->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_lut_dot_i64 null buffer data");
    }
    int rc = prix_lut_dot_i64(
        (const int64_t*)oh_b->data, (const int64_t*)zr_b->data,
        (const int64_t*)tb_b->data, (int64_t*)out->data,
        n_rows, k_wins, m_tables, lut_sz);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_lut_dot_i64 failed");
    }
    return NULL;
}

static XLA_FFI_Error* prix_f2_embed_xor_dot_ffi_common(XLA_FFI_CallFrame* cf, int is_u32) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 2 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_f2_embed_xor_dot expects 2 args (oh_bits, table) and 1 ret");
    }
    const XLA_FFI_Buffer* oh_b = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* tb_b = (const XLA_FFI_Buffer*)cf->args.args[1];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!oh_b || !tb_b || !out ||
        oh_b->rank != 2 || tb_b->rank != 2 || out->rank != 2 ||
        !prix_ffi_is_i64(oh_b->dtype) ||
        (is_u32 && (tb_b->dtype != XLA_FFI_DataType_U32 || out->dtype != XLA_FFI_DataType_U32)) ||
        (!is_u32 && (!prix_ffi_is_i64(tb_b->dtype) || !prix_ffi_is_i64(out->dtype)))) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_f2_embed_xor_dot invalid buffer ranks/dtypes");
    }
    size_t n_tokens = (size_t)oh_b->dims[0];
    size_t w_v = (size_t)oh_b->dims[1];
    size_t vocab_size = (size_t)tb_b->dims[0];
    size_t embed_dim = (size_t)tb_b->dims[1];
    if ((size_t)out->dims[0] != n_tokens || (size_t)out->dims[1] != embed_dim ||
        w_v != (vocab_size + 63u) / 64u) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_f2_embed_xor_dot dimension mismatch");
    }
    if (n_tokens == 0 || embed_dim == 0) return NULL;
    if (!out->data || (vocab_size > 0 && (!oh_b->data || !tb_b->data))) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_f2_embed_xor_dot null buffer data");
    }
    int rc = is_u32
        ? prix_f2_embed_xor_dot_u32(
            (const uint64_t*)oh_b->data, (const uint32_t*)tb_b->data,
            (uint32_t*)out->data, n_tokens, vocab_size, w_v, embed_dim)
        : prix_f2_embed_xor_dot_u64(
            (const uint64_t*)oh_b->data, (const uint64_t*)tb_b->data,
            (uint64_t*)out->data, n_tokens, vocab_size, w_v, embed_dim);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_f2_embed_xor_dot failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_f2_embed_xor_dot_u32_ffi(XLA_FFI_CallFrame* cf) {
    return prix_f2_embed_xor_dot_ffi_common(cf, 1);
}

XLA_FFI_Error* prix_f2_embed_xor_dot_u64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_f2_embed_xor_dot_ffi_common(cf, 0);
}

static XLA_FFI_Error* prix_ctr_u64_ffi_impl(XLA_FFI_CallFrame* cf, int is_chacha) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const char* name = is_chacha ? "prix_chacha12_ctr_u64" : "prix_aes128_ctr_u64";
    if (cf->args.size != 2 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    const XLA_FFI_Buffer* key = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* off = (const XLA_FFI_Buffer*)cf->args.args[1];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!key || !off || !out || key->rank != 1 || key->dims[0] != 2 || off->rank != 0 ||
        out->rank != 1 || !prix_ffi_is_i64(key->dtype) || !prix_ffi_is_i64(off->dtype) ||
        !prix_ffi_is_i64(out->dtype)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    if (out->dims[0] == 0) return NULL;
    if (!key->data || !off->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    const uint64_t* k = (const uint64_t*)key->data;
    const uint64_t offset = *(const uint64_t*)off->data;
    if (is_chacha) {
        prix_chacha12_ctr_u64(k[0], k[1], offset, (uint64_t*)out->data, (size_t)out->dims[0]);
    } else {
#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))
        prix_aes128_ctr_u64(k[0], k[1], offset, (uint64_t*)out->data, (size_t)out->dims[0]);
#else
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_UNIMPLEMENTED, "AES-NI unsupported");
#endif
    }
    return NULL;
}

static XLA_FFI_Error* prix_ctr_soa_u64_ffi_impl(XLA_FFI_CallFrame* cf, int is_chacha) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const char* name = is_chacha ? "prix_chacha12_ctr_soa_u64" : "prix_aes128_ctr_soa_u64";
    if (cf->args.size != 4 || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    const XLA_FFI_Buffer* key = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* base = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* row0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* n_rows = (const XLA_FFI_Buffer*)cf->args.args[3];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!key || !base || !row0 || !n_rows || !out || key->rank != 1 || key->dims[0] != 2 ||
        base->rank != 0 || row0->rank != 0 || n_rows->rank != 0 || out->rank != 2 ||
        !prix_ffi_is_i64(key->dtype) || !prix_ffi_is_i64(base->dtype) ||
        !prix_ffi_is_i64(row0->dtype) || !prix_ffi_is_i64(n_rows->dtype) ||
        !prix_ffi_is_i64(out->dtype)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    if (out->dims[0] == 0 || out->dims[1] == 0) return NULL;
    if (!key->data || !base->data || !row0->data || !n_rows->data || !out->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, name);
    }
    const uint64_t* k = (const uint64_t*)key->data;
    if (is_chacha) {
        prix_chacha12_ctr_soa_u64(
            k[0], k[1], *(const uint64_t*)base->data, *(const uint64_t*)n_rows->data,
            *(const uint64_t*)row0->data, (uint64_t*)out->data, (size_t)out->dims[0],
            (size_t)out->dims[1]);
    } else {
#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))
        prix_aes128_ctr_soa_u64(
            k[0], k[1], *(const uint64_t*)base->data, *(const uint64_t*)n_rows->data,
            *(const uint64_t*)row0->data, (uint64_t*)out->data, (size_t)out->dims[0],
            (size_t)out->dims[1]);
#else
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_UNIMPLEMENTED, "AES-NI unsupported");
#endif
    }
    return NULL;
}

XLA_FFI_Error* prix_chacha12_ctr_u64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_ctr_u64_ffi_impl(cf, 1);
}

XLA_FFI_Error* prix_chacha12_ctr_soa_u64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_ctr_soa_u64_ffi_impl(cf, 1);
}

#if (defined(__x86_64__) || defined(_M_X64)) || (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO))

XLA_FFI_Error* prix_aes128_ctr_u64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_ctr_u64_ffi_impl(cf, 0);
}

XLA_FFI_Error* prix_aes128_ctr_soa_u64_ffi(XLA_FFI_CallFrame* cf) {
    return prix_ctr_soa_u64_ffi_impl(cf, 0);
}

XLA_FFI_Error* prix_aes128_dcf_gen_arith_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 4 || cf->rets.size != 3) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith expects 4 args and 3 rets");
    }
    const XLA_FFI_Buffer* alpha = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* k0 = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* k1 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* nb_buf = (const XLA_FFI_Buffer*)cf->args.args[3];
    XLA_FFI_Buffer* cw = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* vcw = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* gcw = (XLA_FFI_Buffer*)cf->rets.rets[2];
    if (!alpha || !k0 || !k1 || !nb_buf || !cw || !vcw || !gcw ||
        alpha->rank != 1 || k0->rank != 2 || k1->rank != 2 || nb_buf->rank != 0 ||
        cw->rank != 3 || vcw->rank != 2 || gcw->rank != 2 ||
        !prix_ffi_is_i64(alpha->dtype) || !prix_ffi_is_i64(k0->dtype) ||
        !prix_ffi_is_i64(k1->dtype) || !prix_ffi_is_i64(nb_buf->dtype) ||
        !prix_ffi_is_i64(cw->dtype) || !prix_ffi_is_i64(vcw->dtype) ||
        !prix_ffi_is_i64(gcw->dtype) || !nb_buf->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith invalid buffer ranks/dtypes");
    }
    int64_t nbits_i64 = *(const int64_t*)nb_buf->data;
    if (nbits_i64 < 1 || nbits_i64 > 64) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith nbits out of range [1, 64]");
    }
    int nbits = (int)nbits_i64;
    size_t n = (size_t)alpha->dims[0];
    int64_t cw_lvls = (nbits > 3) ? (nbits - 3) : 0;
    if (k0->dims[0] != 2 || (size_t)k0->dims[1] != n ||
        k1->dims[0] != 2 || (size_t)k1->dims[1] != n ||
        cw->dims[0] != cw_lvls || cw->dims[1] != 2 || (size_t)cw->dims[2] != n ||
        vcw->dims[0] != cw_lvls || (size_t)vcw->dims[1] != n ||
        gcw->dims[0] != 8 || (size_t)gcw->dims[1] != n) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith buffer dimension mismatch");
    }
    if (n == 0) return NULL;
    if (!alpha->data || !k0->data || !k1->data || !gcw->data ||
        (cw_lvls > 0 && (!cw->data || !vcw->data))) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith null buffer data");
    }
    int rc = prix_aes128_dcf_gen_arith(
        (const uint64_t*)alpha->data, (const uint64_t*)k0->data,
        (const uint64_t*)k1->data,
        cw_lvls > 0 ? (uint64_t*)cw->data : NULL,
        cw_lvls > 0 ? (int64_t*)vcw->data : NULL,
        (int64_t*)gcw->data, n, nbits);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_gen_arith failed");
    }
    return NULL;
}

static XLA_FFI_Error* prix_aes128_dcf_eval_ffi_common(XLA_FFI_CallFrame* cf, int trunc_mode) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const size_t n_extra = (size_t)trunc_mode;
    const int64_t expected_args = 7 + (int64_t)trunc_mode;
    if (cf->args.size != expected_args || cf->rets.size != 1) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi wrong argument count");
    }
    const XLA_FFI_Buffer* x = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* r_hi = (trunc_mode >= 1) ? (const XLA_FFI_Buffer*)cf->args.args[1] : NULL;
    const XLA_FFI_Buffer* msb_r = (trunc_mode == 2) ? (const XLA_FFI_Buffer*)cf->args.args[2] : NULL;
    const XLA_FFI_Buffer* s_init = (const XLA_FFI_Buffer*)cf->args.args[1 + n_extra];
    const XLA_FFI_Buffer* cw = (const XLA_FFI_Buffer*)cf->args.args[2 + n_extra];
    const XLA_FFI_Buffer* vcw = (const XLA_FFI_Buffer*)cf->args.args[3 + n_extra];
    const XLA_FFI_Buffer* gcw = (const XLA_FFI_Buffer*)cf->args.args[4 + n_extra];
    const XLA_FFI_Buffer* pid_buf = (const XLA_FFI_Buffer*)cf->args.args[5 + n_extra];
    const XLA_FFI_Buffer* nb_buf = (const XLA_FFI_Buffer*)cf->args.args[6 + n_extra];
    XLA_FFI_Buffer* out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!x || !s_init || !cw || !vcw || !gcw || !pid_buf || !nb_buf || !out ||
        (trunc_mode >= 1 && !r_hi) || (trunc_mode == 2 && !msb_r) ||
        x->rank != 1 || s_init->rank != 2 || cw->rank != 3 || vcw->rank != 2 ||
        gcw->rank != 2 || pid_buf->rank != 0 || nb_buf->rank != 0 || out->rank != 1 ||
        !prix_ffi_is_i64(x->dtype) || !prix_ffi_is_i64(s_init->dtype) ||
        !prix_ffi_is_i64(cw->dtype) || !prix_ffi_is_i64(vcw->dtype) ||
        !prix_ffi_is_i64(gcw->dtype) || !prix_ffi_is_i64(pid_buf->dtype) ||
        !prix_ffi_is_i64(nb_buf->dtype) || !prix_ffi_is_i64(out->dtype) ||
        (trunc_mode >= 1 && (r_hi->rank != 1 || !prix_ffi_is_i64(r_hi->dtype))) ||
        (trunc_mode == 2 && (msb_r->rank != 1 || !prix_ffi_is_i64(msb_r->dtype))) ||
        !pid_buf->data || !nb_buf->data) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi invalid buffer ranks/dtypes");
    }
    int64_t nbits_i64 = *(const int64_t*)nb_buf->data;
    int64_t party_i64 = *(const int64_t*)pid_buf->data;
    if (nbits_i64 < 1 || nbits_i64 > 64) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi nbits out of range [1, 64]");
    }
    int nbits = (int)nbits_i64;
    size_t n = (size_t)x->dims[0];
    int64_t cw_lvls = (nbits > 3) ? (nbits - 3) : 0;
    if (s_init->dims[0] != 2 || (size_t)s_init->dims[1] != n ||
        cw->dims[0] != cw_lvls || cw->dims[1] != 2 || (size_t)cw->dims[2] != n ||
        vcw->dims[0] != cw_lvls || (size_t)vcw->dims[1] != n ||
        gcw->dims[0] != 8 || (size_t)gcw->dims[1] != n ||
        (size_t)out->dims[0] != n ||
        (trunc_mode >= 1 && (size_t)r_hi->dims[0] != n) ||
        (trunc_mode == 2 && (size_t)msb_r->dims[0] != n)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi buffer dimension mismatch");
    }
    if (n == 0) return NULL;
    if (!x->data || !s_init->data || !gcw->data || !out->data ||
        (cw_lvls > 0 && (!cw->data || !vcw->data)) ||
        (trunc_mode >= 1 && !r_hi->data) ||
        (trunc_mode == 2 && !msb_r->data)) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi null buffer data");
    }
    int rc = dcf_eval_arith_impl(
        (const uint64_t*)x->data,
        (trunc_mode >= 1) ? (const int64_t*)r_hi->data : NULL,
        (trunc_mode == 2) ? (const int64_t*)msb_r->data : NULL,
        (const uint64_t*)s_init->data,
        cw_lvls > 0 ? (const uint64_t*)cw->data : NULL,
        cw_lvls > 0 ? (const int64_t*)vcw->data : NULL,
        (const int64_t*)gcw->data,
        (int64_t*)out->data,
        n,
        (int)party_i64,
        nbits,
        trunc_mode);
    if (rc != 0) {
        return prix_ffi_make_error(
            cf, XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "prix_aes128_dcf_eval_arith_ffi failed");
    }
    return NULL;
}

XLA_FFI_Error* prix_aes128_dcf_eval_arith_ffi(XLA_FFI_CallFrame* cf) {
    return prix_aes128_dcf_eval_ffi_common(cf, 0);
}

XLA_FFI_Error* prix_aes128_sigma_tr_eval_ffi(XLA_FFI_CallFrame* cf) {
    return prix_aes128_dcf_eval_ffi_common(cf, 1);
}

XLA_FFI_Error* prix_aes128_sigma_ars_eval_ffi(XLA_FFI_CallFrame* cf) {
    return prix_aes128_dcf_eval_ffi_common(cf, 2);
}

XLA_FFI_Error* prix_step_sum_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 11 || cf->rets.size != 3) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* km_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* wn_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    const XLA_FFI_Buffer* prg_b = (const XLA_FFI_Buffer*)cf->args.args[9];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[10];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[2];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !r0_b || !km_b || !wn_b || !prg_b || !meta_b ||
        !r_out || !rho_out || !blk_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        r0_b->rank != 0 || km_b->rank != 0 || wn_b->rank != 0 || prg_b->rank != 0 || meta_b->rank != 1 ||
        r_out->rank != 1 || rho_out->rank != 3 || blk_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || !prix_ffi_is_i64(km_b->dtype) ||
        !prix_ffi_is_i64(wn_b->dtype) || !prix_ffi_is_i64(prg_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(rho_out->dtype) || !prix_ffi_is_i64(blk_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !r0_b->data || !km_b->data || !wn_b->data || !prg_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg invalid args");
    }
    size_t n = (size_t)r_out->dims[0];
    if (n == 0) return NULL;
    int64_t km_i64 = *(const int64_t*)km_b->data;
    if (km_i64 < 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg invalid k_masks");
    }
    size_t k_masks = (size_t)km_i64;
    int with_neg = (int)(*(const int64_t*)wn_b->data != 0);
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg invalid layout");
    }
    size_t exp_packed_n = (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes;
    size_t exp_width = (size_t)lay.cdf_words + (size_t)step_sum_arith_words(&lay, k_masks, with_neg);
    if ((size_t)rho_out->dims[0] != k_masks || (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != exp_packed_n || (size_t)blk_out->dims[0] != exp_width ||
        (size_t)blk_out->dims[1] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg output dim mismatch");
    }
    int is_rank0 = (int)(*(const int64_t*)r0_b->data != 0);
    int prg_id = (int)(*(const int64_t*)prg_b->data);
    if (!r_out->data || !rho_out->data || !blk_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg null data");
    }
    int rc = prix_step_sum_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n, k_masks, with_neg,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)rho_out->data, (int64_t*)blk_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_tele_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 9 || cf->rets.size != 2) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* prg_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !r0_b || !prg_b || !meta_b || !r_out || !blk_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        r0_b->rank != 0 || prg_b->rank != 0 || meta_b->rank != 1 ||
        r_out->rank != 1 || blk_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || !prix_ffi_is_i64(prg_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(blk_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !r0_b->data || !prg_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg invalid args");
    }
    size_t n = (size_t)r_out->dims[0];
    if ((size_t)blk_out->dims[1] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg dim mismatch");
    }
    if (n == 0) return NULL;
    prix_tele_layout_t lay;
    if (prix_parse_tele_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)blk_out->dims[0] < (size_t)(2u + lay.table_words)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg layout dim mismatch");
    }
    int is_rank0 = (int)(*(const int64_t*)r0_b->data != 0);
    int prg_id = (int)(*(const int64_t*)prg_b->data);
    if (!r_out->data || !blk_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg null data");
    }
    int rc = prix_step_tele_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)blk_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_tele_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_one_hot_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 2) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* prg_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* oh_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !r0_b || !prg_b || !r_out || !oh_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        r0_b->rank != 0 || prg_b->rank != 0 || r_out->rank != 1 || oh_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || !prix_ffi_is_i64(prg_b->dtype) ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(oh_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data || !r0_b->data || !prg_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_sim_prg invalid args");
    }
    size_t n_elem = (size_t)oh_out->dims[0];
    size_t lut_sz = (size_t)oh_out->dims[1];
    if ((size_t)r_out->dims[0] != n_elem) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_sim_prg dim mismatch");
    }
    if (n_elem == 0 || lut_sz == 0) return NULL;
    int is_rank0 = (int)(*(const int64_t*)r0_b->data != 0);
    int prg_id = (int)(*(const int64_t*)prg_b->data);
    if (!r_out->data || !oh_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_sim_prg null data");
    }
    int rc = prix_one_hot_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n_elem, lut_sz,
        (int64_t*)r_out->data, (int64_t*)oh_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_radix4_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 9 || cf->rets.size != 6) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* r0_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* prg_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[8];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* cdf_out = (XLA_FFI_Buffer*)cf->rets.rets[2];
    XLA_FFI_Buffer* f2_out = (XLA_FFI_Buffer*)cf->rets.rets[3];
    XLA_FFI_Buffer* e7_out = (XLA_FFI_Buffer*)cf->rets.rets[4];
    XLA_FFI_Buffer* re7_out = (XLA_FFI_Buffer*)cf->rets.rets[5];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !r0_b || !prg_b || !meta_b ||
        !r_out || !rho_out || !cdf_out || !f2_out || !e7_out || !re7_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        r0_b->rank != 0 || prg_b->rank != 0 || meta_b->rank != 1 ||
        r_out->rank != 2 || rho_out->rank != 3 || cdf_out->rank != 2 ||
        f2_out->rank != 3 || e7_out->rank != 3 || re7_out->rank != 3 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        !prix_ffi_is_i64(r0_b->dtype) || !prix_ffi_is_i64(prg_b->dtype) || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(rho_out->dtype) ||
        !prix_ffi_is_i64(cdf_out->dtype) || !prix_ffi_is_i64(f2_out->dtype) ||
        !prix_ffi_is_i64(e7_out->dtype) || !prix_ffi_is_i64(re7_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !r0_b->data || !prg_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg invalid args");
    }
    size_t n = (size_t)r_out->dims[1];
    size_t f2_w = (size_t)f2_out->dims[1];
    if (r_out->dims[0] != 3 || f2_out->dims[0] != 6 || (size_t)f2_out->dims[2] != n ||
        (size_t)cdf_out->dims[1] != 6u * n ||
        e7_out->dims[0] != 3 || e7_out->dims[1] != 7 || (size_t)e7_out->dims[2] != n ||
        re7_out->dims[0] != 3 || re7_out->dims[1] != 7 || (size_t)re7_out->dims[2] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u ||
        (size_t)cdf_out->dims[0] < (size_t)lay.cdf_words ||
        rho_out->dims[0] != 1 ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (6u * n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg layout dim mismatch");
    }
    int is_rank0 = (int)(*(const int64_t*)r0_b->data != 0);
    int prg_id = (int)(*(const int64_t*)prg_b->data);
    if (!r_out->data || !rho_out->data || !cdf_out->data || !f2_out->data ||
        !e7_out->data || !re7_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg null data");
    }
    int rc = prix_step_radix4_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n, f2_w,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)rho_out->data, (int64_t*)cdf_out->data,
        (int64_t*)f2_out->data, (int64_t*)e7_out->data, (int64_t*)re7_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_radix4_sim_prg failed");
    return NULL;
}

static XLA_FFI_Error* prix_step_y0_gate_sim_prg_ffi_common(XLA_FFI_CallFrame* cf, int expect_sin) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const int64_t want_rets = expect_sin ? 7 : 5;
    if (cf->args.size != 8 || cf->rets.size != want_rets) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* e_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* u_out = (XLA_FFI_Buffer*)cf->rets.rets[2];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[3];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[4];
    XLA_FFI_Buffer* rm_out = expect_sin ? (XLA_FFI_Buffer*)cf->rets.rets[5] : NULL;
    XLA_FFI_Buffer* bw_out = expect_sin ? (XLA_FFI_Buffer*)cf->rets.rets[6] : NULL;
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !fl_b || !meta_b ||
        !r_out || !e_out || !u_out || !rho_out || !blk_out ||
        (expect_sin && (!rm_out || !bw_out)) ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 6 || meta_b->rank != 1 ||
        r_out->rank != 1 || e_out->rank != 2 || u_out->rank != 2 ||
        rho_out->rank != 3 || blk_out->rank != 2 ||
        (expect_sin && (rm_out->rank != 1 || bw_out->rank != 1)) ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(e_out->dtype) ||
        !prix_ffi_is_i64(u_out->dtype) || !prix_ffi_is_i64(rho_out->dtype) ||
        !prix_ffi_is_i64(blk_out->dtype) ||
        (expect_sin && (!prix_ffi_is_i64(rm_out->dtype) || !prix_ffi_is_i64(bw_out->dtype))) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg invalid args");
    }
    const int64_t* fl = (const int64_t*)fl_b->data;
    if (fl[1] < 0 || fl[2] <= 0 || fl[3] < 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg invalid flags");
    }
    int is_rank0 = (int)(fl[0] != 0);
    uint32_t j_bits = (uint32_t)fl[1];
    size_t k_cmp = (size_t)fl[2];
    uint32_t s_in = (uint32_t)fl[3];
    int with_x_mask = (int)(fl[4] != 0);
    int prg_id = (int)fl[5];
    if ((expect_sin && s_in == 0u) || (!expect_sin && s_in > 0u)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg s_in mismatch");
    }
    size_t n = (size_t)r_out->dims[0];
    size_t lut_sz = (size_t)e_out->dims[1];
    size_t exp_u = with_x_mask ? 3u : 2u;
    if ((size_t)e_out->dims[0] != n ||
        (size_t)u_out->dims[0] != exp_u || (size_t)u_out->dims[1] != n ||
        (size_t)rho_out->dims[0] != k_cmp || (size_t)blk_out->dims[1] != n ||
        (expect_sin && ((size_t)rm_out->dims[0] != n || (size_t)bw_out->dims[0] != n))) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg dim mismatch");
    }
    if (n == 0 || lut_sz == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes ||
        (size_t)blk_out->dims[0] < (size_t)(lay.cdf_words + (with_x_mask ? 7u : 5u) + (uint32_t)(3u * k_cmp) * lay.lut_words)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg layout dim mismatch");
    }
    if (!r_out->data || !e_out->data || !u_out->data || !rho_out->data || !blk_out->data ||
        (is_rank0 && !s_loc->data) ||
        (expect_sin && (!rm_out->data || !bw_out->data))) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg null data");
    }
    int rc = prix_step_y0_gate_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n, lut_sz, j_bits, k_cmp, s_in, with_x_mask,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)e_out->data, (int64_t*)u_out->data,
        (int64_t*)rho_out->data, (int64_t*)blk_out->data,
        expect_sin ? (int64_t*)rm_out->data : NULL,
        expect_sin ? (int64_t*)bw_out->data : NULL, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_y0_gate_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_y0_gate_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_y0_gate_sim_prg_ffi_common(cf, 0);
}

XLA_FFI_Error* prix_step_y0_gate_sim_prg_sin_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_y0_gate_sim_prg_ffi_common(cf, 1);
}

XLA_FFI_Error* prix_one_hot_shifted_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 7 || cf->rets.size != 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_shifted_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    XLA_FFI_Buffer* e_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !fl_b || !e_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 3 || e_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || !prix_ffi_is_i64(e_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data || !fl_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_shifted_sim_prg invalid args");
    }
    size_t n_elem = (size_t)e_out->dims[0];
    size_t lut_sz = (size_t)e_out->dims[1];
    if (n_elem == 0 || lut_sz == 0) return NULL;
    const int64_t* fl = (const int64_t*)fl_b->data;
    int is_rank0 = (int)(fl[0] != 0);
    uint32_t j_shift = (uint32_t)fl[1];
    int prg_id = (int)fl[2];
    if (!e_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_shifted_sim_prg null data");
    }
    int rc = prix_one_hot_shifted_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n_elem, lut_sz, j_shift, (int64_t*)e_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_one_hot_shifted_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_bior2r_borrow_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 12 || cf->rets.size != 2) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* cr_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* cu_loc = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* crho_loc = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* crho0 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* cblk0 = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* crho1 = (const XLA_FFI_Buffer*)cf->args.args[8];
    const XLA_FFI_Buffer* cblk1 = (const XLA_FFI_Buffer*)cf->args.args[9];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[10];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[11];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!s_loc || !cr_loc || !cu_loc || !crho_loc || !s0 || !crho0 || !cblk0 ||
        !s1 || !crho1 || !cblk1 || !fl_b || !meta_b || !rho_out || !blk_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || cr_loc->rank != 0 || cu_loc->rank != 0 || crho_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || crho0->rank != 0 || cblk0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || crho1->rank != 0 || cblk1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 3 || meta_b->rank != 1 ||
        rho_out->rank != 3 || blk_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(cr_loc->dtype) ||
        !prix_ffi_is_i64(cu_loc->dtype) || !prix_ffi_is_i64(crho_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(crho0->dtype) || !prix_ffi_is_i64(cblk0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(crho1->dtype) || !prix_ffi_is_i64(cblk1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(rho_out->dtype) || !prix_ffi_is_i64(blk_out->dtype) ||
        !cr_loc->data || !cu_loc->data || !crho_loc->data || !s0->data || !crho0->data || !cblk0->data ||
        !s1->data || !crho1->data || !cblk1->data || !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg invalid args");
    }
    size_t n = (size_t)blk_out->dims[1];
    if (n == 0) return NULL;
    const int64_t* fl = (const int64_t*)fl_b->data;
    if (fl[1] < 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg invalid flags");
    }
    int is_rank0 = (int)(fl[0] != 0);
    uint32_t j_bits = (uint32_t)fl[1];
    int prg_id = (int)fl[2];
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)blk_out->dims[0] < (size_t)(lay.cdf_words + 3u * lay.lut_words + 3u) ||
        rho_out->dims[0] != 1 ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg layout dim mismatch");
    }
    if (!rho_out->data || !blk_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg null data");
    }
    int rc = prix_step_bior2r_borrow_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)cr_loc->data,
        *(const uint64_t*)cu_loc->data, *(const uint64_t*)crho_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)crho0->data, *(const uint64_t*)cblk0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)crho1->data, *(const uint64_t*)cblk1->data,
        is_rank0, n, j_bits,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)rho_out->data, (int64_t*)blk_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_bior2r_borrow_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_sum_split_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 11 || cf->rets.size != 2) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* cr_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* crho_loc = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* crho0 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* cblk0 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* crho1 = (const XLA_FFI_Buffer*)cf->args.args[7];
    const XLA_FFI_Buffer* cblk1 = (const XLA_FFI_Buffer*)cf->args.args[8];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[9];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[10];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    if (!s_loc || !cr_loc || !crho_loc || !s0 || !crho0 || !cblk0 ||
        !s1 || !crho1 || !cblk1 || !fl_b || !meta_b || !rho_out || !blk_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || cr_loc->rank != 0 || crho_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || crho0->rank != 0 || cblk0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || crho1->rank != 0 || cblk1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 4 || meta_b->rank != 1 ||
        rho_out->rank != 3 || blk_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(cr_loc->dtype) || !prix_ffi_is_i64(crho_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(crho0->dtype) || !prix_ffi_is_i64(cblk0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(crho1->dtype) || !prix_ffi_is_i64(cblk1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(rho_out->dtype) || !prix_ffi_is_i64(blk_out->dtype) ||
        !cr_loc->data || !crho_loc->data || !s0->data || !crho0->data || !cblk0->data ||
        !s1->data || !crho1->data || !cblk1->data || !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg invalid args");
    }
    size_t n = (size_t)blk_out->dims[1];
    if (n == 0) return NULL;
    const int64_t* fl = (const int64_t*)fl_b->data;
    if (fl[1] < 1) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg invalid k_masks");
    }
    int is_rank0 = (int)(fl[0] != 0);
    size_t k_masks = (size_t)fl[1];
    int with_neg = (int)(fl[2] != 0);
    int prg_id = (int)fl[3];
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        (size_t)blk_out->dims[0] < (size_t)(lay.cdf_words + step_sum_arith_words(&lay, k_masks, with_neg)) ||
        (size_t)rho_out->dims[0] != k_masks ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg layout dim mismatch");
    }
    if (!rho_out->data || !blk_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg null data");
    }
    int rc = prix_step_sum_split_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)cr_loc->data, *(const uint64_t*)crho_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)crho0->data, *(const uint64_t*)cblk0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)crho1->data, *(const uint64_t*)cblk1->data,
        is_rank0, n, k_masks, with_neg,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)rho_out->data, (int64_t*)blk_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_sum_split_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_spline_f2_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    if (cf->args.size != 8 || cf->rets.size != 6) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* cdf_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[2];
    XLA_FFI_Buffer* f2_out = (XLA_FFI_Buffer*)cf->rets.rets[3];
    XLA_FFI_Buffer* m_out = (XLA_FFI_Buffer*)cf->rets.rets[4];
    XLA_FFI_Buffer* rm_out = (XLA_FFI_Buffer*)cf->rets.rets[5];
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !fl_b || !meta_b ||
        !r_out || !cdf_out || !rho_out || !f2_out || !m_out || !rm_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 6 || meta_b->rank != 1 ||
        r_out->rank != 1 || cdf_out->rank != 2 || rho_out->rank != 3 ||
        f2_out->rank != 2 || m_out->rank != 2 || rm_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(cdf_out->dtype) ||
        !prix_ffi_is_i64(rho_out->dtype) || !prix_ffi_is_i64(f2_out->dtype) ||
        !prix_ffi_is_i64(m_out->dtype) || !prix_ffi_is_i64(rm_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg invalid args");
    }
    const int64_t* fl = (const int64_t*)fl_b->data;
    if (fl[1] <= 0 || fl[2] <= 0 || fl[3] <= 0 || fl[4] <= 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg invalid flags");
    }
    int is_rank0 = (int)(fl[0] != 0);
    size_t k_t = (size_t)fl[1];
    uint32_t f2_b = (uint32_t)fl[2];
    uint32_t f2_w1 = (uint32_t)fl[3];
    uint32_t per_w = (uint32_t)fl[4];
    int prg_id = (int)fl[5];
    size_t n = (size_t)r_out->dims[0];
    size_t n_f2w = (size_t)f2_out->dims[0];
    if ((size_t)cdf_out->dims[1] != n || (size_t)f2_out->dims[1] != n ||
        (size_t)m_out->dims[0] != k_t || (size_t)m_out->dims[1] != n ||
        (size_t)rm_out->dims[0] != k_t || (size_t)rm_out->dims[1] != n ||
        (size_t)rho_out->dims[0] != k_t || k_t == 0u) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg dim mismatch");
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u ||
        (size_t)cdf_out->dims[0] < (size_t)lay.cdf_words ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg layout dim mismatch");
    }
    if (!r_out->data || !cdf_out->data || !rho_out->data || !f2_out->data ||
        !m_out->data || !rm_out->data || (is_rank0 && !s_loc->data)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg null data");
    }
    int rc = prix_step_spline_f2_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n, k_t, f2_b, f2_w1, per_w, n_f2w,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)cdf_out->data, (int64_t*)rho_out->data,
        (int64_t*)f2_out->data, (int64_t*)m_out->data, (int64_t*)rm_out->data, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_f2_sim_prg failed");
    return NULL;
}

static XLA_FFI_Error* prix_step_spline_2r_sim_prg_ffi_common(XLA_FFI_CallFrame* cf, int expect_sin) {
    if (prix_ffi_handle_metadata(cf)) return NULL;
    if (cf->stage != XLA_FFI_ExecutionStage_EXECUTE) return NULL;
    const int64_t want_rets = expect_sin ? 5 : 3;
    if (cf->args.size != 8 || cf->rets.size != want_rets) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg wrong arg count");
    }
    const XLA_FFI_Buffer* s_loc = (const XLA_FFI_Buffer*)cf->args.args[0];
    const XLA_FFI_Buffer* c_loc = (const XLA_FFI_Buffer*)cf->args.args[1];
    const XLA_FFI_Buffer* s0 = (const XLA_FFI_Buffer*)cf->args.args[2];
    const XLA_FFI_Buffer* c0 = (const XLA_FFI_Buffer*)cf->args.args[3];
    const XLA_FFI_Buffer* s1 = (const XLA_FFI_Buffer*)cf->args.args[4];
    const XLA_FFI_Buffer* c1 = (const XLA_FFI_Buffer*)cf->args.args[5];
    const XLA_FFI_Buffer* fl_b = (const XLA_FFI_Buffer*)cf->args.args[6];
    const XLA_FFI_Buffer* meta_b = (const XLA_FFI_Buffer*)cf->args.args[7];
    XLA_FFI_Buffer* r_out = (XLA_FFI_Buffer*)cf->rets.rets[0];
    XLA_FFI_Buffer* rho_out = (XLA_FFI_Buffer*)cf->rets.rets[1];
    XLA_FFI_Buffer* blk_out = (XLA_FFI_Buffer*)cf->rets.rets[2];
    XLA_FFI_Buffer* rmask_out = expect_sin ? (XLA_FFI_Buffer*)cf->rets.rets[3] : NULL;
    XLA_FFI_Buffer* bwrap_out = expect_sin ? (XLA_FFI_Buffer*)cf->rets.rets[4] : NULL;
    if (!s_loc || !c_loc || !s0 || !c0 || !s1 || !c1 || !fl_b || !meta_b ||
        !r_out || !rho_out || !blk_out ||
        s_loc->rank != 1 || s_loc->dims[0] != 2 || c_loc->rank != 0 ||
        s0->rank != 1 || s0->dims[0] != 2 || c0->rank != 0 ||
        s1->rank != 1 || s1->dims[0] != 2 || c1->rank != 0 ||
        fl_b->rank != 1 || fl_b->dims[0] != 5 || meta_b->rank != 1 ||
        r_out->rank != 1 || rho_out->rank != 3 || blk_out->rank != 2 ||
        !prix_ffi_is_i64(s_loc->dtype) || !prix_ffi_is_i64(c_loc->dtype) ||
        !prix_ffi_is_i64(s0->dtype) || !prix_ffi_is_i64(c0->dtype) ||
        !prix_ffi_is_i64(s1->dtype) || !prix_ffi_is_i64(c1->dtype) ||
        fl_b->dtype != XLA_FFI_DataType_S64 || meta_b->dtype != XLA_FFI_DataType_S64 ||
        !prix_ffi_is_i64(r_out->dtype) || !prix_ffi_is_i64(rho_out->dtype) || !prix_ffi_is_i64(blk_out->dtype) ||
        !c_loc->data || !s0->data || !c0->data || !s1->data || !c1->data ||
        !fl_b->data || !meta_b->data) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg invalid args");
    }
    const int64_t* fl = (const int64_t*)fl_b->data;
    if (fl[1] < 0 || fl[2] <= 0 || fl[3] < 0) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg invalid flags");
    }
    int is_rank0 = (int)(fl[0] != 0);
    uint32_t shift_idx = (uint32_t)fl[1];
    size_t k_t = (size_t)fl[2];
    uint32_t s_in = (uint32_t)fl[3];
    int prg_id = (int)fl[4];
    if ((s_in > 0u) != (expect_sin != 0) || k_t == 0u) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg s_in mismatch");
    }
    size_t n = (size_t)r_out->dims[0];
    if ((size_t)rho_out->dims[0] != k_t || (size_t)blk_out->dims[1] != n) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg dim mismatch");
    }
    if (expect_sin) {
        if (!rmask_out || !bwrap_out || rmask_out->rank != 1 || bwrap_out->rank != 1 ||
            !prix_ffi_is_i64(rmask_out->dtype) || !prix_ffi_is_i64(bwrap_out->dtype) ||
            (size_t)rmask_out->dims[0] != n || (size_t)bwrap_out->dims[0] != n) {
            return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg sin invalid");
        }
    }
    if (n == 0) return NULL;
    prix_sum_layout_t lay;
    const uint32_t k_scales = (s_in > 0u) ? 3u : 2u;
    if (prix_parse_sum_layout((const int64_t*)meta_b->data, (size_t)meta_b->dims[0], &lay) != 0 ||
        lay.kind != 0u ||
        (size_t)rho_out->dims[1] != (size_t)lay.rho_words ||
        (size_t)rho_out->dims[2] != (n + (size_t)lay.rho_lanes - 1u) / (size_t)lay.rho_lanes ||
        (size_t)blk_out->dims[0] < (size_t)(lay.cdf_words + k_scales + (uint32_t)k_t * k_scales * lay.lut_words)) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg layout dim mismatch");
    }
    if (!r_out->data || !rho_out->data || !blk_out->data || (is_rank0 && !s_loc->data) ||
        (expect_sin && (!rmask_out->data || !bwrap_out->data))) {
        return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg null data");
    }
    int rc = prix_step_spline_2r_sim_prg(
        (const uint64_t*)s_loc->data, *(const uint64_t*)c_loc->data,
        (const uint64_t*)s0->data, *(const uint64_t*)c0->data,
        (const uint64_t*)s1->data, *(const uint64_t*)c1->data,
        is_rank0, n, shift_idx, k_t, s_in,
        (const int64_t*)meta_b->data, (size_t)meta_b->dims[0],
        (int64_t*)r_out->data, (int64_t*)rho_out->data, (int64_t*)blk_out->data,
        expect_sin ? (int64_t*)rmask_out->data : NULL,
        expect_sin ? (int64_t*)bwrap_out->data : NULL, prg_id);
    if (rc != 0) return prix_ffi_make_error(cf, XLA_FFI_Error_Code_INVALID_ARGUMENT, "prix_step_spline_2r_sim_prg failed");
    return NULL;
}

XLA_FFI_Error* prix_step_spline_2r_sim_prg_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_spline_2r_sim_prg_ffi_common(cf, 0);
}

XLA_FFI_Error* prix_step_spline_2r_sim_prg_sin_ffi(XLA_FFI_CallFrame* cf) {
    return prix_step_spline_2r_sim_prg_ffi_common(cf, 1);
}

int prix_aes_has_ffi(void) { return 1; }
#else
int prix_aes_has_ffi(void) { return 0; }
#endif
#else
int prix_cpu_matmul_has_ffi(void) { return 0; }
int prix_aes_has_ffi(void) { return 0; }
#endif

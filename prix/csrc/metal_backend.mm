// Copyright (c) Mehmet Ugurbil.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Native Apple Silicon Metal / MPS + Accelerate (AMX) backend for PriX.
// Compiled on first use into ~/.cache/prix/libprix_metal-*.dylib with:
//   clang++ -O3 -std=c++17 -fPIC -shared -fobjc-arc -ObjC++
//     -framework Metal -framework MetalPerformanceShaders
//     -framework Foundation -framework Accelerate

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kMatmulMaxKFp32 = 512;  // 512 * 128^2 = 2^23 < 2^24 exact FP32
constexpr uint32_t kMatmulMaxK22 = 1u << 11;  // balanced 22b: 2048 * 2^42 = 2^53
constexpr uint32_t kSplineTileBudget = 1u << 19;

inline bool fits_u32(size_t v) { return v <= size_t(UINT32_MAX); }
inline bool fits_i32(size_t v) { return v <= size_t(INT32_MAX); }
inline bool checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}
inline bool checked_mul3(size_t a, size_t b, size_t c, size_t& out) {
    size_t tmp = 0;
    return checked_mul(a, b, tmp) && checked_mul(tmp, c, out);
}
inline bool checked_mul4(size_t a, size_t b, size_t c, size_t d, size_t& out) {
    size_t tmp = 0;
    return checked_mul3(a, b, c, tmp) && checked_mul(tmp, d, out);
}

struct SplitParams {
    uint32_t batch;
    uint32_t rows;
    uint32_t full_cols;
    uint32_t k_start;
    uint32_t k_len;
    uint32_t transpose_slice;
};

struct RecombineParams {
    uint32_t total_elems;
    uint32_t n_terms;
    uint32_t shift_bits;
    uint32_t accumulate;
};

struct GemmU64Params {
    uint32_t B;
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t a_batch_stride;
    uint32_t b_batch_stride;
};

struct Im2Col2DParams {
    uint32_t N;
    uint32_t C_in;
    uint32_t H_in;
    uint32_t W_in;
    uint32_t K_h;
    uint32_t K_w;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_h;
    uint32_t pad_w;
    uint32_t dil_h;
    uint32_t dil_w;
    uint32_t groups;
};

struct Col2Out2DParams {
    uint32_t N;
    uint32_t C_out;
    uint32_t H_out;
    uint32_t W_out;
    uint32_t groups;
};

struct ChaChaStreamParams {
    uint64_t k0;
    uint64_t k1;
    uint64_t offset;
    uint64_t n_u64;
};

struct DpfGenParams {
    uint32_t n;
    uint32_t nbits;
    uint32_t early_term;
    uint32_t rounds;
};

struct DpfEvalParams {
    uint32_t m_queries;
    uint32_t n_elems;
    uint32_t party_id;
    uint32_t nbits;
    uint32_t early_term;
    uint32_t rounds;
};

struct DcfParams {
    uint32_t n;
    uint32_t nbits;
    uint32_t party_id;
    uint32_t rounds;
    uint32_t trunc_mode;
};

struct VdcfParams {
    uint32_t m_queries;
    uint32_t n_elems;
    uint32_t p_width;
    uint32_t party_id;
    uint32_t nbits;
    uint32_t leaf_bits;
    uint32_t rounds;
};

struct SplineParams {
    uint32_t m_starts;
    uint32_t n_elems;
    uint32_t tile_offset;
    uint32_t tile_elems;
    uint32_t p_width;
    uint32_t party_id;
    uint32_t nbits;
    uint32_t leaf_bits;
    uint32_t index_shift;
    uint32_t poly_shift;
    uint32_t poly_nbits;
    uint32_t rounds;
};

struct BfsStepParams {
    uint32_t n_total;
    uint32_t j_offset;
    uint32_t n_chunk;
    uint32_t cur_w;
    uint32_t cw_level;
    uint32_t rounds;
};

struct GrottoParams {
    uint32_t n_total;
    uint32_t j_offset;
    uint32_t n_chunk;
    uint32_t party_id;
    uint32_t J;
    uint32_t j_depth;
    uint32_t out_is_u8;
    uint32_t rounds;
};

struct GrottoWindowParams {
    uint32_t n_total;
    uint32_t j_offset;
    uint32_t n_chunk;
    uint32_t party_id;
    uint32_t nbits;
    uint32_t J;
    uint32_t j_depth;
    uint32_t out_is_u8;
    uint32_t rounds;
};

struct OneHotParams {
    uint32_t n_elems;
    uint32_t party_id;
    uint32_t J;
    uint32_t vocab_size;
    uint32_t rounds;
};

struct MetalContext {
    std::mutex mu;
    std::atomic<pid_t> init_pid{0};
    bool initialized = false;
    bool ok = false;
    std::string init_error;
    std::string device_name;
    uint64_t recommended_max_working_set = 0;
    uint64_t max_buffer_length = 0;
    int unified_memory = 0;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    // Small reusable scratch buffer pool keyed by slot name.
    std::unordered_map<std::string, id<MTLBuffer>> scratch;

    id<MTLComputePipelineState> pipeline(const char* name) {
        auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;
        NSString* fnName = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:fnName];
        if (!fn) return nil;
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return nil;
        pipelines[name] = pso;
        return pso;
    }

    id<MTLBuffer> get_scratch(const char* slot, size_t bytes) {
        size_t need = bytes > 0 ? bytes : 16;
        if (max_buffer_length > 0 && need > max_buffer_length) return nil;
        auto it = scratch.find(slot);
        if (it != scratch.end() && [it->second length] >= need) {
            return it->second;
        }
        if (it != scratch.end()) {
            scratch.erase(it);
        }
        // Round up to 4 KiB page boundary for reuse.
        size_t alloc_sz = (need + 4095) & ~size_t(4095);
        if (alloc_sz < need ||
            (max_buffer_length > 0 && alloc_sz > max_buffer_length)) {
            alloc_sz = need;
        }
        id<MTLBuffer> buf = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (buf) scratch[slot] = buf;
        return buf;
    }

    id<MTLBuffer> upload(const char* slot, const void* src, size_t bytes) {
        id<MTLBuffer> buf = get_scratch(slot, bytes);
        if (!buf) return nil;
        if (bytes > 0 && src != nullptr) {
            memcpy([buf contents], src, bytes);
        }
        return buf;
    }
};

// RAII zeroizer for persistent shared MTLBuffers holding secret FSS root seeds.
struct BufferWiper {
    id<MTLBuffer> buf = nil;
    size_t bytes = 0;
    ~BufferWiper() {
        if (buf && bytes > 0) {
            volatile uint8_t* p = reinterpret_cast<volatile uint8_t*>([buf contents]);
            for (size_t i = 0; i < bytes; ++i) p[i] = 0;
        }
    }
};

MetalContext& ctx() {
    static MetalContext* g_ctx = new MetalContext();
    return *g_ctx;
}

inline void dispatch_1d(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso,
                        size_t n_threads) {
    if (n_threads == 0) return;
    [enc setComputePipelineState:pso];
    NSUInteger w = [pso threadExecutionWidth];
    NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
    NSUInteger tg = w * 8;
    if (tg > max_t) tg = max_t;
    if (tg == 0) tg = 64;
    if (tg > n_threads) tg = n_threads;
    MTLSize grid = MTLSizeMake(n_threads, 1, 1);
    MTLSize group = MTLSizeMake(tg, 1, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
}

int commit_and_wait(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return ([cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -10;
}

// Encodes exact mod-2^64 matmul C = A @ B on GPU buffers inside `cmd`.
// A: (B, M, K) uint64, B_mat: (B, K, N) uint64, C: (B, M, N) uint64.
// `impl`: 0 = auto, 1 = mps_f32, 2 = msl_u64.
int encode_ring_matmul(MetalContext& c,
                       id<MTLCommandBuffer> cmd,
                       id<MTLBuffer> bufA,
                       id<MTLBuffer> bufB,
                       id<MTLBuffer> bufC,
                       uint32_t B,
                       uint32_t M,
                       uint32_t K,
                       uint32_t N,
                       int impl) {
    // `impl`: 0 = auto (native tiled uint64 MSL GEMM/GEMV is ~2x faster than
    // 36x FP32 MPS limbs on Apple Silicon with zero scratch expansion),
    // 1 = mps_f32, 2 = msl_u64.
    const bool use_u64 = (impl != 1);
    if (use_u64) {
        size_t mk_s = 0, kn_s = 0;
        if (!checked_mul(M, K, mk_s) || !checked_mul(K, N, kn_s) ||
            !fits_u32(mk_s) || !fits_u32(kn_s)) {
            return -1;
        }
        GemmU64Params gp{B, M, K, N, uint32_t(mk_s), uint32_t(kn_s)};
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        if (M <= 8) {
            id<MTLComputePipelineState> pso = c.pipeline("ring_gemv_u64");
            if (!pso) { [enc endEncoding]; return -5; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            NSUInteger tgx = 64;
            if (tgx > N) tgx = N;
            MTLSize grid = MTLSizeMake(N, M, B);
            MTLSize group = MTLSizeMake(tgx > 0 ? tgx : 1, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        } else {
            id<MTLComputePipelineState> pso = c.pipeline("ring_gemm_tiled_u64");
            if (!pso) { [enc endEncoding]; return -5; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            MTLSize groups = MTLSizeMake((size_t(N) + 15) / 16, (size_t(M) + 15) / 16, B);
            MTLSize group = MTLSizeMake(16, 16, 1);
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:group];
        }
        [enc endEncoding];
        return 0;
    }

    // Batched 8-bit balanced signed FP32 MPS path (exact for kc <= 512).
    id<MTLComputePipelineState> pso_split = c.pipeline("split_i64_to_8xf32");
    id<MTLComputePipelineState> pso_accum = c.pipeline("accum_diag_f32_to_i64");
    if (!pso_split || !pso_accum) return -5;

    const uint32_t max_kc = (K < kMatmulMaxKFp32) ? K : kMatmulMaxKFp32;
    size_t a_plane_elems = 0, b_plane_elems = 0, c_plane_elems = 0;
    size_t a_f_bytes = 0, b_f_bytes = 0, c_f_bytes = 0;
    if (!checked_mul3(B, M, max_kc, a_plane_elems) ||
        !checked_mul3(B, max_kc, N, b_plane_elems) ||
        !checked_mul3(B, M, N, c_plane_elems) ||
        !fits_u32(a_plane_elems) || !fits_u32(b_plane_elems) || !fits_u32(c_plane_elems) ||
        !checked_mul(a_plane_elems, 8 * sizeof(float), a_f_bytes) ||
        !checked_mul(b_plane_elems, 8 * sizeof(float), b_f_bytes) ||
        !checked_mul(c_plane_elems, 8 * sizeof(float), c_f_bytes)) {
        return -3;
    }

    id<MTLBuffer> bufAf = c.get_scratch("mm_af", a_f_bytes);
    id<MTLBuffer> bufBf = c.get_scratch("mm_bf", b_f_bytes);
    id<MTLBuffer> bufPf = c.get_scratch("mm_pf", c_f_bytes);
    if (!bufAf || !bufBf || !bufPf) return -3;

    for (uint32_t k0 = 0; k0 < K; k0 += kMatmulMaxKFp32) {
        const uint32_t kc = (k0 + kMatmulMaxKFp32 <= K) ? kMatmulMaxKFp32 : (K - k0);
        const size_t cur_a_plane = size_t(B) * M * kc;
        const size_t cur_b_plane = size_t(B) * kc * N;

        // 1. Split A slice and B slice into 8 balanced FP32 digit planes.
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return -6;
            SplitParams spA{B, M, K, k0, kc, 0};
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufAf offset:0 atIndex:1];
            [enc setBytes:&spA length:sizeof(spA) atIndex:2];
            dispatch_1d(enc, pso_split, cur_a_plane);

            SplitParams spB{B, K, N, k0, kc, 1};
            [enc setBuffer:bufB offset:0 atIndex:0];
            [enc setBuffer:bufBf offset:0 atIndex:1];
            [enc setBytes:&spB length:sizeof(spB) atIndex:2];
            dispatch_1d(enc, pso_split, cur_b_plane);
            [enc endEncoding];
        }

        // 2. Diagonal-by-diagonal MPSMatrixMultiplication (at most 8 FP32 matrices in flight).
        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor
            matrixDescriptorWithRows:M
                             columns:kc
                            matrices:B
                            rowBytes:kc * sizeof(float)
                         matrixBytes:size_t(M) * kc * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
            matrixDescriptorWithRows:kc
                             columns:N
                            matrices:B
                            rowBytes:N * sizeof(float)
                         matrixBytes:size_t(kc) * N * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
            matrixDescriptorWithRows:M
                             columns:N
                            matrices:B
                            rowBytes:N * sizeof(float)
                         matrixBytes:size_t(M) * N * sizeof(float)
                            dataType:MPSDataTypeFloat32];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:c.device
             transposeLeft:NO
            transposeRight:NO
                resultRows:M
             resultColumns:N
           interiorColumns:kc
                     alpha:1.0
                      beta:0.0];
        mm.batchStart = 0;
        mm.batchSize = B;

        const size_t a_plane_bytes = cur_a_plane * sizeof(float);
        const size_t b_plane_bytes = cur_b_plane * sizeof(float);
        const size_t c_plane_bytes = c_plane_elems * sizeof(float);

        for (uint32_t s = 0; s < 8; ++s) {
            for (uint32_t i = 0; i <= s; ++i) {
                uint32_t j = s - i;
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:bufAf
                                                             offset:i * a_plane_bytes
                                                         descriptor:descA];
                MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bufBf
                                                             offset:j * b_plane_bytes
                                                         descriptor:descB];
                MPSMatrix* matP = [[MPSMatrix alloc] initWithBuffer:bufPf
                                                             offset:i * c_plane_bytes
                                                         descriptor:descC];
                [mm encodeToCommandBuffer:cmd
                               leftMatrix:matA
                              rightMatrix:matB
                             resultMatrix:matP];
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return -6;
            RecombineParams rp{
                uint32_t(c_plane_elems),
                s + 1u,
                8u * s,
                (k0 == 0 && s == 0) ? 0u : 1u,
            };
            [enc setBuffer:bufPf offset:0 atIndex:0];
            [enc setBuffer:bufC offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            dispatch_1d(enc, pso_accum, c_plane_elems);
            [enc endEncoding];
        }
    }
    return 0;
}

static inline void split_s22_f64(uint64_t u, double& d0, double& d1, double& d2) {
    constexpr uint64_t mask22 = (1ull << 22) - 1ull;
    constexpr uint64_t half22 = 1ull << 21;
    constexpr uint64_t mask20 = (1ull << 20) - 1ull;
    constexpr uint64_t half20 = 1ull << 19;
    int64_t s0 = int64_t((u + half22) & mask22) - int64_t(half22);
    uint64_t u1 = (u - uint64_t(s0)) >> 22;
    int64_t s1 = int64_t((u1 + half22) & mask22) - int64_t(half22);
    uint64_t u2 = (u1 - uint64_t(s1)) >> 22;
    int64_t s2 = int64_t((u2 + half20) & mask20) - int64_t(half20);
    d0 = double(s0);
    d1 = double(s1);
    d2 = double(s2);
}

// CPU Accelerate (AMX) exact 64-bit ring matmul helper for 2D (M, K) @ (K, N).
// Uses 3 signed balanced 22-bit limbs (6 cblas_dgemm calls per K <= 2048 chunk).
void accelerate_matmul_2d(const uint64_t* a, const uint64_t* b, uint64_t* out,
                          size_t M, size_t K, size_t N) {
    const size_t mn = M * N;
    memset(out, 0, mn * sizeof(uint64_t));
    if (M == 0 || K == 0 || N == 0) return;

    std::vector<double> p(mn);
    const size_t max_kc = (K < kMatmulMaxK22) ? K : size_t(kMatmulMaxK22);
    std::vector<double> a_limbs[3], b_limbs[3];
    for (int d = 0; d < 3; ++d) {
        a_limbs[d].resize(M * max_kc);
        b_limbs[d].resize(max_kc * N);
    }
    for (size_t k0 = 0; k0 < K; k0 += kMatmulMaxK22) {
        const size_t kc = (k0 + kMatmulMaxK22 <= K) ? size_t(kMatmulMaxK22) : (K - k0);
        for (size_t m = 0; m < M; ++m) {
            const uint64_t* a_row = a + m * K + k0;
            for (size_t k = 0; k < kc; ++k) {
                size_t idx = m * kc + k;
                split_s22_f64(a_row[k], a_limbs[0][idx], a_limbs[1][idx], a_limbs[2][idx]);
            }
        }
        for (size_t k = 0; k < kc; ++k) {
            const uint64_t* b_row = b + (k0 + k) * N;
            for (size_t n = 0; n < N; ++n) {
                size_t idx = k * N + n;
                split_s22_f64(b_row[n], b_limbs[0][idx], b_limbs[1][idx], b_limbs[2][idx]);
            }
        }
        for (int s = 0; s < 3; ++s) {
            const uint32_t sh = uint32_t(22 * s);
            for (int i = 0; i <= s; ++i) {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            int(M), int(N), int(kc),
                            1.0, a_limbs[i].data(), int(kc),
                            b_limbs[s - i].data(), int(N),
                            0.0, p.data(), int(N));
                for (size_t idx = 0; idx < mn; ++idx) {
                    out[idx] += uint64_t(int64_t(p[idx])) << sh;
                }
            }
        }
    }
}

}  // namespace

extern "C" {

int prix_metal_init(const char* metal_source_utf8) {
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        pid_t cur_pid = getpid();
        pid_t prev_pid = c.init_pid.load(std::memory_order_acquire);
        if (prev_pid != 0 && prev_pid != cur_pid) {
            return -5;
        }
        std::lock_guard<std::mutex> lk(c.mu);
        if (c.initialized) {
            if (c.init_pid.load(std::memory_order_relaxed) != cur_pid) {
                return -5;
            }
            return c.ok ? 0 : -1;
        }
        c.init_pid.store(cur_pid, std::memory_order_release);
        c.initialized = true;
        c.ok = false;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            c.init_error = "no Metal GPU device available";
            return -1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            c.init_error = "failed to create Metal command queue";
            return -2;
        }
        if (!metal_source_utf8 || !metal_source_utf8[0]) {
            c.init_error = "empty Metal shader source";
            return -3;
        }
        NSString* src = [NSString stringWithUTF8String:metal_source_utf8];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            const char* msg = err ? [[err localizedDescription] UTF8String] : nullptr;
            c.init_error = msg ? msg : "MSL compile failed";
            return -4;
        }

        c.device = dev;
        c.queue = q;
        c.library = lib;
        const char* dname = [[dev name] UTF8String];
        c.device_name = dname ? dname : "Metal";
        c.recommended_max_working_set = uint64_t([dev recommendedMaxWorkingSetSize]);
        c.max_buffer_length = uint64_t([dev maxBufferLength]);
        c.unified_memory = [dev hasUnifiedMemory] ? 1 : 0;
        c.ok = true;
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_available(void) {
    MetalContext& c = ctx();
    pid_t prev_pid = c.init_pid.load(std::memory_order_acquire);
    if (prev_pid == 0 || prev_pid != getpid()) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(c.mu);
    return c.ok ? 1 : 0;
}

const char* prix_metal_last_error(void) {
    MetalContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return c.init_error.c_str();
}

const char* prix_metal_device_name(void) {
    MetalContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return c.device_name.c_str();
}

uint64_t prix_metal_working_set_bytes(void) {
    MetalContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return c.recommended_max_working_set;
}

int prix_metal_unified_memory(void) {
    MetalContext& c = ctx();
    std::lock_guard<std::mutex> lk(c.mu);
    return c.unified_memory;
}

int prix_accelerate_int64_matmul(const int64_t* a, const int64_t* b, int64_t* out,
                                 size_t B_a, size_t B_b, size_t M, size_t K, size_t N) {
    if (!a || !b || !out) return -2;
    if (B_a != B_b && B_a != 1 && B_b != 1) return -1;
    if (B_a == 0 || B_b == 0 || M == 0 || N == 0) return 0;
    if (K == 0) {
        size_t B_out = (B_a > B_b) ? B_a : B_b;
        size_t out_bytes = 0;
        if (!checked_mul4(B_out, M, N, sizeof(int64_t), out_bytes)) return -3;
        memset(out, 0, out_bytes);
        return 0;
    }
    try {
        const uint64_t* ua = reinterpret_cast<const uint64_t*>(a);
        const uint64_t* ub = reinterpret_cast<const uint64_t*>(b);
        uint64_t* uo = reinterpret_cast<uint64_t*>(out);
        if (B_b == 1) {
            size_t bm = 0;
            if (!checked_mul(B_a, M, bm) || !fits_i32(bm) || !fits_i32(N) ||
                !fits_i32(K < kMatmulMaxK22 ? K : size_t(kMatmulMaxK22))) {
                return -1;
            }
            accelerate_matmul_2d(ua, ub, uo, bm, K, N);
            return 0;
        }
        if (!fits_i32(M) || !fits_i32(N) ||
            !fits_i32(K < kMatmulMaxK22 ? K : size_t(kMatmulMaxK22))) {
            return -1;
        }
        const size_t B_out = B_b;
        for (size_t bi = 0; bi < B_out; ++bi) {
            const uint64_t* ai = (B_a == 1) ? ua : (ua + bi * M * K);
            const uint64_t* bi_p = ub + bi * K * N;
            accelerate_matmul_2d(ai, bi_p, uo + bi * M * N, M, K, N);
        }
        return 0;
    } catch (...) {
        return -3;
    }
}

int prix_metal_int64_matmul(const int64_t* a, const int64_t* b, int64_t* out,
                            size_t B_a, size_t B_b, size_t M, size_t K, size_t N,
                            int impl) {
    if (!a || !b || !out) return -2;
    if (B_a != B_b && B_a != 1 && B_b != 1) return -1;
    if (B_a == 0 || B_b == 0 || M == 0 || N == 0) return 0;
    if (K == 0) {
        size_t B_out = (B_a > B_b) ? B_a : B_b;
        size_t out_bytes = 0;
        if (!checked_mul4(B_out, M, N, sizeof(int64_t), out_bytes)) return -3;
        memset(out, 0, out_bytes);
        return 0;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;

        size_t eff_B = (B_a > B_b) ? B_a : B_b;
        size_t eff_M = M;
        const bool expand_a = (B_a == 1 && B_b > 1);
        if (B_b == 1) {
            eff_B = 1;
            if (!checked_mul(B_a, M, eff_M)) return -1;
        }
        if (!fits_u32(eff_B) || !fits_u32(eff_M) || !fits_u32(K) || !fits_u32(N)) {
            return -1;
        }

        size_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
        if (!checked_mul4(eff_B, eff_M, K, sizeof(int64_t), a_bytes) ||
            !checked_mul4(eff_B, K, N, sizeof(int64_t), b_bytes) ||
            !checked_mul4(eff_B, eff_M, N, sizeof(int64_t), c_bytes)) {
            return -3;
        }
        if (a_bytes > c.max_buffer_length || b_bytes > c.max_buffer_length ||
            c_bytes > c.max_buffer_length) {
            return -3;
        }

        id<MTLBuffer> bufA = nil;
        if (expand_a) {
            bufA = c.get_scratch("mm_in_a", a_bytes);
            if (bufA) {
                const size_t slice_bytes = M * K * sizeof(int64_t);
                uint8_t* dst = reinterpret_cast<uint8_t*>([bufA contents]);
                for (size_t bi = 0; bi < eff_B; ++bi) {
                    memcpy(dst + bi * slice_bytes, a, slice_bytes);
                }
            }
        } else {
            bufA = c.upload("mm_in_a", a, a_bytes);
        }
        id<MTLBuffer> bufB = c.upload("mm_in_b", b, b_bytes);
        id<MTLBuffer> bufC = c.get_scratch("mm_out_c", c_bytes);
        if (!bufA || !bufB || !bufC) return -3;

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        int rc = encode_ring_matmul(c, cmd, bufA, bufB, bufC,
                                    uint32_t(eff_B), uint32_t(eff_M),
                                    uint32_t(K), uint32_t(N), impl);
        if (rc != 0) return rc;
        rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bufC contents], c_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_int64_conv2d(const int64_t* x, const int64_t* w, int64_t* out,
                            size_t N, size_t C_in, size_t H_in, size_t W_in,
                            size_t C_out, size_t K_h, size_t K_w,
                            size_t stride_h, size_t stride_w,
                            size_t pad_h, size_t pad_w,
                            size_t dil_h, size_t dil_w,
                            size_t groups, int impl) {
    if (!x || !w || !out) return -2;
    if (groups == 0 || C_in % groups != 0 || C_out % groups != 0) return -1;
    if (stride_h == 0 || stride_w == 0 || dil_h == 0 || dil_w == 0) return -1;
    if (K_h == 0 || K_w == 0) return -1;

    const size_t eff_kh = (K_h - 1) * dil_h + 1;
    const size_t eff_kw = (K_w - 1) * dil_w + 1;
    if (H_in + 2 * pad_h < eff_kh || W_in + 2 * pad_w < eff_kw) return -1;
    const size_t H_out = (H_in + 2 * pad_h - eff_kh) / stride_h + 1;
    const size_t W_out = (W_in + 2 * pad_w - eff_kw) / stride_w + 1;
    if (N == 0 || C_out == 0 || H_out == 0 || W_out == 0) return 0;

    const size_t cin_g = C_in / groups;
    const size_t cout_g = C_out / groups;
    size_t k_dim = 0, m_dim = 0, out_elems = 0, out_bytes = 0;
    if (!checked_mul3(cin_g, K_h, K_w, k_dim) ||
        !checked_mul3(N, H_out, W_out, m_dim) ||
        !checked_mul4(N, C_out, H_out, W_out, out_elems) ||
        !checked_mul(out_elems, sizeof(int64_t), out_bytes)) {
        return -3;
    }
    if (k_dim == 0) {
        memset(out, 0, out_bytes);
        return 0;
    }
    size_t col_elems = 0, wt_elems = 0, mat_elems = 0, x_elems = 0;
    if (!checked_mul3(groups, m_dim, k_dim, col_elems) ||
        !checked_mul3(groups, k_dim, cout_g, wt_elems) ||
        !checked_mul3(groups, m_dim, cout_g, mat_elems) ||
        !checked_mul4(N, C_in, H_in, W_in, x_elems) ||
        !fits_u32(N) || !fits_u32(C_in) || !fits_u32(H_in) || !fits_u32(W_in) ||
        !fits_u32(C_out) || !fits_u32(K_h) || !fits_u32(K_w) ||
        !fits_u32(H_out) || !fits_u32(W_out) ||
        !fits_u32(stride_h) || !fits_u32(stride_w) ||
        !fits_u32(pad_h) || !fits_u32(pad_w) ||
        !fits_u32(dil_h) || !fits_u32(dil_w) ||
        !fits_u32(groups) || !fits_u32(m_dim) || !fits_u32(k_dim) ||
        !fits_u32(cout_g) || !fits_u32(col_elems) || !fits_u32(out_elems)) {
        return -1;
    }
    size_t x_bytes = 0, col_bytes = 0, wt_bytes = 0, mat_bytes = 0;
    if (!checked_mul(x_elems, sizeof(int64_t), x_bytes) ||
        !checked_mul(col_elems, sizeof(int64_t), col_bytes) ||
        !checked_mul(wt_elems, sizeof(int64_t), wt_bytes) ||
        !checked_mul(mat_elems, sizeof(int64_t), mat_bytes)) {
        return -3;
    }

    try {
    // Transpose W from (groups, cout_g, k_dim) to (groups, k_dim, cout_g) for matmul.
    std::vector<int64_t> w_t(wt_elems);
    for (size_t g = 0; g < groups; ++g) {
        const int64_t* wg = w + g * cout_g * k_dim;
        int64_t* wtg = w_t.data() + g * k_dim * cout_g;
        for (size_t co = 0; co < cout_g; ++co) {
            for (size_t k = 0; k < k_dim; ++k) {
                wtg[k * cout_g + co] = wg[co * k_dim + k];
            }
        }
    }

    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;

        id<MTLComputePipelineState> pso_im2col = c.pipeline("im2col_i64");
        id<MTLComputePipelineState> pso_col2out = c.pipeline("col2out_i64");
        if (!pso_im2col || !pso_col2out) return -5;

        id<MTLBuffer> bufX = c.upload("conv_x", x, x_bytes);
        id<MTLBuffer> bufCol = c.get_scratch("conv_col", col_bytes);
        id<MTLBuffer> bufWt = c.upload("conv_wt", w_t.data(), wt_bytes);
        id<MTLBuffer> bufMat = c.get_scratch("conv_mat", mat_bytes);
        id<MTLBuffer> bufOut = c.get_scratch("conv_out", out_bytes);
        if (!bufX || !bufCol || !bufWt || !bufMat || !bufOut) return -3;

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return -6;
            Im2Col2DParams ip{
                uint32_t(N), uint32_t(C_in), uint32_t(H_in), uint32_t(W_in),
                uint32_t(K_h), uint32_t(K_w), uint32_t(H_out), uint32_t(W_out),
                uint32_t(stride_h), uint32_t(stride_w),
                uint32_t(pad_h), uint32_t(pad_w),
                uint32_t(dil_h), uint32_t(dil_w),
                uint32_t(groups),
            };
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufCol offset:0 atIndex:1];
            [enc setBytes:&ip length:sizeof(ip) atIndex:2];
            dispatch_1d(enc, pso_im2col, col_elems);
            [enc endEncoding];
        }

        int rc = encode_ring_matmul(c, cmd, bufCol, bufWt, bufMat,
                                    uint32_t(groups), uint32_t(m_dim),
                                    uint32_t(k_dim), uint32_t(cout_g), impl);
        if (rc != 0) return rc;

        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return -6;
            Col2Out2DParams cp{
                uint32_t(N), uint32_t(C_out), uint32_t(H_out), uint32_t(W_out),
                uint32_t(groups),
            };
            [enc setBuffer:bufMat offset:0 atIndex:0];
            [enc setBuffer:bufOut offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            dispatch_1d(enc, pso_col2out, out_elems);
            [enc endEncoding];
        }

        rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bufOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha12_u64(uint64_t k0, uint64_t k1, uint64_t offset,
                            uint64_t* out, size_t n_u64) {
    if (n_u64 == 0) return 0;
    if (!out) return -2;
    size_t out_bytes = 0;
    if (!checked_mul(n_u64, sizeof(uint64_t), out_bytes)) return -3;
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("chacha12_ctr_u64");
        if (!pso) return -5;

        id<MTLBuffer> bufOut = c.get_scratch("prng_out", out_bytes);
        if (!bufOut) return -3;

        ChaChaStreamParams sp{k0, k1, offset, uint64_t(n_u64)};
        uint64_t start = offset & 7ull;
        size_t n_blocks = size_t((start + uint64_t(n_u64) + 7ull) >> 3);

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bufOut offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        dispatch_1d(enc, pso, n_blocks);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bufOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dpf_gen(const uint64_t* alpha, const uint64_t* k0_in,
                              const uint64_t* k1_in, uint64_t* cw_out,
                              size_t n, int nbits, int early_term, int rounds) {
    if (nbits < 1 || nbits > 64 || (rounds != 12 && rounds != 20)) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out) return -2;
    const size_t cw_levels = (early_term && nbits >= 8) ? size_t(nbits - 6) : size_t(nbits);
    size_t cw_bytes = 0, a_bytes = 0, k_bytes = 0;
    if (!fits_u32(n) ||
        !checked_mul(n, sizeof(uint64_t), a_bytes) ||
        !checked_mul3(2, n, sizeof(uint64_t), k_bytes) ||
        !checked_mul4(cw_levels, 2, n, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("dpf_gen_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bA = c.upload("fss_a", alpha, a_bytes);
        id<MTLBuffer> bK0 = c.upload("fss_k0", k0_in, k_bytes);
        id<MTLBuffer> bK1 = c.upload("fss_k1", k1_in, k_bytes);
        BufferWiper wipe_k0{bK0, k_bytes}, wipe_k1{bK1, k_bytes};
        id<MTLBuffer> bCW = c.get_scratch("fss_cw", cw_bytes);
        if (!bA || !bK0 || !bK1 || !bCW) return -3;

        DpfGenParams gp{uint32_t(n), uint32_t(nbits), uint32_t(early_term ? 1 : 0), uint32_t(rounds)};
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bK0 offset:0 atIndex:1];
        [enc setBuffer:bK1 offset:0 atIndex:2];
        [enc setBuffer:bCW offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        dispatch_1d(enc, pso, n);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(cw_out, [bCW contents], cw_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dpf_eval_lt(const uint64_t* x, const uint64_t* s_init,
                                  const uint64_t* cw_all, uint64_t* out,
                                  size_t m_queries, size_t n_elems,
                                  int party_id, int nbits, int early_term, int rounds) {
    if (nbits < 1 || nbits > 64 || (rounds != 12 && rounds != 20)) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    if (!x || !s_init || !cw_all || !out) return -2;
    const size_t cw_levels = (early_term && nbits >= 8) ? size_t(nbits - 6) : size_t(nbits);
    size_t total = 0, out_bytes = 0, s_bytes = 0, cw_bytes = 0;
    if (!checked_mul(m_queries, n_elems, total) ||
        !fits_u32(m_queries) || !fits_u32(n_elems) || !fits_u32(total) ||
        !checked_mul(total, sizeof(uint64_t), out_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(cw_levels, 2, n_elems, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("dpf_eval_lt_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bX = c.upload("fss_x", x, out_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bOut = c.get_scratch("fss_out", out_bytes);
        if (!bX || !bS || !bCW || !bOut) return -3;

        DpfEvalParams ep{
            uint32_t(m_queries), uint32_t(n_elems), uint32_t(party_id),
            uint32_t(nbits), uint32_t(early_term ? 1 : 0), uint32_t(rounds),
        };
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bCW offset:0 atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        dispatch_1d(enc, pso, total);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dcf_gen_arith(const uint64_t* alpha, const uint64_t* k0_in,
                                    const uint64_t* k1_in, uint64_t* cw_out,
                                    int64_t* v_cw_out, int64_t* g_cw_out,
                                    size_t n, int nbits, int rounds) {
    if (nbits < 1 || nbits > 64 || (rounds != 12 && rounds != 20)) return -1;
    if (n == 0) return 0;
    const size_t cw_lvls = (nbits > 3) ? size_t(nbits - 3) : 0;
    if (!alpha || !k0_in || !k1_in || !g_cw_out) return -2;
    if (cw_lvls > 0 && (!cw_out || !v_cw_out)) return -2;
    size_t a_bytes = 0, cw_bytes = 0, vcw_bytes = 0, gcw_bytes = 0, k_bytes = 0;
    if (!fits_u32(n) ||
        !checked_mul(n, sizeof(uint64_t), a_bytes) ||
        !checked_mul3(8, n, sizeof(int64_t), gcw_bytes) ||
        !checked_mul3(2, n, sizeof(uint64_t), k_bytes) ||
        !checked_mul4(cw_lvls, 2, n, sizeof(uint64_t), cw_bytes) ||
        !checked_mul3(cw_lvls, n, sizeof(int64_t), vcw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("dcf_gen_arith_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bA = c.upload("fss_a", alpha, a_bytes);
        id<MTLBuffer> bK0 = c.upload("fss_k0", k0_in, k_bytes);
        id<MTLBuffer> bK1 = c.upload("fss_k1", k1_in, k_bytes);
        BufferWiper wipe_k0{bK0, k_bytes}, wipe_k1{bK1, k_bytes};
        id<MTLBuffer> bCW = c.get_scratch("fss_cw", cw_bytes);
        id<MTLBuffer> bVCW = c.get_scratch("fss_vcw", vcw_bytes);
        id<MTLBuffer> bGCW = c.get_scratch("fss_gcw", gcw_bytes);
        if (!bA || !bK0 || !bK1 || !bCW || !bVCW || !bGCW) return -3;

        DcfParams dp{uint32_t(n), uint32_t(nbits), 0u, uint32_t(rounds), 0u};
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bK0 offset:0 atIndex:1];
        [enc setBuffer:bK1 offset:0 atIndex:2];
        [enc setBuffer:bCW offset:0 atIndex:3];
        [enc setBuffer:bVCW offset:0 atIndex:4];
        [enc setBuffer:bGCW offset:0 atIndex:5];
        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        dispatch_1d(enc, pso, n);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        if (cw_bytes) memcpy(cw_out, [bCW contents], cw_bytes);
        if (vcw_bytes) memcpy(v_cw_out, [bVCW contents], vcw_bytes);
        memcpy(g_cw_out, [bGCW contents], gcw_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

static int metal_dcf_eval_arith_impl(const uint64_t* x, const int64_t* r_hi,
                                     const int64_t* msb_r, const uint64_t* s_init,
                                     const uint64_t* cw_all, const int64_t* v_cw_all,
                                     const int64_t* g_cw, int64_t* out,
                                     size_t n_elems, int party_id, int nbits,
                                     int rounds, int trunc_mode) {
    if (nbits < 1 || nbits > 64 || (rounds != 12 && rounds != 20)) return -1;
    if (n_elems == 0) return 0;
    const size_t cw_lvls = (nbits > 3) ? size_t(nbits - 3) : 0;
    if (!x || !s_init || !g_cw || !out) return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    if (trunc_mode >= 1 && !r_hi) return -2;
    if (trunc_mode == 2 && !msb_r) return -2;
    size_t out_bytes = 0, s_bytes = 0, cw_bytes = 0, vcw_bytes = 0, gcw_bytes = 0;
    if (!fits_u32(n_elems) ||
        !checked_mul(n_elems, sizeof(int64_t), out_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(cw_lvls, 2, n_elems, sizeof(uint64_t), cw_bytes) ||
        !checked_mul3(cw_lvls, n_elems, sizeof(int64_t), vcw_bytes) ||
        !checked_mul3(8, n_elems, sizeof(int64_t), gcw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        const char* kname = (trunc_mode == 0) ? "dcf_eval_arith_chacha"
                                              : "sigma_trunc_eval_chacha";
        id<MTLComputePipelineState> pso = c.pipeline(kname);
        if (!pso) return -5;

        id<MTLBuffer> bX = c.upload("fss_x", x, out_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bVCW = c.upload("fss_vcw", v_cw_all, vcw_bytes);
        id<MTLBuffer> bGCW = c.upload("fss_gcw", g_cw, gcw_bytes);
        id<MTLBuffer> bOut = c.get_scratch("fss_out", out_bytes);
        id<MTLBuffer> bRhi = nil;
        id<MTLBuffer> bMsb = nil;
        if (!bX || !bS || !bCW || !bVCW || !bGCW || !bOut) return -3;
        if (trunc_mode >= 1) {
            const size_t msb_bytes = (trunc_mode == 2) ? out_bytes : 0;
            bRhi = c.upload("fss_rhi", r_hi, out_bytes);
            bMsb = c.upload("fss_msb", msb_r, msb_bytes);
            if (!bRhi || !bMsb) return -3;
        }

        DcfParams dp{
            uint32_t(n_elems), uint32_t(nbits), uint32_t(party_id),
            uint32_t(rounds), uint32_t(trunc_mode),
        };
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        if (trunc_mode == 0) {
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bS offset:0 atIndex:1];
            [enc setBuffer:bCW offset:0 atIndex:2];
            [enc setBuffer:bVCW offset:0 atIndex:3];
            [enc setBuffer:bGCW offset:0 atIndex:4];
            [enc setBuffer:bOut offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        } else {
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bRhi offset:0 atIndex:1];
            [enc setBuffer:bMsb offset:0 atIndex:2];
            [enc setBuffer:bS offset:0 atIndex:3];
            [enc setBuffer:bCW offset:0 atIndex:4];
            [enc setBuffer:bVCW offset:0 atIndex:5];
            [enc setBuffer:bGCW offset:0 atIndex:6];
            [enc setBuffer:bOut offset:0 atIndex:7];
            [enc setBytes:&dp length:sizeof(dp) atIndex:8];
        }
        dispatch_1d(enc, pso, n_elems);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dcf_eval_arith(const uint64_t* x, const uint64_t* s_init,
                                     const uint64_t* cw_all, const int64_t* v_cw_all,
                                     const int64_t* g_cw, int64_t* out,
                                     size_t n_elems, int party_id, int nbits, int rounds) {
    return metal_dcf_eval_arith_impl(x, nullptr, nullptr, s_init, cw_all,
                                     v_cw_all, g_cw, out, n_elems, party_id,
                                     nbits, rounds, 0);
}

int prix_metal_chacha_sigma_tr_eval(const int64_t* x_hat, const int64_t* r_hi,
                                    const uint64_t* s_init, const uint64_t* cw_all,
                                    const int64_t* v_cw_all, const int64_t* g_cw,
                                    int64_t* out, size_t n_elems, int party_id,
                                    int nbits, int rounds) {
    return metal_dcf_eval_arith_impl(reinterpret_cast<const uint64_t*>(x_hat),
                                     r_hi, nullptr, s_init, cw_all, v_cw_all,
                                     g_cw, out, n_elems, party_id, nbits,
                                     rounds, 1);
}

int prix_metal_chacha_sigma_ars_eval(const int64_t* x_hat, const int64_t* r_hi,
                                     const int64_t* msb_r, const uint64_t* s_init,
                                     const uint64_t* cw_all, const int64_t* v_cw_all,
                                     const int64_t* g_cw, int64_t* out,
                                     size_t n_elems, int party_id, int nbits,
                                     int rounds) {
    return metal_dcf_eval_arith_impl(reinterpret_cast<const uint64_t*>(x_hat),
                                     r_hi, msb_r, s_init, cw_all, v_cw_all,
                                     g_cw, out, n_elems, party_id, nbits,
                                     rounds, 2);
}

int prix_metal_chacha_vdcf_gen(const uint64_t* alpha, const int64_t* beta,
                               const uint64_t* k0_in, const uint64_t* k1_in,
                               uint64_t* cw_out, int64_t* v_cw_out, int64_t* g_cw_out,
                               size_t n, int nbits, int p, int leaf_bits, int rounds) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 ||
        leaf_bits < 1 || leaf_bits > 4 || leaf_bits > nbits ||
        (rounds != 12 && rounds != 20)) return -1;
    if (n == 0) return 0;
    const size_t cw_lvls = size_t(nbits - leaf_bits);
    const size_t n_leaves = size_t(1) << leaf_bits;
    if (!alpha || !beta || !k0_in || !k1_in || !g_cw_out) return -2;
    if (cw_lvls > 0 && (!cw_out || !v_cw_out)) return -2;
    size_t a_bytes = 0, b_bytes = 0, k_bytes = 0, cw_bytes = 0, vcw_bytes = 0, gcw_bytes = 0;
    if (!fits_u32(n) ||
        !checked_mul(n, sizeof(uint64_t), a_bytes) ||
        !checked_mul3(n, size_t(p), sizeof(int64_t), b_bytes) ||
        !checked_mul3(2, n, sizeof(uint64_t), k_bytes) ||
        !checked_mul4(cw_lvls, 2, n, sizeof(uint64_t), cw_bytes) ||
        !checked_mul4(cw_lvls, n, size_t(p), sizeof(int64_t), vcw_bytes) ||
        !checked_mul4(n, n_leaves, size_t(p), sizeof(int64_t), gcw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("vdcf_gen_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bA = c.upload("fss_a", alpha, a_bytes);
        id<MTLBuffer> bB = c.upload("fss_b", beta, b_bytes);
        id<MTLBuffer> bK0 = c.upload("fss_k0", k0_in, k_bytes);
        id<MTLBuffer> bK1 = c.upload("fss_k1", k1_in, k_bytes);
        BufferWiper wipe_k0{bK0, k_bytes}, wipe_k1{bK1, k_bytes};
        id<MTLBuffer> bCW = c.get_scratch("fss_cw", cw_bytes);
        id<MTLBuffer> bVCW = c.get_scratch("fss_vcw", vcw_bytes);
        id<MTLBuffer> bGCW = c.get_scratch("fss_gcw", gcw_bytes);
        if (!bA || !bB || !bK0 || !bK1 || !bCW || !bVCW || !bGCW) return -3;

        VdcfParams vp{1u, uint32_t(n), uint32_t(p), 0u, uint32_t(nbits), uint32_t(leaf_bits), uint32_t(rounds)};
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bK0 offset:0 atIndex:2];
        [enc setBuffer:bK1 offset:0 atIndex:3];
        [enc setBuffer:bCW offset:0 atIndex:4];
        [enc setBuffer:bVCW offset:0 atIndex:5];
        [enc setBuffer:bGCW offset:0 atIndex:6];
        [enc setBytes:&vp length:sizeof(vp) atIndex:7];
        dispatch_1d(enc, pso, n);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        if (cw_bytes) memcpy(cw_out, [bCW contents], cw_bytes);
        if (vcw_bytes) memcpy(v_cw_out, [bVCW contents], vcw_bytes);
        memcpy(g_cw_out, [bGCW contents], gcw_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_vdcf_eval(const uint64_t* x, const uint64_t* s_init,
                                const uint64_t* cw_all, const int64_t* v_cw_all,
                                const int64_t* g_cw, int64_t* out,
                                size_t m_queries, size_t n_elems,
                                int p, int party_id, int nbits, int leaf_bits, int rounds) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 ||
        leaf_bits < 1 || leaf_bits > 4 || leaf_bits > nbits ||
        (rounds != 12 && rounds != 20)) return -1;
    if (m_queries == 0 || n_elems == 0) return 0;
    const size_t cw_lvls = size_t(nbits - leaf_bits);
    const size_t n_leaves = size_t(1) << leaf_bits;
    if (!x || !s_init || !g_cw || !out) return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    size_t total = 0, x_bytes = 0, s_bytes = 0, cw_bytes = 0, vcw_bytes = 0, gcw_bytes = 0, out_bytes = 0;
    if (!checked_mul(m_queries, n_elems, total) ||
        !fits_u32(m_queries) || !fits_u32(n_elems) || !fits_u32(total) ||
        !checked_mul(total, sizeof(uint64_t), x_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(cw_lvls, 2, n_elems, sizeof(uint64_t), cw_bytes) ||
        !checked_mul4(cw_lvls, n_elems, size_t(p), sizeof(int64_t), vcw_bytes) ||
        !checked_mul4(n_elems, n_leaves, size_t(p), sizeof(int64_t), gcw_bytes) ||
        !checked_mul3(total, size_t(p), sizeof(int64_t), out_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("vdcf_eval_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bX = c.upload("fss_x", x, x_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bVCW = c.upload("fss_vcw", v_cw_all, vcw_bytes);
        id<MTLBuffer> bGCW = c.upload("fss_gcw", g_cw, gcw_bytes);
        id<MTLBuffer> bOut = c.get_scratch("fss_out", out_bytes);
        if (!bX || !bS || !bCW || !bVCW || !bGCW || !bOut) return -3;

        VdcfParams vp{
            uint32_t(m_queries), uint32_t(n_elems), uint32_t(p),
            uint32_t(party_id), uint32_t(nbits), uint32_t(leaf_bits), uint32_t(rounds),
        };
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bCW offset:0 atIndex:2];
        [enc setBuffer:bVCW offset:0 atIndex:3];
        [enc setBuffer:bGCW offset:0 atIndex:4];
        [enc setBuffer:bOut offset:0 atIndex:5];
        [enc setBytes:&vp length:sizeof(vp) atIndex:6];
        dispatch_1d(enc, pso, total);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_spline_eval(const int64_t* x_hat, const int64_t* rho_sh,
                                  const uint64_t* s_init, const uint64_t* cw_all,
                                  const int64_t* v_cw_all, const int64_t* g_cw,
                                  const uint64_t* starts, const int64_t* W,
                                  const int64_t* W_lo, const int64_t* W_hi,
                                  const int64_t* a_last, int64_t* out_y,
                                  size_t m_starts, size_t n_elems, int p,
                                  int party_id, int nbits, int leaf_bits, int index_shift,
                                  int poly_shift, int poly_nbits, int rounds) {
    if (nbits < 1 || nbits > 64 || p < 1 || p > 3 ||
        leaf_bits < 1 || leaf_bits > 4 || leaf_bits > nbits ||
        index_shift < 0 || index_shift > 63 ||
        poly_shift < 0 || poly_shift > 63 || poly_nbits < 1 || poly_nbits > 64 ||
        (poly_shift > 0 && poly_shift + poly_nbits > 64) ||
        (rounds != 12 && rounds != 20)) return -1;
    if (n_elems == 0) return 0;
    const size_t cw_lvls = size_t(nbits - leaf_bits);
    const size_t n_leaves = size_t(1) << leaf_bits;
    if (!x_hat || !rho_sh || !s_init || !g_cw || !starts || !W || !a_last || !out_y || m_starts == 0)
        return -2;
    if (cw_lvls > 0 && (!cw_all || !v_cw_all)) return -2;
    if (poly_shift > 0 && (!W_lo || !W_hi)) return -2;
    size_t w_bytes = 0, al_bytes = 0, out_bytes = 0, rho_bytes = 0, s_bytes = 0;
    size_t cw_bytes = 0, vcw_bytes = 0, gcw_bytes = 0, st_bytes = 0;
    if (!fits_u32(m_starts) || !fits_u32(n_elems) ||
        !checked_mul4(m_starts, size_t(p), size_t(p), sizeof(int64_t), w_bytes) ||
        !checked_mul3(size_t(p), size_t(p), sizeof(int64_t), al_bytes) ||
        !checked_mul(n_elems, sizeof(int64_t), out_bytes) ||
        !checked_mul3(n_elems, size_t(p), sizeof(int64_t), rho_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(cw_lvls, 2, n_elems, sizeof(uint64_t), cw_bytes) ||
        !checked_mul4(cw_lvls, n_elems, size_t(p), sizeof(int64_t), vcw_bytes) ||
        !checked_mul4(n_elems, n_leaves, size_t(p), sizeof(int64_t), gcw_bytes) ||
        !checked_mul(m_starts, sizeof(uint64_t), st_bytes)) {
        return -3;
    }

    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso_vdcf = c.pipeline("spline_vdcf_stage");
        id<MTLComputePipelineState> pso_horner = c.pipeline("spline_horner_stage");
        if (!pso_vdcf || !pso_horner) return -5;

        id<MTLBuffer> bXh = c.upload("sp_xh", x_hat, out_bytes);
        id<MTLBuffer> bRho = c.upload("sp_rho", rho_sh, rho_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bVCW = c.upload("fss_vcw", v_cw_all, vcw_bytes);
        id<MTLBuffer> bGCW = c.upload("fss_gcw", g_cw, gcw_bytes);
        id<MTLBuffer> bSt = c.upload("sp_starts", starts, st_bytes);
        id<MTLBuffer> bW = c.upload("sp_W", W, w_bytes);
        id<MTLBuffer> bWlo = c.upload("sp_Wlo", poly_shift > 0 ? W_lo : W, w_bytes);
        id<MTLBuffer> bWhi = c.upload("sp_Whi", poly_shift > 0 ? W_hi : W, w_bytes);
        id<MTLBuffer> bAl = c.upload("sp_al", a_last, al_bytes);
        id<MTLBuffer> bOut = c.get_scratch("sp_out", out_bytes);

        size_t tile_n = kSplineTileBudget / (m_starts > 0 ? m_starts : 1);
        if (tile_n < 1) tile_n = 1;
        if (tile_n > n_elems) tile_n = n_elems;
        size_t d_bytes = 0;
        if (!checked_mul4(m_starts, tile_n, size_t(p), sizeof(int64_t), d_bytes)) {
            return -3;
        }
        id<MTLBuffer> bD = c.get_scratch("sp_d", d_bytes);

        if (!bXh || !bRho || !bS || !bCW || !bVCW || !bGCW || !bSt ||
            !bW || !bWlo || !bWhi || !bAl || !bOut || !bD) return -3;

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        for (size_t off = 0; off < n_elems; off += tile_n) {
            size_t cur_n = (off + tile_n <= n_elems) ? tile_n : (n_elems - off);
            SplineParams sp{
                uint32_t(m_starts), uint32_t(n_elems),
                uint32_t(off), uint32_t(cur_n),
                uint32_t(p), uint32_t(party_id),
                uint32_t(nbits), uint32_t(leaf_bits), uint32_t(index_shift),
                uint32_t(poly_shift), uint32_t(poly_nbits),
                uint32_t(rounds),
            };
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bXh offset:0 atIndex:0];
                [enc setBuffer:bS offset:0 atIndex:1];
                [enc setBuffer:bCW offset:0 atIndex:2];
                [enc setBuffer:bVCW offset:0 atIndex:3];
                [enc setBuffer:bGCW offset:0 atIndex:4];
                [enc setBuffer:bSt offset:0 atIndex:5];
                [enc setBuffer:bD offset:0 atIndex:6];
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                dispatch_1d(enc, pso_vdcf, m_starts * cur_n);
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bXh offset:0 atIndex:0];
                [enc setBuffer:bRho offset:0 atIndex:1];
                [enc setBuffer:bSt offset:0 atIndex:2];
                [enc setBuffer:bW offset:0 atIndex:3];
                [enc setBuffer:bWlo offset:0 atIndex:4];
                [enc setBuffer:bWhi offset:0 atIndex:5];
                [enc setBuffer:bAl offset:0 atIndex:6];
                [enc setBuffer:bD offset:0 atIndex:7];
                [enc setBuffer:bOut offset:0 atIndex:8];
                [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                dispatch_1d(enc, pso_horner, cur_n);
                [enc endEncoding];
            }
        }

        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out_y, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_grotto_parities(const uint64_t* x_J, const uint64_t* z_lo,
                                      const uint64_t* s_init, const uint64_t* cw_all,
                                      void* out_buf, size_t n_elems, int party_id,
                                      int J, int j_depth, int out_is_u8, int rounds) {
    if (J < 0 || J > 24 || j_depth < 0 || J + j_depth > 64 || J + j_depth < 1 ||
        (rounds != 12 && rounds != 20)) return -1;
    if (n_elems == 0) return 0;
    if (!x_J || !z_lo || !s_init || !cw_all || !out_buf) return -2;
    const size_t two_J = size_t(1) << J;
    size_t total = 0, out_bytes = 0, n_u64_bytes = 0, s_bytes = 0, cw_bytes = 0;
    if (!checked_mul(two_J, n_elems, total) ||
        !fits_u32(n_elems) || !fits_u32(total) ||
        !checked_mul(total, out_is_u8 ? sizeof(uint8_t) : sizeof(uint64_t), out_bytes) ||
        !checked_mul(n_elems, sizeof(uint64_t), n_u64_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(size_t(J + j_depth), 2, n_elems, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }

    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso_init = c.pipeline("grotto_parities_init");
        id<MTLComputePipelineState> pso_bfs = c.pipeline("dpf_bfs_step_chacha");
        id<MTLComputePipelineState> pso_walk = c.pipeline("grotto_parities_walk");
        id<MTLComputePipelineState> pso_shift = c.pipeline("grotto_parities_shift");
        if (!pso_init || !pso_bfs || !pso_walk || !pso_shift) return -5;

        constexpr size_t kBfsMaxBytes = size_t(64) << 20;
        const size_t node_bytes_per_elem = two_J * 2 * sizeof(uint64_t);
        size_t max_chunk = (node_bytes_per_elem > 0) ? (kBfsMaxBytes / node_bytes_per_elem) : n_elems;
        if (max_chunk == 0) max_chunk = 1;
        if (max_chunk > n_elems) max_chunk = n_elems;
        const size_t bfs_bytes = two_J * 2 * max_chunk * sizeof(uint64_t);
        const size_t scr_bytes = two_J * max_chunk * sizeof(uint8_t);

        id<MTLBuffer> bXJ = c.upload("gr_xj", x_J, n_u64_bytes);
        id<MTLBuffer> bZ = c.upload("gr_z", z_lo, n_u64_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bBfsA = c.get_scratch("bfs_a", bfs_bytes);
        id<MTLBuffer> bBfsB = c.get_scratch("bfs_b", bfs_bytes);
        BufferWiper wipe_a{bBfsA, bfs_bytes}, wipe_b{bBfsB, bfs_bytes};
        id<MTLBuffer> bScr = c.get_scratch("gr_scr", scr_bytes);
        id<MTLBuffer> bOut = c.get_scratch("gr_out", out_bytes);
        if (!bXJ || !bZ || !bS || !bCW || !bBfsA || !bBfsB || !bScr || !bOut) return -3;

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        for (size_t j0 = 0; j0 < n_elems; j0 += max_chunk) {
            const size_t nc = (j0 + max_chunk <= n_elems) ? max_chunk : (n_elems - j0);
            GrottoParams gp{
                uint32_t(n_elems), uint32_t(j0), uint32_t(nc), uint32_t(party_id),
                uint32_t(J), uint32_t(j_depth), uint32_t(out_is_u8 ? 1 : 0), uint32_t(rounds),
            };
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bS offset:0 atIndex:0];
                [enc setBuffer:bBfsA offset:0 atIndex:1];
                [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                dispatch_1d(enc, pso_init, nc);
                [enc endEncoding];
            }
            id<MTLBuffer> cur = bBfsA;
            id<MTLBuffer> nxt = bBfsB;
            for (int lvl = 0; lvl < J; ++lvl) {
                const uint32_t cur_w = 1u << lvl;
                BfsStepParams bp{
                    uint32_t(n_elems), uint32_t(j0), uint32_t(nc),
                    cur_w, uint32_t(lvl), uint32_t(rounds),
                };
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:cur offset:0 atIndex:0];
                [enc setBuffer:bCW offset:0 atIndex:1];
                [enc setBuffer:nxt offset:0 atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                dispatch_1d(enc, pso_bfs, size_t(cur_w) * nc);
                [enc endEncoding];
                id<MTLBuffer> tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bZ offset:0 atIndex:0];
                [enc setBuffer:cur offset:0 atIndex:1];
                [enc setBuffer:bCW offset:0 atIndex:2];
                [enc setBuffer:bScr offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                dispatch_1d(enc, pso_walk, two_J * nc);
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bXJ offset:0 atIndex:0];
                [enc setBuffer:bScr offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bOut offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                dispatch_1d(enc, pso_shift, two_J * nc);
                [enc endEncoding];
            }
        }
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out_buf, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_grotto_window_parities(const uint64_t* e_val, const uint64_t* s_init,
                                             const uint64_t* cw_all, void* out_buf,
                                             size_t n_elems, int party_id, int nbits,
                                             int J, int j_depth, int out_is_u8, int rounds) {
    if (nbits < 1 || nbits > 64 || J < 0 || J > 24 || j_depth < 0 ||
        J + j_depth > nbits || (rounds != 12 && rounds != 20)) return -1;
    if (n_elems == 0) return 0;
    if (!e_val || !s_init || !cw_all || !out_buf) return -2;
    const size_t two_J = size_t(1) << J;
    size_t total = 0, out_bytes = 0, e_bytes = 0, s_bytes = 0, cw_bytes = 0;
    if (!checked_mul(two_J, n_elems, total) ||
        !fits_u32(n_elems) || !fits_u32(total) ||
        !checked_mul(total, out_is_u8 ? sizeof(uint8_t) : sizeof(uint64_t), out_bytes) ||
        !checked_mul(n_elems, sizeof(uint64_t), e_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(size_t(nbits), 2, n_elems, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }

    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso_roots = c.pipeline("grotto_window_roots");
        id<MTLComputePipelineState> pso_bfs = c.pipeline("dpf_bfs_step_chacha");
        id<MTLComputePipelineState> pso_walk = c.pipeline("grotto_window_walk");
        id<MTLComputePipelineState> pso_comb = c.pipeline("grotto_window_combine");
        if (!pso_roots || !pso_bfs || !pso_walk || !pso_comb) return -5;

        constexpr size_t kBfsMaxBytes = size_t(64) << 20;
        const size_t node_bytes_per_elem = 2 * two_J * 2 * sizeof(uint64_t);
        size_t max_chunk = (node_bytes_per_elem > 0) ? (kBfsMaxBytes / node_bytes_per_elem) : n_elems;
        if (max_chunk == 0) max_chunk = 1;
        if (max_chunk > n_elems) max_chunk = n_elems;
        const size_t bfs_bytes = 2 * two_J * 2 * max_chunk * sizeof(uint64_t);
        const size_t scr_bytes = (two_J + 1) * max_chunk * sizeof(uint8_t);
        const int up = nbits - J - j_depth;

        id<MTLBuffer> bE = c.upload("gw_e", e_val, e_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bBfsA = c.get_scratch("bfs_a", bfs_bytes);
        id<MTLBuffer> bBfsB = c.get_scratch("bfs_b", bfs_bytes);
        BufferWiper wipe_a{bBfsA, bfs_bytes}, wipe_b{bBfsB, bfs_bytes};
        id<MTLBuffer> bScr = c.get_scratch("gr_scr", scr_bytes);
        id<MTLBuffer> bOut = c.get_scratch("gr_out", out_bytes);
        if (!bE || !bS || !bCW || !bBfsA || !bBfsB || !bScr || !bOut) return -3;

        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        for (size_t j0 = 0; j0 < n_elems; j0 += max_chunk) {
            const size_t nc = (j0 + max_chunk <= n_elems) ? max_chunk : (n_elems - j0);
            GrottoWindowParams gp{
                uint32_t(n_elems), uint32_t(j0), uint32_t(nc), uint32_t(party_id),
                uint32_t(nbits), uint32_t(J), uint32_t(j_depth),
                uint32_t(out_is_u8 ? 1 : 0), uint32_t(rounds),
            };
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bE offset:0 atIndex:0];
                [enc setBuffer:bS offset:0 atIndex:1];
                [enc setBuffer:bCW offset:0 atIndex:2];
                [enc setBuffer:bBfsA offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                dispatch_1d(enc, pso_roots, 2 * nc);
                [enc endEncoding];
            }
            id<MTLBuffer> cur = bBfsA;
            id<MTLBuffer> nxt = bBfsB;
            for (int lvl = 0; lvl < J; ++lvl) {
                const uint32_t cur_w = 2u << lvl;
                BfsStepParams bp{
                    uint32_t(n_elems), uint32_t(j0), uint32_t(nc),
                    cur_w, uint32_t(up + lvl), uint32_t(rounds),
                };
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:cur offset:0 atIndex:0];
                [enc setBuffer:bCW offset:0 atIndex:1];
                [enc setBuffer:nxt offset:0 atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                dispatch_1d(enc, pso_bfs, size_t(cur_w) * nc);
                [enc endEncoding];
                id<MTLBuffer> tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bE offset:0 atIndex:0];
                [enc setBuffer:cur offset:0 atIndex:1];
                [enc setBuffer:bCW offset:0 atIndex:2];
                [enc setBuffer:bScr offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                dispatch_1d(enc, pso_walk, (two_J + 1) * nc);
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return -6;
                [enc setBuffer:bScr offset:0 atIndex:0];
                [enc setBuffer:bOut offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch_1d(enc, pso_comb, two_J * nc);
                [enc endEncoding];
            }
        }
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out_buf, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dpf_one_hot_gen(const uint64_t* alpha, const uint64_t* k0_in,
                                      const uint64_t* k1_in, uint64_t* cw_out,
                                      int64_t* g_cw_out, size_t n, int J, int rounds) {
    if (J < 1 || J > 30 || (rounds != 12 && rounds != 20)) return -1;
    if (n == 0) return 0;
    if (!alpha || !k0_in || !k1_in || !cw_out || !g_cw_out) return -2;
    size_t cw_bytes = 0, gcw_bytes = 0, k_bytes = 0;
    if (!fits_u32(n) ||
        !checked_mul(n, sizeof(int64_t), gcw_bytes) ||
        !checked_mul3(2, n, sizeof(uint64_t), k_bytes) ||
        !checked_mul4(size_t(J), 2, n, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("dpf_one_hot_gen_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bA = c.upload("fss_a", alpha, gcw_bytes);
        id<MTLBuffer> bK0 = c.upload("fss_k0", k0_in, k_bytes);
        id<MTLBuffer> bK1 = c.upload("fss_k1", k1_in, k_bytes);
        BufferWiper wipe_k0{bK0, k_bytes}, wipe_k1{bK1, k_bytes};
        id<MTLBuffer> bCW = c.get_scratch("fss_cw", cw_bytes);
        id<MTLBuffer> bGCW = c.get_scratch("fss_gcw", gcw_bytes);
        if (!bA || !bK0 || !bK1 || !bCW || !bGCW) return -3;

        OneHotParams op{uint32_t(n), 0u, uint32_t(J), 0u, uint32_t(rounds)};
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bK0 offset:0 atIndex:1];
        [enc setBuffer:bK1 offset:0 atIndex:2];
        [enc setBuffer:bCW offset:0 atIndex:3];
        [enc setBuffer:bGCW offset:0 atIndex:4];
        [enc setBytes:&op length:sizeof(op) atIndex:5];
        dispatch_1d(enc, pso, n);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(cw_out, [bCW contents], cw_bytes);
        memcpy(g_cw_out, [bGCW contents], gcw_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

int prix_metal_chacha_dpf_one_hot_eval(const uint64_t* x_J, const uint64_t* s_init,
                                       const uint64_t* cw_all, const int64_t* g_cw,
                                       int64_t* out_i64, size_t n_elems, int party_id,
                                       int J, size_t vocab_size, int rounds) {
    if (J < 1 || J > 30 || (rounds != 12 && rounds != 20)) return -1;
    const size_t two_J = size_t(1) << J;
    if (vocab_size == 0 || vocab_size > two_J) return -1;
    if (n_elems == 0) return 0;
    if (!x_J || !s_init || !cw_all || !g_cw || !out_i64) return -2;
    size_t total = 0, out_bytes = 0, n_u64_bytes = 0, s_bytes = 0, cw_bytes = 0;
    if (!checked_mul(n_elems, vocab_size, total) ||
        !fits_u32(n_elems) || !fits_u32(vocab_size) || !fits_u32(total) ||
        !checked_mul(total, sizeof(int64_t), out_bytes) ||
        !checked_mul(n_elems, sizeof(uint64_t), n_u64_bytes) ||
        !checked_mul3(2, n_elems, sizeof(uint64_t), s_bytes) ||
        !checked_mul4(size_t(J), 2, n_elems, sizeof(uint64_t), cw_bytes)) {
        return -3;
    }
    try {
    @autoreleasepool {
        MetalContext& c = ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.ok) return -4;
        id<MTLComputePipelineState> pso = c.pipeline("dpf_one_hot_eval_chacha");
        if (!pso) return -5;

        id<MTLBuffer> bXJ = c.upload("oh_xj", x_J, n_u64_bytes);
        id<MTLBuffer> bS = c.upload("fss_s", s_init, s_bytes);
        BufferWiper wipe_s{bS, s_bytes};
        id<MTLBuffer> bCW = c.upload("fss_cw", cw_all, cw_bytes);
        id<MTLBuffer> bGCW = c.upload("fss_gcw", g_cw, n_u64_bytes);
        id<MTLBuffer> bOut = c.get_scratch("oh_out", out_bytes);
        if (!bXJ || !bS || !bCW || !bGCW || !bOut) return -3;

        OneHotParams op{
            uint32_t(n_elems), uint32_t(party_id), uint32_t(J),
            uint32_t(vocab_size), uint32_t(rounds),
        };
        id<MTLCommandBuffer> cmd = [c.queue commandBuffer];
        if (!cmd) return -6;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -6;
        [enc setBuffer:bXJ offset:0 atIndex:0];
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBuffer:bCW offset:0 atIndex:2];
        [enc setBuffer:bGCW offset:0 atIndex:3];
        [enc setBuffer:bOut offset:0 atIndex:4];
        [enc setBytes:&op length:sizeof(op) atIndex:5];
        dispatch_1d(enc, pso, total);
        [enc endEncoding];
        int rc = commit_and_wait(cmd);
        if (rc != 0) return rc;
        memcpy(out_i64, [bOut contents], out_bytes);
        return 0;
    }
    } catch (...) {
        return -3;
    }
}

}  // extern "C"

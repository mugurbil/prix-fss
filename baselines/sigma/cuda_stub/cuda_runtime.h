#pragma once

#include <cstddef>
#include <cstdlib>

enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
};

inline int cudaFree(void*) {
    std::abort();
    return 0;
}

inline int cudaFreeAsync(void*, void*) {
    std::abort();
    return 0;
}

inline int cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind) {
    std::abort();
    return 0;
}

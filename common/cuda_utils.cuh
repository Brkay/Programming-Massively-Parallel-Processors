// cuda_utils.cuh -- shared helpers for all PMPP exercises.
// Include with:  #include "../common/cuda_utils.cuh"
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------

// Wrap every CUDA runtime call:  CUDA_CHECK(cudaMalloc(&p, bytes));
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s (%d) at %s:%d\n  in: %s\n",          \
                    cudaGetErrorString(err_), (int)err_, __FILE__, __LINE__,    \
                    #call);                                                     \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// Call right after a kernel launch. Catches launch-config errors
// (bad grid/block dims, too much shared memory) immediately, and with
// sync=true also catches errors that happen while the kernel runs
// (illegal address, etc.).
#define CUDA_CHECK_KERNEL(sync)                                                 \
    do {                                                                        \
        CUDA_CHECK(cudaGetLastError());                                         \
        if (sync) CUDA_CHECK(cudaDeviceSynchronize());                          \
    } while (0)

// ---------------------------------------------------------------------------
// Timing (cudaEvent based, measures GPU time only)
// ---------------------------------------------------------------------------

struct GpuTimer {
    cudaEvent_t start_, stop_;
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&start_)); CUDA_CHECK(cudaEventCreate(&stop_)); }
    ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
    void start() { CUDA_CHECK(cudaEventRecord(start_)); }
    // Returns elapsed milliseconds since start().
    float stop() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
};

// Runs `launch` once as warm-up, then `reps` timed times; returns mean ms.
// `launch` is any callable that launches the kernel, e.g. a lambda.
template <typename F>
float time_kernel(F launch, int reps = 3) {
    launch();
    CUDA_CHECK_KERNEL(true);
    GpuTimer t;
    t.start();
    for (int i = 0; i < reps; ++i) launch();
    float ms = t.stop();
    CUDA_CHECK_KERNEL(false);
    return ms / reps;
}

// ---------------------------------------------------------------------------
// Data + verification
// ---------------------------------------------------------------------------

// Deterministic pseudo-random fill in [-1, 1).
inline void fill_random(float *a, size_t n, unsigned seed = 42) {
    unsigned s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;               // LCG
        a[i] = (float)(s >> 8) / (float)(1u << 24) * 2.0f - 1.0f;
    }
}

// Compares got[] against ref[]. Tolerance is relative to max(1, |ref|),
// because GPU (FMA) and CPU round differently. Prints the first mismatch.
inline bool verify(const float *got, const float *ref, size_t n,
                   float tol = 1e-3f, const char *name = "") {
    for (size_t i = 0; i < n; ++i) {
        float diff = fabsf(got[i] - ref[i]);
        if (diff > tol * fmaxf(1.0f, fabsf(ref[i])) || std::isnan(got[i])) {
            fprintf(stderr, "[%s] mismatch at %zu: got %f, expected %f\n",
                    name, i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

inline void print_device_info() {
    int dev = 0;
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    printf("Device: %s (CC %d.%d, %d SMs)\n", p.name, p.major, p.minor,
           p.multiProcessorCount);
}

// CPU reference, i-k-j order so the inner loop is contiguous (fast enough
// for 2048). Accumulates over k in the same order as the kernels.
static void matmul_cpu(const float *M, const float *N, float *P, int W) {
    for (int i = 0; i < W * W; ++i) P[i] = 0.0f;
    for (int i = 0; i < W; ++i)
        for (int k = 0; k < W; ++k) {
            float m = M[i * W + k];
            for (int j = 0; j < W; ++j) P[i * W + j] += m * N[k * W + j];
        }
}

// PMPP 5th ed., Chapter 3, Exercise 2: matrix-vector multiplication,
// one thread per output element.  a = B * c,  a_i = sum_j B_ij * c_j
//
// Run: ./ch03_exercise_02          (N = 1024 2048 4096 8192)
//      ./ch03_exercise_02 4096     (a single N)
//
// Prints three markdown tables for ch03-answers.md:
//   1. Host stub breakdown (H2D copy / kernel / D2H copy), verified
//   2. Kernel-only: row-major B (the answer) vs. transposed B (coalesced experiment)
//   3. Block-size sweep for both kernels

#include "../common/cuda_utils.cuh"
#include <chrono>
#include <cstring>

// ---------------------------------------------------------------------------
// The answer: one output element per thread (Berkay's kernel)
// ---------------------------------------------------------------------------
__global__ void MatrixVecMulKernel(float *a, float *B, float *c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; i++) {
            sum += B[idx * N + i] * c[i];
        }
        a[idx] = sum;
    }
}

// Experiment only (not part of the answer): same math, but B is stored
// transposed (BT[j*N + i] = B[i*N + j]). At a fixed j, a warp's threads then
// read consecutive addresses, i.e. coalesced, like the column kernel in ex. 1.
__global__ void MatrixVecMulKernelTransposedB(float *a, float *BT, float *c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; i++) {
            sum += BT[i * N + idx] * c[i];
        }
        a[idx] = sum;
    }
}

// ---------------------------------------------------------------------------
// Host stub: the four-parameter function the question asks for.
// Takes HOST pointers and does all device work. The optional 5th parameter
// only collects timings for the analysis; calling with 4 arguments works.
// ---------------------------------------------------------------------------
struct StubTimes { float h2d_ms, kernel_ms, d2h_ms, total_ms; };

void matVecMul(float *a, float *B, float *c, int N, StubTimes *t = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    size_t vecBytes = (size_t)N * sizeof(float);
    size_t matBytes = (size_t)N * N * sizeof(float);

    float *a_d, *B_d, *c_d;
    CUDA_CHECK(cudaMalloc((void **)&a_d, vecBytes));
    CUDA_CHECK(cudaMalloc((void **)&B_d, matBytes));
    CUDA_CHECK(cudaMalloc((void **)&c_d, vecBytes));

    GpuTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(B_d, B, matBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c_d, c, vecBytes, cudaMemcpyHostToDevice));
    float h2d = timer.stop();

    dim3 dimBlock(256);
    dim3 dimGrid((N + dimBlock.x - 1) / dimBlock.x);
    timer.start();
    MatrixVecMulKernel<<<dimGrid, dimBlock>>>(a_d, B_d, c_d, N);
    float kern = timer.stop();
    CUDA_CHECK_KERNEL(true);

    timer.start();
    CUDA_CHECK(cudaMemcpy(a, a_d, vecBytes, cudaMemcpyDeviceToHost));
    float d2h = timer.stop();

    CUDA_CHECK(cudaFree(a_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(c_d));

    if (t) {
        auto t1 = std::chrono::steady_clock::now();
        *t = {h2d, kern, d2h,
              std::chrono::duration<float, std::milli>(t1 - t0).count()};
    }
}

// CPU reference, same summation order as the kernel.
static void matvec_cpu(float *a, const float *B, const float *c, int N) {
    for (int i = 0; i < N; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) sum += B[(size_t)i * N + j] * c[j];
        a[i] = sum;
    }
}

static char kern_out[8192], sweep_out[16384];
static size_t kern_len = 0, sweep_len = 0;

static void run(int N, bool sweep) {
    size_t vecBytes = (size_t)N * sizeof(float);
    size_t matBytes = (size_t)N * N * sizeof(float);

    float *a = (float *)malloc(vecBytes);
    float *a_ref = (float *)malloc(vecBytes);
    float *B = (float *)malloc(matBytes);
    float *BT = (float *)malloc(matBytes);
    float *c = (float *)malloc(vecBytes);
    if (!a || !a_ref || !B || !BT || !c) { fprintf(stderr, "host malloc failed\n"); exit(EXIT_FAILURE); }

    fill_random(B, (size_t)N * N, 1);
    fill_random(c, N, 2);
    matvec_cpu(a_ref, B, c, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) BT[(size_t)j * N + i] = B[(size_t)i * N + j];

    // --- 1. Host stub (the answer), end to end -----------------------------
    matVecMul(a, B, c, N);                 // warm-up (CUDA context, allocator)
    memset(a, 0, vecBytes);
    StubTimes t;
    matVecMul(a, B, c, N, &t);
    bool ok = verify(a, a_ref, N, 1e-3f, "stub");
    printf("| %d | %.3f | %.3f | %.3f | %.3f | %.1f%% | %s |\n", N, t.h2d_ms,
           t.kernel_ms, t.d2h_ms, t.total_ms, 100.0f * t.kernel_ms / t.total_ms,
           ok ? "PASS" : "FAIL");

    // --- 2./3. Kernel-only timings -----------------------------------------
    float *a_d, *B_d, *BT_d, *c_d;
    CUDA_CHECK(cudaMalloc((void **)&a_d, vecBytes));
    CUDA_CHECK(cudaMalloc((void **)&B_d, matBytes));
    CUDA_CHECK(cudaMalloc((void **)&BT_d, matBytes));
    CUDA_CHECK(cudaMalloc((void **)&c_d, vecBytes));
    CUDA_CHECK(cudaMemcpy(B_d, B, matBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(BT_d, BT, matBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c_d, c, vecBytes, cudaMemcpyHostToDevice));

    // B dominates traffic: effective bandwidth = bytes of B / kernel time.
    auto measure = [&](bool transposed, int b, bool &good) {
        CUDA_CHECK(cudaMemset(a_d, 0, vecBytes));
        dim3 block(b), grid((N + b - 1) / b);
        float ms = transposed
            ? time_kernel([&] { MatrixVecMulKernelTransposedB<<<grid, block>>>(a_d, BT_d, c_d, N); }, 5)
            : time_kernel([&] { MatrixVecMulKernel<<<grid, block>>>(a_d, B_d, c_d, N); }, 5);
        CUDA_CHECK(cudaMemcpy(a, a_d, vecBytes, cudaMemcpyDeviceToHost));
        good = verify(a, a_ref, N, 1e-3f, transposed ? "transposed" : "row-major");
        return ms;
    };
    auto gbps = [&](float ms) { return (double)matBytes / (ms / 1e3) / 1e9; };

    for (int tr = 0; tr < 2; ++tr) {
        bool good;
        float ms = measure(tr, 256, good);
        kern_len += snprintf(kern_out + kern_len, sizeof(kern_out) - kern_len,
            "| %d | %s | %.3f | %.1f | %s |\n", N,
            tr ? "Transposed B (coalesced)" : "Row-major B (answer)", ms, gbps(ms),
            good ? "PASS" : "FAIL");
    }

    if (sweep) {
        const int sizes[] = {32, 64, 128, 256, 512, 1024};
        for (int tr = 0; tr < 2; ++tr)
            for (int b : sizes) {
                bool good;
                float ms = measure(tr, b, good);
                sweep_len += snprintf(sweep_out + sweep_len, sizeof(sweep_out) - sweep_len,
                    "| %d | %s | %d | %d | %.3f | %.1f | %s |\n", N,
                    tr ? "Transposed B" : "Row-major B", b, (N + b - 1) / b, ms,
                    gbps(ms), good ? "PASS" : "FAIL");
            }
    }

    CUDA_CHECK(cudaFree(a_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(BT_d));
    CUDA_CHECK(cudaFree(c_d));
    free(a); free(a_ref); free(B); free(BT); free(c);
}

int main(int argc, char **argv) {
    print_device_info();

    printf("\nHost stub matVecMul (block 256), end to end\n\n");
    printf("| N | H2D (ms) | Kernel (ms) | D2H (ms) | Stub total (ms) | Kernel share | Verified |\n");
    printf("|---|---|---|---|---|---|---|\n");
    if (argc > 1) {
        run(atoi(argv[1]), true);
    } else {
        int sizes[] = {1024, 2048, 4096, 8192};
        for (int n : sizes) run(n, n == 2048 || n == 8192);
    }

    printf("\nKernel only (block 256, mean of 5)\n\n");
    printf("| N | Kernel | Time (ms) | Effective BW (GB/s) | Verified |\n");
    printf("|---|---|---|---|---|\n");
    fputs(kern_out, stdout);

    printf("\nBlock-size sweep\n\n");
    printf("| N | Kernel | Block size | Blocks launched | Time (ms) | Effective BW (GB/s) | Verified |\n");
    printf("|---|---|---|---|---|---|---|\n");
    fputs(sweep_out, stdout);
    return 0;
}

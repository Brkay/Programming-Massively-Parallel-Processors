// PMPP 5th ed., Chapter 3, Exercise 1: matmul kernel variants.
//
// Build: nvcc -O3 -arch=sm_89 exercise_01.cu -o exercise_01
// Run:   ./exercise_01            (widths 256 512 1024 2048)
//        ./exercise_01 1024       (a single width)
//
// Prints two markdown tables for ch03-answers.md: the kernel comparison and
// a block-size sweep for the row/column kernels (Width 1024 and 2048).

#include "../common/cuda_utils.cuh"

// One element per thread (reference GPU kernel from the chapter)
__global__ void MatrixMulKernel(float *M, float *N, float *P, int Width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < Width && col < Width) {
        float Pvalue = 0;
        for (int k = 0; k < Width; k++) {
            Pvalue += M[row * Width + k] * N[k * Width + col];
        }
        P[row * Width + col] = Pvalue;
    }
}

// a) each thread produces one output matrix row
__global__ void MatrixMulKernelThreadPerRow(float *M, float *N, float *P, int Width) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < Width) {
        for (int col = 0; col < Width; col++) {
            float Pvalue = 0;
            for (int k = 0; k < Width; k++) {
                Pvalue += M[row * Width + k] * N[k * Width + col];
            }
            P[row * Width + col] = Pvalue;
        }
    }
}

// b) each thread produces one output matrix column
__global__ void MatrixMulKernelThreadPerCol(float *M, float *N, float *P, int Width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < Width) {
        for (int row = 0; row < Width; row++) {
            float Pvalue = 0;
            for (int k = 0; k < Width; k++) {
                Pvalue += M[row * Width + k] * N[k * Width + col];
            }
            P[row * Width + col] = Pvalue;
        }
    }
}

// c) see ch03-answers.md: column kernel coalesces N reads and P writes
//    (row kernel is strided by Width on M and P); both launch only Width
//    threads, so most SMs sit idle.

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

// Block-size sweep rows are collected here and printed as a second table
// after the main one.
static char sweep_out[16384];
static size_t sweep_len = 0;

static void run(int Width, bool sweep) {
    size_t n = (size_t)Width * Width;
    size_t size = n * sizeof(float);

    float *M = (float *)malloc(size);
    float *N = (float *)malloc(size);
    float *P = (float *)malloc(size);
    float *P_ref = (float *)malloc(size);
    if (!M || !N || !P || !P_ref) { fprintf(stderr, "host malloc failed\n"); exit(EXIT_FAILURE); }

    fill_random(M, n, 1);
    fill_random(N, n, 2);
    matmul_cpu(M, N, P_ref, Width);

    float *M_d, *N_d, *P_d;
    CUDA_CHECK(cudaMalloc((void **)&M_d, size));
    CUDA_CHECK(cudaMalloc((void **)&N_d, size));
    CUDA_CHECK(cudaMalloc((void **)&P_d, size));
    CUDA_CHECK(cudaMemcpy(M_d, M, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_d, N, size, cudaMemcpyHostToDevice));

    double gflop = 2.0 * Width * (double)Width * Width / 1e9;
    int reps = Width >= 2048 ? 1 : 3;   // row/col kernels are slow

    // Launches one kernel variant, times it, verifies it, returns ms.
    // kind: 0 = element (2D blocks of b x b), 1 = row, 2 = column (1D blocks of b)
    auto measure = [&](int kind, int b, bool &ok) {
        CUDA_CHECK(cudaMemset(P_d, 0, size));   // so stale results can't pass
        float ms;
        if (kind == 0) {
            dim3 block(b, b), grid((Width + b - 1) / b, (Width + b - 1) / b);
            ms = time_kernel([&] { MatrixMulKernel<<<grid, block>>>(M_d, N_d, P_d, Width); }, reps);
        } else {
            dim3 block(b), grid((Width + b - 1) / b);
            if (kind == 1)
                ms = time_kernel([&] { MatrixMulKernelThreadPerRow<<<grid, block>>>(M_d, N_d, P_d, Width); }, reps);
            else
                ms = time_kernel([&] { MatrixMulKernelThreadPerCol<<<grid, block>>>(M_d, N_d, P_d, Width); }, reps);
        }
        CUDA_CHECK(cudaMemcpy(P, P_d, size, cudaMemcpyDeviceToHost));
        ok = verify(P, P_ref, n, 1e-3f, kind == 0 ? "element" : kind == 1 ? "row" : "col");
        return ms;
    };

    // Main table: element 16x16, row/col 256
    const char *names[3] = {"One element/thread", "(a) One row/thread", "(b) One column/thread"};
    const int   blocks[3] = {16, 256, 256};
    for (int kind = 0; kind < 3; ++kind) {
        bool ok;
        float ms = measure(kind, blocks[kind], ok);
        printf("| %d | %s | %.3f | %.1f | %s |\n", Width, names[kind], ms,
               gflop / (ms / 1e3), ok ? "PASS" : "FAIL");
    }

    // Sweep: row/col kernels with different 1D block sizes.
    // Total threads is always Width; smaller blocks only spread them over more SMs.
    if (sweep) {
        const int sizes[] = {32, 64, 128, 256, 512, 1024};
        for (int kind = 1; kind <= 2; ++kind)
            for (int b : sizes) {
                bool ok;
                float ms = measure(kind, b, ok);
                sweep_len += snprintf(sweep_out + sweep_len, sizeof(sweep_out) - sweep_len,
                    "| %d | %s | %d | %d | %.3f | %.1f | %s |\n", Width,
                    kind == 1 ? "(a) row" : "(b) column", b, (Width + b - 1) / b,
                    ms, gflop / (ms / 1e3), ok ? "PASS" : "FAIL");
            }
    }

    CUDA_CHECK(cudaFree(M_d));
    CUDA_CHECK(cudaFree(N_d));
    CUDA_CHECK(cudaFree(P_d));
    free(M); free(N); free(P); free(P_ref);
}

int main(int argc, char **argv) {
    print_device_info();
    printf("\n| Width | Kernel | Time (ms) | GFLOP/s | Verified |\n");
    printf("|---|---|---|---|---|\n");
    if (argc > 1) {
        run(atoi(argv[1]), true);
    } else {
        int widths[] = {256, 512, 1024, 2048};
        for (int w : widths) run(w, w >= 1024);   // sweep only the larger sizes
    }

    printf("\nBlock-size sweep (row/col kernels)\n\n");
    printf("| Width | Kernel | Block size | Blocks launched | Time (ms) | GFLOP/s | Verified |\n");
    printf("|---|---|---|---|---|---|---|\n");
    fputs(sweep_out, stdout);
    return 0;
}

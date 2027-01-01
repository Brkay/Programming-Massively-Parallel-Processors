// lab_02_coarsened_matmul.cu  (chapter 6, lab 2: thread coarsening)
//
// C = A * B, all row-major.  A: n x m,  B: m x k,  C: n x k.
//
// Two kernels, same 32 x 32 tile:
//   baseline   matrixMulTiledBaseline   block 32 x 32, 1 output per thread
//              (kernel 1 of exercise_02.cu, renamed)
//   coarsened  matrixMulCoarsened       block 32 x BLOCK_ROWS,
//              TILE_SIZE / BLOCK_ROWS outputs per thread, all in one column
//              (tile rows ty, ty + BLOCK_ROWS, ty + 2 * BLOCK_ROWS, ...)
//
// One program = one BLOCK_ROWS value. CMake builds several programs from
// this file (ch06_lab_02_coarsened_matmul = 8, plus _rows16, _rows4, _rows2)
// so the sweep needs no code changes.
//
// How correctness is checked:
//   - Both kernels must match one CPU reference on 12 shapes, most of them
//     not multiples of the tile, so every bounds check is exercised.
//   - C is pre-filled with NaN: an element a kernel never writes fails.
//
// Run order:
//   1. Correctness. Stops before timing if anything fails.
//   2. Timing on square 2048 and 4096 (median of 10 launches).
//
// Launch count per kernel: 12 (correctness) + 12 (width 2048) + 12 (4096).
// For ncu, profile at width 2048 (the first 2048 launch is number 13,
// so skip 12). At 4096 the instrumented ncu pass can exceed the display
// watchdog (error 702), as happened with tile 16 in the knob study.
//   python3 ncu_compare.py --preset lab02 --exe ./ch06_lab_02_coarsened_matmul --tag rows8

#include "../common/cuda_utils.cuh"

// CMake can override these with -DBLOCK_ROWS=... (see CMakeLists.txt).
#ifndef TILE_SIZE
#define TILE_SIZE 32
#endif

#ifndef BLOCK_ROWS
#define BLOCK_ROWS 8
#endif

#define OUTPUTS_PER_THREAD (TILE_SIZE / BLOCK_ROWS)

static_assert(TILE_SIZE % BLOCK_ROWS == 0,
              "BLOCK_ROWS must divide TILE_SIZE");

// ===========================================================================
// Baseline: block = tile = 32 x 32, one output per thread
// ===========================================================================
__global__ void matrixMulTiledBaseline(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C,
                                       const int n,
                                       const int m,
                                       const int k)
{
    __shared__ float A_ds[TILE_SIZE][TILE_SIZE];
    __shared__ float B_ds[TILE_SIZE][TILE_SIZE];

    unsigned int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float Pvalue = 0;

    for (int i = 0; i < ceil(m / (float)TILE_SIZE); i++)
    {
        // A tile: row from the block, column from the phase
        if (row < n && i * TILE_SIZE + threadIdx.x < m)
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + i * TILE_SIZE + threadIdx.x];
        else
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;

        // B tile: row from the phase, column from the block
        if (threadIdx.y + i * TILE_SIZE < m && col < k)
            B_ds[threadIdx.y][threadIdx.x] = B[(threadIdx.y + i * TILE_SIZE) * k + col];
        else
            B_ds[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++)
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];

        __syncthreads();
    }

    if (row < n && col < k)
        C[row * k + col] = Pvalue;
}

// ===========================================================================
// Coarsened: block = 32 x BLOCK_ROWS, OUTPUTS_PER_THREAD outputs per thread
// ===========================================================================
__global__ void matrixMulCoarsened(const float *__restrict__ A,
                                   const float *__restrict__ B,
                                   float *__restrict__ C,
                                   const int n,
                                   const int m,
                                   const int k) {
    __shared__ float A_ds[TILE_SIZE][TILE_SIZE];
    __shared__ float B_ds[TILE_SIZE][TILE_SIZE];

    unsigned int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float Pvalue[OUTPUTS_PER_THREAD]{};

    for (int i = 0; i < ceil(m / (float) TILE_SIZE); i++) {
        // A tile: row from the block, column from the phase
        for (int p = 0; p < OUTPUTS_PER_THREAD; p++) {
            if (row + p * BLOCK_ROWS < n && i * TILE_SIZE + threadIdx.x < m) {
                A_ds[threadIdx.y + p * BLOCK_ROWS][threadIdx.x] = A[
                    (row + p * BLOCK_ROWS) * m + i * TILE_SIZE + threadIdx.x];
            } else {
                A_ds[threadIdx.y + p * BLOCK_ROWS][threadIdx.x] = 0.0f;
            }

            // B tile: row from the phase, column from the block
            if (threadIdx.y + p * BLOCK_ROWS + i * TILE_SIZE < m && col < k) {
                B_ds[threadIdx.y + p * BLOCK_ROWS][threadIdx.x] = B[
                    (threadIdx.y + p * BLOCK_ROWS + i * TILE_SIZE) * k + col];
            } else {
                B_ds[threadIdx.y + p * BLOCK_ROWS][threadIdx.x] = 0.0f;
            }
        }


        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++) {
            const float B_value = B_ds[j][threadIdx.x];
            for (int p = 0; p < OUTPUTS_PER_THREAD; p++) {
                Pvalue[p] += A_ds[threadIdx.y + p * BLOCK_ROWS][j] * B_value;
            }
        }
        __syncthreads();
    }

    for (int p = 0; p < OUTPUTS_PER_THREAD; p++) {
        if (row + p * BLOCK_ROWS < n && col < k) {
            C[(row + p * BLOCK_ROWS) * k + col] = Pvalue[p];
        }
    }
}

// ===========================================================================
// Harness
// ===========================================================================

// Same signature for both kernels, so one launcher and one loop serve both.
typedef void (*MatmulKernel)(const float* __restrict__,
                             const float* __restrict__,
                             float* __restrict__,
                             const int, const int, const int);

struct KernelVariant {
    const char*  name;
    MatmulKernel kernel;
    int          block_rows;   // blockDim.y; the grid is the same for both
};

static const KernelVariant variants[] = {
    {"baseline (32x32 block, 1 output)", matrixMulTiledBaseline, TILE_SIZE},
    {"coarsened",                        matrixMulCoarsened,     BLOCK_ROWS},
};
static const int variant_count = sizeof(variants) / sizeof(variants[0]);

static void launch_variant(const KernelVariant& variant,
                           const float* device_A,
                           const float* device_B,
                           float* device_C,
                           int n, int m, int k)
{
    // One block covers one TILE_SIZE x TILE_SIZE tile of C in both kernels;
    // only the number of thread rows per block differs.
    dim3 threads_per_block(TILE_SIZE, variant.block_rows);
    dim3 blocks_per_grid((k + TILE_SIZE - 1) / TILE_SIZE,
                         (n + TILE_SIZE - 1) / TILE_SIZE);

    variant.kernel<<<blocks_per_grid, threads_per_block>>>(
        device_A, device_B, device_C, n, m, k);
}

// Plain triple loop; used as the reference for every shape.
static void matmul_cpu_reference(const float* A, const float* B, float* C,
                                 int n, int m, int k)
{
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < m; ++inner) {
                sum += A[(size_t)row * m + inner] * B[(size_t)inner * k + col];
            }
            C[(size_t)row * k + col] = sum;
        }
    }
}

// All buffers for one shape.
struct MatmulBuffers {
    int n, m, k;
    size_t bytes_A, bytes_B, bytes_C;

    float* host_A;
    float* host_B;
    float* host_C_gpu;
    float* host_C_reference;

    float* device_A;
    float* device_B;
    float* device_C;
};

static MatmulBuffers allocate_buffers(int n, int m, int k, bool need_reference)
{
    MatmulBuffers buffers;
    buffers.n = n;
    buffers.m = m;
    buffers.k = k;

    buffers.bytes_A = (size_t)n * m * sizeof(float);
    buffers.bytes_B = (size_t)m * k * sizeof(float);
    buffers.bytes_C = (size_t)n * k * sizeof(float);

    buffers.host_A           = (float*)malloc(buffers.bytes_A);
    buffers.host_B           = (float*)malloc(buffers.bytes_B);
    buffers.host_C_gpu       = (float*)malloc(buffers.bytes_C);
    buffers.host_C_reference = (float*)malloc(buffers.bytes_C);

    fill_random(buffers.host_A, (size_t)n * m, 1);
    fill_random(buffers.host_B, (size_t)m * k, 2);

    if (need_reference) {
        matmul_cpu_reference(buffers.host_A, buffers.host_B,
                             buffers.host_C_reference, n, m, k);
    }

    CUDA_CHECK(cudaMalloc(&buffers.device_A, buffers.bytes_A));
    CUDA_CHECK(cudaMalloc(&buffers.device_B, buffers.bytes_B));
    CUDA_CHECK(cudaMalloc(&buffers.device_C, buffers.bytes_C));

    CUDA_CHECK(cudaMemcpy(buffers.device_A, buffers.host_A,
                          buffers.bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.device_B, buffers.host_B,
                          buffers.bytes_B, cudaMemcpyHostToDevice));
    return buffers;
}

static void free_buffers(MatmulBuffers& buffers)
{
    free(buffers.host_A);
    free(buffers.host_B);
    free(buffers.host_C_gpu);
    free(buffers.host_C_reference);

    CUDA_CHECK(cudaFree(buffers.device_A));
    CUDA_CHECK(cudaFree(buffers.device_B));
    CUDA_CHECK(cudaFree(buffers.device_C));
}

// ---------------------------------------------------------------------------
// Correctness
// ---------------------------------------------------------------------------

struct MatmulShape {
    int n;   // rows of A and C
    int m;   // inner dimension
    int k;   // columns of B and C
};

// Runs every variant on one shape. C is pre-filled with NaN so an element
// a kernel never writes fails the check. Prints one table row.
static bool check_shape(MatmulShape shape)
{
    MatmulBuffers buffers = allocate_buffers(shape.n, shape.m, shape.k, true);
    size_t element_count_C = (size_t)shape.n * shape.k;

    char label[96];
    bool shape_correct = true;

    printf("| %5d | %5d | %5d |", shape.n, shape.m, shape.k);

    for (int v = 0; v < variant_count; ++v) {
        const int all_bits_set = 0xFF;   // 0xFFFFFFFF is a NaN
        CUDA_CHECK(cudaMemset(buffers.device_C, all_bits_set, buffers.bytes_C));

        launch_variant(variants[v], buffers.device_A, buffers.device_B,
                       buffers.device_C, shape.n, shape.m, shape.k);
        CUDA_CHECK_KERNEL(true);

        CUDA_CHECK(cudaMemcpy(buffers.host_C_gpu, buffers.device_C,
                              buffers.bytes_C, cudaMemcpyDeviceToHost));

        snprintf(label, sizeof(label), "%s, %dx%d * %dx%d",
                 variants[v].name, shape.n, shape.m, shape.m, shape.k);

        bool is_correct = verify(buffers.host_C_gpu, buffers.host_C_reference,
                                 element_count_C, 1e-3f, label);
        printf(" %s |", is_correct ? "PASS" : "FAIL");
        shape_correct = shape_correct && is_correct;
    }
    printf("\n");

    free_buffers(buffers);
    return shape_correct;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

static int compare_floats_ascending(const void* left, const void* right)
{
    float left_value  = *(const float*)left;
    float right_value = *(const float*)right;
    return (left_value > right_value) - (left_value < right_value);
}

static float median_time_ms(const KernelVariant& variant,
                            const MatmulBuffers& buffers)
{
    const int warmup_launches = 2;
    const int timed_launches  = 10;

    for (int launch = 0; launch < warmup_launches; ++launch) {
        launch_variant(variant, buffers.device_A, buffers.device_B,
                       buffers.device_C, buffers.n, buffers.m, buffers.k);
    }
    CUDA_CHECK_KERNEL(true);

    float launch_times_ms[timed_launches];
    GpuTimer timer;
    for (int launch = 0; launch < timed_launches; ++launch) {
        timer.start();
        launch_variant(variant, buffers.device_A, buffers.device_B,
                       buffers.device_C, buffers.n, buffers.m, buffers.k);
        launch_times_ms[launch] = timer.stop();
    }
    CUDA_CHECK_KERNEL(false);

    qsort(launch_times_ms, timed_launches, sizeof(float),
          compare_floats_ascending);
    return launch_times_ms[timed_launches / 2];
}

static void time_square(int width)
{
    // No CPU reference needed for timing (it would take minutes at 4096).
    MatmulBuffers buffers = allocate_buffers(width, width, width, false);
    double flop_count = 2.0 * width * (double)width * width;

    float baseline_ms = 0.0f;
    for (int v = 0; v < variant_count; ++v) {
        float median_ms = median_time_ms(variants[v], buffers);
        if (v == 0)
            baseline_ms = median_ms;

        double gflops = flop_count / (median_ms * 1e-3) / 1e9;
        printf("| %5d | %-34s | %10.3f | %8.1f | %6.2fx |\n",
               width, variants[v].name, median_ms, gflops,
               median_ms / baseline_ms);
    }
    free_buffers(buffers);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main()
{
    print_device_info();
    printf("TILE_SIZE = %d, BLOCK_ROWS = %d, outputs per thread = %d\n\n",
           TILE_SIZE, BLOCK_ROWS, OUTPUTS_PER_THREAD);

    const MatmulShape test_shapes[] = {
        {   1,    1,    1},   // smallest possible
        {  32,   32,   32},   // exactly one tile, one phase
        {  64,   64,   64},   // exact multiples
        {  33,   33,   33},   // one full tile + 1 in every direction
        {1025, 1025, 1025},   // square, partial last tile
        {   7,    5,    3},   // all dims smaller than one tile
        {1000,   37,  513},   // nothing a multiple of 32, short inner dim
        { 100,    1,  100},   // inner dim 1 (outer product)
        {   1,  100,    1},   // one output (dot product)
        {   1, 1000,  777},   // C is a single row
        { 777, 1000,    1},   // C is a single column
        {  65,  200,   31},   // n > k, inner dim not a multiple
    };
    const int test_count = sizeof(test_shapes) / sizeof(test_shapes[0]);

    printf("## Correctness (checked against one CPU reference)\n\n");
    printf("|     n |     m |     k | baseline | coarsened |\n");
    printf("|------:|------:|------:|:---|:---|\n");

    bool all_correct = true;
    for (int test = 0; test < test_count; ++test) {
        all_correct = check_shape(test_shapes[test]) && all_correct;
    }

    if (!all_correct) {
        printf("\nSome shapes failed; skipping timing.\n");
        return EXIT_FAILURE;
    }

    printf("\n## Timing, square (median of 10; ratio vs baseline)\n\n");
    printf("| width | kernel                             |  time (ms) |  GFLOP/s |  ratio  |\n");
    printf("|------:|:-----------------------------------|-----------:|---------:|--------:|\n");
    time_square(2048);
    time_square(4096);

    return EXIT_SUCCESS;
}

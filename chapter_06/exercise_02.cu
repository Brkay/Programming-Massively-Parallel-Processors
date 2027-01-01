// exercise_02.cu  (chapter 6, exercise 2: corner turning)
//
// Compares four tiled matmul kernels.  C = A * B, with
//   A: n x m, row-major
//   B: m x k, row-major OR column-major (depends on the kernel)
//   C: n x k, row-major
//
//   1. matrixMulCornerTuning            B row-major
//   2. matrixMulCornerTuningColMajorB   B column-major, naive B load
//   3. matrixMulCornerTurningColMajorB  B column-major, corner-turned B load
//   4. matrixMulCornerTurningColMajorBPadded   same as 3, with B_ds padded to TILE+1
//
// How correctness is checked:
//   - B is generated ONCE, row-major (B_row).
//   - B_col is built on the host as the transpose of that memory layout,
//     i.e. the SAME matrix stored column-major.
//   - Kernel 1 gets B_row, kernels 2-4 get B_col.
//   - All four must match ONE CPU reference computed from B_row.
//   So the column-major kernels are checked against a reference that never
//   uses column-major indexing; a layout mistake cannot cancel out.
//
// Run order:
//   1. Correctness on 12 shapes (mostly not multiples of TILE_SIZE).
//      Stops before timing if anything fails.
//   2. Timing on square 2048 and 4096 (median of 10 launches).
//
// Suggested ncu run (profile the first 4096 launch of one kernel):
//   Each kernel is launched 12 times in the correctness table and
//   12 times at width 2048, so its first 4096 launch is number 25:
//   skip 24 launches of that kernel, then profile 1.
//   ncu --set detailed --import-source yes \
//       --kernel-name regex:'^matrixMulCornerTurningColMajorB$' \
//       --launch-skip 24 --launch-count 1 \
//       -o kernel3_4096 ./ch06_exercise_02
//   Repeat with the other three kernel names (kernel1_4096 ... ).
//   Compare: Memory Workload Analysis -> Sectors/Req of the B global load
//   (expected about 32 for kernel 2, 4 for kernels 1, 3, 4) and
//   shared-memory Bank Conflicts on the B_ds store (large for 3, ~0 for 4).

#include "../common/cuda_utils.cuh"

// Tile edge length. Also blockDim.x and blockDim.y.
#define TILE_SIZE 32

// ===========================================================================
// Kernel 1: B row-major
// ===========================================================================
__global__ void matrixMulCornerTuning(const float* __restrict__ A,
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
        {
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + i * TILE_SIZE + threadIdx.x];
        }
        else
        {
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // B tile: row from the phase, column from the block
        if (threadIdx.y + i * TILE_SIZE < m && col < k)
        {
            B_ds[threadIdx.y][threadIdx.x] = B[(threadIdx.y + i * TILE_SIZE) * k + col];
        }
        else
        {
            B_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++)
        {
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < k)
    {
        C[row * k + col] = Pvalue;
    }
}

// ===========================================================================
// Kernel 2: B column-major, naive B load
// ===========================================================================
__global__ void matrixMulCornerTuningColMajorB(const float* __restrict__ A,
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
        if (row < n && i * TILE_SIZE + threadIdx.x < m)
        {
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + i * TILE_SIZE + threadIdx.x];
        }
        else
        {
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // B is column-major: element (inner, col) lives at col * m + inner.
        // threadIdx.x moves col -> neighbours are m floats apart (uncoalesced).
        if (threadIdx.y + i * TILE_SIZE < m && col < k)
        {
            B_ds[threadIdx.y][threadIdx.x] = B[col * m + (threadIdx.y + i * TILE_SIZE)];
        }
        else
        {
            B_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++)
        {
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < k)
    {
        C[row * k + col] = Pvalue;
    }
}

// ===========================================================================
// Kernels 3 and 4: corner-turned B load. One template, padding as a parameter
// (B_PADDING = 0 -> kernel 3, B_PADDING = 1 -> kernel 4).
// ===========================================================================
template <int B_PADDING>
__device__ void matmulCornerTurningBody(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        const int n,
                                        const int m,
                                        const int k)
{
    __shared__ float A_ds[TILE_SIZE][TILE_SIZE];
    __shared__ float B_ds[TILE_SIZE][TILE_SIZE + B_PADDING];

    unsigned int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    unsigned int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float Pvalue = 0.0f;

    int numPhases = (m + TILE_SIZE - 1) / TILE_SIZE;

    for (int i = 0; i < numPhases; i++)
    {
        // A tile (row-major): threadIdx.x walks along a row -> coalesced
        unsigned int aCol = i * TILE_SIZE + threadIdx.x;

        if (row < n && aCol < m)
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + aCol];
        else
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;

        // B tile (column-major), corner-turned:
        // threadIdx.x walks down a column of B (contiguous) -> coalesced,
        // threadIdx.y picks the column. Stored transposed so B_ds stays
        // [local inner][local column] and the compute loop is unchanged.
        unsigned int bInner = i * TILE_SIZE + threadIdx.x;
        unsigned int bCol   = blockIdx.x * TILE_SIZE + threadIdx.y;

        if (bInner < m && bCol < k)
            B_ds[threadIdx.x][threadIdx.y] = B[bCol * m + bInner];
        else
            B_ds[threadIdx.x][threadIdx.y] = 0.0f;

        __syncthreads();

        for (int j = 0; j < TILE_SIZE; j++)
        {
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < k)
    {
        C[row * k + col] = Pvalue;
    }
}

__global__ void matrixMulCornerTurningColMajorB(const float* __restrict__ A,
                                                const float* __restrict__ B,
                                                float* __restrict__ C,
                                                const int n,
                                                const int m,
                                                const int k)
{
    matmulCornerTurningBody<0>(A, B, C, n, m, k);
}

__global__ void matrixMulCornerTurningColMajorBPadded(const float* __restrict__ A,
                                                      const float* __restrict__ B,
                                                      float* __restrict__ C,
                                                      const int n,
                                                      const int m,
                                                      const int k)
{
    matmulCornerTurningBody<1>(A, B, C, n, m, k);
}

// ===========================================================================
// Harness
// ===========================================================================

// Which kernel, and which layout of B it expects.
enum BLayout { B_ROW_MAJOR, B_COLUMN_MAJOR };

// The pointer type spells out __restrict__ and const int exactly like the
// kernels. nvcc accepts it either way (top-level qualifiers on parameters are
// not part of a function's type), but CLion's analyzer is stricter.
typedef void (*MatmulKernel)(const float* __restrict__,
                             const float* __restrict__,
                             float* __restrict__,
                             const int, const int, const int);

struct KernelVariant {
    const char*  name;
    MatmulKernel kernel;
    BLayout      b_layout;
};

static const KernelVariant variants[] = {
    {"1 row-major B",                matrixMulCornerTuning,                 B_ROW_MAJOR},
    {"2 col-major B, naive",         matrixMulCornerTuningColMajorB,        B_COLUMN_MAJOR},
    {"3 col-major B, corner-turned", matrixMulCornerTurningColMajorB,       B_COLUMN_MAJOR},
    {"4 col-major B, turned+padded", matrixMulCornerTurningColMajorBPadded, B_COLUMN_MAJOR},
};
static const int variant_count = sizeof(variants) / sizeof(variants[0]);

static void launch_variant(const KernelVariant& variant,
                           const float* device_A,
                           const float* device_B,
                           float* device_C,
                           int n, int m, int k)
{
    dim3 threads_per_block(TILE_SIZE, TILE_SIZE);
    dim3 blocks_per_grid((k + TILE_SIZE - 1) / TILE_SIZE,
                         (n + TILE_SIZE - 1) / TILE_SIZE);

    variant.kernel<<<blocks_per_grid, threads_per_block>>>(
        device_A, device_B, device_C, n, m, k);
}

// B_col[col * m + inner] = B_row[inner * k + col]:
// the same m x k matrix, stored column by column.
static void row_major_to_column_major(const float* B_row, float* B_col,
                                      int m, int k)
{
    for (int inner = 0; inner < m; ++inner) {
        for (int col = 0; col < k; ++col) {
            B_col[(size_t)col * m + inner] = B_row[(size_t)inner * k + col];
        }
    }
}

// CPU reference using ONLY row-major indexing.
static void matmul_cpu_row_major(const float* A, const float* B_row, float* C,
                                 int n, int m, int k)
{
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < k; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < m; ++inner) {
                sum += A[(size_t)row * m + inner] * B_row[(size_t)inner * k + col];
            }
            C[(size_t)row * k + col] = sum;
        }
    }
}

// All buffers for one shape. Device holds BOTH layouts of B.
struct MatmulBuffers {
    int n, m, k;
    size_t bytes_A, bytes_B, bytes_C;

    float* host_A;
    float* host_B_row;
    float* host_B_col;
    float* host_C_gpu;
    float* host_C_reference;

    float* device_A;
    float* device_B_row;
    float* device_B_col;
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
    buffers.host_B_row       = (float*)malloc(buffers.bytes_B);
    buffers.host_B_col       = (float*)malloc(buffers.bytes_B);
    buffers.host_C_gpu       = (float*)malloc(buffers.bytes_C);
    buffers.host_C_reference = (float*)malloc(buffers.bytes_C);

    fill_random(buffers.host_A,     (size_t)n * m, 1);
    fill_random(buffers.host_B_row, (size_t)m * k, 2);
    row_major_to_column_major(buffers.host_B_row, buffers.host_B_col, m, k);

    if (need_reference) {
        matmul_cpu_row_major(buffers.host_A, buffers.host_B_row,
                             buffers.host_C_reference, n, m, k);
    }

    CUDA_CHECK(cudaMalloc(&buffers.device_A,     buffers.bytes_A));
    CUDA_CHECK(cudaMalloc(&buffers.device_B_row, buffers.bytes_B));
    CUDA_CHECK(cudaMalloc(&buffers.device_B_col, buffers.bytes_B));
    CUDA_CHECK(cudaMalloc(&buffers.device_C,     buffers.bytes_C));

    CUDA_CHECK(cudaMemcpy(buffers.device_A, buffers.host_A,
                          buffers.bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.device_B_row, buffers.host_B_row,
                          buffers.bytes_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.device_B_col, buffers.host_B_col,
                          buffers.bytes_B, cudaMemcpyHostToDevice));
    return buffers;
}

static void free_buffers(MatmulBuffers& buffers)
{
    free(buffers.host_A);
    free(buffers.host_B_row);
    free(buffers.host_B_col);
    free(buffers.host_C_gpu);
    free(buffers.host_C_reference);

    CUDA_CHECK(cudaFree(buffers.device_A));
    CUDA_CHECK(cudaFree(buffers.device_B_row));
    CUDA_CHECK(cudaFree(buffers.device_B_col));
    CUDA_CHECK(cudaFree(buffers.device_C));
}

static const float* device_B_for(const MatmulBuffers& buffers, BLayout layout)
{
    if (layout == B_ROW_MAJOR)
        return buffers.device_B_row;
    return buffers.device_B_col;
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

        launch_variant(variants[v], buffers.device_A,
                       device_B_for(buffers, variants[v].b_layout),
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
    const float* device_B = device_B_for(buffers, variant.b_layout);

    for (int launch = 0; launch < warmup_launches; ++launch) {
        launch_variant(variant, buffers.device_A, device_B, buffers.device_C,
                       buffers.n, buffers.m, buffers.k);
    }
    CUDA_CHECK_KERNEL(true);

    float launch_times_ms[timed_launches];
    GpuTimer timer;
    for (int launch = 0; launch < timed_launches; ++launch) {
        timer.start();
        launch_variant(variant, buffers.device_A, device_B, buffers.device_C,
                       buffers.n, buffers.m, buffers.k);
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
        printf("| %5d | %-30s | %10.3f | %8.1f | %6.2fx |\n",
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
    printf("TILE_SIZE = %d\n\n", TILE_SIZE);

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

    printf("## Correctness (all checked against one row-major CPU reference)\n\n");
    printf("|     n |     m |     k |");
    for (int v = 0; v < variant_count; ++v)
        printf(" K%d |", v + 1);
    printf("\n|------:|------:|------:|");
    for (int v = 0; v < variant_count; ++v)
        printf(":---|");
    printf("\n");

    bool all_correct = true;
    for (int test = 0; test < test_count; ++test) {
        all_correct = check_shape(test_shapes[test]) && all_correct;
    }

    if (!all_correct) {
        printf("\nSome shapes failed; skipping timing.\n");
        return EXIT_FAILURE;
    }

    printf("\n## Timing, square (median of 10; ratio vs kernel 1)\n\n");
    printf("| width | kernel                         |  time (ms) |  GFLOP/s |  ratio  |\n");
    printf("|------:|:-------------------------------|-----------:|---------:|--------:|\n");
    time_square(2048);
    time_square(4096);

    return EXIT_SUCCESS;
}

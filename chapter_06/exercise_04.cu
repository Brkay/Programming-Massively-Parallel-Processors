// exercise_04.cu  (chapter 6, exercise 4: vector addition with float4 loads)
//
//   vecAdd        float4 for the first 4*(N/4) elements,
//                 one thread walks the up-to-3 leftover elements.
//   vecAddScalar  plain one-float-per-thread version, for comparison.
//
// Run order:
//   1. Correctness on N values chosen to hit every boundary case
//      (N < 4, N not divisible by 4, N/4 an exact multiple of the block size,
//      and the same +1/+2/+3). C is pre-filled with NaN so any element the
//      kernel forgets to write fails.
//   2. Timing on N = 2^26 (+3) for both kernels: time and effective GB/s
//      (12 bytes per element: read a, read b, write c).
//
// Suggested ncu check (one launch each):
//   ncu --set detailed --launch-count 2 --kernel-name regex:vecAdd ./ch06_exercise_04
//   Compare: same DRAM bytes, ~4x fewer load instructions for vecAdd,
//   and LDG.E.128 in its SASS (Source page).

#include "../common/cuda_utils.cuh"

#define STRIDE 4   // floats per float4

// ===========================================================================
// Kernel
// ===========================================================================
__global__ void vecAdd(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ c,
                       const int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;      // index in float4 units

    if (i < N / STRIDE)
    {
        float4 a4 = reinterpret_cast<const float4*>(a)[i];
        float4 b4 = reinterpret_cast<const float4*>(b)[i];
        float4 c4;
        c4.x = a4.x + b4.x;
        c4.y = a4.y + b4.y;
        c4.z = a4.z + b4.z;
        c4.w = a4.w + b4.w;

        reinterpret_cast<float4*>(c)[i] = c4;
    }
    else
    {
        int idx = i * STRIDE;
        while (idx < N)
        {
            c[idx] = a[idx] + b[idx];
            idx++;
        }
    }
}

// Scalar reference kernel: one element per thread.
__global__ void vecAddScalar(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ c,
                             const int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N)
    {
        c[i] = a[i] + b[i];
    }
}

// ===========================================================================
// Launchers
// ===========================================================================

static const int THREADS_PER_BLOCK = 256;

static int blocks_for_vector_kernel(int N)
{
    // ceil(ceil(N / T) / 4) == ceil(N / (4T)).
    return ((N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK + STRIDE - 1) / STRIDE;
}

static void launch_vector(const float* a, const float* b, float* c, int N)
{
    vecAdd<<<blocks_for_vector_kernel(N), THREADS_PER_BLOCK>>>(a, b, c, N);
}

static void launch_scalar(const float* a, const float* b, float* c, int N)
{
    int blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    vecAddScalar<<<blocks, THREADS_PER_BLOCK>>>(a, b, c, N);
}

// ===========================================================================
// Buffers
// ===========================================================================

struct VecBuffers {
    int N;
    size_t bytes;

    float* host_a;
    float* host_b;
    float* host_c_gpu;
    float* host_c_reference;

    float* device_a;
    float* device_b;
    float* device_c;
};

static VecBuffers allocate_buffers(int N)
{
    VecBuffers buffers;
    buffers.N = N;
    buffers.bytes = (size_t)N * sizeof(float);

    buffers.host_a           = (float*)malloc(buffers.bytes);
    buffers.host_b           = (float*)malloc(buffers.bytes);
    buffers.host_c_gpu       = (float*)malloc(buffers.bytes);
    buffers.host_c_reference = (float*)malloc(buffers.bytes);

    fill_random(buffers.host_a, N, 1);
    fill_random(buffers.host_b, N, 2);
    for (int i = 0; i < N; ++i) {
        buffers.host_c_reference[i] = buffers.host_a[i] + buffers.host_b[i];
    }

    // cudaMalloc returns 256-byte aligned pointers, so float4 access is legal.
    CUDA_CHECK(cudaMalloc(&buffers.device_a, buffers.bytes));
    CUDA_CHECK(cudaMalloc(&buffers.device_b, buffers.bytes));
    CUDA_CHECK(cudaMalloc(&buffers.device_c, buffers.bytes));

    CUDA_CHECK(cudaMemcpy(buffers.device_a, buffers.host_a,
                          buffers.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers.device_b, buffers.host_b,
                          buffers.bytes, cudaMemcpyHostToDevice));
    return buffers;
}

static void free_buffers(VecBuffers& buffers)
{
    free(buffers.host_a);
    free(buffers.host_b);
    free(buffers.host_c_gpu);
    free(buffers.host_c_reference);

    CUDA_CHECK(cudaFree(buffers.device_a));
    CUDA_CHECK(cudaFree(buffers.device_b));
    CUDA_CHECK(cudaFree(buffers.device_c));
}

// ===========================================================================
// Correctness
// ===========================================================================

static bool check_size(int N, const char* reason)
{
    VecBuffers buffers = allocate_buffers(N);

    const int all_bits_set = 0xFF;   // 0xFFFFFFFF is a NaN
    CUDA_CHECK(cudaMemset(buffers.device_c, all_bits_set, buffers.bytes));

    launch_vector(buffers.device_a, buffers.device_b, buffers.device_c, N);
    CUDA_CHECK_KERNEL(true);

    CUDA_CHECK(cudaMemcpy(buffers.host_c_gpu, buffers.device_c,
                          buffers.bytes, cudaMemcpyDeviceToHost));

    char label[64];
    snprintf(label, sizeof(label), "vecAdd N=%d", N);
    bool is_correct = verify(buffers.host_c_gpu, buffers.host_c_reference,
                             N, 1e-6f, label);

    int blocks = blocks_for_vector_kernel(N);
    printf("| %10d | %6d | %8d | %8d | %-40s | %s |\n",
           N, N % STRIDE, blocks * THREADS_PER_BLOCK, N / STRIDE + 1,
           reason, is_correct ? "PASS" : "FAIL");

    free_buffers(buffers);
    return is_correct;
}

// ===========================================================================
// Timing
// ===========================================================================

template <typename Launcher>
static void time_one(const char* name, Launcher launch, const VecBuffers& buffers)
{
    float mean_ms = time_kernel([&]() {
        launch(buffers.device_a, buffers.device_b, buffers.device_c, buffers.N);
    }, 20);

    double bytes_moved = 3.0 * buffers.bytes;   // read a, read b, write c
    double gigabytes_per_second = bytes_moved / (mean_ms * 1e-3) / 1e9;

    printf("| %10d | %-14s | %9.3f | %8.1f |\n",
           buffers.N, name, mean_ms, gigabytes_per_second);
}

// ===========================================================================
// Main
// ===========================================================================

int main()
{
    print_device_info();
    printf("THREADS_PER_BLOCK = %d, STRIDE = %d\n\n", THREADS_PER_BLOCK, STRIDE);

    // One float4 per thread, so N = 4 * 256 * blocks makes N/4 an exact
    // multiple of the block size: the tail thread then needs its own block.
    const int exact_multiple = STRIDE * THREADS_PER_BLOCK * 4;   // 4096

    struct SizeCase { int N; const char* reason; };
    const SizeCase sizes[] = {
        {1,                  "N < 4: thread 0 does the whole tail"},
        {2,                  "N < 4"},
        {3,                  "N < 4"},
        {4,                  "exactly one float4, no tail"},
        {5,                  "one float4 + 1 leftover"},
        {1030,               "not divisible by 4 (2 leftovers)"},
        {exact_multiple,     "N/4 exact multiple of block, no tail"},
        {exact_multiple + 1, "N/4 exact multiple of block, +1"},
        {exact_multiple + 2, "N/4 exact multiple of block, +2"},
        {exact_multiple + 3, "N/4 exact multiple of block, +3"},
        {(1 << 20) + 3,      "large, 3 leftovers"},
    };
    const int size_count = sizeof(sizes) / sizeof(sizes[0]);

    printf("## Correctness (vecAdd)\n\n");
    printf("|          N | N %% 4 | threads  | needed   | case                                     | result |\n");
    printf("|-----------:|-------:|---------:|---------:|:-----------------------------------------|:-------|\n");

    bool all_correct = true;
    for (int s = 0; s < size_count; ++s) {
        all_correct = check_size(sizes[s].N, sizes[s].reason) && all_correct;
    }
    printf("\n('needed' = N/4 + 1, the vector threads plus the tail thread.)\n");

    if (!all_correct) {
        printf("\nSome sizes failed; skipping timing.\n");
        return EXIT_FAILURE;
    }

    printf("\n## Timing (mean of 20 launches)\n\n");
    printf("|          N | kernel         | time (ms) |   GB/s   |\n");
    printf("|-----------:|:---------------|----------:|---------:|\n");

    // 2^26 is timed twice, before and after 2^26 + 3, so an order effect
    // (clocks, memory placement) shows up as a difference between the two.
    const int timing_sizes[] = {1 << 26, (1 << 26) + 3, 1 << 26};
    const int timing_count = sizeof(timing_sizes) / sizeof(timing_sizes[0]);
    for (int t = 0; t < timing_count; ++t) {
        VecBuffers buffers = allocate_buffers(timing_sizes[t]);
        time_one("vecAdd float4", launch_vector, buffers);
        time_one("scalar",        launch_scalar, buffers);
        free_buffers(buffers);
    }

    return EXIT_SUCCESS;
}

# PMPP 5th ed. — Chapter 3 answers

Code: [`exercise_01.cu`](exercise_01.cu) · shared helpers: [`../common/cuda_utils.cuh`](../common/cuda_utils.cuh)

## Exercise 1 — Matrix multiplication variants

> In this chapter, we implemented a matrix multiplication kernel that has each thread produce one output matrix element. In this question, you will implement different matrix-matrix multiplication kernels and compare them.
> a. Write a kernel that has each thread produce one output matrix row. Fill in the execution configuration parameters for the design.
> b. Write a kernel that has each thread produce one output matrix column. Fill in the execution configuration parameters for the design.
> c. Analyze the pros and cons of each kernel design above.

### a) One output row per thread

```cuda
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

dim3 dimBlock(256, 1, 1);
dim3 dimGrid((Width + 255) / 256, 1, 1);
MatrixMulKernelThreadPerRow<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, Width);
```

### b) One output column per thread

```cuda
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

dim3 dimBlock(256, 1, 1);
dim3 dimGrid((Width + 255) / 256, 1, 1);
MatrixMulKernelThreadPerCol<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, Width);
```

### c) Pros and cons

- **Same amount of work.** Both kernels issue the same number of global loads (2·Width³ in total). What differs is how a warp's loads map to memory transactions.
- **Memory access (column kernel wins).** At a fixed `k`, a warp's 32 threads have consecutive indices:
  - Row kernel: the `M[row*Width+k]` reads and the `P` writes are strided by `Width`, so each lands in a different cache line (uncoalesced). All threads read the same `N[k*Width+col]` (a broadcast, which is cheap).
  - Column kernel: all threads read the same `M` address (broadcast). The `N` reads and `P` writes are consecutive (coalesced).
- **Shape dependence.** For a non-square P (m × o), the row kernel launches m threads and the column kernel launches o threads. A tall P (m ≫ o) can make the row kernel worthwhile despite its uncoalesced accesses, but only when the extra parallelism outweighs the lost coalescing.
- **Conclusion.** One element per thread > one column per thread > one row per thread (for square matrices).

### Runtime (RTX 4080)

Release build, mean of 3 runs (1 run at 2048), all results verified against a CPU reference.

| Width | Kernel | Time (ms) | GFLOP/s | Verified |
|---|---|---|---|---|
| 256 | One element/thread | 0.018 | 1834.2 | PASS |
| 256 | (a) One row/thread | 7.822 | 4.3 | PASS |
| 256 | (b) One column/thread | 1.362 | 24.6 | PASS |
| 512 | One element/thread | 0.097 | 2760.9 | PASS |
| 512 | (a) One row/thread | 28.228 | 9.5 | PASS |
| 512 | (b) One column/thread | 4.445 | 60.4 | PASS |
| 1024 | One element/thread | 0.639 | 3362.6 | PASS |
| 1024 | (a) One row/thread | 100.670 | 21.3 | PASS |
| 1024 | (b) One column/thread | 18.743 | 114.6 | PASS |
| 2048 | One element/thread | 5.058 | 3396.7 | PASS |
| 2048 | (a) One row/thread | 400.332 | 42.9 | PASS |
| 2048 | (b) One column/thread | 75.209 | 228.4 | PASS |

**Observations**

- **Column vs row is about 5.3–6.4× at every width.** This is the coalescing effect. It is smaller than the 32× worst case because each row-kernel thread walks along its own row of M, so a 128 B cache line it loads serves the next 31 `k` steps from L1.
- **Row/col time grows about 4× per doubling of Width, even though the work grows 8×.** Doubling Width also doubles the thread count, and the GPU still has idle SMs to absorb them (2048 threads = 8 blocks, so at most 8 of 76 SMs are busy). Their GFLOP/s therefore doubles with every step, but they are still starved for parallelism.
- **Element kernel time grows about 8× per doubling once Width ≥ 1024 (0.639 → 5.058 ms).** The GPU is full, so time scales with the work, and throughput plateaus at about 3.4 TFLOP/s. At 256 it only reaches 1.8 TFLOP/s: 65K threads don't fill the GPU and launch overhead dominates the 18 µs.
- **Element vs column at 1024: about 29× faster.** Parallelism matters more than coalescing here.
- **3.4 TFLOP/s is about 7% of the 4080's FP32 peak (about 49 TFLOP/s).** The kernel does 2 loads (8 B) per 2 FLOPs. Without caches it would need about 13.6 TB/s, about 19× the 717 GB/s DRAM bandwidth, so L1/L2 reuse is already doing most of the work. Tiling with shared memory (chapter 5) makes that reuse explicit.

### Block-size sweep (row/column kernels)

The total thread count is always `Width`. The block size only decides how many blocks, and therefore how many SMs, share the work.

| Width | Kernel | Block size | Blocks launched | Time (ms) | GFLOP/s | Verified |
|---|---|---|---|---|---|---|
| 1024 | (a) row | 32 | 32 | 27.880 | 77.0 | PASS |
| 1024 | (a) row | 64 | 16 | 35.239 | 60.9 | PASS |
| 1024 | (a) row | 128 | 8 | 59.467 | 36.1 | PASS |
| 1024 | (a) row | 256 | 4 | 100.165 | 21.4 | PASS |
| 1024 | (a) row | 512 | 2 | 202.582 | 10.6 | PASS |
| 1024 | (a) row | 1024 | 1 | 410.567 | 5.2 | PASS |
| 1024 | (b) column | 32 | 32 | 18.029 | 119.1 | PASS |
| 1024 | (b) column | 64 | 16 | 17.325 | 124.0 | PASS |
| 1024 | (b) column | 128 | 8 | 17.744 | 121.0 | PASS |
| 1024 | (b) column | 256 | 4 | 18.747 | 114.6 | PASS |
| 1024 | (b) column | 512 | 2 | 24.017 | 89.4 | PASS |
| 1024 | (b) column | 1024 | 1 | 47.899 | 44.8 | PASS |
| 2048 | (a) row | 32 | 64 | 111.330 | 154.3 | PASS |
| 2048 | (a) row | 64 | 32 | 142.893 | 120.2 | PASS |
| 2048 | (a) row | 128 | 16 | 230.608 | 74.5 | PASS |
| 2048 | (a) row | 256 | 8 | 400.785 | 42.9 | PASS |
| 2048 | (a) row | 512 | 4 | 819.072 | 21.0 | PASS |
| 2048 | (a) row | 1024 | 2 | 1575.517 | 10.9 | PASS |
| 2048 | (b) column | 32 | 64 | 69.652 | 246.7 | PASS |
| 2048 | (b) column | 64 | 32 | 69.760 | 246.3 | PASS |
| 2048 | (b) column | 128 | 16 | 71.558 | 240.1 | PASS |
| 2048 | (b) column | 256 | 8 | 75.130 | 228.7 | PASS |
| 2048 | (b) column | 512 | 4 | 97.676 | 175.9 | PASS |
| 2048 | (b) column | 1024 | 2 | 190.897 | 90.0 | PASS |

**Observations**

- **The row kernel is limited by per-SM throughput.** From 1024 down to 256 threads per block, halving the block size (doubling the SMs in use) halves the time almost exactly. Each warp-wide load of M is uncoalesced and becomes up to 32 separate transactions, so the load/store units and L1 of each SM saturate. More SMs means more of those units. Below 256 the gains shrink (about 1.7×, 1.6×, then 1.3×): as warps per SM drop toward 1, nothing is left to hide latency, and latency becomes the limit instead.
- **The column kernel is limited by latency.** It is flat from 32 to 256 threads per block. Its coalesced loads don't saturate an SM, so adding SMs doesn't help. Each thread runs a dependent chain of Width² multiply-adds, and the chain itself is the floor: 1024² iterations in about 17.3 ms and 2048² iterations in about 69.7 ms both work out to about 17 ns per iteration. It only slows down at 512 and 1024 threads per block, when 16–32 warps share one SM and that SM finally saturates.
- **The gap between them shrinks from about 5.4× (256 threads per block) to about 1.5–1.6× (32 threads per block).** Most of the coalescing penalty is a bandwidth penalty, and it hurts most when many warps share one SM.
- **Lesson:** when a design launches few threads, choose the block size so the grid covers as many SMs as possible. This never comes up for the one-element-per-thread kernel, because Width² threads fill the GPU at any reasonable block size. Even at its best, the column kernel (about 247 GFLOP/s) is still about 14× slower than one element per thread.

---

## Exercise 2 — Matrix-vector multiplication

> A matrix-vector multiplication takes an input matrix B and a vector c and produces one output vector a. Each element of the output vector a is the dot product of one row of the input matrix B and c, i.e., aᵢ = Σⱼ Bᵢⱼ × cⱼ. For simplicity, we will only handle square matrices whose elements are single precision floating-point numbers. Write a matrix-vector multiplication kernel and the host stub function that can be called with four parameters: pointer to the output vector a, pointer to the input matrix B, pointer to the input vector c, and the number of elements in each dimension N. Use one thread to calculate an output vector element.

Code: [`exercise_02.cu`](exercise_02.cu)

### Kernel

```cuda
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
```

### Host stub

```cuda
void matVecMul(float *a, float *B, float *c, int N) {
    size_t vecBytes = (size_t)N * sizeof(float);
    size_t matBytes = (size_t)N * N * sizeof(float);

    float *a_d, *B_d, *c_d;
    CUDA_CHECK(cudaMalloc((void **)&a_d, vecBytes));
    CUDA_CHECK(cudaMalloc((void **)&B_d, matBytes));
    CUDA_CHECK(cudaMalloc((void **)&c_d, vecBytes));

    CUDA_CHECK(cudaMemcpy(B_d, B, matBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c_d, c, vecBytes, cudaMemcpyHostToDevice));

    dim3 dimBlock(256);
    dim3 dimGrid((N + dimBlock.x - 1) / dimBlock.x);
    MatrixVecMulKernel<<<dimGrid, dimBlock>>>(a_d, B_d, c_d, N);
    CUDA_CHECK_KERNEL(true);

    CUDA_CHECK(cudaMemcpy(a, a_d, vecBytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(a_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(c_d));
}
```

### Runtime (RTX 4080)

All runs verified against a CPU reference. Effective bandwidth = bytes of B ÷ kernel time (B is ≥ 99.9% of the traffic). Peak DRAM bandwidth of the 4080 is about 717 GB/s, and its L2 is 64 MB.

**Host stub, end to end (block 256)**

| N | H2D (ms) | Kernel (ms) | D2H (ms) | Stub total (ms) | Kernel share | Verified |
|---|---|---|---|---|---|---|
| 1024 | 0.231 | 0.114 | 0.007 | 0.590 | 19.3% | PASS |
| 2048 | 0.701 | 0.221 | 0.009 | 1.379 | 16.0% | PASS |
| 4096 | 2.911 | 0.442 | 0.009 | 4.689 | 9.4% | PASS |
| 8192 | 12.555 | 0.875 | 0.013 | 17.895 | 4.9% | PASS |

**Kernel only (block 256, mean of 5)**

| N | Kernel | Time (ms) | Effective BW (GB/s) | Verified |
|---|---|---|---|---|
| 1024 | Row-major B (answer) | 0.110 | 38.1 | PASS |
| 1024 | Transposed B (coalesced) | 0.020 | 205.4 | PASS |
| 2048 | Row-major B (answer) | 0.219 | 76.6 | PASS |
| 2048 | Transposed B (coalesced) | 0.039 | 433.4 | PASS |
| 4096 | Row-major B (answer) | 0.438 | 153.3 | PASS |
| 4096 | Transposed B (coalesced) | 0.092 | 729.9 | PASS |
| 8192 | Row-major B (answer) | 0.870 | 308.7 | PASS |
| 8192 | Transposed B (coalesced) | 0.445 | 603.2 | PASS |

**Block-size sweep**

| N | Kernel | Block size | Blocks launched | Time (ms) | Effective BW (GB/s) | Verified |
|---|---|---|---|---|---|---|
| 2048 | Row-major B | 32 | 64 | 0.054 | 308.0 | PASS |
| 2048 | Row-major B | 64 | 32 | 0.069 | 243.6 | PASS |
| 2048 | Row-major B | 128 | 16 | 0.110 | 152.7 | PASS |
| 2048 | Row-major B | 256 | 8 | 0.218 | 76.9 | PASS |
| 2048 | Row-major B | 512 | 4 | 0.444 | 37.8 | PASS |
| 2048 | Row-major B | 1024 | 2 | 0.899 | 18.7 | PASS |
| 2048 | Transposed B | 32 | 64 | 0.038 | 442.8 | PASS |
| 2048 | Transposed B | 64 | 32 | 0.038 | 440.4 | PASS |
| 2048 | Transposed B | 128 | 16 | 0.038 | 443.0 | PASS |
| 2048 | Transposed B | 256 | 8 | 0.039 | 431.7 | PASS |
| 2048 | Transposed B | 512 | 4 | 0.055 | 306.9 | PASS |
| 2048 | Transposed B | 1024 | 2 | 0.107 | 156.7 | PASS |
| 8192 | Row-major B | 32 | 256 | 0.814 | 329.7 | PASS |
| 8192 | Row-major B | 64 | 128 | 0.810 | 331.2 | PASS |
| 8192 | Row-major B | 128 | 64 | 0.812 | 330.5 | PASS |
| 8192 | Row-major B | 256 | 32 | 0.869 | 308.8 | PASS |
| 8192 | Row-major B | 512 | 16 | 1.835 | 146.3 | PASS |
| 8192 | Row-major B | 1024 | 8 | 3.951 | 67.9 | PASS |
| 8192 | Transposed B | 32 | 256 | 0.436 | 616.3 | PASS |
| 8192 | Transposed B | 64 | 128 | 0.438 | 612.5 | PASS |
| 8192 | Transposed B | 128 | 64 | 0.436 | 615.9 | PASS |
| 8192 | Transposed B | 256 | 32 | 0.442 | 607.9 | PASS |
| 8192 | Transposed B | 512 | 16 | 0.444 | 604.6 | PASS |
| 8192 | Transposed B | 1024 | 8 | 0.474 | 566.2 | PASS |

### Analysis

- **The PCIe transfer dominates the stub.** Copying B in takes 2–14× longer than the kernel, and the kernel is only 5–19% of the stub's time. At N = 8192 the copy moves 256 MB in 12.6 ms, about 21 GB/s, which is the PCIe 4.0 ×16 limit for pageable host memory. The rest of the stub total is `cudaMalloc`/`cudaFree`. Matrix-vector multiply does 2 FLOPs per 4-byte element of B and reuses nothing, so offloading a single call is not worth it. It only pays off when B stays on the GPU across many calls, the way model weights do in inference.
- **The kernel is memory-bound, so the metric is GB/s, not FLOP/s.**
- **Row-major B (the answer) is uncoalesced.** This follows from the index formula, not from the timings: at a fixed `i`, a warp's 32 threads read `B[idx*N + i]` for 32 consecutive `idx`, so the addresses are `N` floats apart. This is the same pattern as the row kernel in exercise 1. With block 256 its time doubles when N doubles, even though B grows 4×. The number of blocks also doubles (4 → 32), so the reading that fits the sweep below is that each SM in use is saturated by uncoalesced requests, and doubling N brings twice as many SMs into play.
- **Storing B transposed makes the reads coalesced and gives a 2–5.6× speedup.** At N = 8192 (256 MB, much larger than the 64 MB L2) it reaches about 610 GB/s, about 85% of DRAM peak. That is the real ceiling for this operation. The 730 GB/s at N = 4096 is above DRAM peak because the 64 MB matrix largely stays in L2 between the repeated timed runs, so that number measures partly L2, not DRAM.
- **Block size works as in exercise 1.** Row-major needs many SMs because each SM saturates on uncoalesced requests: at N = 2048, halving the block size roughly halves the time down to 128 threads per block. At N = 8192 it plateaus at about 330 GB/s once at least 64 blocks are in flight. The transposed kernel is almost flat. At N = 8192, even 8 blocks of 1024 (8 SMs) reach 566 GB/s, because coalesced requests let a few SMs nearly saturate DRAM.
- **Why row-major tops out at about 330 GB/s (hypothesis, not yet profiled).** What the data shows: if each 4-byte load fetched its own 32-byte sector from DRAM with no reuse, effective bandwidth could not exceed about 717 / 8 ≈ 90 GB/s. Seeing 330 GB/s means caches serve most of the reuse along each thread's row (the next 7 loop steps fall in the same sector). Which cache (L1 or L2) does it, and whether the limit is L1/LSU request throughput, is architectural reasoning that the timings cannot confirm. Nsight Compute can (sector hit rates, DRAM bytes read, requests vs. sectors per load).
- **The standard fix without transposing is one warp (or block) per row,** with the 32 threads striding along the row and combining their partial sums with a reduction (covered in the reduction chapter). That gives coalesced reads on row-major B, but it no longer uses one thread per output element.

---

## Exercise 3 — Counting threads and blocks

> `foo_kernel` launched with `M = 150`, `N = 300`, `bd(16, 32)`, `gd((N - 1)/16 + 1, (M - 1)/32 + 1)`.

`gd = ((300 − 1)/16 + 1, (150 − 1)/32 + 1) = (18 + 1, 4 + 1) = (19, 5)` (integer division).

| | Question | Answer |
|---|---|---|
| a | Threads per block | 16 × 32 = **512** |
| b | Threads in the grid | 512 × 95 = **48,640** |
| c | Blocks in the grid | 19 × 5 = **95** |
| d | Threads that execute line 05 (pass `row < M && col < N`) | 150 × 300 = **45,000** |

The 3,640 extra threads come from the grid covering 19 × 16 = 304 columns and 5 × 32 = 160 rows.

## Exercise 4 — 2D index (width 400, height 500; row 20, column 10)

| | Layout | Index |
|---|---|---|
| a | Row major: `row * width + col` | 20 × 400 + 10 = **8,010** |
| b | Column major: `col * height + row` | 10 × 500 + 20 = **5,020** |

## Exercise 5 — 3D index (width 400, height 500, depth 300; x = 10, y = 20, z = 5)

Row major: `z * (width * height) + y * width + x`

5 × (400 × 500) + 20 × 400 + 10 = 1,000,000 + 8,000 + 10 = **1,008,010**

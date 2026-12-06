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

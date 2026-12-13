# PMPP Chapter 5: Memory Architecture and Data Locality, Exercise Answers

> Exercise numbers follow the 5th edition. The exercise text is copied from what Berkay pasted in the thread. Berkay solves each one first; this file records the reviewed answer.

---

## Exercise 1
Consider matrix addition. Can one use shared memory to reduce the global memory bandwidth consumption? *Hint: analyze the elements accessed by each thread and see if there is any commonality between threads.*

**Answer: No.**

- **No reuse.** In `C[i] = A[i] + B[i]`, every element of A and B is read **exactly once, by exactly one thread**. Shared memory only saves global bandwidth when the same data is used more than once, either by several threads in a block (as in tiled matmul, where TILE threads share each loaded value) or by one thread repeatedly. With a reuse count of 1, staging through shared memory only adds a global → shared → register copy plus a barrier, which makes it slightly slower.
- **A cache doesn't help either.** Each byte must come from DRAM once, and nothing is read twice, so there's nothing to hit.
- **The traffic is already minimal.** 12 B per element (read A, read B, write C) for 1 FLOP gives I ≈ 0.083 FLOP/B, far left of the RTX 4080 ridge (~68 FLOP/B). The kernel is memory-bound by nature. The only optimization is to approach peak DRAM bandwidth: **coalesced** accesses (consecutive threads → consecutive addresses, so every fetched 32 B sector is fully used) and enough loads in flight.

### Follow-up: what if each thread computes two elements?
- **Global traffic: unchanged.** Each element is still read exactly once. Two elements per thread creates no reuse, so shared memory still has nothing to offer.
- **Performance: can improve slightly** (thread coarsening, chapter 6):
  - index math, bounds check and launch overhead are spread over 2 elements, with half as many threads;
  - a thread can issue all 4 loads before waiting (more memory-level parallelism, which helps hide DRAM latency);
  - adjacent pairs allow one `float2` load instead of two scalar loads.
- **The mapping matters for coalescing:**
  - adjacent pairs `(2t, 2t+1)` with scalar loads → each load instruction is stride-2 across the warp (half of each sector used per instruction; the other half is usually caught by L1/L2). With `float2` it's perfect.
  - strided pairs `(t, t + N/2)` or a grid-stride loop → every load instruction is fully coalesced.

---

## Exercise 2
Draw the equivalent of Fig. 5.7 for an 8×8 matrix multiplication with 2×2 tiling and 4×4 tiling. Verify that the reduction in global memory bandwidth is indeed proportional to the dimension size of the tiles.

*Check the sketch PDF: [ch05-ex02-sketch.pdf](ch05-ex02-sketch.pdf).*

**Setup:** P = M·N, all 8×8. One thread per P element, one block per output tile.

**What the drawing shows**
- **2×2 tiling:** the block for P₀₀, P₀₁, P₁₀, P₁₁ runs **4 phases**. In each phase its 4 threads load one 2×2 tile of M (rows 0–1) and one 2×2 tile of N (cols 0–1) into shared memory and add one partial product into their registers. The block for P₀₂…P₁₃ needs the **same M rows 0–1**, but it is a different block with its own shared memory, so it **reloads** them.
- **4×4 tiling:** the block for P₀₀…P₃₃ (16 outputs) runs **2 phases**, each loading a 4×4 M tile and a 4×4 N tile. Each loaded element is shared by 4 threads instead of 2.

**Verification 1: loads of one element (M₀₀).** M₀₀ is needed by every output in row 0 of P (8 outputs). It's loaded once per **block** in block-row 0:

| Scheme | Blocks in block-row 0 | Loads of M₀₀ | Reduction vs naive |
|---|---|---|---|
| Naive (no tiling) | n/a (1 load per output) | 8 | 1× |
| 2×2 tiles | 8 / 2 = 4 | **4** | **2×** |
| 4×4 tiles | 8 / 4 = 2 | **2** | **4×** |

**Verification 2: total global loads.**
- Naive: 64 outputs × 8 steps × 2 loads = **1024**
- 2×2: 16 blocks × 4 phases × (4 + 4) loads = **512**
- 4×4: 4 blocks × 2 phases × (16 + 16) loads = **256**

General: **2·W³ / T** loads for a W×W problem with T×T tiles, so the reduction factor vs naive is exactly **T**: 2× for 2×2 and 4× for 4×4. Going from 2×2 to 4×4 halves the traffic (4 → 2 loads of M₀₀), which matches T doubling. ✔ Proportional to the tile dimension.

**Why T and not T²:** each loaded element is reused by the T threads in its tile row (for M) or tile column (for N), not by all T² threads in the block. And blocks don't share with each other, so every block in the same block-row reloads the same M strip.

---

## Exercise 3
What type of incorrect execution behavior can happen if one forgot to use one or both `__syncthreads()` in the kernel of Fig. 5.9?

**Answer: race conditions on `Mds`/`Nds`, giving wrong P values that can change from run to run.**

A block has many warps (TILE 16 → 8 warps, TILE 32 → 32 warps). The SM schedules them **independently**: it switches to whichever warp is ready in order to hide latency, so at any moment the warps of one block can be at different points in the loop. Each slot of `Mds`/`Nds` is written by one thread and read by TILE other threads, which are often in other warps.

- **Missing barrier 1 (after the loads): read-after-write (RAW) hazard.** A fast warp starts the inner product before slower warps have written their elements of this phase's tile. It reads **stale values from the previous phase** (or uninitialized shared memory in phase 0), and its dot product is wrong.
- **Missing barrier 2 (after the inner product): write-after-read (WAR) hazard.** A fast warp finishes phase `ph`, moves on, and **overwrites** `Mds`/`Nds` with phase `ph+1` data while slower warps are still reading phase `ph`. Those slower threads then mix data from two phases. (After the final phase there are no more writes, so that last barrier 2 is the only one that isn't strictly needed.)
- **Missing both:** both hazards.

**What it looks like in practice:** wrong results that depend on timing. They're often correct for small sizes or on one run and wrong on another, which makes the bug easy to miss. `compute-sanitizer --tool racecheck` reports both hazards.

**Two common misconceptions:**
- *"Threads in the same warp run in lockstep, so they're safe without a barrier."* You can't rely on that. Since Volta (independent thread scheduling), threads of a warp aren't guaranteed to be synchronized unless you use `__syncwarp()`/`__syncthreads()`. And the threads that share a tile span several warps anyway.
- *"Some blocks run longer than others."* That doesn't matter here. Each block has its **own** `Mds`/`Nds`, and `__syncthreads()` only synchronizes threads **within** a block. The races are between warps of the same block.

---

## Exercise 4
Assuming capacity were not an issue for registers or shared memory, give one important reason why it would be valuable to use shared memory instead of registers to hold values fetched from global memory. Explain your answer.

**Answer: shared memory is visible to every thread in the block, so one global fetch can be reused by many threads. Registers are private to one thread.**

- If values were held only in registers, every thread that needs an element would have to **fetch it from global memory itself**. In matmul, each element of M is needed by all the threads computing that row of P, so it would be fetched many times.
- With shared memory, **one thread fetches it once**, and every other thread in the block reads it from fast on-chip memory. That cuts global traffic by the reuse factor: TILE× in tiled matmul (exercise 2).
- So the benefit isn't speed of access (registers are faster), it's **sharing**. Shared memory turns one global load into many on-chip loads across threads. That's the mechanism behind tiling.

*Nuance:* warp shuffle instructions (`__shfl_sync`) can pass register values between threads, but only **within one warp**. Sharing across the warps of a block still requires shared memory.

---

## Exercise 5
For our tiled matrix-matrix multiplication kernel, if we use a 32×32 tile, what is the reduction of memory bandwidth usage for input matrices M and N?

**Answer: 32× (a factor of 1/32 of the naive kernel's global traffic for M and N).**

- Each element loaded into `Mds` is used by the **32 threads in its tile row**, and each element of `Nds` by the **32 threads in its tile column**. That's 32 uses per global load, against 1 in the naive kernel. (It's not 32×32 = 1024 uses: a value is shared along one row or column of the tile, not by the whole block.)
- Per block, per phase: 2 × 32 × 32 = 2,048 loads feed 32 × 32 × 32 = 32,768 multiply-adds. The naive kernel would need 2 loads per multiply-add (65,536). 65,536 / 2,048 = **32**.
- In general it's 2·W³/T loads, so the reduction is **T** (exercise 2).

*Roofline view (RTX 4080):* intensity goes from 0.25 to 0.25 × 32 = **8 FLOP/B**. The bandwidth ceiling becomes ≈ 8 × 717 GB/s ≈ 5.7 TFLOP/s, which is still left of the ~68 FLOP/B ridge, so the kernel stays memory-bound in this model.

---

## Exercise 6
Assume that a CUDA kernel is launched with 1000 thread blocks, each of which has 512 threads. If a variable is declared as a local variable in the kernel, how many versions of the variable will be created through the lifetime of the execution of the kernel?

**Answer: 512 × 1000 = 512,000 versions.**

- A local (automatic) variable is **private to each thread**, so every thread gets its own copy, held in registers (or in local memory if it spills).
- Every thread in the grid gets one, whether or not it later does any work. A boundary check doesn't change the count.

*Total vs. at the same time (RTX 4080):* the 512,000 copies don't all exist at once. With 512-thread blocks, an SM holds at most 1536 / 512 = 3 blocks (assuming registers and shared memory don't limit it further). That's 76 × 3 = 228 resident blocks = **116,736 live copies** at a time, and the grid runs in ≈ 1000 / 228 ≈ 4.4 waves. Each copy exists only while its thread's block is resident.

---

## Exercise 7
In the previous question, if a variable is declared as a shared memory variable, how many versions of the variable will be created through the lifetime of the execution of the kernel?

**Answer: 1000 versions, one per block.**

- A `__shared__` variable has **block scope**: all 512 threads of a block see the same single copy, and each block gets its own.
- *At the same time (RTX 4080):* at most 228 copies are live at once (3 resident blocks per SM × 76 SMs, as in exercise 6). Each block's copy is allocated when the block starts and freed when it finishes, so the contents don't carry over to later blocks.

---

## Exercise 8
Consider performing a matrix multiplication of two input matrices with dimensions N×N. How many times is each element in the input matrices requested from global memory when:
a. There is no tiling?
b. Tiles of size T×T are used?

**a. N times.** M[i][k] is needed by every output in row i of P (N outputs), and each of those threads loads it itself. Likewise, N[k][j] is needed by the N outputs in column j.

**b. N/T times** (⌈N/T⌉ if T doesn't divide N). M[i][k] is loaded once per **block** in block-row ⌊i/T⌋, and there are N/T such blocks. Inside a block, the T threads of that tile row share the single copy in shared memory. The same holds for N along block-columns.

Check against exercise 2 (N = 8): no tiling gives 8 loads; T = 2 gives 4, and T = 4 gives 2. The reduction is T×.

---

## Exercise 9
A kernel performs 36 floating-point operations and 7 32-bit global memory accesses per thread. For each of the following device properties, indicate whether this kernel is compute- or memory-bound.
a. Peak FLOPS = 200 GFLOPS, Peak Memory Bandwidth = 100 GB/s
b. Peak FLOPS = 300 GFLOPS, Peak Memory Bandwidth = 250 GB/s

Per thread: 36 FLOPs, 7 × 4 B = 28 B. Intensity **I = 36 / 28 ≈ 1.29 FLOP/B**.

**a. Memory-bound.**
- Math: 36 / 200 G = 0.18 ns. Memory: 28 / 100 G = 0.28 ns. Memory takes longer.
- Roofline: ridge = 200 / 100 = 2 FLOP/B > 1.29, so the kernel sits left of the ridge. Attainable ≈ 1.29 × 100 G ≈ 129 GFLOPS (65% of peak).

**b. Compute-bound (barely).**
- Math: 36 / 300 G = 0.12 ns. Memory: 28 / 250 G = 0.112 ns. Math takes longer.
- Roofline: ridge = 300 / 250 = 1.2 FLOP/B < 1.29, so the kernel sits just right of the ridge. Attainable = 300 GFLOPS (peak).

*Note:* in (b) the two times differ by only about 7%. On real hardware, where achievable bandwidth is usually 80–90% of the peak, this kernel would most likely behave as memory-bound. Close to the ridge, the peak-based answer isn't a reliable prediction.

---

## Exercise 10
A kernel transposes each BLOCK_WIDTH × BLOCK_WIDTH tile of matrix A in place (BLOCK_WIDTH known at compile time, 1–20; matrix dimensions are multiples of it):

```cuda
dim3 blockDim(BLOCK_WIDTH, BLOCK_WIDTH);
dim3 gridDim(A_width/blockDim.x, A_height/blockDim.y);
BlockTranspose<<<gridDim, blockDim>>>(A, A_width, A_height);

__global__ void BlockTranspose(float* A_elements, int A_width, int A_height)
{
    __shared__ float blockA[BLOCK_WIDTH][BLOCK_WIDTH];
    int baseIdx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    baseIdx += (blockIdx.y * BLOCK_SIZE + threadIdx.y) * A_width;
    blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
    A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
}
```
a. For what values of BLOCK_SIZE will this kernel execute correctly?
b. What is the root cause of the incorrect behavior? Suggest a fix that works for all BLOCK_SIZE values.

*(The code mixes `BLOCK_WIDTH` and `BLOCK_SIZE`; they are taken to be the same constant.)*

**Root cause (b): a read-after-write race on `blockA`.** Thread (x, y) writes `blockA[y][x]` and then reads `blockA[x][y]`, which is written by a **different** thread, (y, x). With no barrier in between, the reader can run before the writer has stored its value, so it reads stale or uninitialized shared memory.

**a. The textbook answer is BLOCK_SIZE = 1 to 5.** With BLOCK_SIZE² ≤ 32 (5 × 5 = 25), the whole block is one warp, and under the book's model a warp executes in lockstep: every write in the warp finishes before any thread executes the next instruction. From 6 up (36 threads, 2+ warps), warps are scheduled independently, so the race is real.

*Modern caveat:* since Volta (independent thread scheduling, which includes the RTX 4080), lockstep within a warp is **not guaranteed**. Strictly, only **BLOCK_SIZE = 1** is guaranteed correct, because there a thread reads back its own write. For 2–5 it usually works in practice, but that relies on undefined behavior.

**Fix: put a barrier between the write and the read.**
```cuda
    blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
    __syncthreads();
    A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
```
This is correct for every BLOCK_SIZE from 1 to 20 (at most 400 threads per block). The in-place global write is safe: each thread overwrites only the element it read itself, and blocks touch disjoint tiles.

*Performance side note:* the read `blockA[threadIdx.x][threadIdx.y]` walks down a column, which causes bank conflicts for some widths (e.g. 16 gives an 8-way conflict, as in the bank discussion). Padding to `blockA[BLOCK_WIDTH][BLOCK_WIDTH + 1]` removes them.

---

## Exercise 11
Consider the following kernel and host function:

```cuda
__global__ void foo_kernel(float* a, float* b) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    float x[4];
    __shared__ float y_s;
    __shared__ float b_s[128];
    for (unsigned int j = 0; j < 4; ++j) {
        x[j] = a[j*blockDim.x*gridDim.x + i];
    }
    if (threadIdx.x == 0) {
        y_s = 7.4f;
    }
    b_s[threadIdx.x] = b[i];
    __syncthreads();
    b[i] = 2.5f*x[0] + 3.7f*x[1] + 6.3f*x[2] + 8.5f*x[3]
         + y_s*b_s[threadIdx.x] + b_s[(threadIdx.x + 3)%128];
}
void foo(int* a_d, int* b_d) {
    unsigned int N = 1024;
    foo_kernel<<<(N + 128 - 1)/128, 128>>>(a_d, b_d);
}
```
*(The book's host function passes `int*` to a `float*` kernel. That's a typo in the figure and doesn't affect the answers.)*

Launch: ⌈1024 / 128⌉ = **8 blocks × 128 threads = 1024 threads**.

**a. `i`: 1024 versions.** It's a local variable, so there's one per thread.

**b. `x[]`: 1024 versions.** It's a local array, one per thread. Its indices are compile-time constants after the loop is unrolled, so it can live in registers.

**c. `y_s`: 8 versions.** It's `__shared__`, so there's one per block.

**d. `b_s[]`: 8 versions.** One per block.

**e. Shared memory per block: 4 + 128 × 4 = 516 B.**

**f. 10 / 24 ≈ 0.42 OP/B.**
- FLOPs per thread (lines 14–15): 5 multiplies (four constants × `x[j]`, plus `y_s * b_s[...]`) and 5 adds = **10**.
- Global accesses per thread: 4 loads of `a` (loop), 1 load of `b` (into `b_s`), 1 store to `b` = **6 × 4 B = 24 B**.
- `b_s` and `y_s` are shared memory, so they don't count as global traffic.
- (If a key counts only loads, it gets 10 / 20 = 0.5 OP/B. The store is real DRAM traffic, so 24 B is the honest count.)

---

## Exercise 12
Consider a GPU with these limits: 2048 threads/SM, 32 blocks/SM, 64K (65,536) registers/SM, and 96 KB of shared memory/SM. For each kernel, specify whether it can achieve full occupancy. If not, specify the limiting factor.
a. 64 threads/block, 27 registers/thread, 4 KB of shared memory/SM
b. 256 threads/block, 31 registers/thread, 8 KB of shared memory/SM

*(The book says "shared memory/SM", but per block is clearly meant. Per SM, shared memory could never limit occupancy and the question would be trivial.)*

Method: work out the maximum number of blocks per SM allowed by each resource, then take the minimum.

**a. Not full: 75% occupancy, limited by shared memory.**

| Resource | Blocks/SM allowed |
|---|---|
| Threads: 2048 / 64 | 32 |
| Block slots | 32 |
| Registers: 65,536 / (27 × 64 = 1,728) | 37 |
| Shared memory: 96 KB / 4 KB | **24** ← limit |

24 blocks × 64 = 1,536 threads → 1536 / 2048 = **75%**.

**b. Full occupancy (100%).**

| Resource | Blocks/SM allowed |
|---|---|
| Threads: 2048 / 256 | **8** |
| Block slots | 32 |
| Registers: 65,536 / (31 × 256 = 7,936) | **8** (8.26) |
| Shared memory: 96 KB / 8 KB | 12 |

8 blocks × 256 = 2,048 threads = 100%. Threads and registers both allow exactly 8. Registers are the tight one: 2048 × 31 = 63,488 of 65,536. One more register per thread (33 → 67,584) would drop it to 7 blocks (87.5%).

*Hardware nuance:* real GPUs allocate registers per warp in chunks (256 registers on recent GPUs), so 31 registers/thread is rounded up to 32. That gives 2048 × 32 = 65,536, which still fits exactly. Same answer, but there's no slack left at all.

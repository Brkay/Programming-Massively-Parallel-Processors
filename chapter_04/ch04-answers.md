# PMPP Chapter 4: Compute Architecture and Scheduling, Exercise Answers

> **Note:** The exercise text is paraphrased from memory of the 4th edition. The 5th edition may number the exercises differently or use different values, so check against the book. Answers are added as Berkay solves each exercise.

---

## Exercise 1
A kernel is launched with N = 1024, 128 threads per block, and grid size `(N + 128 - 1) / 128`:

```cuda
__global__ void foo_kernel(int* a, int* b) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (threadIdx.x < 40 || threadIdx.x >= 104) {   // line 04
        b[i] = a[i] + 1;
    }
    if (i % 2 == 0) {                               // line 07
        a[i] = b[i] * 2;
    }
    for (unsigned int j = 0; j < 5 - (i % 3); ++j) {
        b[i] += j;
    }
}
```

### a) Warps per block
**Answer: 4.** 128 / 32 = 4.

### b) Warps in the grid
**Answer: 32.** Blocks = (1024 + 127) / 128 = 8, and 8 × 4 = 32.

### c) Line 04 (`threadIdx.x < 40 || threadIdx.x >= 104`)
Each warp's thread range compared with the condition:

| Warp | threadIdx.x | Threads that take the branch | Status | SIMD efficiency |
|---|---|---|---|---|
| 0 | 0–31 | all 32 | active, not divergent | 100% |
| 1 | 32–63 | 32–39 (8 threads) | active, divergent | 8/32 = 25% |
| 2 | 64–95 | none | not active | — |
| 3 | 96–127 | 104–127 (24 threads) | active, divergent | 24/32 = 75% |

- i. Active warps in the grid: **24** (3 per block × 8 blocks)
- ii. Divergent warps in the grid: **16** (2 per block × 8 blocks)
- iii. SIMD efficiency of warp 0: **100%**
- iv. SIMD efficiency of warp 1: **25%**
- v. SIMD efficiency of warp 3: **75%**

### d) Line 07 (`i % 2 == 0`)
Every warp holds 32 consecutive values of `i`, so exactly the 16 even ones take the branch.
- i. Active warps: **32** (all of them)
- ii. Divergent warps: **32** (all of them)
- iii. SIMD efficiency of warp 0: **50%**

### e) The loop (`j < 5 - (i % 3)`)
`i % 3` is 0, 1 or 2, so a thread runs 5, 4 or 3 iterations. All three values appear in every warp. The warp keeps looping as long as any of its threads still has iterations left, so it runs 5 iterations.

| Iteration j | Threads that run it | Divergent? |
|---|---|---|
| 0, 1, 2 | all threads | no |
| 3 | threads with bound 4 or 5 (`i % 3` = 1 or 0) | yes |
| 4 | threads with bound 5 (`i % 3` = 0) | yes |

- i. Iterations with no divergence: **3**
- ii. Iterations with divergence: **2**

---

## Exercise 2
Vector addition of length 2000, one output element per thread, 512 threads per block, minimum number of blocks. How many threads are in the grid?

**Answer: 2048.** Blocks = (2000 + 512 − 1) / 512 = 4, and 4 × 512 = 2048. The last 48 threads fail the `i < n` check.

---

## Exercise 3
For exercise 2, how many warps diverge because of the boundary check on vector length?

**Answer: 1.** The 48 out-of-range threads are i = 2000–2047.
- Warp 62 (i = 1984–2015): 1984–1999 pass and 2000–2015 fail, so it is **divergent**.
- Warp 63 (i = 2016–2047): every thread fails, so it is not active and does not diverge.
- Warps 0–61: every thread passes, no divergence.

---

## Exercise 4
Eight threads of a block reach a `__syncthreads()` after 2.0, 2.3, 3.0, 2.8, 2.4, 1.9, 2.6 and 2.9 µs; they spend the rest of the time waiting at the barrier. What percentage of the threads' total execution time is spent waiting?

**Answer: ≈ 17.1%.** Every thread is held until the slowest one arrives, at 3.0 µs.
- Waiting times: 1.0, 0.7, 0, 0.2, 0.6, 1.1, 0.4, 0.1 → sum **4.1 µs**
- Total thread time: 8 × 3.0 = **24 µs** (check: 19.9 µs working + 4.1 µs waiting)
- 4.1 / 24 = **17.08%**

---

## Exercise 5
A CUDA programmer says that if a kernel only uses blocks of 32 threads, `__syncthreads()` can be left out wherever barrier synchronization is needed. Is this a good idea? Explain.

**Answer: No.**
- A 32-thread block is one warp, so other warps belong to other blocks and never share its shared memory. The risk is inside the warp itself.
- Since Volta (independent thread scheduling), the threads of a warp are not guaranteed to run in lockstep. After a divergent branch they may run in either order and need not reconverge, so one thread can read a shared-memory slot before another thread has written it.
- `__syncthreads()` is also a memory fence and a compiler barrier. Without it, the compiler may keep values in registers or reorder loads and stores, and other threads never see the writes.
- The code silently breaks if the block size is changed later.
- Inside a single warp, use `__syncwarp()` (cheaper) or warp shuffles instead of dropping synchronization entirely.

Example of the bug:
```cuda
__shared__ float s[32];
if (threadIdx.x < 16) s[threadIdx.x] = f(x);   // divergent: only half the warp writes
// missing __syncwarp() / __syncthreads()
float y = s[threadIdx.x % 16];                  // threads 16-31 may read before the write
```

---

## Exercise 6
A CUDA device's SM can take up to 1536 threads and up to 4 thread blocks. Which block configuration results in the most threads in the SM? (a) 128 threads per block (b) 256 (c) 512 (d) 1024

**Answer: (c) 512.** Blocks per SM = min(4, ⌊1536 / block size⌋).

| Block size | Blocks per SM | Limited by | Threads per SM |
|---|---|---|---|
| 128 | 4 | block limit | 512 |
| 256 | 4 | block limit | 1024 |
| 512 | 3 | thread limit | **1536** |
| 1024 | 1 | thread limit | 1024 |

---

## Exercise 7
A device allows up to 64 blocks per SM and 2048 threads per SM. Which of these assignments per SM are possible, and what is the occupancy of each? (a) 8 blocks × 128 threads (b) 16 × 64 (c) 32 × 32 (d) 64 × 32 (e) 32 × 64

**Answer: all five are possible** (none exceeds 64 blocks or 2048 threads). Occupancy = threads / 2048.

| Assignment | Threads | Possible? | Occupancy |
|---|---|---|---|
| a. 8 × 128 | 1024 | yes | 50% |
| b. 16 × 64 | 1024 | yes | 50% |
| c. 32 × 32 | 1024 | yes | 50% |
| d. 64 × 32 | 2048 | yes | 100% |
| e. 32 × 64 | 2048 | yes | 100% |

---

## Exercise 8
A GPU allows 2048 threads per SM, 32 blocks per SM and 64K (65,536) registers per SM. For each kernel, can it reach full occupancy? If not, what limits it?

| Kernel | Blocks needed for 2048 threads | Blocks that fit (limit) | Registers used | Occupancy | Limiting factor |
|---|---|---|---|---|---|
| a. 128 threads/block, 30 regs/thread | 16 | 16 | 16 × 128 × 30 = 61,440 ≤ 65,536 | **100%** | none, full occupancy |
| b. 32 threads/block, 29 regs/thread | 64 | 32 (block limit) | 32 × 32 × 29 = 29,696 | **50%** (1024 threads) | blocks per SM |
| c. 256 threads/block, 34 regs/thread | 8 | 7 (registers: 8 × 256 × 34 = 69,632 > 65,536; 7 blocks use 60,928) | 60,928 | **87.5%** (1792 threads) | registers per SM |

**Note on (c): trading registers for occupancy.** Capping registers at 32 per thread (`__launch_bounds__` or `-maxrregcount=32`) lets all 8 blocks fit (8 × 256 × 32 = 65,536), giving 100% occupancy.
- The cap does not always cause spills. The compiler first tries to fit the code into fewer registers for free: it recomputes cheap values, reorders instructions and reuses registers sooner.
- If that is not enough, variables spill to **local memory**: private to each thread, but physically in device DRAM, cached in L1/L2. A few spills that stay in L1 are cheap; spills that reach L2 or DRAM cost hundreds of cycles each and extra bandwidth.
- Trade-off: 64 resident warps instead of 56 (more latency hiding) against possible extra memory traffic. Occupancy only helps until latency is hidden, so 87.5% → 100% may gain little, and any spills can make it a net loss.
- Check it instead of assuming:
  ```
  nvcc -Xptxas -v kernel.cu                    # registers per thread, "bytes spill stores/loads"
  nvcc -maxrregcount=32 -Xptxas -v kernel.cu
  ```
  0 bytes spilled means the cap was free. Then time both versions, or compare achieved occupancy and local memory traffic in Nsight Compute.

---

## Exercise 9
A student multiplies two 1024 × 1024 matrices with 32 × 32 thread blocks, one thread per output element, on a device that allows up to 512 threads per block and up to 8 blocks per SM. The student says each thread block computes one 32 × 32 tile, so all output elements are covered. What would you say?

**Answer: the launch fails.** A 32 × 32 block has 32 × 32 = **1024 threads**, more than the 512-thread-per-block limit, so the block cannot exist at all.
- The kernel never runs. The launch returns `cudaErrorInvalidConfiguration` ("invalid configuration argument"). This is silent unless the code checks `cudaGetLastError()` after the launch, so the output matrix just keeps garbage or zeros.
- The 8-blocks-per-SM limit is not the problem here; a block that is too big fails before any SM limit is considered.
- Fix: use blocks of at most 512 threads, e.g. 16 × 16 (256 threads) with a 64 × 64 grid, or 16 × 32 (512 threads) with a 64 × 32 grid.

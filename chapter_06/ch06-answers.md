# PMPP Chapter 6: Performance Considerations, Exercise Answers

> Exercise numbers follow the 5th edition.

---

## Exercise 1: coalescing and bank conflicts in `foo_kernel`

For each of the following memory accesses, specify whether they are coalesced, uncoalesced, or if coalescing is not applicable.

```cpp
01 __global__ void foo_kernel(float* a, float* b, float* c, float* d, float* e) {
02     unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03     __shared__ float a_s[256];
04     __shared__ float bc_s[4*256];
05     a_s[threadIdx.x] = a[i];
06     for(unsigned int j = 0; j < 4; ++j) {
07         bc_s[j*256 + threadIdx.x] = b[j*blockDim.x*gridDim.x + i] + c[i*4 + j];
08     }
09     __syncthreads();
10     d[i + 8] = a_s[threadIdx.x];
11     e[i*8] = bc_s[threadIdx.x*4];
12 }
```

**Method:** for a global access, fix everything except `threadIdx.x` (call it t) and look at the addresses one warp produces in a single instruction. Coalescing means the 32 threads read 32 consecutive 4-byte words. Shared memory accesses are never "coalesced"; for those, the relevant question is bank conflicts (bank = word index mod 32).

| | Access | Index across the warp | Answer |
|---|---|---|---|
| a | `a[i]` (line 05) | base + t | **Coalesced** |
| b | `a_s[threadIdx.x]` (line 05) | t | **Not applicable** (shared). Banks 0..31, no conflict |
| c | `b[j*blockDim.x*gridDim.x + i]` (line 07) | constant + t | **Coalesced** |
| d | `c[i*4 + j]` (line 07) | 4t + const | **Uncoalesced**: stride 4, 16 sectors per warp instead of 4, 25% of each fetched sector used |
| e | `bc_s[j*256 + threadIdx.x]` (line 07) | constant + t | **Not applicable**. No conflict (j*256 is a multiple of 32, so it only shifts the start) |
| f | `a_s[threadIdx.x]` (line 10) | t | **Not applicable**. No conflict |
| g | `d[i + 8]` (line 10) | base + 8 + t | **Coalesced**. The +8 floats (32 B) shift means the warp's 128 B spans two 128 B lines, but it is still exactly 4 sectors at sector granularity |
| h | `bc_s[threadIdx.x*4]` (line 11) | 4t | **Not applicable** for coalescing, but a **4-way bank conflict** (see below) |
| i | `e[i*8]` (line 11) | 8t + const | **Uncoalesced**: stride 8 (32 B), so every thread hits its own sector. 32 sectors per warp, 12.5% used, worse than d |

### Notes
- **d and i:** writing the warp's addresses as `c[4t + j]` (with blockIdx folded into a constant base) is the cleanest way to see the stride. Across the 4 iterations of j, the same sectors of c are touched again, so L1 may absorb part of the waste (a hypothesis, not profiled).
- **h:** thread t reads word 4t, so its bank is (4t) mod 32: threads 0..7 hit banks 0, 4, 8, …, 28, and thread 8 wraps back to bank 0. Only 8 of the 32 banks are used, each by 4 threads, which gives a **4-way conflict** and 4 passes. General rule: a stride of s words gives a gcd(s, 32)-way conflict. Watch out: the bank is the word index mod 32, not the index ÷ 4. Index 4 is in bank 4.
- **c:** the j-loop has a constant trip count, so it can be fully unrolled. All 4 `b` loads (each one coalesced, 1 KB·gridDim apart) can then be issued back to back and overlap (6.6).
- **To confirm in ncu:** Sectors/Req for the global loads (expected 4, 4, 16 for a, b, c, and 4 and 32 for the d and e stores), and the shared-memory Bank Conflicts counter for line 11.

---

## Exercise 2: corner turning for a column-major B

Apply the corner-turning optimization to the tiled matmul kernel, where B is stored column-major.

**Reference: the all-row-major version** (`from-scratch/tiled-matmul/tiled_matmul.cu`, also written from scratch). With B row-major, both tile loads already put `threadIdx.x` on the contiguous index (`B[(inner) * k + col]`), so both are coalesced and no corner turning is needed:

```cpp
#define TILE_SIZE 32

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
        // Only true if block is TILE_SIZE x TILE_SIZE (one load per slot)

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

        // Multiply add Pvalue
        for (int j = 0; j < TILE_SIZE; j++)
        {
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];
        }

        __syncthreads();
    }

    // Write to C
    if (row < n && col < k)
    {
        C[row * k + col] = Pvalue;
    }
}```

The only difference in the column-major version below is the B load: the element (inner, col) moves from `inner * k + col` to `col * m + inner`.

**Starting point: the from-scratch kernel** (`from-scratch/tiled-matmul/tiled_matmul_b_colmajor.cu`). It computes `C = A·B` with A n×m row-major, B m×k column-major, C n×k row-major, and `TILE_SIZE = 32`. It is correct, but its B load is not coalesced:

```cpp
#define TILE_SIZE 32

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
        // Only true if block is TILE_SIZE x TILE_SIZE (one load per slot)

        // A tile: row from the block, column from the phase
        if (row < n && i * TILE_SIZE + threadIdx.x < m)
        {
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + i * TILE_SIZE + threadIdx.x];
        }
        else
        {
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // B tile: inner index from the phase, column from the block.
        // B is column-major: element (inner, col) lives at col * m + inner.
        if (threadIdx.y + i * TILE_SIZE < m && col < k)
        {
            B_ds[threadIdx.y][threadIdx.x] = B[col * m + (threadIdx.y + i * TILE_SIZE)];
        }
        else
        {
            B_ds[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Multiply add Pvalue
        for (int j = 0; j < TILE_SIZE; j++)
        {
            Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];
        }

        __syncthreads();
    }

    // Write to C
    if (row < n && col < k)
    {
        C[row * k + col] = Pvalue;
    }
}```

**Diagnosis:** within a warp only `threadIdx.x` changes, so it moves `col`, and neighbouring threads are **m floats apart**. For m ≥ 8 every thread hits its own 32 B sector: **32 sectors per request, 4 B used per 32 B sector, 12.5% efficiency** (ncu: Sectors/Req = 32).

**Corner turning:** make `threadIdx.x` move along the **contiguous** direction of B (the inner index), and let `threadIdx.y` choose the column. Then write the value **transposed** into shared memory, so the compute loop is unchanged.

```cpp
// B tile, corner-turned: threadIdx.x walks down a column of B (contiguous in column-major)
unsigned int bInner = i * TILE_SIZE + threadIdx.x;
unsigned int bCol   = blockIdx.x * TILE_SIZE + threadIdx.y;

if (bInner < m && bCol < k)
    B_ds[threadIdx.x][threadIdx.y] = B[bCol * m + bInner];
else
    B_ds[threadIdx.x][threadIdx.y] = 0.0f;      // zero the SAME slot the if-branch would write
```

The compute loop `Pvalue += A_ds[threadIdx.y][j] * B_ds[j][threadIdx.x];` is unchanged, because `B_ds` still holds `B_ds[local inner][local column]`. The A load is unchanged too (A is row-major and already coalesced).

**What changed:**
- **Global B load:** consecutive `threadIdx.x` means consecutive addresses, so 4 sectors per request at 100% (it was 32 at 12.5%).
- **Bounds check:** it must test the same two quantities as the address (`bInner < m`, `bCol < k`). The old `col < k` used `threadIdx.x`, which no longer selects the column.

**New problem: a shared-memory bank conflict on the store.** In one warp `threadIdx.x` = 0..31 and `threadIdx.y` is fixed, so `B_ds[threadIdx.x][threadIdx.y]` has a stride of TILE_SIZE = 32 words, which gives gcd(32, 32) = a **32-way conflict**.

**Fix: padding.**
```cpp
__shared__ float B_ds[TILE_SIZE][TILE_SIZE + 1];
```
- **Store** `B_ds[tx][ty]`: the stride is 33 words, so gcd(33, 32) = 1 and there is no conflict.
- **Compute read** `B_ds[j][tx]`: consecutive `tx` means consecutive words in one row, so there is still no conflict.
- **`A_ds[ty][j]`**: all threads of a warp share the same `ty` (a 32-wide block row) and read the same word, which is a broadcast. No conflict.

**Cost:** 32 extra floats (128 B) per block. This doesn't change the occupancy limit here.

### Full kernel (corner-turned and padded)

```cpp
#define TILE_SIZE 32

// C (n x k, row-major) = A (n x m, row-major) * B (m x k, COLUMN-major)
// Each block computes one TILE_SIZE x TILE_SIZE tile of C, one element per thread.
// Launch: block = (TILE_SIZE, TILE_SIZE)
//         grid  = (ceil(k / TILE_SIZE), ceil(n / TILE_SIZE))
__global__ void matrixMulCornerTurningColMajorB(const float* __restrict__ A,
                                                const float* __restrict__ B,
                                                float* __restrict__ C,
                                                const int n,
                                                const int m,
                                                const int k)
{
    __shared__ float A_ds[TILE_SIZE][TILE_SIZE];
    __shared__ float B_ds[TILE_SIZE][TILE_SIZE + 1];   // +1 column: conflict-free transposed store

    unsigned int row = blockIdx.y * TILE_SIZE + threadIdx.y;   // row of C (and of A)
    unsigned int col = blockIdx.x * TILE_SIZE + threadIdx.x;   // column of C

    float Pvalue = 0.0f;

    int numPhases = (m + TILE_SIZE - 1) / TILE_SIZE;           // integer ceil(m / TILE_SIZE)

    for (int i = 0; i < numPhases; i++)
    {
        // ---- A tile (row-major): threadIdx.x walks along a row -> coalesced ----
        unsigned int aCol = i * TILE_SIZE + threadIdx.x;

        if (row < n && aCol < m)
            A_ds[threadIdx.y][threadIdx.x] = A[row * m + aCol];
        else
            A_ds[threadIdx.y][threadIdx.x] = 0.0f;

        // ---- B tile (column-major), corner-turned ----
        // threadIdx.x walks down a column of B (the contiguous direction) -> coalesced.
        // threadIdx.y picks which column of the tile.
        unsigned int bInner = i * TILE_SIZE + threadIdx.x;
        unsigned int bCol   = blockIdx.x * TILE_SIZE + threadIdx.y;

        // Store transposed, so B_ds stays [local inner][local column]
        // and the compute loop below is unchanged.
        if (bInner < m && bCol < k)
            B_ds[threadIdx.x][threadIdx.y] = B[bCol * m + bInner];
        else
            B_ds[threadIdx.x][threadIdx.y] = 0.0f;

        __syncthreads();

        // ---- Partial dot product for this phase ----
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
```

Differences from the starting kernel: the B load block (indices, bounds check, transposed store), the `+ 1` on `B_ds`, and the phase count written as an integer ceiling (same value as `ceil(m / (float)TILE_SIZE)`, but without float math in the loop condition). For the corner-turned version *without* padding, drop the `+ 1`.

### Measured on the RTX 4080 (median of 10 launches, all 12 correctness shapes PASS for all four kernels)

| width | kernel | time (ms) | GFLOP/s | time vs kernel 1 |
|---:|:---|---:|---:|---:|
| 2048 | 1 row-major B | 4.650 | 3694.6 | 1.00× |
| 2048 | 2 column-major B, naive | 5.828 | 2947.9 | 1.25× |
| 2048 | 3 column-major B, corner-turned | 5.890 | 2916.8 | 1.27× |
| 2048 | 4 column-major B, corner-turned + padded | 4.597 | 3737.4 | 0.99× |
| 4096 | 1 row-major B | 33.763 | 4070.7 | 1.00× |
| 4096 | 2 column-major B, naive | 41.850 | 3284.1 | 1.24× |
| 4096 | 3 column-major B, corner-turned | 41.442 | 3316.4 | 1.23× |
| 4096 | 4 column-major B, corner-turned + padded | 33.095 | 4152.9 | 0.98× |

- **Data:** the naive column-major load costs about 25%. Corner turning **alone** recovers nothing (kernel 3 ≈ kernel 2). Corner turning **plus padding** brings it back to the row-major speed (kernel 4 ≈ kernel 1; the 1–2% difference is within run-to-run noise until repeated).
- **From the code:** kernel 3 fixes the global load but adds a 32-way bank conflict on the `B_ds` store; kernel 4 removes it. So both problems are real, and each one alone costs about the same here.
### Nsight Compute, first launch at width 4096 (`--set detailed`)

| | K1 row-major | K2 col-major naive | K3 corner-turned | K4 turned + padded |
|---|---:|---:|---:|---:|
| Duration (ms, under ncu) | 37.78 | 46.92 | 46.39 | 37.01 |
| Global load requests | 134.2 M | 134.2 M | 134.2 M | 134.2 M |
| Global sectors requested from L1 | 536.9 M | 2,418 M | 536.9 M | 536.9 M |
| Sectors / request | 4 | 18 | 4 | 4 |
| Excessive global sectors | 0 | 1,879 M (78%) | 0 | 0 |
| L1 hit rate | 0% | 77.7% | 0% | 0% |
| Sectors L1 → L2 (all kernels) | 536.9 M | 536.9 M | 536.9 M | 536.9 M |
| DRAM read | 2.24 GB | 2.03 GB | 1.86 GB | 1.97 GB |
| Shared wavefronts (ideal 3,355 M) | 3,355 M | 3,355 M | 5,436 M | 3,355 M |
| Excessive shared wavefronts | 0 | 0 | 2,080 M (38%) | 0 |
| Top stall: MIO throttle (samples) | 2.09 M | 2.09 M | 2.31 M | 2.09 M |
| Long scoreboard stalls | 0.43 M | 0.88 M | 0.65 M | 0.35 M |
| Barrier stalls | 0.23 M | 0.64 M | 0.59 M | 0.22 M |
| Occupancy (theoretical = achieved) | 66.7% | 66.7% | 66.7% | 66.7% |

- **Kernel 2, global side:** Sectors/Req is 18, the average of A (4) and B (32). The 1,879 M excess sectors are exactly B's 67.1 M requests × 28 extra sectors.
- **Why kernel 2 is only 25% slower:** L1 catches the waste (hit rate 77.7%). Warp `ty+1` reads the next inner index of the same columns, which lies in sectors warp `ty` already fetched. L1 → L2 traffic is identical for all four kernels (536.9 M sectors). The cost stays inside the SM, as extra L1 wavefronts and longer load latency, which shows up as more long-scoreboard and barrier stalls.
- **Kernel 3, shared side:** global is fixed (4 sectors/request, 0 excess), but the transposed store adds 2,080 M excess wavefronts. The 134.2 M shared stores are two `STS` instructions per phase (A tile and B tile), so the B store runs 67.1 M times: 2,080 M / 67.1 M = **31 excess wavefronts per B store**, exactly the 32-way conflict predicted. The Source page puts 100% of the excess on the B-tile `STS`.
- **Kernel 4:** zero excess on both sides, and every counter matches kernel 1.
- **What limits all four kernels:** MIO throttle is the top stall everywhere. The shared-memory instruction queue is full because the inner loop issues about one shared load per FMA (2.68 G shared loads; the compiler merged four `A_ds` reads into one 128-bit load). DRAM is nearly idle (about 2 GB read in 37 ms). Occupancy is 66.7%: one 1024-thread block per SM, limited by warps per block (and by registers and shared memory, which give the same limit). Thread coarsening (lab 2) targets exactly this limit.

---

## Exercise 3: which BLOCK_SIZE avoids uncoalesced accesses?

For tiled matrix multiplication in Chapter 5, out of the possible range of values for BLOCK_SIZE, for what values of BLOCK_SIZE will the kernel completely avoid uncoalesced accesses to global memory? (You need to consider only square blocks.)

**Answer (book's model): BLOCK_SIZE = 32 only.**

**Why.** Both tile loads put `threadIdx.x` on the contiguous index:
- `M[Row*Width + ph*TILE + tx]`
- `N[(ph*TILE + ty)*Width + Col]` with `Col = bx*TILE + tx`

So *within one block row* (fixed ty) the threads read consecutive floats. A warp, however, is 32 threads in **linear** order, `linear = ty*BLOCK_SIZE + tx`:
- **BLOCK_SIZE < 32:** one warp spans several block rows: 32 / BLOCK_SIZE of them, or all BLOCK_SIZE rows when the whole block is smaller than a warp. Each change of ty jumps a whole matrix row (Width floats), so the warp reads that many separate contiguous pieces: 2 for 16, 4 for 8, 4 for 4 (a 16-thread block).
- **The general condition is BLOCK_SIZE a multiple of 32,** so that no warp crosses a row boundary. "≥ 32" is not enough: with a row width of 48, warp 1 would be tx 32..47 of row 0 plus tx 0..15 of row 1. Warps repeat in groups of three (96 threads = 2 rows), and the middle one of each group straddles a row boundary, so one warp in three is split.
- **The square-block limit:** BLOCK_SIZE² ≤ 1024 threads gives BLOCK_SIZE ≤ 32. The only multiple of 32 left is **32**.

### Refinement: the sector view (what actually costs bandwidth on the RTX 4080)
Memory moves in 32 B sectors (8 floats). Assume Width is a multiple of 8, so each piece starts on a sector boundary:

| BLOCK_SIZE | Threads per block | Pieces per warp | Bytes per piece | Sectors touched per warp | Useful bytes per sector | Efficiency |
|---|---|---|---|---|---|---|
| 32 | 1024 | 1 | 128 B | 4 | 32 B | **100%** |
| 16 | 256 | 2 | 64 B | 4 | 32 B | **100%** |
| 8 | 64 | 4 | 32 B | 4 | 32 B | **100%** |
| 4 | 16 (one warp, half empty) | 4 | 16 B | 4 | 16 B | 50% |
| 2 | 4 (one warp, 4 of 32 lanes active) | 2 | 8 B | 2 | 8 B | 25% |

For BLOCK_SIZE = 4 and 2 the whole block is smaller than a warp, so the single warp has only 16 or 4 active threads. The number of pieces is therefore BLOCK_SIZE (one per block row), not 32 / BLOCK_SIZE. The per-sector waste (50% and 75%) is the same either way.

- At sector granularity, any BLOCK_SIZE that is a **multiple of 8** wastes **no** bandwidth (given aligned rows). Real waste starts below 8 floats per piece.
- A size like 12 (pieces of 48 B) does not line up with sector boundaries, so it wastes part of a sector.
- Even with no wasted bytes, more pieces mean more separate memory transactions per instruction (more L1 wavefronts), so 32 is still the cleanest choice. The bandwidth penalty, though, is zero down to 8.
- **ncu check:** Sectors/Req for the M and N loads should read 4, 4, 4, 4 and 2 for BLOCK_SIZE 32, 16, 8, 4 and 2. For 4 and 2 the low count reflects the partly empty warp, so judge those by the bytes used per sector, not by Sectors/Req alone. Not yet measured.

---

## Exercise 4: vector addition with vector loads and correct boundaries

Implement a vector addition kernel that uses vector loads and handles the boundary conditions correctly.

```cpp
#define STRIDE 4   // floats per float4

// Launch: threads = threadNumbers per block
//         blocks  = ((N + threadNumbers - 1) / threadNumbers + STRIDE - 1) / STRIDE
__global__ void vecAdd(const float* __restrict__ a,
                       const float* __restrict__ b,
                       float* __restrict__ c,
                       const int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;      // index in float4 units

    if (i < N / STRIDE)
    {
        // Vector part: one 16-byte load per array per thread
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
        // Tail: only thread i == N/STRIDE enters the loop (idx = first leftover);
        // every later thread has idx >= N and skips it.
        int idx = i * STRIDE;
        while (idx < N)
        {
            c[idx] = a[idx] + b[idx];
            idx++;
        }
    }
}
```

**Boundary reasoning**
- **Vector part:** threads `0 .. N/4 - 1` each cover 4 full elements (`4i .. 4i+3`).
- **Tail:** the up to 3 leftover elements `4·(N/4) .. N-1` are walked by the single thread `i = N/4`. Thread `N/4 + 1` has `idx = 4·(N/4) + 4 > N - 1`, so it does nothing. When `N % 4 == 0`, thread `N/4` also has `idx = N` and does nothing.
- **Grid size:** the formula equals `ceil(N / (4·threadNumbers))` blocks, so the grid has `threadNumbers · ceil(N / (4·threadNumbers)) ≥ N/4` threads. When `N % 4 ≠ 0`, the exact quotient N/4 is larger than `floor(N/4)`, so the integer thread count is at least `floor(N/4) + 1`, and the tail thread always exists. Example: N = 4097, 256 threads per block gives 5 blocks = 1280 threads ≥ 1025 needed. N = 1030 gives 2 blocks = 512 ≥ 258.
- **Small N:** for N < 4, N/4 = 0, so thread 0 takes the else branch and walks all N elements.

**Measured on the RTX 4080** (all 11 correctness sizes PASS, including N < 4 and every N % 4; mean of 20 launches):

| N | float4 (ms, GB/s) | scalar (ms, GB/s) |
|---:|---:|---:|
| 2^26 | 1.264, 637.0 | 1.234, 652.7 |
| 2^26 + 3 | 1.295, 621.7 | 1.266, 636.3 |
| 2^26 (again, after 2^26 + 3) | 1.284, 627.0 | 1.234, 652.8 |

- **float4 vs scalar:** the same speed, both near the DRAM bandwidth (~717 GB/s spec). vecadd moves 12 bytes per FLOP and is memory-bound; the scalar version is already fully coalesced, so wider loads cut instructions but not bytes, and bytes are the limit.
- **The tail costs nothing measurable:** 2^26 + 3 is within ~2% of 2^26. (A first run had shown 2^26 + 3 about 40% slower for *both* kernels; the re-run, with 2^26 timed before and after it, did not reproduce it, so that was a one-off measurement disturbance, not the kernel. Lesson: repeat a surprising measurement before explaining it.)

---

## Exercise 5: banks accessed for `a[threadIdx.x*stride]`

Consider the following shared memory array and access to the array by a block with one warp (32 threads):

```cpp
__shared__ float a[1024];
a[threadIdx.x*stride] = ...;
```

Assume that `a[0]` is placed in bank 0. For each of the following values of stride, specify the banks accessed by the warp and the number of bank conflicts on each bank (if any).

**Rule:** thread t accesses bank `(stride·t) mod 32`. With `g = gcd(stride, 32)`, threads t1 and t2 collide exactly when `t1 − t2` is a multiple of `32/g`. So the warp touches the **32/g banks that are multiples of g**, each hit by **g threads** at different addresses: a **g-way** conflict, g serialized passes.

| | stride | g = gcd(stride, 32) | Banks accessed (in thread order) | Threads per bank | Conflict |
|---|---|---|---|---|---|
| a | 32 | 32 | 0 | 32 | **32-way** |
| b | 31 | 1 | all 32 (0, 31, 30, 29, …) | 1 | none |
| c | 24 | 8 | 0, 24, 16, 8 | 8 | **8-way** |
| d | 16 | 16 | 0, 16 | 16 | **16-way** |
| e | 12 | 4 | 0, 12, 24, 4, 16, 28, 8, 20 | 4 | **4-way** |
| f | 8 | 8 | 0, 8, 16, 24 | 8 | **8-way** |
| g | 7 | 1 | all 32 (0, 7, 14, 21, 28, 3, …) | 1 | none |

Every odd stride is conflict-free (g = 1). That's why padding a 32-wide tile to 33 removes column conflicts. The largest index used is 31·32 = 992 < 1024, so every access stays inside `a`.

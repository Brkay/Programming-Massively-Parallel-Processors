# Chapter 6: One Experiment per Optimization Knob

Goal: understand each design decision by isolating it. Every study uses the same method:

1. **Find the limiter** from the profile (not from intuition).
2. **Predict** what the knob changes, and what it costs. Write it down before running.
3. **Measure** time, then ncu, and compare against a baseline.
4. **Explain** any gap between prediction and data.

Baseline for the matmul studies: `exercise_02.cu` kernel 1 (row-major, 32×32 tile, 32×32 block) at width 4096.

Known starting point (ncu, 2026-12-28): DRAM 6–9% busy; top stall **MIO throttle** (shared-memory queue, about one shared load per FMA); occupancy 66.7% (one 1024-thread block per SM).

---

| # | Knob | Relieves | Costs | Experiment | Status |
|---|---|---|---|---|---|
| 1 | Coalescing / corner turning | Wasted global sectors | Bank conflicts on the transposed store (fixed by padding) | `exercise_02.cu` kernels 1–4 | **Done** (below) |
| 2 | Occupancy via smaller tile | Latency (more warps to switch to) | Half the reuse, so 2× L1/L2 traffic | TILE_SIZE = 16 vs 32 (same code) | **Done** (below) |
| 3 | Thread coarsening | Shared loads per FMA (the MIO limiter) | Registers per thread, possibly occupancy | `ch06-lab-02-coarsened-matmul.md`, `lab_02_coarsened_matmul.cu` | **Done** (below) |
| 4 | Bigger tile (64×64) | Global traffic (more reuse per load) | Shared memory per block; needs coarsening, since a block can't exceed 1024 threads | Optional extension of lab 2 (2D register tile) | After 3 |
| 5 | Double buffering (barrier removal, 6.7) | Barrier waits | 2× shared memory, so occupancy | `ch06-lab-guide.md` (1D smoothing) | After the ch5 lab |
| 6 | Prefetch with `cp.async` | Global load latency | 2× shared memory, more complex code | Extra experiment on kernel 4, if the book doesn't cover it | Later |

---

## Study 1: coalescing and corner turning (B column-major)

Four kernels, same tile (32×32) and launch: K1 row-major B (reference), K2 column-major B with the naive load, K3 corner-turned load, K4 corner-turned load with `B_ds[32][33]` padding. All pass the 12 correctness shapes.

**Prediction:** K2 much slower (32 sectors per B request); K3 fixes global; K4 also removes the 32-way store conflict and matches K1.

**Timing (median of 10 launches, normal run):**

| Width | K1 | K2 | K3 | K4 |
|---|---:|---:|---:|---:|
| 2048 (ms) | 4.650 | 5.828 (1.25×) | 5.890 (1.27×) | 4.597 (0.99×) |
| 4096 (ms) | 33.763 | 41.850 (1.24×) | 41.442 (1.23×) | 33.095 (0.98×) |

**ncu, first launch at width 4096:**

| | K1 | K2 | K3 | K4 |
|---|---:|---:|---:|---:|
| Duration (ms, under ncu) | 37.78 | 46.92 | 46.39 | 37.01 |
| Global sectors per request | 4 | 18 | 4 | 4 |
| Excessive global sectors | 0 | 1,879 M (78%) | 0 | 0 |
| L1 hit rate | 0% | 77.7% | 0% | 0% |
| Sectors L1 → L2 | 536.9 M | 536.9 M | 536.9 M | 536.9 M |
| L2 hit rate | 87.4% | 88.4% | 89.3% | 88.7% |
| DRAM read | 2.24 GB | 2.03 GB | 1.86 GB | 1.97 GB |
| Excessive shared wavefronts | 0 | 0 | 2,080 M (38%) | 0 |
| Stall samples: MIO / long scoreboard / barrier | 2.09 / 0.43 / 0.23 M | 2.09 / 0.88 / 0.64 M | 2.31 / 0.65 / 0.59 M | 2.09 / 0.35 / 0.22 M |
| Occupancy | 66.7% | 66.7% | 66.7% | 66.7% |

**What the data shows:**
- **K2:** 18 sectors per request is the average of A (4) and B (32). The 1,879 M excess sectors are exactly B's 67.1 M requests × 28.
- **Why K2 is only ~25% slower, not ~8×:** warp `ty+1` reads the next inner index of the same columns, which lies in the sectors warp `ty` just fetched. L1 catches them (77.7% hit rate), so L1 → L2 traffic is identical for all four kernels. The cost stays inside the SM, as more long-scoreboard and barrier stalls.
- **K3:** the global side is fixed, but the transposed store `B_ds[tx][ty]` is a 32-way conflict. The 134.2 M shared stores are two instructions (A and B tiles), so the B store runs 67.1 M times: 2,080 M / 67.1 M = **31 extra wavefronts per store**, exactly as predicted. The Source page puts 100% of the excess on the B-tile `STS`.
- **Both problems cost about the same:** fixing only one (K3) gains nothing over K2.
- **K4:** zero excess on both sides; every counter matches K1. The 2% edge over K1 repeats in both runs, but it is small and most likely a caching effect of the block order (slightly higher L2 hit rate, fewer long-scoreboard stalls), not a real advantage of the column-major layout.
- **Limiter for all four:** MIO throttle (shared-memory queue). DRAM is 6–9% busy. This pointed to studies 2 and 3.

**Lessons:**
- A fix on one side (global) can move the cost to the other (shared). Check both.
- Caches can hide uncoalesced access when neighbouring warps reuse the same sectors, so the penalty can be far smaller than the sector arithmetic suggests.
- Kernel-wide totals mix instructions; when a total disagrees with a prediction, find the responsible line on the Source page.

---

## Study 2: occupancy vs reuse (tile 16 vs 32)

Profiled at width 2048 (at 4096 the instrumented ncu pass of tile 16 exceeded the display watchdog, error 702). Kernel 1 unless stated. Durations are under ncu (locked clocks).

**Prediction (Claude, before the run):** about the same speed or slower, because MIO throttle, not latency, was the limiter. **Wrong for this size.**

| | Tile 32 | Tile 16 | Change |
|---|---:|---:|---|
| Duration K1 / K2 / K3 / K4 (ms) | 4.66 / 5.84 / 5.82 / 4.60 | 4.39 / 5.38 / 4.75 / 4.40 | all faster |
| Blocks per SM (limit) | 1 (warps) | 6 (warps, registers) | |
| Achieved occupancy | 66.6% | 98.9% | +50% more warps |
| Executed IPC | 0.92 | 1.21 | +32% |
| Global load requests | 16.8 M | 33.6 M | 2× (half the reuse), as predicted |
| Sectors L1 → L2 | 67.1 M | 133.3 M | 2×, as predicted |
| L2 hit rate | 97.5% | 98.6% | both matrices (16 MB each) fit in the 64 MB L2 |
| DRAM read | 58 MB | 54 MB | unchanged |
| Shared load instructions | 335.5 M | 335.5 M | unchanged, as predicted |
| Shared store instructions | 16.8 M | 33.6 M | 2× |
| Stall samples: MIO / long scoreboard / barrier | 261 K / 45 K / 27 K | 207 K / 57 K / 62 K | MIO down; waits spread out |

**Why tile 16 won (from the data, plus one hypothesis):**
- The work per FMA in shared memory is identical, yet IPC rose 32% and MIO stalls fell. So the MIO queue was not saturated all the time; it was **bursty**.
- Hypothesis (consistent with the numbers, not directly measured): with **one block per SM**, every `__syncthreads()` stops the whole SM. All warps load together (memory busy, math idle), then all compute together (MIO busy), then all wait at the barrier. With **six independent blocks**, one block can load while another computes and a third waits, so the pipes are kept busy more evenly. More blocks hide **barrier and phase** gaps, not just DRAM latency.
- The cost (2× L1/L2 traffic) was cheap here because everything hit in L2. At 4096 (L2 hit rate ~88%) the balance may differ: compare the 4096 timing table of both builds.

**Bank conflicts at tile 16 (exact match with the bank arithmetic):**
- K3 unpadded `B_ds[16][16]`: a warp covers two tile rows, bank = (16·tx + ty) mod 32, so only 4 distinct banks: **8-way**. Measured: 117.4 M excess / 16.8 M B stores = **7 extra per store**. ✓
- K4 padded `B_ds[16][17]`: bank = (17·tx + ty) mod 32 has exactly one collision (tx = 15 and tx = 0 with the next ty): **2-way**. Measured: 16.8 M excess / 16.8 M = **1 extra per store**. ✓ Padding by 1 is conflict-free only when a warp covers one full row.

**Lesson:** the profile's top stall told us *which* unit was busy, not *whether* it was busy all the time. Occupancy (more independent blocks) can help even a kernel that isn't DRAM-bound, by filling the gaps around barriers.

---

## Study 3: thread coarsening (32×32 tile, block 32 × BLOCK_ROWS)

Each thread computes `32 / BLOCK_ROWS` outputs in one column (tile rows `ty + p·BLOCK_ROWS`), reading `B_ds[j][tx]` once per `j` into a register and reusing it for all its outputs. All builds pass the 12 correctness shapes.

**Timing (median of 10 launches, normal run):**

| BLOCK_ROWS | Threads per block | Outputs per thread | 2048 (ms) | 4096 (ms) | GFLOP/s at 4096 | Speedup vs baseline at 4096 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 (baseline) | 1024 | 1 | 4.61–4.65 | 33.90–34.43 | ~4,050 | 1.00× |
| 16 | 512 | 2 | 2.520 | 18.042 | 7,618 | 1.88× |
| 8 | 256 | 4 | 1.796 | 13.469 | 10,204 | 2.52× |
| 4 | 128 | 8 | **1.449** | **11.508** | **11,942** | **2.99×** |
| 2 | 64 | 16 | 2.126 | 14.951 | 9,192 | 2.27× |

**Shared loads per FMA, from the code** (the compiler reads `A_ds` four `j` values at a time with one 128-bit load, as seen in the exercise 2 SASS):
A costs 1/4 load per FMA in every build; B costs 1/(outputs per thread). So 0.25 + 1/P per FMA.

| Outputs per thread P | Shared loads per FMA | Speedup if time ∝ shared loads | Measured speedup |
|---:|---:|---:|---:|
| 1 | 1.25 | 1.00× | 1.00× |
| 2 | 0.75 | 1.67× | 1.88× |
| 4 | 0.50 | 2.50× | 2.52× |
| 8 | 0.375 | 3.33× | 2.99× |
| 16 | 0.31 | 4.00× | 2.27× |

**What the data shows:**
- Up to 4 outputs per thread, the speedup follows the shared-load count almost exactly: the MIO limiter from studies 1 and 2 was the real bottleneck, and coarsening relieved it.
- At 8 outputs the curve bends (3.0× measured vs 3.3× from the model) but is still the fastest: about 11.9 TFLOP/s, 3× the baseline.
- At 16 outputs it gets **slower** than at 8, although it needs the fewest shared loads. A different limit has taken over.

**Registers from `-Xptxas -v` (coarsened kernel; baseline 38), no spills in any build:** 2 outputs: 40; 4 outputs: 40; 8 outputs: 54; 16 outputs: 48 (fewer than at 8, so registers are not what slows the 16-output build). With 54 registers and 128-thread blocks, registers allow about 9 blocks = 36 warps per SM (75% occupancy), while 4 outputs with 40 registers reaches 100% (6 blocks of 256). So at 8 outputs the register cost already shows, yet the kernel is still fastest.

**ncu at width 2048 (coarsened kernel; baseline in the first column):**

| | Baseline | 2 outputs | 4 outputs | 8 outputs | 16 outputs |
|---|---:|---:|---:|---:|---:|
| Duration (ms, under ncu) | 4.66 | 2.52 | 1.80 | **1.45** | 2.11 |
| Registers per thread | 38 | 40 | 40 | 54 | 48 |
| Achieved occupancy | 66.7% | 98.2% | 96.1% | 70.7% | 42.7% |
| Shared load instructions | 335.5 M | 201.3 M | 134.2 M | 100.7 M | **151.0 M** |
| Shared loads per FMA (268.4 M FMA instr.) | 1.25 | 0.75 | 0.50 | 0.375 | **0.56** |
| Shared load wavefronts | 402.7 M | 268.5 M | 201.3 M | 167.8 M | 151.0 M |
| Stall MIO throttle (cycles per instr.) | 21.2 | 22.4 | 11.7 | 6.2 | 4.8 |
| Stall short scoreboard | 0.0 | 0.1 | 3.4 | 1.5 | 1.0 |
| Stall long scoreboard | 3.7 | 2.5 | 1.2 | 0.6 | 2.1 |
| Stall barrier | 2.2 | 3.2 | 3.3 | 2.1 | 0.5 |
| Global load requests / sectors per request | 16.8 M / 4 | same | same | same | same |

**What the data shows:**
- **The shared-load model is exact up to 8 outputs:** 1.25, 0.75, 0.50, 0.375 loads per FMA, precisely the 0.25 + 1/P predicted from the code. Global traffic is identical in every build (same tiles), so the whole speedup comes from fewer shared loads.
- **The limiter moves:** MIO throttle per instruction falls from 21 to 6 cycles. At 4 and 8 outputs, short scoreboard (waiting for a shared load's *result*) appears: the queue is no longer full, and what remains is load latency.
- **Why 16 outputs is slower, two measured causes:**
  1. **The compiler changed the A loads.** 16 outputs needs *more* shared loads than 8 (151 M vs 101 M, 0.56 per FMA instead of the expected 0.31), and wavefronts equal instructions, so the 128-bit `LDS.128` reads of `A_ds` are gone. 0.56 = 1/16 (B) + 1/2 (A) matches A being read two `j` values at a time (64-bit loads). **Verified in SASS (Source page, inner loop):** the 16-output build reads `A_ds` with `LDS.64`, the 8-output build with `LDS.128`. Likely reason for the compiler's choice: four `j` values × 16 rows would need 64 registers just for A, so it kept fewer registers (48 instead of 54) and paid in loads.
  2. **Occupancy 42.7%** (the predicted ~45%): ~9 KB of shared memory per block allows only about 11 blocks per SM, and 64-thread blocks fill just ~700 of 1536 thread slots. Long-scoreboard stalls rise again (2.1) with fewer warps to hide latency.
- **8 outputs wins despite 70.7% occupancy** (54 registers limit it): fewest shared loads and enough warps.

**Lessons:**
- Coarsening trades registers and occupancy for fewer shared loads per FMA; the best point is where both are still acceptable (8 outputs here, 3× the baseline).
- The compiler is part of the design: it can silently change the instruction mix (128-bit vs 64-bit loads) when register pressure rises. Instruction counts in ncu reveal it.
- A small block size plus a fixed shared-memory tile means few threads per SM; that's why production kernels coarsen in 2D (e.g. 4×4 outputs per thread) and use bigger tiles instead of ever-thinner blocks.

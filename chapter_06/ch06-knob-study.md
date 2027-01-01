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
| 3 | Thread coarsening | Shared loads per FMA (the MIO limiter) | Registers per thread, possibly occupancy | `ch06-lab-02-coarsened-matmul.md` | Kernel to write |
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

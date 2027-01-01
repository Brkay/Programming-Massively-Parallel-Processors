# Ch. 6 cheat sheet: Performance Considerations

Reference numbers are for the RTX 4080 (CC 8.9): 76 SMs, 1536 threads / 24 blocks / 64K registers / ~100 KB shared memory per SM (~1 KB reserved per block), 64 MB L2, ~717 GB/s DRAM (spec).

## The method (6.9)
1. **Profile first.** GPU Speed Of Light: the highest percentage names the busy unit (DRAM, L1/TEX = shared memory, or FMA). Both low means latency-bound: look at stalls and occupancy.
2. **Find the limiter:** Warp State stall reasons, Occupancy block limits, Memory Workload tables.
3. **Apply the knob that relieves that limiter,** predict its cost, re-profile against a baseline. The limiter usually moves.
4. **Stop** near the roof for the kernel's intensity (e.g. > 80% of DRAM bandwidth). Past that, only a new algorithm helps.

Every optimization spends one resource to relieve another. On a non-limiter it does nothing; where it consumes the limiter, it makes things worse.

## Global memory (6.1–6.3)
- **Sectors:** DRAM ↔ L1 traffic moves in 32 B sectors. A warp's 32 × 4 B loads ideally touch **4 sectors** (128 B), if the first address is 32 B-aligned.
- **Stride s floats** (s ≤ 8): 4s sectors, 1/s efficiency. s ≥ 8: 32 sectors, 12.5%.
- **Rule:** each *warp instruction* must read contiguous memory. `threadIdx.x` goes on the contiguous dimension.
- **cudaMalloc** aligns the base to 256 B; offsets are your responsibility (row length × row index must stay a multiple of 8 floats for aligned rows; `cudaMallocPitch` pads rows).
- **Corner turning:** to read a column-major matrix in tiles, let `threadIdx.x` walk down the column (contiguous), then store transposed into shared memory. Pad the tile to avoid the store's bank conflict.
- **Caches can hide uncoalesced access** when neighbouring warps reuse the same sectors (L1 hits), so the real penalty can be far below the sector arithmetic.
- **DRAM channels/banks:** interleaving spreads bursts over channels; all requests on one channel ("camping") divides bandwidth. Modern GPUs hash addresses, mostly avoiding it.
- **Vector loads** (`float4`, `LDG.E.128`): 4× fewer instructions, same bytes. Help when instruction issue is the limit, not when DRAM bandwidth is. Need 16 B alignment and a tail for N % 4.

```cpp
const float4* a4 = reinterpret_cast<const float4*>(a);   // keep the const
```

## Shared memory (6.4)
- 32 banks × 4 B; word k is in bank k mod 32. Conflicts happen only **within one warp instruction**, between **different addresses** in the same bank. Same address = broadcast.
- Stride s gives a gcd(s, 32)-way conflict. Odd strides are conflict-free.
- **Padding** `[T][T+1]` makes column access conflict-free when a warp covers one full row. If a warp covers several rows (T = 16), recompute the banks: padding by 1 can leave a 2-way conflict.
- ncu counts conflicts as extra **wavefronts** (passes). `LDS.128` costs 2 wavefronts and is not a conflict.

## Thread coarsening (6.5) and register tiling
- Give each thread several outputs to reuse loaded values in registers. In tiled matmul: keep the tile, shrink the block to 32 × BLOCK_ROWS, thread owns rows `ty + p·BLOCK_ROWS`; one `B_ds[j][tx]` in a register feeds all its FMAs.
- Shared loads per FMA ≈ (A share) + 1/outputs. This is the lever when MIO throttle is the top stall.
- Costs: registers (occupancy), and with a fixed shared tile, thin blocks mean few threads per SM. Best point is in the middle; production kernels use 2D register tiles (e.g. 4×4 outputs).
- Keep coalescing: block-strided `i = b·blockDim·C + c·blockDim + t` or a grid-stride loop, never `C·tid + c`.
- The accumulator array size must be a **compile-time constant** or it goes to local memory.

## Loop unrolling and ILP (6.6)
- Warps issue in order; a load doesn't block until its result is used (scoreboard → "Long Scoreboard" stall). Unrolling puts several independent loads in flight.
- Idiom: load all values into `float vals[C]` in one `#pragma unroll` loop, compute in a second.
- Blockers: true dependencies (pointer chasing), aliasing (use `__restrict__`, a promise), calls that aren't inlined.
- The compiler picks the instruction mix under register pressure (e.g. `LDS.128` vs `LDS.64`); instruction counts in ncu reveal it.

## Barriers and double buffering (6.7)
- A barrier waits for the **slowest warp**. It only costs time when Stall Barrier **and** No Eligible are both high.
- With **one block per SM**, every `__syncthreads()` idles the whole SM; several smaller blocks overlap load, compute and wait phases. More blocks can help a kernel that isn't DRAM-bound.
- 5th-ed. double buffering: two buffers + pointer swap remove the write-after-read barrier; costs 2× shared memory (occupancy).
- Prefetch double buffering (load tile i+1 while computing tile i) uses `cp.async` / `cuda::memcpy_async` (CC 8.0+).

## ncu symptom → knob (6.8)

| Symptom | Knob |
|---|---|
| Low Achieved Occupancy + high No Eligible | occupancy (block size, registers, shared memory) |
| Long Scoreboard dominant, one `LDG` in flight | unrolling / ILP |
| Active threads per warp ≪ 32 | less divergence |
| Sectors/Req > 4 | coalescing, corner turning |
| DRAM bytes ≫ input size | shared memory tiling |
| L1/TEX near peak, MIO throttle / Short Scoreboard | register tiling, coarsening |
| Many `LDG`, LG Throttle | vector loads |
| Excessive shared wavefronts | padding / index change |
| Stall Barrier **and** No Eligible high | fewer barriers, double buffering, more blocks |

## Habits
- **Predict before you measure**, then explain every gap. Repeat a surprising measurement before explaining it.
- **Kernel-wide totals mix instructions.** When a total disagrees with the prediction, find the line on the Source page (build with `-lineinfo`).
- **Launch math with ceilings:** `(N + STRIDE*T - 1) / (STRIDE*T)`, never `N / STRIDE / T`.
- **Profile long kernels at a smaller size** on a GPU that drives the display: instrumented ncu passes can hit the watchdog (error 702).
- `-Xptxas -v` for registers and spills; ncu flushes caches before each profiled kernel by default.

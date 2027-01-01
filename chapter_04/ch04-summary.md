# Ch. 4 cheat sheet: Compute Architecture and Scheduling

Reference numbers are for the RTX 4080 (CC 8.9). Query them on other GPUs.

| Resource | Limit |
|---|---|
| SMs | 76 |
| Threads per block | 1024 |
| Threads per SM | 1536 (48 warps) |
| Blocks per SM | 24 |
| Registers per SM | 64K |
| Shared memory per SM | ~100 KB |
| Schedulers per SM | 4 |

## Execution model
- **Blocks → SMs.** A whole block runs on one SM until it finishes. There is no ordering between blocks, which lets the same kernel scale across GPUs.
- **Warps.** A block is split into warps of 32 consecutive linear thread IDs. The linear ID is x fastest, then y, then z. Example: a 16×16 block has 8 warps of 2 rows each.
- **SIMT.** You write scalar per-thread code, and the hardware issues one instruction per warp. 32 is the scheduling granularity, not the ALU width. Use `warpSize`.

## Control divergence
- When lanes of a warp take different paths, the warp runs each path in turn with masks. **SIMD efficiency** = active lanes / 32.
- Only divergence **within** a warp costs anything. Make branch conditions uniform per warp when you can.
- In loops, a warp runs the **maximum** trip count of its lanes.
- Boundary checks diverge only in edge warps. Making `blockDim.x` a multiple of 32 keeps each warp inside one row.
- Since Volta each thread has its own PC, so a warp is **not** guaranteed to run in lockstep or to reconverge.

## Synchronization
| Data passes between... | Use |
|---|---|
| lanes of one warp, in registers | `__shfl_sync`, `__shfl_down_sync`, `__shfl_xor_sync` |
| lanes of one warp, through shared memory | `__syncwarp()` |
| warps of one block | `__syncthreads()` (all threads must reach it) |
| blocks | a new kernel launch, or atomics |

**Rule:** reading another thread's write needs a sync in between. Divergence alone never needs one.

Warp sum:
```cuda
for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);   // lane 0 ends with the total
```

## Latency hiding
- Switching warps costs nothing because all resident warps' registers stay on chip. The scheduler issues from any ready warp each cycle.
- Latencies are roughly: ALU 4–6 cycles, shared memory 20–30, global memory several hundred.
- Warps needed ≈ latency ÷ independent instructions per warp before it stalls.
- Get there with **more warps** (occupancy) or **more ILP** per thread: several loads in flight, multiple accumulators, `#pragma unroll`. ILP costs registers.
- Latency hiding can't get you past the bandwidth limit. A kernel needs about 70 FLOP/byte to be compute-bound on the 4080 (roofline).

## Occupancy
`blocks/SM = min(maxBlocks, maxThreads/blockSize, regs/(regsPerThread*blockSize), smem/smemPerBlock)`

Occupancy = resident warps / max warps.
- Very small blocks hit the block limit. Large blocks can waste thread slots.
- Registers and shared memory per thread or block can cut whole blocks.
- You can cap registers with `__launch_bounds__(N)` or `-maxrregcount`. The risk is spills to local memory, which lives in DRAM and is cached.
- Higher occupancy only helps until latency is hidden.
- A block larger than the per-block limit never launches (`cudaErrorInvalidConfiguration`).

## Portable launch pattern
```cuda
__global__ void k(float *x, size_t n) {                    // grid-stride loop: correct for any grid size
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) { ... }
}
int sms;  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
int bps;  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k, 256, 0);
k<<<sms * bps, 256>>>(x, n);                               // fill the GPU once
```
- `cudaOccupancyMaxPotentialBlockSize` suggests a block size.
- Build fat binaries with one `-gencode` per architecture plus PTX, so newer GPUs can JIT.

## Tools
- `nvcc -Xptxas -v`: registers, shared memory and spill bytes per kernel.
- Nsight Compute: achieved occupancy, warp stall reasons, local-memory traffic.
- `cuobjdump -sass`: check whether a branch is real or predicated.

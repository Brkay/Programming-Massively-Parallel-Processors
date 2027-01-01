# Ch. 3 cheat sheet: Multidimensional Grids and Data

## Launch configuration
```cuda
dim3 block(16, 16);                                   // bx*by*bz <= 1024
dim3 grid((width + 15) / 16, (height + 15) / 16);     // ceil-divide per dimension
kernel<<<grid, block>>>(...);
```
- Unused dimensions default to 1.
- Grid limits: x up to 2³¹−1, y and z up to 65,535.
- Match the grid shape to the data: a 2D grid for images and matrices, 3D for volumes.

## 2D thread → data mapping
```cuda
int col = blockIdx.x * blockDim.x + threadIdx.x;   // x = columns (fastest-varying)
int row = blockIdx.y * blockDim.y + threadIdx.y;   // y = rows
if (row < height && col < width) { ... }
```
**x maps to columns.** Warps are formed along x, so consecutive `threadIdx.x` should touch consecutive addresses.

## Linearization (C arrays are row-major and device buffers are 1D)
| Layout | Flat index |
|---|---|
| 2D row-major | `row * width + col` |
| 2D column-major | `col * height + row` |
| 3D row-major | `z * (width * height) + y * width + x` |
| Interleaved channels (RGB) | `(row * width + col) * CHANNELS + c` |

## Standard kernel patterns
- **Pointwise map** (e.g. grayscale): one thread per output pixel, no neighbours.
- **Stencil / patch** (e.g. blur): one thread per output pixel, looping over a `(2R+1)²` neighbourhood.
  - Bounds-check the thread's own pixel **and** each neighbour.
  - Normalize by the number of pixels actually summed.
- **Matrix multiplication** (one thread per output element):
  ```cuda
  float sum = 0;
  for (int k = 0; k < K; ++k) sum += M[row*K + k] * N[k*Ncols + col];
  P[row*Ncols + col] = sum;
  ```

## Choosing the thread-to-work mapping
1. **Expose enough parallelism.** Prefer one thread per *output element*. A design that launches only `Width` threads (one per row or column) leaves most SMs idle and gives each thread a long serial chain.
2. **Coalescing.** At a fixed loop step, list the addresses the 32 lanes of a warp touch:
   - consecutive: coalesced, good;
   - the same address: a broadcast, cheap;
   - `stride` apart: uncoalesced, bad.

   If it's strided, swap the mapping or transpose the data layout.
3. **Few threads?** Then pick a small block size so the blocks spread over more SMs.
4. **Memory-bound kernels** (matvec, elementwise): measure in GB/s against DRAM bandwidth, not FLOP/s.
5. **Host↔device copies** often cost more than the kernel. Offloading only pays when data stays resident across many launches.

## Habits
- Get orientation from the index formula, not from how "A × B" is written.
- Allocate large host arrays with `malloc` / `cudaMallocHost`, not on the stack.
- Matrix bytes = `rows * cols * sizeof(T)`.
- Verify against a CPU reference using non-trivial random input.

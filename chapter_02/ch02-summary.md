# Ch. 2 cheat sheet: Heterogeneous Data Parallel Computing

## Core ideas
- **Data parallelism:** the same independent operation on many elements, one thread per element (or a few elements per thread).
- **Host vs device:** the CPU (host) runs control flow and launches **kernels**; the GPU (device) runs them. They have separate memories, so data is copied explicitly.

## Program skeleton
```cuda
// 1. allocate   2. copy in   3. launch   4. copy out   5. free
cudaMalloc((void**)&x_d, bytes);
cudaMemcpy(x_d, x_h, bytes, cudaMemcpyHostToDevice);
kernel<<<numBlocks, threadsPerBlock>>>(x_d, y_d, n);
CUDA_CHECK(cudaGetLastError());
cudaMemcpy(y_h, y_d, bytes, cudaMemcpyDeviceToHost);
cudaFree(x_d);
```

## Kernel skeleton
```cuda
__global__ void kernel(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index
    if (i < n) y[i] = f(x[i]);                        // boundary check
}
// launch: (n + B - 1) / B blocks of B threads
```

## Built-ins
| Variable | Meaning |
|---|---|
| `threadIdx` | thread's position in its block |
| `blockIdx` | block's position in the grid |
| `blockDim` | threads per block (≤ 1024) |
| `gridDim` | blocks in the grid |

## Function qualifiers
| Qualifier | Runs on | Called from |
|---|---|---|
| `__global__` | device | host (a launch); returns `void` |
| `__device__` | device | device |
| `__host__` (default) | host | host |
| `__host__ __device__` | both | either (compiled twice from one source) |

## API essentials
- `cudaMalloc(void** ptr, size_t bytes)`: pass the **address** of the pointer; the size is in **bytes**.
- `cudaMemcpy(dst, src, bytes, kind)`: destination first, like `memcpy`.
- Every API call returns a `cudaError_t`; read it with `cudaGetErrorString(err)`. A kernel launch returns nothing, so check it with `cudaGetLastError()`.
- `<<<grid, block>>>`: grid comes **first**.

## Mapping more than one element per thread
- **Coalesced (preferred):** block `b` covers `[b*2*B, (b+1)*2*B)`; a thread handles `i` and `i + B`, with `i = b*2*B + t`. Adjacent threads touch adjacent addresses.
- **Adjacent pairs:** `i = 2*(b*B + t)`. Each warp's access is strided by 2, which is worse.

## Habits
- Name pointers `_h` for host and `_d` for device.
- Wrap every API call in an error-check macro and check after every launch.
- The grid usually overshoots `n`, so always add the bounds check.

# PMPP Chapter 2: Heterogeneous Data Parallel Computing, Exercise Answers

---

## Exercise 1
If each thread in the grid computes one output element of vector addition, which expression maps thread and block indices to the data index `i`?

(A) `i = threadIdx.x + threadIdx.y;` (B) `i = blockIdx.x + threadIdx.x;` (C) `i = blockIdx.x*blockDim.x + threadIdx.x;` (D) `i = blockIdx.x*threadIdx.x;`

**Answer: (C)** `i = blockIdx.x*blockDim.x + threadIdx.x;`
Each block covers `blockDim.x` consecutive elements, so you skip the earlier blocks and then add the thread's offset inside its block.

---

## Exercise 2
Each thread computes **two adjacent** elements. What is the index of the first element a thread processes?

(A) `i = blockIdx.x*blockDim.x + threadIdx.x + 2;` (B) `i = blockIdx.x*threadIdx.x*2;` (C) `i = (blockIdx.x*blockDim.x + threadIdx.x)*2;` (D) `i = blockIdx.x*blockDim.x*2 + threadIdx.x;`

**Answer: (C)** `i = (blockIdx.x*blockDim.x + threadIdx.x)*2;`
Global thread `t` owns elements `2t` and `2t+1`.

---

## Exercise 3
Each thread computes two elements. Each block handles `2*blockDim.x` consecutive elements split into two sections. All threads first process one element each in section 1, then one element each in section 2. What is the index of the first element a thread processes?

(A) `i = blockIdx.x*blockDim.x + threadIdx.x + 2;` (B) `i = blockIdx.x*threadIdx.x*2;` (C) `i = (blockIdx.x*blockDim.x + threadIdx.x)*2;` (D) `i = blockIdx.x*blockDim.x*2 + threadIdx.x;`

**Answer: (D)** `i = blockIdx.x*blockDim.x*2 + threadIdx.x;`
The block starts at `blockIdx.x * 2*blockDim.x`, and the first element is at offset `threadIdx.x`. The second element is at `i + blockDim.x`. With this layout, adjacent threads touch adjacent addresses (coalesced access).

---

## Exercise 4
Vector addition with length 8000, one output element per thread, block size 1024 threads, minimum number of blocks. How many threads are in the grid?

(A) 8000 (B) 8196 (C) 8192 (D) 8200

**Answer: (C) 8192**
`ceil(8000/1024) = 8` blocks, and 8 × 1024 = 8192 threads. The extra 192 threads fail the `if (i < n)` bounds check.

---

## Exercise 5
To allocate an array of `v` integers in device global memory, what is the second argument of `cudaMalloc`?

(A) `n` (B) `v` (C) `n * sizeof(int)` (D) `v * sizeof(int)`

**Answer: (D)** `v * sizeof(int)`, because the size is given in **bytes**.

---

## Exercise 6
To allocate an array of `n` floats and have the pointer `A_d` point to it, what is the first argument of `cudaMalloc`?

(A) `n` (B) `(void*) A_d` (C) `*A_d` (D) `(void**) &A_d`

**Answer: (D)** `(void**) &A_d`
`cudaMalloc` writes the device address into your pointer variable, so it needs the pointer's address, cast to a generic `void**`.

---

## Exercise 7
To copy 3000 bytes from host array `A_h` to device array `A_d`, which call is correct?

(A) `cudaMemcpy(3000, A_h, A_d, cudaMemcpyHostToDevice);` (B) `cudaMemcpy(A_h, A_d, 3000, cudaMemcpyDeviceToHost);` (C) `cudaMemcpy(A_d, A_h, 3000, cudaMemcpyHostToDevice);` (D) `cudaMemcpy(3000, A_d, A_h, cudaMemcpyHostToDevice);`

**Answer: (C)** `cudaMemcpy(A_d, A_h, 3000, cudaMemcpyHostToDevice);`
The argument order is destination, source, byte count, direction, the same as `memcpy` plus a direction.

---

## Exercise 8
How do you declare a variable `err` that receives the return value of a CUDA API call?

(A) `int err;` (B) `cudaError err;` (C) `cudaError_t err;` (D) `cudaSuccess_t err;`

**Answer: (C)** `cudaError_t err;`

---

## Exercise 9
```cuda
01 __global__ void foo_kernel(float* a, float* b, unsigned int N) {
02     unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03     if (i < N) {
04         b[i] = 2.7f*a[i] - 4.3f;   // exact constants don't matter here
05     }
06 }
07 void foo(float* a_d, float* b_d) {
08     unsigned int N = 200000;
09     foo_kernel<<<(N + 128 - 1)/128, 128>>>(a_d, b_d, N);
10 }
```

| Part | Question | Answer |
|---|---|---|
| a | Threads per block | **128** |
| b | Threads in the grid | **200,064** (1563 × 128) |
| c | Blocks in the grid | **1563**, since (200000 + 127)/128 = 1563 with integer division (200000/128 = 1562.5, rounded up) |
| d | Threads that execute line 02 | **200,064**, because every launched thread computes `i` |
| e | Threads that execute line 04 | **200,000**, because only threads with `i < N` pass the check (64 threads are filtered out) |

---

## Exercise 10
A new intern is annoyed that many functions must be written twice, once for the host and once for the device. What can you tell them?

**Answer:** You don't need two copies. Declare the function with **both** qualifiers, `__host__ __device__`. NVCC then compiles one host version and one device version from the same source. The function can be called from host code and from kernels or device functions. (A function with no qualifier is host-only by default.)

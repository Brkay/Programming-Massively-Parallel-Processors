cmake_minimum_required(VERSION 3.20)

# 1. Point CMake to the local CUDA compiler (must come before project())
set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")

# 2. Define the project and enable both C++ and CUDA
project(pmpp_exercises LANGUAGES CXX CUDA)

# 3. Default to Release; otherwise CMAKE_BUILD_TYPE is empty and none of the
#    *_RELEASE flags below are applied.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 4. Enforce modern language standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 5. Target the RTX 4080 (Ada Lovelace / Compute Capability 8.9)
set(CMAKE_CUDA_ARCHITECTURES 89)

# ==========================================
# RELEASE PROFILE FLAGS
# ==========================================

# Host (CPU) flags for .cpp files
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

# .cu files (device code + host code inside .cu):
# -O3:                 host-side optimization (device code is optimized by default)
# -Xcompiler=...:      forward flags to the host compiler for host code in .cu files
# -lineinfo:           source-line mapping for Nsight Compute, no runtime cost
# --ptxas-options=-v:  print register / shared memory usage per kernel
# -use_fast_math is left off so timings compare kernel designs, not approximate math.
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -Xcompiler=-O3,-march=native -DNDEBUG -lineinfo --ptxas-options=-v")

# ==========================================
# DEBUG PROFILE FLAGS
# ==========================================

# Host (CPU) flags for .cpp files
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -Wall -Wextra")

# .cu files:
# -g / -G:  host / device debug symbols (-G needed to step into kernels with cuda-gdb)
# -Xcompiler=-Wall,-Wextra: warnings for host code inside .cu files
set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g -G -Xcompiler=-Wall,-Wextra")

# ==========================================
# SHARED HEADER (common/cuda_utils.cuh)
# ==========================================
# Header-only INTERFACE target. It must be defined BEFORE add_subdirectory(),
# otherwise target_link_libraries(... pmpp_common) is treated as a plain
# library name and the linker fails with "cannot find -lpmpp_common".
add_library(pmpp_common INTERFACE)
target_include_directories(pmpp_common INTERFACE ${CMAKE_SOURCE_DIR}/common)

# ==========================================
# CHAPTERS
# ==========================================
add_subdirectory(chapter_03)
# add_subdirectory(chapter_04)
# add_subdirectory(chapter_05)

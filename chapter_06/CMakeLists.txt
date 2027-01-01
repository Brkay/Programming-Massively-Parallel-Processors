# chapter_06/CMakeLists.txt
# Builds every exercise_NN.cu and lab_NN_*.cu in this folder as its own
# executable, named ch06_exercise_NN / ch06_lab_NN_*. New files are picked
# up on the next cmake run.

file(GLOB EXERCISES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/exercise_*.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/lab_*.cu)

foreach(src ${EXERCISES})
  get_filename_component(name ${src} NAME_WE)      # exercise_01
  add_executable(ch06_${name} ${src})
  target_link_libraries(ch06_${name} PRIVATE pmpp_common)

  # -lineinfo: keep source line numbers in the binary, so Nsight Compute's
  # Source page can show sectors and bank conflicts per line of your .cu file.
  # It does not change the generated code or its speed.
  target_compile_options(ch06_${name} PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endforeach()

# Exercise 2 again with 16x16 tiles, to compare occupancy (256-thread blocks
# fit 6 per SM = 100%) against tile reuse (each loaded value used 16 times
# instead of 32).
add_executable(ch06_exercise_02_tile16 ${CMAKE_CURRENT_SOURCE_DIR}/exercise_02.cu)
target_link_libraries(ch06_exercise_02_tile16 PRIVATE pmpp_common)
target_compile_definitions(ch06_exercise_02_tile16 PRIVATE TILE_SIZE=16)
target_compile_options(ch06_exercise_02_tile16 PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Lab 2 (thread coarsening): the same file built once per BLOCK_ROWS value.
# ch06_lab_02_coarsened_matmul (from the loop above) uses the default, 8.
# -Xptxas -v prints registers and spill bytes per kernel in the build output:
# look for "0 bytes spill stores, 0 bytes spill loads".
target_compile_options(ch06_lab_02_coarsened_matmul PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)

foreach(block_rows 16 4 2)
  set(target ch06_lab_02_coarsened_matmul_rows${block_rows})
  add_executable(${target} ${CMAKE_CURRENT_SOURCE_DIR}/lab_02_coarsened_matmul.cu)
  target_link_libraries(${target} PRIVATE pmpp_common)
  target_compile_definitions(${target} PRIVATE BLOCK_ROWS=${block_rows})
  target_compile_options(${target} PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
          $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endforeach()

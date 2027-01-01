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

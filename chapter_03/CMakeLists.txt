# chapter_03/CMakeLists.txt
# Builds every exercise_NN.cu in this folder as its own executable,
# named ch03_exercise_NN. New exercises are picked up on the next cmake run.
file(GLOB EXERCISES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exercise_*.cu)
foreach(src ${EXERCISES})

    get_filename_component(name ${src} NAME_WE)      # exercise_01

    add_executable(ch03_${name} ${src})

    target_link_libraries(ch03_${name} PRIVATE pmpp_common)
endforeach()
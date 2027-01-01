# chapter_05/CMakeLists.txt
# Builds every exercise_NN.cu and lab_NN_*.cu in this folder as its own
# executable (ch05_exercise_NN, ch05_lab_NN_name). New files are picked up
# on the next cmake run.

file(GLOB SOURCES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/exercise_*.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/lab_*.cu)

foreach(src ${SOURCES})
    get_filename_component(name ${src} NAME_WE)      # lab_00_machine
    add_executable(ch05_${name} ${src})
    target_link_libraries(ch05_${name} PRIVATE pmpp_common)
endforeach()

# SPDX-License-Identifier: Apache-2.0

# One test executable per operator family, named after the family.
function(flagcv_add_test family)
  add_executable(test_${family} test_${family}.cpp)
  target_link_libraries(test_${family} PRIVATE flagcv)
  target_include_directories(test_${family} PRIVATE ${PROJECT_SOURCE_DIR})
  flagcv_enable_warnings(test_${family})
  add_test(NAME ${family} COMMAND test_${family})
endfunction()

# These integration tests exercise CUDA GpuMat and the NVIDIA runtime.
option(FLAGCV_BUILD_OPENCV_TESTS "Build OpenCV-backed NVIDIA image tests/benchmarks" OFF)
if(NOT FLAGCV_BUILD_OPENCV_TESTS)
  return()
endif()
if(NOT "nvidia" IN_LIST FLAGCV_BACKENDS)
  message(FATAL_ERROR "FLAGCV_BUILD_OPENCV_TESTS requires the nvidia backend")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV 4.12 REQUIRED COMPONENTS
  core imgproc dnn cudaarithm cudaimgproc cudafilters cudawarping)

add_subdirectory("${PROJECT_SOURCE_DIR}/reference"
  "${PROJECT_BINARY_DIR}/reference")
add_subdirectory("${PROJECT_SOURCE_DIR}/baseline"
  "${PROJECT_BINARY_DIR}/baseline")

# Regenerate the C++ manifest whenever the shared Python workloads change.
set(image_cases "${CMAKE_CURRENT_BINARY_DIR}/image_cases.jsonl")
file(GLOB image_workload_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/workloads/*.py")
add_custom_command(OUTPUT "${image_cases}"
  COMMAND "${Python3_EXECUTABLE}" -m workloads.image_cases "${image_cases}" --json-lines
  DEPENDS ${image_workload_sources}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  VERBATIM)
add_custom_target(flagcv_image_cases DEPENDS "${image_cases}")

function(flagcv_image_fixture target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${target} PRIVATE flagcv ${OpenCV_LIBS} CUDA::cudart)
  target_compile_definitions(${target} PRIVATE FLAGCV_IMAGE_CASES="${image_cases}")
  add_dependencies(${target} flagcv_image_cases)
endfunction()

foreach(op add subtract multiply bitwise_and bitwise_not flip resize threshold cvt_color in_range copy_make_border gaussian_blur
    warp_affine warp_perspective remap blob_from_images_with_params find_contours)
  flagcv_add_test(${op})
  flagcv_image_fixture(test_${op})
  add_executable(benchmark_${op}
    "${PROJECT_SOURCE_DIR}/benchmark/cpp/test_${op}_benchmark.cpp")
  flagcv_image_fixture(benchmark_${op})
  target_compile_definitions(benchmark_${op} PRIVATE
    FLAGCV_BENCHMARK_PROTOCOL="${PROJECT_SOURCE_DIR}/benchmark/protocol.json")
  flagcv_enable_warnings(benchmark_${op})
endforeach()

flagcv_add_test(scalar_parameters)
flagcv_image_fixture(test_scalar_parameters)
flagcv_add_test(image_limits)
flagcv_add_test(pointwise_reference)
flagcv_image_fixture(test_pointwise_reference)

flagcv_add_test(launch_sequence)
flagcv_image_fixture(test_launch_sequence)
flagcv_add_test(contour_replay)
flagcv_image_fixture(test_contour_replay)
flagcv_add_test(perspective_parameters)
flagcv_image_fixture(test_perspective_parameters)
flagcv_add_test(image_alignment)
flagcv_image_fixture(test_image_alignment)

# Selection validates actual CPU/CUDA calls without any timing or profiler.
flagcv_add_test(baseline_selection)
flagcv_image_fixture(test_baseline_selection)

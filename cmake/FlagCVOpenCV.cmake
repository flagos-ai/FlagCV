# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Native reference/baseline libraries and one manifest for both C++ runners.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV 5 REQUIRED COMPONENTS core imgproc geometry dnn)
add_subdirectory(reference)
if(FLAGCV_BUILD_BENCHMARKS)
  add_subdirectory(baseline)
endif()
set(FLAGCV_OPENCV_EVALUATION ON)

execute_process(
  COMMAND
    "${Python3_EXECUTABLE}" -c
    "from workloads.image_cases import PROFILES; print(';'.join(PROFILES))"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  OUTPUT_VARIABLE FLAGCV_IMAGE_OPERATORS
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/workloads")
set(FLAGCV_IMAGE_CASES "${PROJECT_BINARY_DIR}/workloads/image_cases.jsonl")
file(GLOB image_workload_sources CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/workloads/*.py")
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS ${image_workload_sources})
add_custom_command(
  OUTPUT "${FLAGCV_IMAGE_CASES}"
  COMMAND "${Python3_EXECUTABLE}" -m workloads.image_cases
          "${FLAGCV_IMAGE_CASES}" --json-lines
  DEPENDS ${image_workload_sources}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  VERBATIM)
add_custom_target(flagcv_image_cases DEPENDS "${FLAGCV_IMAGE_CASES}")

function(flagcv_image_fixture target)
  target_include_directories(
    ${target} PRIVATE "${PROJECT_SOURCE_DIR}"
                      "${PROJECT_BINARY_DIR}/validation" ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(${target} PRIVATE flagcv ${OpenCV_LIBS} CUDA::cudart)
  target_compile_definitions(${target}
                             PRIVATE FLAGCV_IMAGE_CASES="${FLAGCV_IMAGE_CASES}")
  add_dependencies(${target} flagcv_image_cases)
endfunction()

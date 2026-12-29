# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set(FLAGCV_VALIDATION_HEADERS "${PROJECT_BINARY_DIR}/validation")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/reference/tolerance.json")
file(READ "${PROJECT_SOURCE_DIR}/reference/tolerance.json" FLAGCV_TOLERANCE_JSON)
foreach(width IN ITEMS 16 32 64)
  string(JSON FLAGCV_FP${width}_EPSILON GET
    "${FLAGCV_TOLERANCE_JSON}" floating float${width})
endforeach()
string(JSON FLAGCV_FP32_ARITHMETIC_RTOL GET
  "${FLAGCV_TOLERANCE_JSON}" float32_arithmetic_regression rtol)
string(JSON FLAGCV_FP32_ARITHMETIC_ATOL GET
  "${FLAGCV_TOLERANCE_JSON}" float32_arithmetic_regression atol)
configure_file("${PROJECT_SOURCE_DIR}/tests/cpp/common/numerical_policy.hpp.in"
  "${FLAGCV_VALIDATION_HEADERS}/numerical_policy.hpp" @ONLY)

function(flagcv_add_gpu_test vendor sdk devices)
  find_package(Threads REQUIRED)
  set(target flagcv_test_${vendor})
  add_executable(${target} "${PROJECT_SOURCE_DIR}/tests/cpp/test_gpu.cpp")
  target_include_directories(${target} PRIVATE "${FLAGCV_VALIDATION_HEADERS}")
  target_link_libraries(${target} PRIVATE flagcv opencv_core "${sdk}" Threads::Threads)
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE
    FLAGCV_TEST_DATA="${PROJECT_SOURCE_DIR}/tests/data" ${ARGN})
  flagcv_enable_warnings(${target})
  add_test(NAME flagcv.${vendor}.public_api COMMAND ${target} "${devices}")
  set_tests_properties(flagcv.${vendor}.public_api PROPERTIES
    LABELS "${vendor};gpu" TIMEOUT 420)

  set(overlay "${CMAKE_CURRENT_BINARY_DIR}/platform-failure")
  file(MAKE_DIRECTORY "${overlay}/backends/${vendor}/kernels")
  file(CREATE_LINK "${PROJECT_SOURCE_DIR}/compiler" "${overlay}/compiler" SYMBOLIC)
  file(CREATE_LINK "${PROJECT_SOURCE_DIR}/kernels" "${overlay}/kernels" SYMBOLIC)
  file(CREATE_LINK "${PROJECT_SOURCE_DIR}/backends/${vendor}/compiler.py"
    "${overlay}/backends/${vendor}/compiler.py" SYMBOLIC)
  file(WRITE "${overlay}/backends/${vendor}/kernels/registry.json" [=[
{"kernels":[{"name":"add","source":"../../../kernels/common/pointwise.py",
             "function":"flagcv_missing_platform_entry","plan":"pointwise"}]}
]=])
  add_test(NAME flagcv.${vendor}.platform_failure COMMAND ${target} --platform-failure)
  set_tests_properties(flagcv.${vendor}.platform_failure PROPERTIES
    ENVIRONMENT "FLAGCV_DATA_DIR=${overlay}" LABELS "${vendor};gpu" TIMEOUT 120)

  foreach(operator IN ITEMS resize warpaffine cvtcolor projective border_threshold
                            spatial_filters extended_imgproc execution_cache)
    set(imgproc_target flagcv_test_${vendor}_${operator})
    add_executable(${imgproc_target} "${PROJECT_SOURCE_DIR}/tests/cpp/test_${operator}.cpp")
    if(operator STREQUAL "resize")
      target_sources(${imgproc_target} PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpp/common/resize_reference.cpp")
      target_compile_options(${imgproc_target} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
    endif()
    target_include_directories(${imgproc_target} PRIVATE "${FLAGCV_VALIDATION_HEADERS}" "${PROJECT_SOURCE_DIR}")
    target_link_libraries(${imgproc_target} PRIVATE flagcv opencv_core opencv_imgproc "${sdk}")
    target_compile_definitions(${imgproc_target} PRIVATE FLAGCV_TEST_VENDOR="${vendor}" ${ARGN})
    target_compile_features(${imgproc_target} PRIVATE cxx_std_17)
    flagcv_enable_warnings(${imgproc_target})
    set(test_args "")
    if(operator STREQUAL "projective" AND NOT FLAGCV_TEST_COMPREHENSIVE)
      set(test_args --smoke)
    endif()
    add_test(NAME flagcv.${vendor}.${operator} COMMAND ${imgproc_target} ${test_args})
    set_tests_properties(flagcv.${vendor}.${operator} PROPERTIES LABELS "${vendor};gpu" TIMEOUT 1200)
  endforeach()
endfunction()

function(flagcv_add_gpu_benchmark vendor sdk)
  set(target flagcv_benchmark_${vendor})
  add_executable(${target} "${PROJECT_SOURCE_DIR}/benchmark/cpp/benchmark.cpp")
  add_dependencies(${target} flagcv_core_workload)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}"
    "${FLAGCV_VALIDATION_HEADERS}" "${PROJECT_BINARY_DIR}/benchmark")
  target_link_libraries(${target} PRIVATE flagcv opencv_core "${sdk}")
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE FLAGCV_BENCHMARK_VENDOR="${vendor}" ${ARGN})
  flagcv_enable_warnings(${target})
endfunction()

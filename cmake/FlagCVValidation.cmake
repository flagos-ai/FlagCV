# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

function(flagcv_add_gpu_test vendor sdk devices)
  find_package(Threads REQUIRED)
  set(target flagcv_test_${vendor})
  add_executable(
    ${target} "${PROJECT_SOURCE_DIR}/tests/cpp/test_pointwise_parameters.cpp")
  target_include_directories(${target} PRIVATE "${FLAGCV_VALIDATION_HEADERS}"
                                               "${PROJECT_SOURCE_DIR}")
  target_link_libraries(${target} PRIVATE flagcv opencv_core "${sdk}"
                                          Threads::Threads)
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(
    ${target} PRIVATE FLAGCV_TEST_DATA="${PROJECT_SOURCE_DIR}/workloads/data"
                      ${ARGN})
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
endfunction()

function(flagcv_add_gpu_benchmark vendor sdk)
  find_package(OpenCV 5 REQUIRED COMPONENTS core imgproc geometry dnn)
  set(target flagcv_benchmark_${vendor})
  add_executable(${target} "${PROJECT_SOURCE_DIR}/benchmark/cpp/hip.cpp")
  add_dependencies(${target} flagcv_core_workload)
  target_include_directories(
    ${target} PRIVATE "${PROJECT_SOURCE_DIR}" "${FLAGCV_VALIDATION_HEADERS}"
                      "${PROJECT_BINARY_DIR}/benchmark")
  target_link_libraries(${target} PRIVATE flagcv ${OpenCV_LIBS} "${sdk}")
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(
    ${target}
    PRIVATE
      FLAGCV_BENCHMARK_VENDOR="${vendor}"
      FLAGCV_BENCHMARK_PROTOCOL="${PROJECT_SOURCE_DIR}/benchmark/protocol.json"
      ${ARGN})
  flagcv_enable_warnings(${target})
endfunction()

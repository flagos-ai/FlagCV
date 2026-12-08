# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

if(FLAGCV_OPENCV_EVALUATION)
  foreach(op IN LISTS FLAGCV_IMAGE_OPERATORS)
    add_executable(benchmark_${op} test_${op}_benchmark.cpp)
    flagcv_image_fixture(benchmark_${op})
    target_link_libraries(benchmark_${op} PRIVATE flagcv_opencv_baseline)
    target_compile_definitions(
      benchmark_${op}
      PRIVATE
        FLAGCV_BENCHMARK_PROTOCOL="${PROJECT_SOURCE_DIR}/benchmark/protocol.json"
    )
    flagcv_enable_warnings(benchmark_${op})
  endforeach()
endif()

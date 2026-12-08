# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

if(TARGET flagcv_amd OR TARGET flagcv_hygon)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(workload_header "${CMAKE_CURRENT_BINARY_DIR}/core_cases.hpp")
  file(GLOB hip_workloads CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/workloads/*.py")
  add_custom_command(OUTPUT "${workload_header}"
    COMMAND Python3::Interpreter -m benchmark.cpp.hip_cases --cpp-header "${workload_header}"
    DEPENDS "${PROJECT_SOURCE_DIR}/benchmark/cpp/hip_cases.py"
            ${hip_workloads}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    VERBATIM)
  add_custom_target(flagcv_core_workload DEPENDS "${workload_header}")
endif()

add_subdirectory(cpp)

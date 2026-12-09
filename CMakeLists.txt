# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.23)

project(
  FlagCV
  VERSION 0.2.0
  DESCRIPTION "Multi-backend image processing runtime with Triton kernels"
  LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
include(CTest)

option(BUILD_SHARED_LIBS "Build the relocatable FlagCV shared runtime" ON)
option(FLAGCV_BUILD_TESTS "Build FlagCV tests" ${BUILD_TESTING})
option(FLAGCV_TEST_COMPREHENSIVE "Run the full C++ projective matrix in CTest" OFF)
option(FLAGCV_BUILD_BENCHMARKS "Build FlagCV C++ benchmarks" OFF)
option(FLAGCV_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)

set(FLAGCV_BACKENDS "nvidia"
    CACHE STRING "Semicolon-separated backend plugins to build")

# Plugins land in lib/flagcv/ in the build tree, mirroring the install tree.
set(FLAGCV_PLUGIN_OUTPUT_DIR "${PROJECT_BINARY_DIR}/lib/flagcv")

function(flagcv_enable_warnings target)
  target_compile_options(${target} PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>)
  if(FLAGCV_WARNINGS_AS_ERRORS)
    target_compile_options(${target} PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Werror>)
  endif()
endfunction()

install(FILES LICENSE THIRD_PARTY_LICENSES.txt DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv")

add_subdirectory(src)
add_subdirectory(backends)

# Kernels and the external compiler are installed as data, not compiled here.
install(FILES kernels/registry.json
  DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/kernels")
install(DIRECTORY kernels/common/
  DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/kernels/common"
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY compiler/
  DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/compiler"
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY tables/cvtcolor/
  DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/tables/cvtcolor"
  FILES_MATCHING PATTERN "*.bin")

configure_package_config_file(
  cmake/FlagCVConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/FlagCVConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/FlagCV")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/FlagCVConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMinorVersion)
install(EXPORT FlagCVTargets
  FILE FlagCVTargets.cmake
  NAMESPACE FlagCV::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/FlagCV")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/FlagCVConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/FlagCVConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/FlagCV")

if(FLAGCV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(FLAGCV_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()

if(FLAGCV_BUILD_TESTS OR FLAGCV_BUILD_BENCHMARKS)
  include(cmake/FlagCVValidation.cmake)
  foreach(vendor IN ITEMS nvidia amd hygon)
    add_subdirectory(backends/${vendor}/validation)
  endforeach()
endif()

set(FLAGCV_BENCHMARK_IMGPROC_BACKEND "" CACHE STRING "Build live Imgproc benchmarks for nvidia, amd or hygon")
if(FLAGCV_BUILD_BENCHMARKS AND FLAGCV_BENCHMARK_IMGPROC_BACKEND)
  add_subdirectory(benchmark/imgproc)
  install(FILES benchmark/imgproc_live.py DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/benchmark")
  install(FILES helpers/benchmark_protocol.py helpers/tolerance.py helpers/tolerance.json DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/helpers")
endif()

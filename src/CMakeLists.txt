# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Operator sources are added here as they land: one file per family under
# core/ or imgproc/, plus its lowering under lowering/.
add_library(
  flagcv
  core/copy_make_border.cpp
  core/in_range.cpp
  imgproc/blob.cpp
  imgproc/cvt_color.cpp
  imgproc/find_contours.cpp
  imgproc/gaussian_blur.cpp
  imgproc/geometry.cpp
  imgproc/resize.cpp
  imgproc/threshold.cpp
  lowering/blob.cpp
  lowering/copy_make_border.cpp
  lowering/cvt_color.cpp
  lowering/find_contours.cpp
  lowering/gaussian_blur.cpp
  lowering/geometry.cpp
  lowering/in_range.cpp
  lowering/resize.cpp
  lowering/threshold.cpp
  core/arithmetic.cpp
  core/bitwise.cpp
  core/flip.cpp
  image/gpumat.cpp
  lowering/flip.cpp
  lowering/pointwise.cpp
  runtime/compiler_client.cpp
  runtime/json.cpp
  runtime/paths.cpp
  runtime/runtime.cpp)

target_include_directories(flagcv
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${PROJECT_SOURCE_DIR})

# Build-tree fallbacks for locating kernels, the compiler and plugins; the
# install tree is found relative to the library itself (src/runtime/paths.hpp).
file(RELATIVE_PATH FLAGCV_DATA_FROM_LIBDIR
  "${CMAKE_INSTALL_FULL_LIBDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/flagcv")
target_compile_definitions(flagcv PRIVATE
  FLAGCV_DATA_FROM_LIBDIR="${FLAGCV_DATA_FROM_LIBDIR}"
  FLAGCV_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
  FLAGCV_PLUGIN_BUILD_DIR="${FLAGCV_PLUGIN_OUTPUT_DIR}")

# The core links no vendor SDK and no Python: only the dynamic loader, for
# backend plugins.
target_link_libraries(flagcv PRIVATE ${CMAKE_DL_LIBS})
target_compile_features(flagcv PUBLIC cxx_std_17)
flagcv_enable_warnings(flagcv)
set_target_properties(flagcv PROPERTIES VERSION "${PROJECT_VERSION}"
  SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")

install(TARGETS flagcv EXPORT FlagCVTargets)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/" TYPE INCLUDE)

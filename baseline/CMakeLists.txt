# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.23)
project(flagcv_opencv_baseline LANGUAGES CXX)
find_package(OpenCV 4.12 REQUIRED COMPONENTS core imgproc dnn cudaarithm cudaimgproc cudafilters cudawarping)
add_library(flagcv_opencv_baseline SHARED opencv/bridge.cpp)
target_compile_features(flagcv_opencv_baseline PRIVATE cxx_std_17)
target_compile_options(flagcv_opencv_baseline PRIVATE -Wall -Wextra)
target_include_directories(flagcv_opencv_baseline PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(flagcv_opencv_baseline PRIVATE ${OpenCV_LIBS})
find_package(CUDAToolkit REQUIRED)
target_link_libraries(flagcv_opencv_baseline PRIVATE CUDA::cudart)
target_compile_definitions(flagcv_opencv_baseline PRIVATE
  FLAGCV_BENCHMARK_PROTOCOL="${CMAKE_CURRENT_SOURCE_DIR}/../benchmark/protocol.json")

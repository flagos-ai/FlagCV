# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.23)
project(flagcv_opencv_reference LANGUAGES CXX)
find_package(OpenCV 4.12 REQUIRED COMPONENTS core imgproc dnn)
add_library(flagcv_opencv_reference SHARED opencv_cpu/bridge.cpp)
target_compile_features(flagcv_opencv_reference PRIVATE cxx_std_17)
target_compile_options(flagcv_opencv_reference PRIVATE -Wall -Wextra)
target_include_directories(flagcv_opencv_reference PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(flagcv_opencv_reference PRIVATE ${OpenCV_LIBS})

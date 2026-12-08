// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// OpenCV CPU correctness calls for the shared image workloads.

#pragma once
#include "../../workloads/image_data.hpp"
#include <string_view>

namespace flagcv_reference {
inline void pointwise(std::string_view op, const cv::Mat& a, const cv::Mat& b,
                      cv::Mat& dst, int flip_code = 0, const cv::Mat& mask = {},
                      double scale = 1.0) {
  if (op == "add")
    cv::add(a, b, dst, mask);
  else if (op == "subtract")
    cv::subtract(a, b, dst, mask);
  else if (op == "multiply") {
    // OpenCV 5's optimized uint16 multiply can wrap before saturation.
    const bool optimized = cv::useOptimized();
    if (a.depth() == CV_16U) cv::setUseOptimized(false);
    try {
      cv::multiply(a, b, dst, scale);
    } catch (...) {
      cv::setUseOptimized(optimized);
      throw;
    }
    cv::setUseOptimized(optimized);
  } else if (op == "bitwise_and")
    cv::bitwise_and(a, b, dst, mask);
  else if (op == "bitwise_not")
    cv::bitwise_not(a, dst, mask);
  else if (op == "flip")
    cv::flip(a, dst, flip_code);
  else
    throw std::invalid_argument("Unknown pointwise operator");
}

struct Context : flagcv_workloads::ImageData {
  explicit Context(const char* text, int threads = 1) : ImageData(text) {
    cv::setNumThreads(threads);
    cv::setUseOptimized(true);
  }
  void run_cpu() {
    if (op == "add" || op == "subtract" || op == "multiply" ||
        op == "bitwise_and" || op == "bitwise_not" || op == "flip")
      pointwise(op, src, src2, dst, flip_code);
    else if (op == "resize")
      cv::resize(src, dst, dsize, 0, 0, interpolation);
    else if (op == "cvt_color")
      cv::cvtColor(src, dst, color_code);
    else if (op == "copy_make_border")
      cv::copyMakeBorder(src, dst, top, bottom, left, right, border_mode,
                         value);
    else if (op == "warp_affine")
      cv::warpAffine(src, dst, matrix, dsize, interpolation, border_mode,
                     value);
    else if (op == "warp_perspective")
      cv::warpPerspective(src, dst, matrix, dsize, interpolation, border_mode,
                          value);
    else if (op == "remap")
      cv::remap(src, dst, map_x, map_y, interpolation, border_mode, value);
    else if (op == "threshold")
      cv::threshold(src, dst, threshold_value, maxval, threshold_mode);
    else if (op == "in_range")
      cv::inRange(src, lower, upper, dst);
    else if (op == "gaussian_blur")
      cv::GaussianBlur(src, dst, cv::Size(ksize, ksize), sigma, sigma,
                       border_mode);
    else if (op == "find_contours")
      cv::findContours(src, contours, hierarchy, contour_mode,
                       cv::CHAIN_APPROX_SIMPLE);
    else if (op == "blob_from_images_with_params")
      cv::dnn::blobFromImagesWithParams(images, dst, blob);
    else
      throw std::invalid_argument("Unknown operator: " + op);
  }
};
}  // namespace flagcv_reference

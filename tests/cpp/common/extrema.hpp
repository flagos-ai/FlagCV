// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <opencv2/core.hpp>

#include <cmath>

namespace flagcv_test {

template <typename T>
void fix_extrema_special_values(const cv::Mat& a, const cv::Mat& b, cv::Mat& dst,
                                bool maximum) {
  for (int y = 0; y < a.rows; ++y) {
    const auto* left = a.ptr<T>(y);
    const auto* right = b.ptr<T>(y);
    auto* out = dst.ptr<T>(y);
    for (int x = 0; x < a.cols * a.channels(); ++x) {
      const T lhs = left[x], rhs = right[x];
      if (std::isnan(rhs)) {
        out[x] = lhs;
      } else if (std::isnan(lhs)) {
        out[x] = rhs;
      } else if (lhs == T{0} && rhs == T{0}) {
        const bool negative = maximum ? std::signbit(lhs) && std::signbit(rhs)
                                      : std::signbit(lhs) || std::signbit(rhs);
        out[x] = negative ? -T{0} : T{0};
      }
    }
  }
}

inline void extrema_reference(const cv::Mat& a, const cv::Mat& b, cv::Mat& dst,
                              bool maximum) {
  if (maximum) cv::max(a, b, dst);
  else cv::min(a, b, dst);
  if (a.depth() == CV_32F) fix_extrema_special_values<float>(a, b, dst, maximum);
  if (a.depth() == CV_64F) fix_extrema_special_values<double>(a, b, dst, maximum);
}

template <typename T>
bool extrema_equal(const cv::Mat& actual, const cv::Mat& expected) {
  for (int y = 0; y < actual.rows; ++y) {
    const auto* lhs = actual.ptr<T>(y);
    const auto* rhs = expected.ptr<T>(y);
    for (int x = 0; x < actual.cols * actual.channels(); ++x) {
      const T a = lhs[x], b = rhs[x];
      if (std::isnan(a) && std::isnan(b)) continue;
      if (a != b || (b == T{0} && std::signbit(a) != std::signbit(b))) return false;
    }
  }
  return true;
}

}  // namespace flagcv_test

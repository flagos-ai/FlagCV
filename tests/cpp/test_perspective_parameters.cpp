// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"

int main() {
  return flagcv_test::for_each_image(
      "warp_perspective", [](flagcv_test::ImageCase& item) {
        const cv::Mat original = item.reference.matrix.clone();
        auto check = [&] {
          item.reference.run_cpu();
          item.run();
          item.check();
        };
        check();
        item.reference.matrix.at<double>(0, 2) += 0.5;
        check();  // Changed runtime coefficients, same compiled specialization.
        item.reference.matrix *= 16;
        check();  // Same mapping, divisor outside reciprocal-refinement bounds.
        item.reference.matrix = original;
        check();  // Reuse the original specialization with original arguments.
      });
}

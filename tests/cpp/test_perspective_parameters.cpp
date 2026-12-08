// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"

int main() {
  const int status = flagcv_test::for_each_image(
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
        item.reference.matrix = cv::Mat::eye(3, 3, CV_64F);
        check();  // Includes zero numerators in the shared-division path.
        item.reference.matrix.at<double>(0, 2) = 0x1p-40;
        check();  // Tiny coefficients require generic division despite normal
                  // w.
        item.reference.matrix = original;
        check();  // Reuse the original specialization with original arguments.
      });
  if (status) return status;
  try {
    flagcv::Handle handle;
    const std::array<double, 9> matrix = {1, 0, 0, 0, 1, 0, 0, 0.125, 1};
    for (const std::string dtype : {"uint8", "uint16", "float32"}) {
      const std::string text =
          "{\"op\":\"warp_perspective\",\"case_id\":\"partial/" + dtype +
          "\",\"shape\":[4,3],\"channels\":3,\"dtype\":\"" + dtype +
          R"(","params":{"matrix":[1,0,0,0,1,0,0,0.125,1],
             "border":"reflect101","interpolation":"linear","value":[0,0,0,0]}})";
      flagcv_test::ImageCase item(text, handle);
      // The denominator vanishes only outside the valid output, at y=8.
      flagcv::warpPerspective(handle, flagcv_test::view(item.source),
                              flagcv_test::view(item.output), matrix,
                              flagcv::Border::kReflect101,
                              item.native_stream());
      item.check();
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

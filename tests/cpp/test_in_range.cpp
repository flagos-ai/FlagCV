// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_test.hpp"

int main() {
  const int status = flagcv_test::test_images("in_range");
  if (status) return status;
  try {
    flagcv::Handle handle;
    for (const std::string dtype :
         {"uint8", "int8", "uint16", "int16", "int32", "float32", "float64"}) {
      const std::string text =
          "{\"op\":\"in_range\",\"case_id\":\"bounds/" + dtype +
          "\",\"shape\":[4,8],\"channels\":3,\"dtype\":\"" + dtype +
          "\",\"params\":{\"lower\":[0,0,0,0],\"upper\":[255,255,255,255]}}";
      flagcv_test::ImageCase item(text, handle);
      // Input, lower bound, upper bound: fractional integer rounding,
      // bounds outside 16-bit ranges, and values requiring more than FP32.
      const double cases[][3] = {
          {127, 126.5, 127.5},
          {65535, 65534.5, 65535.5},
          {16777217, 16777216, 16777216},
          {32767, -70000.5, 70000.5},
          {1, 1.0000000009313226, 2},
      };
      for (const auto& values : cases) {
        item.reference.src.setTo(cv::Scalar::all(values[0]));
        item.source.upload(item.input, item.stream);
        item.reference.lower = cv::Scalar::all(values[1]);
        item.reference.upper = cv::Scalar::all(values[2]);
        item.reference.run_cpu();
        item.run();
        item.check();
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

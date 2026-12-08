// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Metadata-only checks: no device allocations are needed to reject unsafe
// sizes.
#include <flagcv/imgproc.hpp>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/lowering/lowering.hpp"

int main() {
  const auto input = flagcv::GpuMat(reinterpret_cast<void*>(0x1000), 49152,
                                    16384, flagcv::Depth::k8U, 3);
  const auto gray = flagcv::GpuMat(reinterpret_cast<void*>(1ULL << 40), 49152,
                                   16384, flagcv::Depth::k8U, 1);
  const auto color =
      flagcv::GpuMat(gray.data(), 49152, 16384, flagcv::Depth::k8U, 3);
  auto rejected = [](auto call) {
    try {
      call();
      return false;
    } catch (const std::invalid_argument& error) {
      return std::string(error.what()).find("32-bit image offsets") !=
             std::string::npos;
    }
  };
  if (!rejected([&] {
        flagcv::lower_cvt_color(input, gray,
                                flagcv::ColorConversion::kBGR2Gray);
      }) ||
      !rejected([&] {
        flagcv::lower_threshold(input, color, 42, 255,
                                flagcv::ThresholdMode::kBinary);
      }) ||
      !rejected([&] { flagcv::lower_in_range(input, gray, {}, {}); })) {
    std::cerr << "unsafe image size was not rejected\n";
    return 1;
  }
  return 0;
}

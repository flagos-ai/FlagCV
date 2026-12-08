// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Shared benchmark settings for the native timing runner.

#pragma once
#include <cstdlib>
#include <opencv2/core.hpp>
#include <stdexcept>

namespace flagcv_benchmark {
inline int setting(const char* name) {
  static const cv::FileStorage protocol(
      std::getenv("FLAGCV_BENCHMARK_PROTOCOL_PATH")
          ? std::getenv("FLAGCV_BENCHMARK_PROTOCOL_PATH")
          : FLAGCV_BENCHMARK_PROTOCOL,
      cv::FileStorage::READ);
  if (!protocol.isOpened())
    throw std::runtime_error("Cannot read benchmark protocol");
  if (protocol[name].empty())
    throw std::runtime_error("Missing benchmark setting");
  return static_cast<int>(protocol[name]);
}
}  // namespace flagcv_benchmark

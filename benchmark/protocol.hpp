// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Shared benchmark settings and CPU sampling for native OpenCV baselines.

#pragma once
#include <chrono>
#include <opencv2/core.hpp>
#include <stdexcept>

namespace flagcv_benchmark {
inline int setting(const char* name) {
  static const cv::FileStorage protocol(FLAGCV_BENCHMARK_PROTOCOL,
                                        cv::FileStorage::READ);
  if (!protocol.isOpened())
    throw std::runtime_error("Cannot read benchmark protocol");
  if (protocol[name].empty())
    throw std::runtime_error("Missing benchmark setting");
  return static_cast<int>(protocol[name]);
}
template <class Call>
double cpu_sample_us(Call call) {
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  do {
    call();
  } while (
      std::chrono::duration<double, std::milli>(Clock::now() - start).count() <
      setting("cpu_warmup_ms"));
  const int duration = setting("cpu_sample_ms");
  start = Clock::now();
  int count = 0;
  double elapsed;
  do {
    call();
    ++count;
    elapsed =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  } while (elapsed < duration * 1000);
  return elapsed / count;
}
}  // namespace flagcv_benchmark

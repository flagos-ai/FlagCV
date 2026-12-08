// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// CPU timing and paired GPU invocations marked for CUPTI collection.

#pragma once
#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <string>
#include <vector>

#include "benchmark/protocol.hpp"

namespace flagcv_test {
template <class Candidate, class CPU, class GPU>
void time_image(const std::string& id, Candidate candidate, CPU cpu, GPU gpu,
                bool cuda_baseline, cv::cuda::Stream& stream,
                bool api_latency) {
  const int samples = flagcv_benchmark::setting("samples");
  const int iterations = flagcv_benchmark::setting("iterations");
  cv::cuda::GpuMat cache(1, flagcv_benchmark::setting("cache_bytes"), CV_8U);
  auto native = cv::cuda::StreamAccessor::getStream(stream);
  const auto warmup_start = std::chrono::steady_clock::now();
  int warmup_count = 0;
  while (warmup_count < flagcv_benchmark::setting("warmup") ||
         std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - warmup_start)
                 .count() < flagcv_benchmark::setting("warmup_ms")) {
    ++warmup_count;
    candidate();
    if (cuda_baseline)
      gpu();
    else if (api_latency)
      cpu();
    stream.waitForCompletion();
  }
  stream.waitForCompletion();
  if (api_latency) {
    using Clock = std::chrono::steady_clock;
    for (int group = 0; group < samples; ++group) {
      double candidate_sum = 0, baseline_sum = 0;
      for (int i = 0; i < iterations; ++i) {
        for (int j = 0; j < 2; ++j) {
          const bool baseline = (j + i + group) % 2;
          const bool device = !baseline || cuda_baseline;
          if (device) {
            auto status =
                cudaMemsetAsync(cache.data, 0, cache.step * cache.rows, native);
            if (status != cudaSuccess)
              throw std::runtime_error(cudaGetErrorString(status));
            stream.waitForCompletion();
          }
          const auto start = Clock::now();
          if (!baseline)
            candidate();
          else if (cuda_baseline)
            gpu();
          else
            cpu();
          if (device) stream.waitForCompletion();
          const double elapsed =
              std::chrono::duration<double, std::micro>(Clock::now() - start)
                  .count();
          (baseline ? baseline_sum : candidate_sum) += elapsed;
        }
      }
      std::cout << "API " << id << ' ' << group << ' '
                << candidate_sum / iterations << ' '
                << baseline_sum / iterations << '\n';
    }
    return;
  }
  for (int group = 0; group < samples; ++group)
    for (int i = 0; i < iterations; ++i) {
      for (int j = 0; j < (cuda_baseline ? 2 : 1); ++j) {
        const bool baseline = cuda_baseline && ((j + i + group) % 2);
        auto status =
            cudaMemsetAsync(cache.data, 0, cache.step * cache.rows, native);
        if (status != cudaSuccess)
          throw std::runtime_error(cudaGetErrorString(status));
        stream.waitForCompletion();
        auto label = id + (baseline ? "::opencv::" : "::flagcv::") +
                     std::to_string(group);
        nvtxRangePushA(label.c_str());
        if (baseline)
          gpu();
        else
          candidate();
        stream.waitForCompletion();
        nvtxRangePop();
      }
    }
}
}  // namespace flagcv_test

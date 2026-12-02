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
                bool cuda_baseline, cv::cuda::Stream& stream) {
  const int samples = flagcv_benchmark::setting("samples");
  const int iterations = flagcv_benchmark::setting("iterations");
  cv::cuda::GpuMat cache(1, flagcv_benchmark::setting("cache_bytes"), CV_8U);
  auto native = cv::cuda::StreamAccessor::getStream(stream);
  for (int i = 0; i < flagcv_benchmark::setting("warmup"); ++i) {
    candidate();
    if (cuda_baseline) gpu();
  }
  stream.waitForCompletion();
  if (!cuda_baseline) {
    std::vector<double> values(samples);
    for (auto& value : values) value = flagcv_benchmark::cpu_sample_us(cpu);
    std::sort(values.begin(), values.end());
    std::cout << "CPU " << id << ' ' << values[samples / 2] << '\n';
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

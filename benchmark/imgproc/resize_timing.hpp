// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <flagcv/flagcv.hpp>
#ifndef FLAGCV_TEST_HIP
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#endif
#include <opencv2/imgproc.hpp>
#include "live_device.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace live {
using namespace flagcv;

using Clock = std::chrono::steady_clock;
inline double since_us(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}
using Call = std::function<void()>;
constexpr int kSamples = 11;
constexpr int kBatch = 12;
#ifndef FLAGCV_TEST_HIP
inline void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

struct Events {
  cudaEvent_t start, finish;
  Events() {
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
  }
  ~Events() {
    cudaEventDestroy(start);
    cudaEventDestroy(finish);
  }
};

struct Sample {
  double wall, batch, event;
};

inline Sample measure(const Call& call, cudaStream_t stream,
                      const Events& events) {
  auto start = Clock::now();
  call();
  check(cudaStreamSynchronize(stream));
  double wall = since_us(start);
  start = Clock::now();
  for (int i = 0; i < kBatch; ++i) call();
  check(cudaStreamSynchronize(stream));
  double batch = since_us(start) / kBatch;
  check(cudaEventRecord(events.start, stream));
  for (int i = 0; i < kBatch; ++i) call();
  check(cudaEventRecord(events.finish, stream));
  check(cudaEventSynchronize(events.finish));
  float ms = 0;
  check(cudaEventElapsedTime(&ms, events.start, events.finish));
  return {wall, batch, 1000 * ms / kBatch};
}

#else
struct Events {};
#endif

#ifndef FLAGCV_TEST_HIP
inline cv::cuda::GpuMat comparator_view(const GpuMat& image, int type) {
  return {image.height(), image.width(), type, image.data(),
          static_cast<std::size_t>(image.row_pitch())};
}

inline void require_matched_output_layout(std::string_view id,
                                          const GpuMat& candidate,
                                          std::size_t offset,
                                          const GpuMat& native,
                                          std::size_t native_offset) {
  if (candidate.row_pitch() != native.row_pitch() || offset != native_offset)
    throw std::runtime_error("candidate and CUDA output layouts differ");
  std::cerr << "LIVE_LAYOUT," << id << ',' << candidate.row_pitch() << ','
            << offset << ',' << native.row_pitch() << ',' << native_offset
            << '\n';
}
#endif

struct Table {
  std::unique_ptr<flagcv_test::DeviceMemory> buffer;
  std::size_t bytes = 0;
  DeviceWorkspace view() const {
    return {buffer ? buffer->ptr : nullptr, bytes};
  }
};

inline Table upload(const void* data, std::size_t bytes,
                    const flagcv_test::Stream& stream) {
  Table table;
  if (bytes) {
    table.bytes = bytes;
    table.buffer = std::make_unique<flagcv_test::DeviceMemory>(bytes);
    flagcv_test::cuda_check(cudaMemcpyAsync(
        table.buffer->ptr, data, bytes, cudaMemcpyHostToDevice, stream.value));
    stream.wait();
  }
  return table;
}

}  // namespace live

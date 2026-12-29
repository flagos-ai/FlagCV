// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef FLAGCV_TEST_HIP
#include "hip_test_api.hpp"
#else
#include <cuda_runtime_api.h>
#endif

#include <cmath>
#include <cstring>
#include <string>

#include "numerical_policy.hpp"
#include "operators.hpp"

namespace flagcv_test {

inline void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

inline void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class DeviceMemory {
 public:
  explicit DeviceMemory(std::size_t bytes) { cuda_check(cudaMalloc(&ptr, bytes)); }
  ~DeviceMemory() { (void)cudaFree(ptr); }
  DeviceMemory(const DeviceMemory&) = delete;
  DeviceMemory& operator=(const DeviceMemory&) = delete;
  void* ptr = nullptr;
};

class Stream {
 public:
  explicit Stream(bool custom = true) {
    if (custom) cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking));
  }
  ~Stream() { if (value) (void)cudaStreamDestroy(value); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  void wait() const { cuda_check(cudaStreamSynchronize(value)); }
  cudaStream_t value = nullptr;
};

/* The storage includes guard rows and the column padding outside its ROI. */
class Image {
 public:
  Image(int rows, int cols, int type, int x = 0, int y = 0, int extra = 0)
      : host(rows + y + (y != 0), cols + x + extra, type),
        roi(x, y, cols, rows), device(host.total() * host.elemSize()) {}

  cv::Mat pixels() const { return host(roi); }

  flagcv::GpuMat view() const {
    auto* start = static_cast<unsigned char*>(device.ptr) +
                  roi.y * host.step + roi.x * host.elemSize();
    return {start, roi.width, roi.height, depth_for(host.depth()), host.channels(),
            static_cast<std::int64_t>(host.step)};
  }

  void upload(cudaStream_t stream) const {
    cuda_check(cudaMemcpyAsync(device.ptr, host.data, host.total() * host.elemSize(),
                               cudaMemcpyHostToDevice, stream));
  }

  cv::Mat download(const Stream& stream) const {
    cv::Mat received(host.size(), host.type());
    cuda_check(cudaMemcpyAsync(received.data, device.ptr,
                               received.total() * received.elemSize(),
                               cudaMemcpyDeviceToHost, stream.value));
    stream.wait();
    return received;
  }

  cv::Mat host;
  const cv::Rect roi;
  DeviceMemory device;
};

inline bool bytes_equal(const cv::Mat& a, const cv::Mat& b) {
  require(a.size() == b.size() && a.type() == b.type(), "matrix layout changed");
  for (int y = 0; y < a.rows; ++y)
    if (std::memcmp(a.ptr(y), b.ptr(y), a.cols * a.elemSize())) return false;
  return true;
}

template <typename Call>
void check_convenience(const Image& destination, const Stream& stream,
                       const cv::Mat& explicit_output, Call call) {
  destination.upload(stream.value);
  call();
  require(bytes_equal(destination.download(stream), explicit_output),
          "convenience overload output differs from explicit Handle");
}

inline bool pixels_match(const cv::Mat& actual, const cv::Mat& expected, bool bitwise = false) {
  if (actual.size() != expected.size() || actual.type() != expected.type()) return false;
  const int depth = expected.depth();
  if (bitwise || (depth != CV_16F && depth != CV_32F && depth != CV_64F))
    return bytes_equal(actual, expected);

  const double epsilon = depth == CV_16F ? float16_epsilon :
                         depth == CV_32F ? float32_epsilon : float64_epsilon;
  cv::Mat lhs, rhs;
  actual.convertTo(lhs, CV_64F);
  expected.convertTo(rhs, CV_64F);
  for (int y = 0; y < lhs.rows; ++y) {
    for (int x = 0; x < lhs.cols * lhs.channels(); ++x) {
      if (!floating_matches(lhs.ptr<double>(y)[x], rhs.ptr<double>(y)[x], epsilon))
        return false;
    }
  }
  return true;
}

inline void compare(Op op, const cv::Mat& actual, const cv::Mat& expected) {
  if (op == Op::max && (expected.depth() == CV_32F || expected.depth() == CV_64F)) {
    require(actual.size() == expected.size() && actual.type() == expected.type(),
            "matrix layout changed");
    require(expected.depth() == CV_32F ? extrema_equal<float>(actual, expected)
                                       : extrema_equal<double>(actual, expected),
            "extrema output differs");
    return;
  }
  require(pixels_match(actual, expected, !arithmetic(op)), "result differs from the CPU reference");
}

}  // namespace flagcv_test

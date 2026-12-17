/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#include <flagcv/core.hpp>

#include <stdexcept>

#include "src/runtime/runtime.hpp"

namespace flagcv {
namespace {

bool matches_opencv_depth(Depth depth, int dtype) {
  switch (depth) {
    case Depth::k8U:
      return dtype == 0;  // CV_8U
    case Depth::k16U:
      return dtype == 2;  // CV_16U
    case Depth::k32F:
      return dtype == 5;  // CV_32F
    case Depth::k16F:
      return dtype == 7;  // CV_16F
    default:
      return false;
  }
}

}  // namespace

void add(Handle& handle, const GpuMat& src1, const GpuMat& src2,
         const GpuMat& dst, Stream stream) {
  launch_pointwise(handle, src1, src2, dst, nullptr, PointwiseMode::kAdd,
                   stream);
}

void add(Handle& handle, const GpuMat& src1, const GpuMat& src2,
         const GpuMat& dst, const GpuMat& mask, Stream stream) {
  launch_pointwise(handle, src1, src2, dst, &mask, PointwiseMode::kAdd,
                   stream);
}

void subtract(Handle& handle, const GpuMat& src1, const GpuMat& src2,
              const GpuMat& dst, Stream stream) {
  launch_pointwise(handle, src1, src2, dst, nullptr, PointwiseMode::kSubtract,
                   stream);
}

void subtract(Handle& handle, const GpuMat& src1, const GpuMat& src2,
              const GpuMat& dst, const GpuMat& mask, Stream stream) {
  launch_pointwise(handle, src1, src2, dst, &mask, PointwiseMode::kSubtract,
                   stream);
}

void multiply(Handle& handle, const GpuMat& src1, const GpuMat& src2,
              const GpuMat& dst, double scale, int dtype, Stream stream) {
  if (dtype != -1 && !matches_opencv_depth(dst.depth(), dtype)) {
    throw std::invalid_argument(
        "multiply dtype must be -1 or match the destination OpenCV depth");
  }
  launch_pointwise(handle, src1, src2, dst, nullptr, PointwiseMode::kMultiply,
                   stream, scale);
}

void add(const GpuMat& src1, const GpuMat& src2, const GpuMat& dst,
         Stream stream) {
  add(detail::currentHandle(), src1, src2, dst, stream);
}

void add(const GpuMat& src1, const GpuMat& src2, const GpuMat& dst,
         const GpuMat& mask, Stream stream) {
  add(detail::currentHandle(), src1, src2, dst, mask, stream);
}

void subtract(const GpuMat& src1, const GpuMat& src2, const GpuMat& dst,
              Stream stream) {
  subtract(detail::currentHandle(), src1, src2, dst, stream);
}

void subtract(const GpuMat& src1, const GpuMat& src2, const GpuMat& dst,
              const GpuMat& mask, Stream stream) {
  subtract(detail::currentHandle(), src1, src2, dst, mask, stream);
}

void multiply(const GpuMat& src1, const GpuMat& src2, const GpuMat& dst,
              double scale, int dtype, Stream stream) {
  multiply(detail::currentHandle(), src1, src2, dst, scale, dtype, stream);
}

void max(Handle& handle, const GpuMat& src1, const GpuMat& src2,
         const GpuMat& dst, Stream stream) {
  launch_pointwise(handle, src1, src2, dst, nullptr,
                   PointwiseMode::kMax, stream);
}

void max(const GpuMat& src1, const GpuMat& src2,
         const GpuMat& dst, Stream stream) {
  max(detail::currentHandle(), src1, src2, dst, stream);
}

}  // namespace flagcv

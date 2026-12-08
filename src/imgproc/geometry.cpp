// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"
namespace flagcv {
void warpAffine(Handle& handle, const GpuMat& src, const GpuMat& dst,
                const std::array<double, 6>& m, Border border, Stream stream) {
  std::array<double, 9> matrix = {m[0], m[1], m[2], m[3], m[4], m[5], 0, 0, 1};
  execute(handle, stream, "warp_affine", [&] { return lower_warp(src, dst, matrix, border, false); },
          src, dst, matrix, border);
}
void warpPerspective(Handle& handle, const GpuMat& src, const GpuMat& dst,
                     const std::array<double, 9>& matrix, Border border,
                     Stream stream) {
  execute(handle, stream, "warp_perspective", [&] { return lower_warp(src, dst, matrix, border, true); },
          src, dst, matrix, border);
}
void remap(Handle& handle, const GpuMat& src, const GpuMat& dst,
           const GpuMat& x, const GpuMat& y, Border border, Stream stream) {
  execute(handle, stream, "remap", [&] { return lower_remap(src, dst, x, y, border); },
          src, dst, x, y, border);
}
}  // namespace flagcv

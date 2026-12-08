// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"
namespace flagcv {
void GaussianBlur(Handle& handle, const GpuMat& src, const GpuMat& dst,
                  int ksize, double sigma, Border border, Stream stream) {
  execute(handle, stream, "gaussian_blur", [&] { return lower_gaussian_blur(src, dst, ksize, sigma, border); },
          src, dst, ksize, sigma, border);
}
}  // namespace flagcv

/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */
#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"

namespace flagcv {
void threshold(Handle& handle, const GpuMat& src, const GpuMat& dst,
               double thresh, double maxval, ThresholdMode mode,
               Stream stream) {
  launch(handle, lower_threshold(src, dst, thresh, maxval, mode),
         {src.data(), dst.data()}, stream);
}
}  // namespace flagcv

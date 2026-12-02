/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */
#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"

namespace flagcv {
void cvtColor(Handle& handle, const GpuMat& src, const GpuMat& dst,
              ColorConversion code, Stream stream) {
  launch(handle, lower_cvt_color(src, dst, code), {src.data(), dst.data()},
         stream);
}
}  // namespace flagcv

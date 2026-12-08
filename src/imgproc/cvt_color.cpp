/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */
#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"

namespace flagcv {
void cvtColor(Handle& handle, const GpuMat& src, const GpuMat& dst,
              ColorConversion code, Stream stream) {
  execute(handle, stream, "cvt_color", [&] { return lower_cvt_color(src, dst, code); },
          src, dst, code);
}
}  // namespace flagcv

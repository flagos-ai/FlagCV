/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"

namespace flagcv {

void resize(Handle& handle, const GpuMat& src, const GpuMat& dst,
            Interpolation interpolation, Stream stream) {
  execute(handle, stream, "resize", [&] { return lower_resize(src, dst, interpolation); },
          src, dst, interpolation);
}

}  // namespace flagcv

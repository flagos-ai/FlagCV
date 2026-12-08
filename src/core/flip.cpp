/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#include <flagcv/core.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"

namespace flagcv {

void flip(Handle& handle, const GpuMat& src, const GpuMat& dst, int flip_code,
          Stream stream) {
  execute(handle, stream, "flip", [&] { return lower_flip(src, dst, flip_code); },
          src, dst, flip_code);
}

void flip(const GpuMat& src, const GpuMat& dst, int flip_code,
          Stream stream) {
  flip(detail::currentHandle(), src, dst, flip_code, stream);
}

}  // namespace flagcv

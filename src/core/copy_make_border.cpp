// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/core.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"
namespace flagcv {
void copyMakeBorder(Handle& handle, const GpuMat& src, const GpuMat& dst,
                    int top, int bottom, int left, int right, Border border,
                    Scalar value, Stream stream) {
  execute(handle, stream, "copy_make_border", [&] {
    return lower_copy_make_border(src, dst, top, bottom, left, right, border, value);
  }, src, dst, top, bottom, left, right, border, value);
}
}  // namespace flagcv

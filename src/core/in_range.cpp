// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/core.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"
namespace flagcv {
void inRange(Handle& handle, const GpuMat& src, Scalar lower, Scalar upper,
             const GpuMat& dst, Stream stream) {
  execute(handle, stream, "in_range", [&] { return lower_in_range(src, dst, lower, upper); },
          src, dst, lower, upper);
}
}  // namespace flagcv

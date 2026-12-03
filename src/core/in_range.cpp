// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/core.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"
namespace flagcv {
void inRange(Handle& handle, const GpuMat& src, BorderValue lower, BorderValue upper,
             const GpuMat& dst, Stream stream) {
  launch(handle, lower_in_range(src, dst, lower, upper), stream);
}
}  // namespace flagcv

// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"

namespace flagcv {
void findContours(Handle& handle, const GpuMat& src, const Contours& dst,
                  ContourWorkspace workspace, ContourMode mode, Stream stream) {
  for (auto& stage : lower_contours(src, dst, workspace, mode))
    launch(handle, std::move(stage), stream);
}
}  // namespace flagcv

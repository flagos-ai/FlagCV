// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"

namespace flagcv {
void findContours(Handle& handle, const GpuMat& src, const Contours& dst,
                  Workspace workspace, ContourMode mode, Stream stream) {
  execute(handle, stream, "find_contours", [&] { return lower_contours(src, dst, workspace, mode); },
          src, dst.points, dst.offsets, dst.hierarchy, dst.counts, workspace.data, workspace.bytes, mode);
}
}  // namespace flagcv

// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/execution.hpp"
namespace flagcv {
void blobFromImagesWithParams(Handle& handle, const GpuMat& images,
                              const GpuMat& dst, const Image2BlobParams& params,
                              Stream stream) {
  execute(handle, stream, "blob", [&] { return lower_blob(images, dst, params); },
          images, dst, params.batch, params.width, params.height, params.swap_rb,
          params.letterbox, params.scale, params.mean, params.value);
}
}  // namespace flagcv

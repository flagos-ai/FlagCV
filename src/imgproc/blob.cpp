// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/imgproc.hpp>

#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"
namespace flagcv {
void blobFromImagesWithParams(Handle& handle, const GpuMat& images,
                              const GpuMat& dst, const Image2BlobParams& params,
                              Stream stream) {
  launch(handle, lower_blob(images, dst, params), {images.data(), dst.data()},
         stream);
}
}  // namespace flagcv

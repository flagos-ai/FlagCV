// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"

int main() {
  return flagcv_test::for_each_image(
      "warp_affine", [](flagcv_test::ImageCase& item) {
        // Dense rows do not imply an aligned base pointer. Shift the image by
        // one scalar element, exercising the packed-load fallback.
        cv::cuda::GpuMat storage(
            1, item.input.rows * item.input.cols * item.input.channels() + 1,
            item.input.depth());
        item.source = cv::cuda::GpuMat(item.input.rows, item.input.cols,
                                       item.input.type(),
                                       storage.data + item.input.elemSize1(),
                                       item.input.cols * item.input.elemSize());
        item.source.upload(item.input, item.stream);
        item.run();
        item.check();
      });
}

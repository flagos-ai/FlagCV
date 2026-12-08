// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"

int main() {
  return flagcv_test::for_each_image(
      "find_contours", [](flagcv_test::ImageCase& item) {
        item.run();
        item.check();
        item.reference.src.setTo(0);
        item.reference.run_cpu();
        item.source.upload(item.input, item.stream);
        item.run();
        item.check();
        item.reference.generate();
        item.reference.run_cpu();
        item.source.upload(item.input, item.stream);
        item.run();
        item.check();
      });
}

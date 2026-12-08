// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Run every acceptance case for one C++ image operator and check its output.

#pragma once
#include "image_case.hpp"
namespace flagcv_test {
inline int test_images(const std::string& op) {
  return for_each_image(op, [](ImageCase& item) {
    item.run();
    item.check();
  });
}
}  // namespace flagcv_test

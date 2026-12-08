// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_benchmark.hpp"

int main(int argc, char** argv) {
  return flagcv_test::benchmark_images("blob_from_images_with_params", argc,
                                       argv);
}

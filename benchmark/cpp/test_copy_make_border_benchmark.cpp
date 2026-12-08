// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_benchmark.hpp"

int main(int argc, char** argv) {
  return flagcv_test::benchmark_images("copy_make_border", argc, argv);
}

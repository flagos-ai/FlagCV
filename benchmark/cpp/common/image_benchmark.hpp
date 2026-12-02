// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// C++ correctness prechecks, baseline selection and benchmark dispatch.

#pragma once
#include "baseline/opencv/operation.hpp"
#include "image_timing.hpp"
#include "tests/cpp/common/image_case.hpp"
namespace flagcv_test {
inline int benchmark_images(const std::string& op, int argc, char** argv) {
  const bool check_only = argc == 2 && std::string(argv[1]) == "--check-only";
  if (argc != 1 && !check_only) {
    std::cerr << "Usage: benchmark_" << op << " [--check-only]\n";
    return 2;
  }
  return for_each_image(op, [check_only](ImageCase& item) {
    item.run();
    item.check();
    flagcv_baseline::Context baseline(item.text.c_str());
    baseline.generate();
    const auto selection = baseline.select_backend(item.native_stream());
    std::cout << "BASELINE " << selection.json(item.id) << '\n';
    if (check_only) return;
    time_image(item.id, [&] { item.run(); }, [&] { baseline.run_cpu(); },
               [&] { baseline.run_gpu(item.native_stream()); }, selection.cuda,
               item.stream);
  });
}
}  // namespace flagcv_test

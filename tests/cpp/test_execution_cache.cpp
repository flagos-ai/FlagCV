// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Exact invocation hits reuse validation; changed values must rebuild safely.
#include "common/image_case.hpp"
#include "src/runtime/execution.hpp"

int main() {
  return flagcv_test::for_each_image("threshold", [](flagcv_test::ImageCase& item) {
    if (item.reference.height != 224 || item.reference.src.depth() != CV_8U) return;
    int builds = 0;
    auto apply = [&](double value, bool sequence) {
      auto src = flagcv_test::view(item.source);
      auto dst = flagcv_test::view(item.output);
      flagcv::execute(item.handle, item.native_stream(), "cache_test", [&] {
        ++builds;
        auto op = flagcv::lower_threshold(src, dst, value, 255,
                                         flagcv::ThresholdMode::kBinary);
        std::vector<flagcv::LoweredOp> stages{op};
        if (sequence) stages.push_back(std::move(op));
        return stages;
      }, src, dst, value, sequence);
      item.reference.threshold_value = value;
      item.reference.run_cpu();
      item.check();
    };
    apply(127, false);
    apply(127, false);
    if (builds != 1) throw std::runtime_error("unchanged invocation rebuilt");
    item.reference.src.setTo(255);
    item.source.upload(item.input, item.stream);
    apply(127, false);
    item.stream.waitForCompletion();
    item.stream = cv::cuda::Stream();
    apply(127, false);
    if (builds != 1) throw std::runtime_error("data or stream changed the plan");
    apply(12, false);
    if (builds != 2) throw std::runtime_error("scalar change missed");
    cv::cuda::GpuMat replacement;
    cv::cuda::createContinuous(item.output.rows, item.output.cols,
                              item.output.type(), replacement);
    item.output = replacement;
    apply(12, false);
    if (builds != 3) throw std::runtime_error("buffer change missed");
    apply(12, true);
    apply(12, true);
    if (builds != 4) throw std::runtime_error("sequence plan not reused");
    // A failed replacement must leave the valid cached plan usable.
    auto src = flagcv_test::view(item.source);
    auto dst = flagcv_test::view(item.output);
    bool rejected = false;
    try {
      flagcv::execute(item.handle, item.native_stream(), "cache_test", []() -> flagcv::LoweredOp {
        throw std::invalid_argument("invalid replacement");
      }, src, dst, 0.0, true);
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid replacement accepted");
    apply(12, true);
    if (builds != 4) throw std::runtime_error("valid plan lost after failure");
  });
}

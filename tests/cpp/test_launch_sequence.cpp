// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"
#include "src/lowering/lowering.hpp"
#include "src/runtime/runtime.hpp"

// A graph must observe new input contents and new argument values, buffers and
// streams. These cases also exercise the unchanged sequential fallback
// contract.
int main() {
  return flagcv_test::for_each_image(
      "threshold", [](flagcv_test::ImageCase& item) {
        cv::cuda::GpuMat scratch;
        cv::cuda::createContinuous(item.input.rows, item.input.cols,
                                   item.input.type(), scratch);
        auto apply = [&](double threshold) {
          const double maximum =
              item.reference.src.depth() == CV_32F || item.reference.src.depth() == CV_64F
                  ? 1
                  : 255;
          cv::Mat temp;
          cv::threshold(item.reference.src, temp, threshold, maximum,
                        cv::THRESH_BINARY);
          cv::threshold(temp, item.reference.dst, maximum / 2, maximum,
                        cv::THRESH_TRUNC);
          auto src = flagcv_test::view(item.source),
               middle = flagcv_test::view(scratch);
          auto dst = flagcv_test::view(item.output);
          std::vector<flagcv::LoweredLaunch> stages = {
              {flagcv::lower_threshold(src, middle, threshold, maximum,
                                       flagcv::ThresholdMode::kBinary),
               {src.data(), middle.data()}},
              {flagcv::lower_threshold(middle, dst, maximum / 2, maximum,
                                       flagcv::ThresholdMode::kTrunc),
               {middle.data(), dst.data()}}};
          flagcv::launch_sequence(item.handle, stages, item.native_stream());
          item.check();
        };
        apply(127);  // Includes the packed uint8 route.
        apply(127);  // Replay the exact same sequence.
        item.reference.generate(555);
        item.source.upload(item.input, item.stream);
        apply(127);  // Same addresses, changed input contents.
        apply(0.5);  // Same compiled kernels, changed scalar values.
        cv::cuda::GpuMat replacement;
        cv::cuda::createContinuous(item.output.rows, item.output.cols,
                                   item.output.type(), replacement);
        item.output = replacement;
        apply(0.5);  // Changed destination address.
        item.stream.waitForCompletion();
        item.stream = cv::cuda::Stream();
        apply(0.5);  // Replay on another caller-owned stream.
      });
}

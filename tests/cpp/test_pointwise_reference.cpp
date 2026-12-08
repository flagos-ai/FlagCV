// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Verify the original six C++ operators and unified baseline against OpenCV
// CPU.

#include "baseline/opencv/operation.hpp"
#include "common/image_case.hpp"

int main() {
  try {
    flagcv::Handle handle;
    for (const std::string op : {"add", "subtract", "multiply", "bitwise_and",
                                 "bitwise_not", "flip"}) {
      for (const std::string dtype : {"uint8", "float32"}) {
        if (dtype == "float32" && op.find("bitwise") == 0) continue;
        for (int height : {1, 31}) {
          for (int flip_code : {-1, 0, 1}) {
            if (op != "flip" && flip_code != 0) continue;
            const auto text = "{\"op\":\"" + op +
                              "\",\"case_id\":\"pointwise-check\","
                              "\"dtype\":\"" +
                              dtype + "\",\"shape\":[" +
                              std::to_string(height) +
                              ",67],\"channels\":1,"
                              "\"params\":{\"flip_code\":" +
                              std::to_string(flip_code) + "}}";
            flagcv_test::ImageCase item(text, handle);
            item.run();
            item.check();

            flagcv_baseline::Context baseline(text.c_str());
            baseline.set_input(
                item.input.data, item.input.depth(), nullptr, nullptr,
                item.reference.src2.empty() ? nullptr
                                            : item.reference.src2.data);
            baseline.run_cpu();
            if (cv::norm(baseline.dst, item.reference.dst, cv::NORM_INF) != 0)
              throw std::runtime_error("CPU baseline differs from reference");
            if (!baseline.select_backend(item.native_stream()).cuda)
              throw std::runtime_error("Expected CUDA for pointwise/flip");
            baseline.run_gpu(item.native_stream());
            cv::Mat result;
            baseline.gdst.download(result, item.stream);
            item.stream.waitForCompletion();
            if (!(cv::norm(result, item.reference.dst, cv::NORM_INF) < 1e-4))
              throw std::runtime_error(
                  "CUDA baseline differs from CPU reference");
          }
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

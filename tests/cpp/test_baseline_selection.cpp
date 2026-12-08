// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Validate CPU/CUDA baseline selection and error propagation without timing.

#include <fstream>
#include <iostream>
#include <stdexcept>

#include "baseline/opencv/operation.hpp"

namespace {
using flagcv_baseline::Context;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check_error_classification() {
  using flagcv_baseline::unsupported_cuda;
  const auto error = [](int code, const char* message, const char* file) {
    return cv::Exception(static_cast<cv::Error::Code>(code), message, "resize",
                         file, 1);
  };
  const char* resize_file = "/build/modules/cudawarping/src/resize.cpp";
  require(unsupported_cuda("resize",
                           error(cv::Error::StsAssert,
                                 "src.depth() <= CV_32F && src.channels() <= 4",
                                 resize_file)),
          "Known format assertion was not recognized");
  for (int code :
       {cv::Error::StsNoMem, cv::Error::GpuApiCallError, cv::Error::StsBadArg})
    require(!unsupported_cuda(
                "resize",
                error(code, "src.depth() <= CV_32F && src.channels() <= 4",
                      resize_file)),
            "An execution error was misclassified as unsupported");
  require(!unsupported_cuda("resize", error(cv::Error::StsAssert,
                                            "dsize.width > 0", resize_file)),
          "Invalid arguments must not fall back");
  require(!unsupported_cuda(
              "resize", error(cv::Error::StsAssert,
                              "src.depth() <= CV_32F && src.channels() <= 4",
                              "/unexpected/source.cpp")),
          "Unrelated assertions must not fall back");
  require(!unsupported_cuda(
              "resize",
              error(cv::Error::StsUnsupportedFormat,
                    "Unexpected source/destination mismatch", resize_file)),
          "Unknown format errors must not fall back");
}

void check_exact_workload(void* stream) {
  const char* text = R"({"op":"resize","case_id":"resize-int32",
    "dtype":"int32","shape":[16,16],"channels":1,
    "params":{"dsize":[16,16],"interpolation":"nearest"}})";
  Context item(text);
  item.generate();
  // OpenCV's same-size path can copy int32, while its resizing dispatch cannot.
  // Both probes use the same operator and dtype, deliberately defeating a
  // table.
  require(item.select_backend(stream).cuda,
          "Same-size int32 copy should use CUDA");
  item.dsize = cv::Size(8, 8);
  auto reduced = item.select_backend(stream);
  require(!reduced.cuda && !item.gpu, "Unsupported resizing must select CPU");
  require(reduced.reason == "unsupported_cuda_workload",
          "Missing fallback reason");
  require(item.gsrc.empty(), "Partial CUDA state was not released");
  item.dsize = cv::Size(16, 16);
  require(item.select_backend(stream).cuda, "Selection was incorrectly cached");

  Context exact(R"({"op":"resize","case_id":"exact-nearest",
    "dtype":"uint8","shape":[16,16],"channels":1,
    "params":{"dsize":[8,8],"interpolation":"nearest_exact"}})");
  require(!exact.select_backend(stream).cuda,
          "CPU-only interpolation must select CPU");
  Context gaussian(R"({"op":"gaussian_blur","case_id":"large-filter",
    "dtype":"float32","shape":[16,16],"channels":1,
    "params":{"ksize":33,"sigma":0,"border":"reflect101"}})");
  require(!gaussian.select_backend(stream).cuda,
          "CPU-supported filters beyond CUDA's size limit must select CPU");

  Context invalid(text);
  invalid.dsize = cv::Size(-1, -1);
  bool rejected = false;
  try {
    invalid.select_backend(stream);
  } catch (const cv::Exception&) {
    rejected = true;
  }
  require(rejected, "Malformed dimensions were silently downgraded to CPU");
}
}  // namespace

int main() {
  try {
    check_error_classification();
    cv::cuda::Stream stream;
    auto native = cv::cuda::StreamAccessor::getStream(stream);
    check_exact_workload(native);
    std::ifstream input(FLAGCV_IMAGE_CASES);
    if (!input) throw std::runtime_error("Cannot read workload manifest");
    int count = 0;
    std::string text;
    while (std::getline(input, text)) {
      Context item(text.c_str());
      item.generate();
      const auto selection = item.select_backend(native);
      require(selection.cuda == item.gpu, "Inconsistent selected backend");
      if (selection.cuda) {
        item.run_gpu(native);
        stream.waitForCompletion();
      } else {
        item.run_cpu();
        require(!selection.detail.empty(), "CPU selection needs a reason");
      }
      std::cout << "BASELINE "
                << selection.json(
                       static_cast<std::string>(item.spec["case_id"]))
                << '\n';
      ++count;
    }
    require(count > 0, "No workloads were checked");
    std::cout << "All baseline selections passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

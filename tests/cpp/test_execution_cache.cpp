// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Repeated public calls must validate current bindings and read current pixels.
#include <flagcv/flagcv.hpp>
#include <opencv2/imgproc.hpp>

#include "common/cuda_image.hpp"

int main() {
  using namespace flagcv_test;
  using flagcv::ThresholdMode;
  flagcv::Handle handle(FLAGCV_TEST_VENDOR, 0);
  Stream first, second;
  Image src(7, 9, CV_8U), dst(7, 9, CV_8U), other(7, 9, CV_8U, 2, 1, 5);
  cv::RNG rng(421);
  const auto check = [&](Image& output, int cutoff, const Stream& stream) {
    rng.fill(src.host, cv::RNG::UNIFORM, 0, 256);
    output.host.setTo(19);
    auto expected = output.host.clone();
    cv::threshold(src.pixels(), expected(output.roi), cutoff, 255, cv::THRESH_BINARY);
    src.upload(stream.value);
    output.upload(stream.value);
    flagcv::threshold(handle, src.view(), output.view(), cutoff, 255,
                      ThresholdMode::kBinary, false, stream.value);
    require(bytes_equal(output.download(stream), expected), "stale threshold or bad ROI");
    require(bytes_equal(src.download(stream), src.host), "source changed");
  };
  check(dst, 127, first);
  check(dst, 127, first);
  check(dst, 127, second);
  check(dst, 12, second);
  auto previous = dst.download(second);
  check(other, 12, second);
  require(bytes_equal(dst.download(second), previous), "old output was overwritten");

  constexpr auto method = flagcv::AutomaticThreshold::kOtsu;
  const auto bytes = flagcv::thresholdWorkspaceBytes(src.view().depth(), method);
  DeviceMemory workspace(bytes), replacement(bytes);
  const auto automatic = [&](DeviceMemory& scratch, std::size_t size) {
    flagcv::thresholdAuto(handle, src.view(), dst.view(), 255, ThresholdMode::kBinary,
                          method, {scratch.ptr, size}, false, first.value);
  };
  for (auto* scratch : {&workspace, &replacement}) {
    rng.fill(src.host, cv::RNG::UNIFORM, 0, 256);
    cv::Mat expected;
    const auto cutoff = cv::threshold(src.host, expected, 0, 255, cv::THRESH_OTSU);
    src.upload(first.value);
    int selected = -1;
    cuda_check(cudaMemcpy(scratch->ptr, &selected, sizeof(selected), cudaMemcpyHostToDevice));
    automatic(*scratch, bytes);
    require(bytes_equal(dst.download(first), expected), "stale automatic threshold");
    cuda_check(cudaMemcpy(&selected, scratch->ptr, sizeof(selected), cudaMemcpyDeviceToHost));
    require(selected == cutoff, "wrong threshold workspace");
    try {
      automatic(*scratch, bytes - 1);
      throw std::runtime_error("undersized workspace accepted");
    } catch (const std::invalid_argument&) {
      // A rejected replacement must leave the previous invocation usable.
    }
    dst.upload(first.value);
    automatic(*scratch, bytes);
    require(bytes_equal(dst.download(first), expected), "replay after invalid workspace");
  }
}

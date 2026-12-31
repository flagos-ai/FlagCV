// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <flagcv/flagcv.hpp>
#include <opencv2/imgproc.hpp>

#include "cuda_image.hpp"

namespace flagcv_test::projective {
using flagcv::Border;
using flagcv::BorderValue;
using flagcv::Interpolation;
using flagcv::PerspectiveMatrix;
using flagcv_test::bytes_equal;
using flagcv_test::Image;
using flagcv_test::require;
using flagcv_test::Stream;

constexpr struct {
  Interpolation gpu;
  int cpu;
} modes[] = {{Interpolation::kNearest, cv::INTER_NEAREST},
             {Interpolation::kLinear, cv::INTER_LINEAR},
             {Interpolation::kCubic, cv::INTER_CUBIC},
             {Interpolation::kArea, cv::INTER_AREA}};
constexpr struct {
  Border gpu;
  int cpu;
} borders[] = {{Border::kConstant, cv::BORDER_CONSTANT},
               {Border::kReplicate, cv::BORDER_REPLICATE},
               {Border::kReflect, cv::BORDER_REFLECT},
               {Border::kWrap, cv::BORDER_WRAP},
               {Border::kReflect101, cv::BORDER_REFLECT_101},
               {Border::kTransparent, cv::BORDER_TRANSPARENT}};
constexpr BorderValue value{2.5, -1.25, 123, 9};

inline void check(const Image& src, const Image& dst, const Stream& stream,
                  const cv::Mat& ref, bool bitwise) {
  cv::Mat host = dst.download(stream);
  require(flagcv_test::pixels_match(host(dst.roi), ref, bitwise),
          "geometry output differs from the CPU reference");
  dst.pixels().copyTo(host(dst.roi));
  require(bytes_equal(host, dst.host), "geometry modified destination guards");
  require(bytes_equal(src.host, src.download(stream)),
          "geometry modified source");
}

inline void fill(Image& src, Image& dst) {
  const int depth = src.host.depth();
  const double high = depth == CV_8U ? 256 : (depth == CV_16U ? 65536 : 2);
  cv::RNG rng(18458);
  for (Image* image : {&src, &dst})
    rng.fill(image->host, cv::RNG::UNIFORM, depth == CV_32F ? -2 : 0, high);
}

}  // namespace flagcv_test::projective

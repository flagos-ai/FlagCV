// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Image setup, C++ execution and CPU reference checks shared with benchmarks.

#pragma once
#include <cuda_runtime_api.h>

#include <flagcv/flagcv.hpp>
#include <fstream>
#include <iostream>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>

#include "contour_test.hpp"
#include "numerical_policy.hpp"
#include "reference/opencv/operation.hpp"
#include "src/runtime/json.hpp"

namespace flagcv_test {
inline flagcv::Depth depth(int value) {
  static const flagcv::Depth values[] = {
      flagcv::Depth::k8U,  flagcv::Depth::k8S,  flagcv::Depth::k16U,
      flagcv::Depth::k16S, flagcv::Depth::k32S, flagcv::Depth::k32F,
      flagcv::Depth::k64F, flagcv::Depth::k16F};
  if (value < 0 || value > 7) throw std::invalid_argument("invalid depth");
  return values[value];
}
inline flagcv::GpuMat view(const cv::cuda::GpuMat& image) {
  return flagcv::GpuMat(image.data, image.cols, image.rows,
                        depth(image.depth()), image.channels(), image.step);
}

inline void candidate(flagcv_workloads::ImageData& ctx, flagcv::Handle& handle,
                      const cv::cuda::GpuMat& source,
                      const cv::cuda::GpuMat& map_x,
                      const cv::cuda::GpuMat& map_y,
                      const cv::cuda::GpuMat& output, cudaStream_t stream,
                      const cv::cuda::GpuMat& second = cv::cuda::GpuMat()) {
  const auto src = view(source), dst = view(output);
  if (ctx.op == "add") {
    flagcv::add(handle, src, view(second), dst, stream);
  } else if (ctx.op == "subtract") {
    flagcv::subtract(handle, src, view(second), dst, stream);
  } else if (ctx.op == "multiply") {
    flagcv::multiply(handle, src, view(second), dst, 1.0, -1, stream);
  } else if (ctx.op == "bitwise_and") {
    flagcv::bitwise_and(handle, src, view(second), dst, stream);
  } else if (ctx.op == "bitwise_not") {
    flagcv::bitwise_not(handle, src, dst, stream);
  } else if (ctx.op == "flip") {
    flagcv::flip(handle, src, dst, ctx.flip_code, stream);
  } else if (ctx.op == "resize") {
    flagcv::resize(handle, src, dst,
                   ctx.interpolation == cv::INTER_NEAREST
                       ? flagcv::Interpolation::kNearest
                       : flagcv::Interpolation::kLinear,
                   stream);
  } else if (ctx.op == "threshold") {
    flagcv::threshold(handle, src, dst, ctx.threshold_value, ctx.maxval,
                      ctx.threshold_mode == cv::THRESH_BINARY
                          ? flagcv::ThresholdMode::kBinary
                          : flagcv::ThresholdMode::kTrunc,
                      stream);
  } else if (ctx.op == "cvt_color") {
    const auto code = ctx.color_code == cv::COLOR_BGR2GRAY
                          ? flagcv::ColorConversion::kBGR2Gray
                      : ctx.color_code == cv::COLOR_BGR2RGB
                          ? flagcv::ColorConversion::kBGR2RGB
                          : flagcv::ColorConversion::kBGR2HSV;
    flagcv::cvtColor(handle, src, dst, code, stream);
  } else if (ctx.op == "warp_affine") {
    std::array<double, 6> m;
    std::copy_n(ctx.matrix.ptr<double>(), 6, m.begin());
    flagcv::warpAffine(handle, src, dst, m, flagcv::Border::kConstant, stream);
  } else if (ctx.op == "warp_perspective") {
    std::array<double, 9> m;
    std::copy_n(ctx.matrix.ptr<double>(), 9, m.begin());
    flagcv::warpPerspective(handle, src, dst, m, flagcv::Border::kConstant,
                            stream);
  } else if (ctx.op == "remap") {
    flagcv::remap(handle, src, dst, view(map_x), view(map_y),
                  flagcv::Border::kReflect101, stream);
  } else if (ctx.op == "blob_from_images_with_params") {
    flagcv::Image2BlobParams p;
    p.batch = static_cast<int>(ctx.images.size());
    p.width = ctx.blob.size.width;
    p.height = ctx.blob.size.height;
    p.swap_rb = ctx.blob.swapRB;
    p.letterbox = ctx.blob.paddingmode == cv::dnn::DNN_PMODE_LETTERBOX;
    for (int c = 0; c < 4; ++c) {
      p.scale[c] = ctx.blob.scalefactor[c];
      p.mean[c] = ctx.blob.mean[c];
      p.value[c] = ctx.blob.borderValue[c];
    }
    flagcv::blobFromImagesWithParams(handle, src, dst, p, stream);
  } else if (ctx.op == "gaussian_blur") {
    flagcv::GaussianBlur(handle, src, dst, ctx.ksize, ctx.sigma,
                         flagcv::Border::kReflect101, stream);
  } else if (ctx.op == "in_range") {
    flagcv::inRange(
        handle, src, {ctx.lower[0], ctx.lower[1], ctx.lower[2], ctx.lower[3]},
        {ctx.upper[0], ctx.upper[1], ctx.upper[2], ctx.upper[3]}, dst, stream);
  } else if (ctx.op == "copy_make_border") {
    flagcv::copyMakeBorder(
        handle, src, dst, ctx.top, ctx.bottom, ctx.left, ctx.right,
        ctx.border_mode == cv::BORDER_CONSTANT ? flagcv::Border::kConstant
                                               : flagcv::Border::kReflect101,
        {ctx.value[0], ctx.value[1], ctx.value[2], ctx.value[3]}, stream);
  } else {
    throw std::invalid_argument("unimplemented C++ image test dispatch: " +
                                ctx.op);
  }
}

struct ImageCase {
  flagcv_reference::Context reference;
  std::string text;
  flagcv::Handle& handle;
  cv::cuda::Stream stream;
  cv::cuda::GpuMat source, source2, output, map_x, map_y;
  cv::Mat input;
  std::unique_ptr<ContourBuffers> contours;
  std::string id;

  ImageCase(const std::string& text, flagcv::Handle& h)
      : reference(text.c_str()), text(text), handle(h) {
    auto item = flagcv::json::Value::parse(text);
    id = item.at("case_id").as_string();
    reference.generate();
    reference.run_cpu();
    input = reference.src;
    if (!reference.images.empty()) cv::vconcat(reference.images, input);
    cv::cuda::createContinuous(input.rows, input.cols, input.type(), source);
    source.upload(input, stream);
    if (!reference.src2.empty()) {
      cv::cuda::createContinuous(reference.src2.rows, reference.src2.cols,
                                 reference.src2.type(), source2);
      source2.upload(reference.src2, stream);
    }
    if (reference.op == "remap") {
      cv::cuda::createContinuous(reference.height, reference.width, CV_32F,
                                 map_x);
      cv::cuda::createContinuous(reference.height, reference.width, CV_32F,
                                 map_y);
      map_x.upload(reference.map_x, stream);
      map_y.upload(reference.map_y, stream);
    }
    if (reference.op == "find_contours") {
      contours =
          std::make_unique<ContourBuffers>(reference.width, reference.height);
    } else {
      const int rows = reference.dst.dims == 4
                           ? reference.dst.size[0] * reference.dst.size[1] *
                                 reference.dst.size[2]
                           : reference.dst.rows;
      const int cols =
          reference.dst.dims == 4 ? reference.dst.size[3] : reference.dst.cols;
      cv::cuda::createContinuous(rows, cols, reference.dst.type(), output);
      cv::Mat poison = reference.dst.reshape(1, rows).clone();
      auto bytes = poison.total() * poison.elemSize();
      for (std::size_t i = 0; i < bytes; ++i) poison.data[i] ^= 255;
      output.upload(poison.reshape(output.channels(), rows), stream);
    }
    for (const auto* buffer : {&source, &source2, &output, &map_x, &map_y})
      if (!buffer->empty() && !buffer->isContinuous())
        throw std::runtime_error("Workload requires contiguous device buffers");
  }
  cudaStream_t native_stream() {
    return cv::cuda::StreamAccessor::getStream(stream);
  }
  void run() {
    if (contours)
      flagcv::findContours(handle, view(source), contours->output,
                           contours->workspace,
                           reference.contour_mode == cv::RETR_EXTERNAL
                               ? flagcv::ContourMode::kExternal
                               : flagcv::ContourMode::kTree,
                           native_stream());
    else
      candidate(reference, handle, source, map_x, map_y, output,
                native_stream(), source2);
  }
  void check() {
    cv::Mat observed_source;
    source.download(observed_source, stream);
    stream.waitForCompletion();
    if (std::memcmp(observed_source.data, input.data,
                    input.total() * input.elemSize()))
      throw std::runtime_error(id + ": source changed");
    if (!source2.empty()) {
      cv::Mat observed_second;
      source2.download(observed_second, stream);
      stream.waitForCompletion();
      if (std::memcmp(observed_second.data, reference.src2.data,
                      reference.src2.total() * reference.src2.elemSize()))
        throw std::runtime_error(id + ": second source changed");
    }
    if (contours) {
      compare_contours(*contours, reference.contours, reference.hierarchy,
                       stream);
      return;
    }
    cv::Mat result;
    output.download(result, stream);
    stream.waitForCompletion();
    if (reference.dst.dims == 4)
      result = result.reshape(1, reference.dst.dims, reference.dst.size.p);
    const bool bitwise = reference.op == "bitwise_and" ||
                         reference.op == "bitwise_not" ||
                         reference.op == "flip";
    if (!bitwise &&
        (reference.dst.depth() == CV_32F || reference.dst.depth() == CV_64F ||
         reference.dst.depth() == CV_16F)) {
      cv::Mat a, b;
      result.convertTo(a, CV_64F);
      reference.dst.convertTo(b, CV_64F);
      const double error = cv::norm(a, b, cv::NORM_INF);
      if (!cv::checkRange(a) || !(error < max_absolute_error))
        throw std::runtime_error(
            id + ": floating point mismatch, max_abs=" + std::to_string(error));
    } else if (std::memcmp(result.data, reference.dst.data,
                           reference.dst.total() * reference.dst.elemSize())) {
      throw std::runtime_error(id + ": integer mismatch");
    }
  }
};

template <class Function>
int for_each_image(const std::string& op, Function function) {
  try {
    std::ifstream file(FLAGCV_IMAGE_CASES);
    if (!file) throw std::runtime_error("cannot open workload manifest");
    int count = 0;
    flagcv::Handle handle;
    std::string text;
    while (std::getline(file, text)) {
      if (flagcv::json::Value::parse(text).at("op").as_string() != op) continue;
      ImageCase item(text, handle);
      function(item);
      std::cout << item.id << " pass\n";
      ++count;
    }
    if (!count) throw std::runtime_error("no cases selected");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << op << ": " << error.what() << '\n';
    return 1;
  }
}
}  // namespace flagcv_test

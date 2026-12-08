// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Workload decoding, buffer shapes and deterministic inputs. No operator
// execution.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace flagcv_workloads {

inline cv::Scalar scalar(const cv::FileNode& node) {
  cv::Scalar value;
  for (int i = 0; i < std::min(4, static_cast<int>(node.size())); ++i)
    value[i] = static_cast<double>(node[i]);
  return value;
}

inline int border(const std::string& name) {
  if (name == "constant") return cv::BORDER_CONSTANT;
  if (name == "reflect101") return cv::BORDER_REFLECT101;
  throw std::invalid_argument("Unsupported border: " + name);
}

struct ImageData {
  cv::FileStorage spec;
  cv::FileNode params;
  std::string op, dtype, summary;
  int height, width, channels, interpolation = cv::INTER_LINEAR;
  int border_mode = cv::BORDER_CONSTANT, color_code = 0, threshold_mode = 0;
  int contour_mode = 0, ksize = 0, top = 0, bottom = 0, left = 0, right = 0;
  int flip_code = 0;
  double threshold_value = 0, maxval = 0, sigma = 0;
  cv::Size dsize;
  cv::Scalar value, lower, upper;
  cv::Mat src, src2, dst, map_x, map_y, matrix;
  std::vector<cv::Mat> images;
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::dnn::Image2BlobParams blob;

  ImageData(const char* text)
      : spec(text, cv::FileStorage::READ | cv::FileStorage::MEMORY) {
    if (!spec.isOpened()) throw std::invalid_argument("Invalid workload JSON");
    op = static_cast<std::string>(spec["op"]);
    dtype = static_cast<std::string>(spec["dtype"]);
    height = static_cast<int>(spec["shape"][0]);
    width = static_cast<int>(spec["shape"][1]);
    channels = static_cast<int>(spec["channels"]);
    params = spec["params"];
    const std::vector<std::string> depths = {"uint8",   "int8",   "uint16",
                                             "int16",   "int32",  "float32",
                                             "float64", "float16"};
    auto found = std::find(depths.begin(), depths.end(), dtype);
    if (found == depths.end())
      throw std::invalid_argument("Unknown image depth");
    src = cv::Mat::zeros(
        height, width,
        CV_MAKETYPE(static_cast<int>(found - depths.begin()), channels));
    dsize = src.size();
    int dst_type = src.type();
    if (!params["border"].empty())
      border_mode = border(static_cast<std::string>(params["border"]));
    if (!params["value"].empty()) value = scalar(params["value"]);
    if (!params["interpolation"].empty()) {
      const auto method = static_cast<std::string>(params["interpolation"]);
      if (method == "nearest")
        interpolation = cv::INTER_NEAREST;
      else if (method == "linear")
        interpolation = cv::INTER_LINEAR;
      else if (method == "area")
        interpolation = cv::INTER_AREA;
      else if (method == "cubic")
        interpolation = cv::INTER_CUBIC;
      else if (method == "lanczos4")
        interpolation = cv::INTER_LANCZOS4;
      else if (method == "nearest_exact")
        interpolation = cv::INTER_NEAREST_EXACT;
      else if (method == "linear_exact")
        interpolation = cv::INTER_LINEAR_EXACT;
      else
        throw std::invalid_argument("Unknown interpolation: " + method);
    }
    if (op == "add" || op == "subtract" || op == "multiply" ||
        op == "bitwise_and") {
      src2 = cv::Mat::zeros(src.size(), src.type());
    } else if (op == "flip") {
      flip_code = static_cast<int>(params["flip_code"]);
    } else if (op == "resize") {
      dsize = cv::Size(static_cast<int>(params["dsize"][0]),
                       static_cast<int>(params["dsize"][1]));
    } else if (op == "cvt_color") {
      auto code = static_cast<std::string>(params["code"]);
      if (code == "BGR2RGB")
        color_code = cv::COLOR_BGR2RGB;
      else if (code == "BGR2GRAY") {
        color_code = cv::COLOR_BGR2GRAY;
        dst_type = CV_MAKETYPE(src.depth(), 1);
      } else if (code == "BGR2HSV")
        color_code = cv::COLOR_BGR2HSV;
      else
        throw std::invalid_argument("Unknown color code");
    } else if (op == "copy_make_border") {
      top = static_cast<int>(params["top"]);
      bottom = static_cast<int>(params["bottom"]);
      left = static_cast<int>(params["left"]);
      right = static_cast<int>(params["right"]);
      dsize = cv::Size(width + left + right, height + top + bottom);
    } else if (op == "warp_affine") {
      matrix = cv::getRotationMatrix2D(
          cv::Point2f(width * 0.5f, height * 0.5f),
          static_cast<double>(params["angle_degrees"]), 1.0);
      matrix.at<double>(0, 2) += static_cast<double>(params["translate"][0]);
      matrix.at<double>(1, 2) += static_cast<double>(params["translate"][1]);
    } else if (op == "warp_perspective") {
      matrix.create(3, 3, CV_64F);
      for (int i = 0; i < 9; ++i)
        matrix.ptr<double>()[i] = static_cast<double>(params["matrix"][i]);
    } else if (op == "remap") {
      map_x.create(height, width, CV_32F);
      map_y.create(height, width, CV_32F);
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          map_x.at<float>(y, x) =
              x + 4.0f * std::sin(static_cast<float>(y) / 31.0f);
          map_y.at<float>(y, x) =
              y + 3.0f * std::cos(static_cast<float>(x) / 29.0f);
        }
    } else if (op == "threshold") {
      threshold_mode = static_cast<std::string>(params["mode"]) == "binary"
                           ? cv::THRESH_BINARY
                           : cv::THRESH_TRUNC;
      threshold_value = static_cast<double>(params["thresh"]);
      maxval = static_cast<double>(params["maxval"]);
    } else if (op == "in_range") {
      lower = scalar(params["lower"]);
      upper = scalar(params["upper"]);
      dst_type = CV_8UC1;
    } else if (op == "gaussian_blur") {
      ksize = static_cast<int>(params["ksize"]);
      sigma = static_cast<double>(params["sigma"]);
    } else if (op == "find_contours") {
      contour_mode = static_cast<std::string>(params["mode"]) == "external"
                         ? cv::RETR_EXTERNAL
                         : cv::RETR_TREE;
    } else if (op == "blob_from_images_with_params") {
      blob.size = cv::Size(static_cast<int>(params["dsize"][0]),
                           static_cast<int>(params["dsize"][1]));
      blob.ddepth = CV_32F;
      blob.datalayout = cv::DNN_LAYOUT_NCHW;
      blob.swapRB = static_cast<int>(params["swap_rb"]) != 0;
      blob.mean = scalar(params["mean"]);
      blob.scalefactor = scalar(params["scale"]);
      blob.paddingmode =
          static_cast<std::string>(params["padding"]) == "letterbox"
              ? cv::dnn::DNN_PMODE_LETTERBOX
              : cv::dnn::DNN_PMODE_NULL;
      blob.borderValue = value;
      int batch = static_cast<int>(params["batch"]);
      for (int i = 0; i < batch; ++i) images.push_back(src.clone());
      int dims[] = {batch, 3, blob.size.height, blob.size.width};
      dst.create(4, dims, CV_32F);
    }
    if (op != "blob_from_images_with_params" && op != "find_contours")
      dst.create(dsize, dst_type);
  }

  void set_input(const void* data, int depth, const float* mx, const float* my,
                 const void* second) {
    if (!data || depth != src.depth())
      throw std::invalid_argument(
          "Input pointer/depth does not match workload");
    if (src2.empty() != (second == nullptr))
      throw std::invalid_argument("Second input does not match workload");
    if ((mx == nullptr) != (my == nullptr) || (mx && op != "remap"))
      throw std::invalid_argument("Unexpected remap inputs");
    cv::Mat image(height, width, src.type(), const_cast<void*>(data));
    image.copyTo(src);
    if (second)
      cv::Mat(height, width, src.type(), const_cast<void*>(second))
          .copyTo(src2);
    const auto* bytes = static_cast<const unsigned char*>(data);
    const auto image_bytes = image.total() * image.elemSize();
    for (size_t i = 0; i < images.size(); ++i)
      cv::Mat(height, width, image.type(),
              const_cast<unsigned char*>(bytes + i * image_bytes))
          .copyTo(images[i]);
    if (mx) {
      cv::Mat(height, width, CV_32F, const_cast<float*>(mx)).copyTo(map_x);
      cv::Mat(height, width, CV_32F, const_cast<float*>(my)).copyTo(map_y);
    }
  }

  void generate(std::uint32_t seed = 991) {
    auto fill = [seed](cv::Mat& image, std::uint64_t offset) {
      const auto size = image.total() * image.channels();
      for (std::size_t i = 0; i < size; ++i) {
        std::uint32_t value = static_cast<std::uint32_t>(offset + i + seed);
        value ^= value << 13;
        value ^= value >> 17;
        value ^= value << 5;
        const float fraction =
            static_cast<float>(value & 0xffffff) / 16777216.0f;
        switch (image.depth()) {
          case CV_8U:
            image.ptr<std::uint8_t>()[i] = static_cast<std::uint8_t>(value);
            break;
          case CV_8S:
            image.ptr<std::int8_t>()[i] = static_cast<std::int8_t>(value);
            break;
          case CV_16U:
            image.ptr<std::uint16_t>()[i] = static_cast<std::uint16_t>(value);
            break;
          case CV_16S:
            image.ptr<std::int16_t>()[i] = static_cast<std::int16_t>(value);
            break;
          case CV_32S:
            image.ptr<std::int32_t>()[i] = static_cast<std::int32_t>(value);
            break;
          case CV_16F:
            image.ptr<cv::hfloat>()[i] = cv::hfloat(fraction);
            break;
          case CV_32F:
            image.ptr<float>()[i] = fraction;
            break;
          case CV_64F:
            image.ptr<double>()[i] = fraction;
            break;
        }
      }
    };
    fill(src, 0);
    if (!src2.empty()) fill(src2, src.total() * src.channels());
    if (op == "find_contours") {
      src.setTo(0);
      for (int gy = 0; gy < 8; ++gy)
        for (int gx = 0; gx < 8; ++gx) {
          const int y0 = gy * height / 8 + height / 64,
                    y1 = (gy + 1) * height / 8 - height / 64;
          const int x0 = gx * width / 8 + width / 64,
                    x1 = (gx + 1) * width / 8 - width / 64;
          src(cv::Rect(x0, y0, x1 - x0, y1 - y0)).setTo(255);
        }
    }
    for (std::size_t i = 0; i < images.size(); ++i)
      fill(images[i], i * src.total() * src.channels());
  }
};
}  // namespace flagcv_workloads

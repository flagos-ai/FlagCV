// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// C ABI for the OpenCV CPU correctness reference and output retrieval.

#include "operation.hpp"

namespace {
thread_local std::string error;
using namespace flagcv_reference;
}  // namespace

extern "C" {
const char* flagcv_reference_error() { return error.c_str(); }
const char* flagcv_reference_build_info() {
  static std::string info = cv::getBuildInformation();
  return info.c_str();
}
const char* flagcv_reference_version() { return CV_VERSION; }

void* flagcv_reference_create(const char* json, int threads) {
  try {
    error.clear();
    return new Context(json, threads);
  } catch (const std::exception& exc) {
    error = exc.what();
    return nullptr;
  }
}
void flagcv_reference_destroy(void* context) {
  delete static_cast<Context*>(context);
}
int flagcv_reference_run(void* context) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    ctx.run_cpu();
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}
const char* flagcv_reference_summary(void* context) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    cv::FileStorage out("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                                cv::FileStorage::FORMAT_JSON);
    if (ctx.op == "find_contours") {
      size_t points = 0;
      double area = 0;
      for (const auto& contour : ctx.contours) {
        points += contour.size();
        area += cv::contourArea(contour);
      }
      out << "contours" << static_cast<int>(ctx.contours.size());
      out << "points" << static_cast<int>(points) << "total_area" << area;
    } else {
      cv::Mat host;
      host = ctx.dst;
      out << "elements" << static_cast<double>(host.total() * host.channels());
      auto sum = cv::sum(host);
      double total = 0;
      for (int c = 0; c < host.channels(); ++c) total += sum[c];
      out << "sum" << total;
      out << "contiguous" << static_cast<int>(host.isContinuous());
    }
    ctx.summary = out.releaseAndGetString();
    return ctx.summary.c_str();
  } catch (const std::exception& exc) {
    error = exc.what();
    return nullptr;
  }
}
int flagcv_reference_copy_output(void* context, void* destination,
                                 size_t bytes) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    if (ctx.op == "find_contours")
      throw std::invalid_argument("Contour output is structural; use summary");
    cv::Mat host;
    host = ctx.dst;
    if (!host.isContinuous()) host = host.clone();
    if (bytes != host.total() * host.elemSize())
      throw std::invalid_argument("Output byte size mismatch");
    std::memcpy(destination, host.data, bytes);
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}
int flagcv_reference_copy_contours(void* context, void* points, void* offsets,
                                   void* hierarchy, int max_points,
                                   int max_contours) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    if (ctx.op != "find_contours")
      throw std::invalid_argument("Not a contour context");
    int count = 0;
    for (const auto& contour : ctx.contours)
      count += static_cast<int>(contour.size());
    if (count > max_points ||
        static_cast<int>(ctx.contours.size()) > max_contours)
      throw std::invalid_argument("Insufficient contour capacity");
    int offset = 0;
    auto* dst = static_cast<cv::Point*>(points);
    auto* indexes = static_cast<int*>(offsets);
    indexes[0] = 0;
    for (size_t i = 0; i < ctx.contours.size(); ++i) {
      const auto& contour = ctx.contours[i];
      std::memcpy(dst + offset, contour.data(),
                  contour.size() * sizeof(cv::Point));
      offset += static_cast<int>(contour.size());
      indexes[i + 1] = offset;
    }
    std::memcpy(hierarchy, ctx.hierarchy.data(),
                ctx.hierarchy.size() * sizeof(cv::Vec4i));
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}
}

extern "C" int flagcv_reference_set_input(void* handle, const void* data,
                                          int depth, const float* mx,
                                          const float* my) {
  try {
    auto& ctx = *static_cast<Context*>(handle);
    cv::Mat image(ctx.height, ctx.width, CV_MAKETYPE(depth, ctx.channels),
                  const_cast<void*>(data));
    image.copyTo(ctx.src);
    const auto* bytes = static_cast<const unsigned char*>(data);
    const auto image_bytes = image.total() * image.elemSize();
    for (size_t i = 0; i < ctx.images.size(); ++i) {
      cv::Mat batch_image(ctx.height, ctx.width, image.type(),
                          const_cast<unsigned char*>(bytes + i * image_bytes));
      batch_image.copyTo(ctx.images[i]);
    }
    if (mx && my) {
      cv::Mat(ctx.height, ctx.width, CV_32F, const_cast<float*>(mx))
          .copyTo(ctx.map_x);
      cv::Mat(ctx.height, ctx.width, CV_32F, const_cast<float*>(my))
          .copyTo(ctx.map_y);
    }
    return 0;
  } catch (const std::exception& ex) {
    error = ex.what();
    return -1;
  }
}

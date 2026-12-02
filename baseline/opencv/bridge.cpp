// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// C ABI for baseline input setup, CPU/CUDA selection, execution and CPU timing.

#include "../../benchmark/protocol.hpp"
#include "operation.hpp"

namespace {
thread_local std::string error;
using namespace flagcv_baseline;
}  // namespace

extern "C" {
const char* flagcv_baseline_error() { return error.c_str(); }
const char* flagcv_baseline_build_info() {
  static std::string info = cv::getBuildInformation();
  return info.c_str();
}
const char* flagcv_baseline_version() { return CV_VERSION; }

void* flagcv_baseline_create(const char* json, int threads) {
  try {
    error.clear();
    return new Context(json, threads);
  }
  catch (const std::exception& exc) {
    error = exc.what();
    return nullptr;
  }
}
void flagcv_baseline_destroy(void* context) {
  delete static_cast<Context*>(context);
}
int flagcv_baseline_run(void* context, void* stream) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    if (ctx.gpu)
      ctx.run_gpu(stream);
    else
      ctx.run_cpu();
    return 0;
  }
  catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}
double flagcv_baseline_cpu_ms(void* context) {
  try {
    auto& ctx = *static_cast<Context*>(context);
    return flagcv_benchmark::cpu_sample_us([&] { ctx.run_cpu(); }) / 1000;
  }
  catch (const std::exception& exc) {
    error = exc.what();
    return std::numeric_limits<double>::quiet_NaN();
  }
}
}

extern "C" int flagcv_baseline_set_input(void* handle, const void* data,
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
  }
  catch (const std::exception& ex) {
    error = ex.what();
    return -1;
  }
}

extern "C" int flagcv_baseline_prepare_cuda(void* handle) {
  try {
    static_cast<Context*>(handle)->prepare_cuda();
    return 0;
  }
  catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}

extern "C" const char* flagcv_baseline_select(void* handle, void* stream) {
  try {
    auto& ctx = *static_cast<Context*>(handle);
    const auto selection = ctx.select_backend(stream);
    ctx.summary = selection.json(static_cast<std::string>(ctx.spec["case_id"]));
    return ctx.summary.c_str();
  }
  catch (const std::exception& exc) {
    error = exc.what();
    return nullptr;
  }
}

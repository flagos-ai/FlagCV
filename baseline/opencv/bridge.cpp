// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// C ABI for baseline input setup, CPU/CUDA selection, execution and CPU timing.

#include "operation.hpp"

#include <cstring>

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
  } catch (const std::exception& exc) {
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
  } catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}
}

extern "C" int flagcv_baseline_set_input(void* handle, const void* data,
                                         int depth, const float* mx,
                                         const float* my, const void* second) {
  try {
    auto& ctx = *static_cast<Context*>(handle);
    ctx.set_input(data, depth, mx, my, second);
    return 0;
  } catch (const std::exception& ex) {
    error = ex.what();
    return -1;
  }
}

extern "C" const char* flagcv_baseline_select(void* handle, void* stream) {
  try {
    auto& ctx = *static_cast<Context*>(handle);
    const auto selection = ctx.select_backend(stream);
    ctx.summary = selection.json(static_cast<std::string>(ctx.spec["case_id"]));
    return ctx.summary.c_str();
  } catch (const std::exception& exc) {
    error = exc.what();
    return nullptr;
  }
}

// Output snapshots are for validation, outside every measured invocation.
extern "C" int flagcv_baseline_copy_output(void* handle, void* output,
                                           size_t bytes) {
  try {
    auto& ctx = *static_cast<Context*>(handle);
    cv::Mat snapshot;
    if (ctx.gpu)
      ctx.gdst.download(snapshot);
    else
      snapshot = ctx.dst;
    if (!output || !snapshot.isContinuous() ||
        snapshot.total() * snapshot.elemSize() != bytes)
      throw std::invalid_argument("Baseline output buffer size or layout differs");
    std::memcpy(output, snapshot.data, bytes);
    return 0;
  } catch (const std::exception& exc) {
    error = exc.what();
    return -1;
  }
}

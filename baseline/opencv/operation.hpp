// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// OpenCV CPU/CUDA baseline calls and per-workload backend selection.

#pragma once
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

#include "../../workloads/image_data.hpp"
#include "selection.hpp"

namespace flagcv_baseline {
struct Context : flagcv_workloads::ImageData {
  bool gpu = false;
  cv::cuda::GpuMat gsrc, gsrc2, gdst, gmap_x, gmap_y;
  cv::Ptr<cv::cuda::Filter> gaussian;
  explicit Context(const char* text, int threads = 1) : ImageData(text) {
    cv::setNumThreads(threads);
    cv::setUseOptimized(true);
  }
  // Probe this exact invocation. There is deliberately no dtype or shape cache.
  Selection select_backend(void* native_stream) {
    gpu = false;
    if (op == "find_contours" || op == "blob_from_images_with_params") {
      run_cpu();  // A CPU fallback must also accept the workload.
      return {false, "no_cuda_entry", "No CUDA entry in this adapter"};
    }
    auto stream = cv::cuda::StreamAccessor::wrapStream(
        reinterpret_cast<cudaStream_t>(native_stream));
    try {
      prepare_cuda();
      run_gpu(native_stream);
      stream.waitForCompletion();  // Surface asynchronous errors before
                                   // deciding.
    }
    catch (const cv::Exception& error) {
      gpu = false;
      if (!unsupported_cuda(op, error)) throw;
      // A failed preparation may already have queued uploads. Synchronization
      // errors propagate; they must never be mistaken for missing support.
      stream.waitForCompletion();
      gsrc.release();
      gsrc2.release();
      gdst.release();
      gmap_x.release();
      gmap_y.release();
      gaussian.release();
      run_cpu();
      return {false, "unsupported_cuda_workload", error.err, error.code};
    }
    catch (...) {
      gpu = false;
      throw;
    }
    gpu = true;
    return {true, "cuda_probe_succeeded", ""};
  }

  void prepare_cuda() {
    if (op == "find_contours" || op == "blob_from_images_with_params")
      throw std::invalid_argument("No matching public OpenCV CUDA API");
    cv::cuda::createContinuous(height, width, src.type(), gsrc);
    gsrc.upload(src);
    if (!src2.empty()) gsrc2.upload(src2);
    cv::cuda::createContinuous(dst.rows, dst.cols, dst.type(), gdst);
    if (op == "remap") {
      gmap_x.upload(map_x);
      gmap_y.upload(map_y);
    }
    if (op == "gaussian_blur")
      gaussian = cv::cuda::createGaussianFilter(
          src.type(), dst.type(), cv::Size(ksize, ksize), sigma, sigma,
          border_mode, border_mode);
    gpu = true;
  }

  // The tensor benchmark owns these buffers; every invocation writes its dst.
  void bind_cuda(void* first, void* second, void* output) {
    if (op != "add" && op != "subtract" && op != "multiply" &&
        op != "bitwise_and" && op != "bitwise_not" && op != "flip")
      throw std::invalid_argument("External buffers require a pointwise/flip workload");
    if (!gpu || !first || !output || src2.empty() != (second == nullptr))
      throw std::invalid_argument("Invalid CUDA operand binding");
    gsrc = cv::cuda::GpuMat(height, width, src.type(), first);
    gsrc2 = second ? cv::cuda::GpuMat(height, width, src.type(), second)
                  : cv::cuda::GpuMat();
    gdst = cv::cuda::GpuMat(height, width, dst.type(), output);
  }
  void run_cpu() {
    if (op == "add")
      cv::add(src, src2, dst);
    else if (op == "subtract")
      cv::subtract(src, src2, dst);
    else if (op == "multiply")
      cv::multiply(src, src2, dst);
    else if (op == "bitwise_and")
      cv::bitwise_and(src, src2, dst);
    else if (op == "bitwise_not")
      cv::bitwise_not(src, dst);
    else if (op == "flip")
      cv::flip(src, dst, flip_code);
    else if (op == "resize")
      cv::resize(src, dst, dsize, 0, 0, interpolation);
    else if (op == "cvt_color")
      cv::cvtColor(src, dst, color_code);
    else if (op == "copy_make_border")
      cv::copyMakeBorder(src, dst, top, bottom, left, right, border_mode,
                         value);
    else if (op == "warp_affine")
      cv::warpAffine(src, dst, matrix, dsize, interpolation, border_mode,
                     value);
    else if (op == "warp_perspective")
      cv::warpPerspective(src, dst, matrix, dsize, interpolation, border_mode,
                          value);
    else if (op == "remap")
      cv::remap(src, dst, map_x, map_y, interpolation, border_mode, value);
    else if (op == "threshold")
      cv::threshold(src, dst, threshold_value, maxval, threshold_mode);
    else if (op == "in_range")
      cv::inRange(src, lower, upper, dst);
    else if (op == "gaussian_blur")
      cv::GaussianBlur(src, dst, cv::Size(ksize, ksize), sigma, sigma,
                       border_mode);
    else if (op == "find_contours")
      cv::findContours(src, contours, hierarchy, contour_mode,
                       cv::CHAIN_APPROX_SIMPLE);
    else if (op == "blob_from_images_with_params")
      cv::dnn::blobFromImagesWithParams(images, dst, blob);
    else
      throw std::invalid_argument("Unknown operator: " + op);
  }

  void run_gpu(void* native_stream) {
    auto stream = cv::cuda::StreamAccessor::wrapStream(
        reinterpret_cast<cudaStream_t>(native_stream));
    auto* destination = gdst.data;
    if (op == "add")
      cv::cuda::add(gsrc, gsrc2, gdst, cv::noArray(), -1, stream);
    else if (op == "subtract")
      cv::cuda::subtract(gsrc, gsrc2, gdst, cv::noArray(), -1, stream);
    else if (op == "multiply")
      cv::cuda::multiply(gsrc, gsrc2, gdst, 1.0, -1, stream);
    else if (op == "bitwise_and")
      cv::cuda::bitwise_and(gsrc, gsrc2, gdst, cv::noArray(), stream);
    else if (op == "bitwise_not")
      cv::cuda::bitwise_not(gsrc, gdst, cv::noArray(), stream);
    else if (op == "flip")
      cv::cuda::flip(gsrc, gdst, flip_code, stream);
    else if (op == "resize")
      cv::cuda::resize(gsrc, gdst, dsize, 0, 0, interpolation, stream);
    else if (op == "cvt_color")
      cv::cuda::cvtColor(gsrc, gdst, color_code, 0, stream);
    else if (op == "copy_make_border")
      cv::cuda::copyMakeBorder(gsrc, gdst, top, bottom, left, right,
                               border_mode, value, stream);
    else if (op == "warp_affine")
      cv::cuda::warpAffine(gsrc, gdst, matrix, dsize, interpolation,
                           border_mode, value, stream);
    else if (op == "warp_perspective")
      cv::cuda::warpPerspective(gsrc, gdst, matrix, dsize, interpolation,
                                border_mode, value, stream);
    else if (op == "remap")
      cv::cuda::remap(gsrc, gdst, gmap_x, gmap_y, interpolation, border_mode,
                      value, stream);
    else if (op == "threshold")
      cv::cuda::threshold(gsrc, gdst, threshold_value, maxval, threshold_mode,
                          stream);
    else if (op == "in_range")
      cv::cuda::inRange(gsrc, lower, upper, gdst, stream);
    else if (op == "gaussian_blur")
      gaussian->apply(gsrc, gdst, stream);
    else
      throw std::invalid_argument("No CUDA API for operator: " + op);
    if (gdst.data != destination)
      throw std::runtime_error("OpenCV replaced the preallocated destination");
  }
};
}  // namespace flagcv_baseline

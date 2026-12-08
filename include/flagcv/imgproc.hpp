/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#ifndef FLAGCV_IMGPROC_HPP_
#define FLAGCV_IMGPROC_HPP_

#include <flagcv/gpumat.hpp>
#include <flagcv/handle.hpp>

/*
 * Colour conversion, geometric transforms, filtering, thresholding, contours
 * and batched preprocessing with OpenCV-style interfaces.
 *
 * Calling convention is identical to flagcv/core.hpp.
 */
namespace flagcv {

/* 3x3 reflect101 Gaussian filter, tightly packed 1-4 channel input/output.
 * Supports 8U, 16U, 16S, 32F, 64F and positive finite sigma. */
void GaussianBlur(Handle& handle, const GpuMat& src, const GpuMat& dst,
                  int ksize, double sigma, Border border = Border::kReflect101,
                  Stream stream = nullptr);

/* Linear resampling with zero constant or reflect101 border, tightly packed
 * 1-4 channel 8U/16U/16S/32F/64F images. Matrices map source to destination. */
void warpAffine(Handle& handle, const GpuMat& src, const GpuMat& dst,
                const std::array<double, 6>& matrix,
                Border border = Border::kConstant, Stream stream = nullptr);
void warpPerspective(Handle& handle, const GpuMat& src, const GpuMat& dst,
                     const std::array<double, 9>& matrix,
                     Border border = Border::kConstant,
                     Stream stream = nullptr);
void remap(Handle& handle, const GpuMat& src, const GpuMat& dst,
           const GpuMat& map_x, const GpuMat& map_y,
           Border border = Border::kReflect101, Stream stream = nullptr);

enum class ContourMode { kExternal, kTree };
struct Contours {
  GpuMat points;     // int32 pairs, capacity 4*src.width*src.height
  GpuMat offsets;    // int32, point capacity + 1
  GpuMat hierarchy;  // int32 quadruples, capacity equal to point capacity
  GpuMat counts;     // four int32 values; first two are contour and point count
};
struct Workspace {
  void* data = nullptr;
  std::size_t bytes = 0;
};
std::size_t contourWorkspaceSize(int width, int height);
/* Binary 8U C1 input, CHAIN_APPROX_SIMPLE, tightly packed caller-owned buffers.
 * Valid output prefixes are described by counts. Calls enqueue on stream. */
void findContours(Handle& handle, const GpuMat& src, const Contours& dst,
                  Workspace workspace,
                  ContourMode mode = ContourMode::kExternal,
                  Stream stream = nullptr);

struct Image2BlobParams {
  int batch = 1;
  int width = 224;
  int height = 224;
  bool swap_rb = true;
  bool letterbox = false;
  Scalar scale = {1, 1, 1, 1};
  Scalar mean = {};
  Scalar value = {};
};
/* Contiguous NHWC batch as a C3 image with batch*height rows. Output is FP32
 * NCHW storage viewed as a C1 image with batch*3*output_height rows. */
void blobFromImagesWithParams(Handle& handle, const GpuMat& images,
                              const GpuMat& dst, const Image2BlobParams& params,
                              Stream stream = nullptr);

enum class ColorConversion { kBGR2RGB, kBGR2Gray, kBGR2HSV };

/* Tightly packed 8U, 16U or 32F BGR input. HSV supports 8U and 32F.
 * The destination is preallocated and disjoint; gray has one channel.
 * Input contains at most INT32_MAX channel values. */
void cvtColor(Handle& handle, const GpuMat& src, const GpuMat& dst,
              ColorConversion code, Stream stream = nullptr);

enum class ThresholdMode { kBinary, kTrunc };

/* Preallocated output, same layout and depth as src. Supports 8U, 16U,
 * 16S, 32F and 64F, 1-4 tightly packed channels. Exact in-place use is safe.
 * Input contains at most INT32_MAX channel values. */
void threshold(Handle& handle, const GpuMat& src, const GpuMat& dst,
               double thresh, double maxval, ThresholdMode mode,
               Stream stream = nullptr);

/* Exact 2x reduction between tightly packed src and preallocated dst.
 * Nearest supports all depths and 1-4 channels. Linear supports 8U, 16U, 16S,
 * 32F and 64F with 1, 3 or 4 channels. The two views must not overlap, and the
 * source must contain at most INT32_MAX channel values. */
void resize(Handle& handle, const GpuMat& src, const GpuMat& dst,
            Interpolation interpolation = Interpolation::kLinear,
            Stream stream = nullptr);

}  // namespace flagcv

#endif  // FLAGCV_IMGPROC_HPP_

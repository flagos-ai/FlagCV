/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#ifndef FLAGCV_SRC_LOWERING_LOWERING_HPP_
#define FLAGCV_SRC_LOWERING_LOWERING_HPP_

#include <flagcv/imgproc.hpp>

#include "src/image/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace flagcv {

// Shared family lowering validates operands on every call. The compiler
// provider chooses the launch geometry for the selected device.
struct LoweredOp {
  // Constexpr values specialize the cache key. Runtime values share a
  // variant when their types and any divisibility hints match.
  struct Param {
    const char* name;
    std::int64_t value = 0;
    bool compile_time = false;
    // Specialize on divisibility by 16 only for strides or extents that
    // affect vectorization.
    bool divisibility_hint = false;
    float fp32_value = 0;
    bool is_fp32 = false;
  };

  /* Registry key naming the kernel to resolve. */
  const char* kernel = nullptr;

  /* Image operands in kernel argument order. */
  std::vector<ImageSpec> images;

  /*
   * Scalar kernel arguments, in kernel argument order after the image
   * pointers. Row strides here are in elements, not bytes.
   */
  std::vector<Param> params;

  void add_image(const ImageSpec& image) { images.push_back(image); }

  void add_param(const char* name, std::int64_t value) {
    params.push_back(Param{name, value, false, false});
  }

  /* A runtime param that also specialises on % 16; see divisibility_hint. */
  void add_hinted_param(const char* name, std::int64_t value) {
    params.push_back(Param{name, value, false, true});
  }

  void add_fp32_param(const char* name, float value) {
    params.push_back(Param{name, 0, false, false, value, true});
  }

  void add_constexpr(const char* name, std::int64_t value) {
    params.push_back(Param{name, value, true, false});
  }
};

enum class PointwiseMode {
  kAdd, kSubtract, kMultiply, kAnd, kNot, kOr = 5, kXor = 6, kMax = 7
};
LoweredOp lower_pointwise(const GpuMat& src1, const GpuMat& src2,
                          const GpuMat& dst, const GpuMat* mask,
                          PointwiseMode mode, double scale = 1.0);

/* flip: flip_code == 0 mirrors rows, > 0 mirrors columns, < 0 both. */
LoweredOp lower_flip(const GpuMat& src, const GpuMat& dst, int flip_code);

LoweredOp lower_warp_affine(const GpuMat& src, const GpuMat& dst,
                           const AffineMatrix& matrix, Interpolation interpolation,
                           Border border, const BorderValue& border_value,
                           bool inverse_map);

LoweredOp lower_warp_perspective(const GpuMat& src, const GpuMat& dst,
                                 const PerspectiveMatrix& matrix,
                                 Interpolation interpolation, Border border,
                                 const BorderValue& border_value, bool inverse_map);
LoweredOp lower_remap(const GpuMat& src, const GpuMat& dst, const GpuMat& map1,
                      const GpuMat& map2, Interpolation interpolation,
                      Border border, const BorderValue& border_value, bool relative_map);

LoweredOp lower_resize(const GpuMat& src, const GpuMat& dst, const ResizePlan& plan,
                        DeviceWorkspace workspace, int count,
                        std::int64_t src_pitch, std::int64_t dst_pitch, bool batch);

LoweredOp lower_cvtcolor(const GpuMat& src, const GpuMat& dst, int code,
                          DeviceWorkspace workspace);

LoweredOp lower_gaussian(const GpuMat& src, const GpuMat& dst,
                         const GaussianPlan& plan, DeviceWorkspace workspace);
std::array<LoweredOp, 2> lower_gaussian_separable(
    const GpuMat& src, const GpuMat& dst, const GaussianPlan& plan,
    DeviceWorkspace workspace, const GpuMat& scratch);
LoweredOp lower_filter2d(const GpuMat& src, const GpuMat& dst,
                         const Filter2DPlan& plan, DeviceWorkspace workspace);

LoweredOp lower_in_range(const GpuMat& src, const GpuMat& dst, BorderValue lower, BorderValue upper);
LoweredOp lower_blob(const GpuMat& src, const GpuMat& dst, const Image2BlobParams& params);
std::vector<LoweredOp> lower_contours(const GpuMat& src, const Contours& dst,
                                     ContourWorkspace workspace, ContourMode mode);

}  // namespace flagcv

#endif  // FLAGCV_SRC_LOWERING_LOWERING_HPP_

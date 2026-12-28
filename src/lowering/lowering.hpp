/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#ifndef FLAGCV_SRC_LOWERING_LOWERING_HPP_
#define FLAGCV_SRC_LOWERING_LOWERING_HPP_

#include <flagcv/imgproc.hpp>

#include "src/image/types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace flagcv {

/*
 * Result of lowering one operator call: validated operands plus the kernel's
 * scalar arguments.
 *
 * Lowering checks public semantics only. Block sizes, shared memory and grid
 * extents are platform properties decided by the platform compiler, so adding
 * a platform never touches a lowering file.
 *
 * Why this layer exists at all in an immediate-mode runtime: several entry
 * points share one family (bitwise_and/or/xor/not would be four entries over
 * one family), and keeping validation here rather than in the entry points is
 * what stops them from drifting on what operands they accept.
 */
struct LoweredOp {
  /*
   * One scalar kernel argument. A compile-time param becomes a Triton
   * constexpr: its value enters the kernel cache key and each new value
   * compiles a new kernel. A runtime param is passed at launch: only its type
   * enters the key, so new values (image sizes, strides) reuse the kernel.
   * Keep compile-time params to small closed sets such as modes and channel
   * counts.
   */
  struct Param {
    const char* name;
    std::int64_t value = 0;
    bool compile_time = false;
    /*
     * Runtime params only: also specialise on value % 16 == 0, the way
     * Triton's JIT does. Worth it where the compiler needs that fact to
     * vectorise: strides (row starts provably aligned) and the extent that
     * bounds the vectorised axis (the mask is then constant over 16-element
     * groups). Not for other extents, where it only doubles the variants.
     */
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

/*
 * One lowering function per operator family, defined in
 * src/lowering/<family>.cpp and declared here.
 *
 * There is no central dispatch: an entry point knows its own family and calls
 * its lowering directly.
 */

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

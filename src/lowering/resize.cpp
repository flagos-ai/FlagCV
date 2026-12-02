/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */

#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"

namespace flagcv {

LoweredOp lower_resize(const GpuMat& src, const GpuMat& dst,
                       Interpolation mode) {
  const auto s = to_spec(src, "src");
  const auto d = to_spec(dst, "dst");
  if (s.width != 2LL * d.width || s.height != 2LL * d.height) {
    throw std::invalid_argument("resize requires exact 2x reduction");
  }
  if (s.channels != d.channels || s.depth != d.depth || s.channels > 4 ||
      static_cast<std::int64_t>(s.width) * s.channels >
          std::numeric_limits<int>::max()) {
    throw std::invalid_argument("unsupported resize layout");
  }
  if (mode != Interpolation::kNearest && mode != Interpolation::kLinear) {
    throw std::invalid_argument(
        "resize supports nearest and linear interpolation");
  }
  if (mode == Interpolation::kLinear &&
      (s.channels == 2 || s.depth == Depth::k8S || s.depth == Depth::k32S ||
       s.depth == Depth::k16F)) {
    throw std::invalid_argument(
        "unsupported linear resize channel count or depth");
  }
  if (s.row_stride != std::int64_t{s.width} * s.channels ||
      d.row_stride != std::int64_t{d.width} * d.channels ||
      s.row_stride * s.height > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "resize requires densely packed images with 32-bit offsets");
  }
  if (images_overlap(src, dst)) {
    throw std::invalid_argument("resize requires disjoint src and dst");
  }
  LoweredOp op;
  op.kernel = "resize";
  op.add_image(s);
  op.add_image(d);
  op.add_constexpr("OH", d.height);
  op.add_constexpr("OW", d.width);
  op.add_constexpr("C", s.channels);
  op.add_constexpr("MODE", mode == Interpolation::kNearest ? 1 : 0);
  return op;
}

}  // namespace flagcv

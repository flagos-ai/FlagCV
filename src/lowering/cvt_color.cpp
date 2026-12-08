/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */
#include <flagcv/imgproc.hpp>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"

namespace flagcv {
LoweredOp lower_cvt_color(const GpuMat& src, const GpuMat& dst,
                          ColorConversion code) {
  const auto s = to_spec(src, "src");
  const auto d = to_spec(dst, "dst");
  if (s.row_stride * s.height > std::numeric_limits<int>::max())
    throw std::invalid_argument("cvtColor requires 32-bit image offsets");
  if (code != ColorConversion::kBGR2RGB && code != ColorConversion::kBGR2Gray &&
      code != ColorConversion::kBGR2HSV)
    throw std::invalid_argument("unsupported color conversion");
  const bool gray = code == ColorConversion::kBGR2Gray;
  if (s.width != d.width || s.height != d.height || s.depth != d.depth ||
      s.channels != 3 || d.channels != (gray ? 1 : 3) ||
      s.row_stride != std::int64_t{s.width} * 3 ||
      d.row_stride != std::int64_t{d.width} * d.channels ||
      (s.depth != Depth::k8U && s.depth != Depth::k16U &&
       s.depth != Depth::k32F) ||
      (code == ColorConversion::kBGR2HSV && s.depth == Depth::k16U))
    throw std::invalid_argument("unsupported color conversion layout or depth");
  if (images_overlap(src, dst))
    throw std::invalid_argument("color conversion requires disjoint images");
  LoweredOp op;
  op.kernel = "cvt_color";
  op.add_image(s);
  op.add_image(d);
  const std::int64_t pixels = std::int64_t{s.width} * s.height;
  op.add_hinted_param("COUNT",
                      code == ColorConversion::kBGR2RGB ? 3 * pixels : pixels);
  op.add_constexpr("MODE", static_cast<int>(code));
  return op;
}
}  // namespace flagcv

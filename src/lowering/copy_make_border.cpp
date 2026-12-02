// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"
namespace flagcv {
LoweredOp lower_copy_make_border(const GpuMat& src, const GpuMat& dst, int top,
                                 int bottom, int left, int right, Border border,
                                 Scalar value) {
  const auto s = to_spec(src, "src"), d = to_spec(dst, "dst");
  require_dense(s);
  require_dense(d);
  if (top < 0 || bottom < 0 || left < 0 || right < 0 ||
      d.width != std::int64_t{s.width} + left + right ||
      d.height != std::int64_t{s.height} + top + bottom || s.depth != d.depth ||
      s.channels != d.channels || images_overlap(src, dst))
    throw std::invalid_argument("invalid border extents or image layout");
  if (border != Border::kConstant && border != Border::kReflect101)
    throw std::invalid_argument("unsupported border mode");
  if (s.row_stride * s.height > std::numeric_limits<int>::max() ||
      d.row_stride * d.height > std::numeric_limits<int>::max())
    throw std::invalid_argument("border requires 32-bit image offsets");
  LoweredOp op;
  op.kernel = "copy_make_border";
  op.add_image(s);
  op.add_image(d);
  op.add_param("H", s.height);
  op.add_hinted_param("W", s.width);
  op.add_param("OH", d.height);
  op.add_hinted_param("OW", d.width);
  op.add_param("top", top);
  op.add_hinted_param("left", left);
  for (int c = 0; c < 4; ++c) {
    if (!std::isfinite(value[c]))
      throw std::invalid_argument("border value must be finite");
    op.add_scalar("v" + std::to_string(c), border_scalar(value[c], s.depth));
  }
  op.add_constexpr("C", s.channels);
  op.add_constexpr("REFLECT", border == Border::kReflect101);
  bool uniform = true;
  for (int c = 1; c < s.channels; ++c)
    uniform = uniform && value[c] == value[0];
  op.add_constexpr("UNIFORM", uniform);
  return op;
}
}  // namespace flagcv

// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"
namespace flagcv {
namespace {
constexpr const char* lo_names[] = {"lo0", "lo1", "lo2", "lo3"};
constexpr const char* hi_names[] = {"hi0", "hi1", "hi2", "hi3"};
}  // namespace

LoweredOp lower_in_range(const GpuMat& src, const GpuMat& dst, Scalar lower,
                         Scalar upper) {
  const auto s = to_spec(src, "src"), d = to_spec(dst, "dst");
  require_dense(s);
  require_dense(d);
  if (s.row_stride * s.height > std::numeric_limits<int>::max())
    throw std::invalid_argument("inRange requires 32-bit image offsets");
  require_mask(d, s);
  if (s.depth == Depth::k16F || images_overlap(src, dst))
    throw std::invalid_argument(
        "inRange requires supported depth and disjoint images");
  if (s.depth == Depth::k32F) {
    for (int c = 0; c < 4; ++c) {
      lower[c] = static_cast<float>(lower[c]);
      upper[c] = static_cast<float>(upper[c]);
    }
  }
  LoweredOp op;
  op.kernel = "in_range";
  op.add_image(s);
  op.add_image(d);
  op.add_hinted_param("N", std::int64_t{s.width} * s.height);
  for (int c = 0; c < 4; ++c) {
    if (!std::isfinite(lower[c]) || !std::isfinite(upper[c]))
      throw std::invalid_argument("inRange bounds must be finite");
    op.add_scalar(lo_names[c],
                  is_integer(s.depth) ? std::nearbyint(lower[c]) : lower[c]);
  }
  for (int c = 0; c < 4; ++c)
    op.add_scalar(hi_names[c],
                  is_integer(s.depth) ? std::nearbyint(upper[c]) : upper[c]);
  op.add_constexpr("C", s.channels);
  return op;
}
}  // namespace flagcv

/* Copyright (c) 2025-2026 BAAI. SPDX-License-Identifier: Apache-2.0 */
#include <algorithm>
#include <cmath>
#include <flagcv/imgproc.hpp>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"

namespace flagcv {
LoweredOp lower_threshold(const GpuMat& src, const GpuMat& dst, double thresh,
                          double maxval, ThresholdMode mode) {
  const auto s = to_spec(src, "src");
  const auto d = to_spec(dst, "dst");
  require_same_layout(s, d);
  if (s.row_stride * s.height > std::numeric_limits<int>::max())
    throw std::invalid_argument("threshold requires 32-bit image offsets");
  if (s.channels > 4 || s.depth == Depth::k8S || s.depth == Depth::k32S ||
      s.depth == Depth::k16F ||
      s.row_stride != std::int64_t{s.width} * s.channels ||
      d.row_stride != s.row_stride) {
    throw std::invalid_argument("unsupported threshold layout or depth");
  }
  if (mode != ThresholdMode::kBinary && mode != ThresholdMode::kTrunc)
    throw std::invalid_argument("unsupported threshold mode");
  if (!std::isfinite(thresh) || !std::isfinite(maxval))
    throw std::invalid_argument("threshold scalars must be finite");
  if (images_overlap(src, dst) && src.data() != dst.data())
    throw std::invalid_argument("threshold does not support partial overlap");
  if (is_integer(s.depth)) {
    thresh = std::floor(thresh);
    const double minimum = s.depth == Depth::k16S ? -32768 : 0;
    const double maximum =
        s.depth == Depth::k8U ? 255 : (s.depth == Depth::k16U ? 65535 : 32767);
    maxval = std::clamp(std::nearbyint(maxval), minimum, maximum);
    if (mode == ThresholdMode::kTrunc) thresh = std::max(thresh, minimum);
  } else if (s.depth == Depth::k32F) {
    thresh = static_cast<float>(thresh);
    maxval = static_cast<float>(maxval);
  }
  LoweredOp op;
  op.kernel = "threshold";
  op.add_image(s);
  op.add_image(d);
  const auto count = s.row_stride * s.height;
  const bool packed = s.depth == Depth::k8U && thresh == 127 &&
                      (mode == ThresholdMode::kTrunc || maxval == 255) &&
                      count % 4 == 0 &&
                      reinterpret_cast<std::uintptr_t>(src.data()) % 4 == 0 &&
                      reinterpret_cast<std::uintptr_t>(dst.data()) % 4 == 0;
  op.add_hinted_param("N", packed ? count / 4 : count);
  op.add_scalar("thresh", thresh);
  op.add_scalar("maxval", maxval);
  op.add_constexpr("TRUNC", mode == ThresholdMode::kTrunc);
  op.add_constexpr("PACKED", packed);
  return op;
}
}  // namespace flagcv

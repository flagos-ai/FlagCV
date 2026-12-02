// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"
namespace flagcv {
LoweredOp lower_gaussian_blur(const GpuMat& src, const GpuMat& dst, int ksize,
                              double sigma, Border border) {
  const auto s = to_spec(src, "src"), d = to_spec(dst, "dst");
  require_same_layout(s, d);
  require_dense(s);
  require_dense(d);
  if (ksize != 3 || border != Border::kReflect101 || !std::isfinite(sigma) ||
      sigma <= 0 || s.depth == Depth::k8S || s.depth == Depth::k32S ||
      s.depth == Depth::k16F || s.width < 2 || s.height < 2 ||
      s.row_stride * s.height > std::numeric_limits<int>::max() ||
      images_overlap(src, dst))
    throw std::invalid_argument(
        "unsupported GaussianBlur profile or image layout");
  double w0 = std::exp(-1.0 / (2 * sigma * sigma));
  w0 /= 1 + 2 * w0;
  if (s.depth == Depth::k8U || s.depth == Depth::k16U) {
    const double scale = s.depth == Depth::k8U ? 256 : 65536;
    w0 = std::nearbyint(w0 * scale) / scale;
  }
  LoweredOp op;
  op.kernel = "gaussian_blur";
  op.add_image(s);
  op.add_image(d);
  op.add_scalar("w0", w0);
  op.add_scalar("w1", 1 - 2 * w0);
  op.add_constexpr("H", s.height);
  op.add_constexpr("W", s.width);
  op.add_constexpr("C", s.channels);
  return op;
}
}  // namespace flagcv

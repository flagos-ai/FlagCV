// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"
namespace flagcv {
namespace {
constexpr const char* m_names[] = {"m0", "m1", "m2", "m3", "m4",
                                   "m5", "m6", "m7", "m8"};
}  // namespace

namespace {
LoweredOp prepare(const GpuMat& src, const GpuMat& dst, Border border) {
  const auto s = to_spec(src, "src"), d = to_spec(dst, "dst");
  require_dense(s);
  require_dense(d);
  if (s.depth != d.depth || s.channels != d.channels || s.depth == Depth::k8S ||
      s.depth == Depth::k32S || s.depth == Depth::k16F || s.width < 2 ||
      s.height < 2 ||
      s.row_stride * s.height > std::numeric_limits<int>::max() ||
      d.row_stride * d.height > std::numeric_limits<int>::max() ||
      images_overlap(src, dst))
    throw std::invalid_argument("unsupported resampling layout or depth");
  if (border != Border::kConstant && border != Border::kReflect101)
    throw std::invalid_argument("unsupported resampling border mode");
  LoweredOp op;
  op.add_image(s);
  op.add_image(d);
  return op;
}
void geometry(LoweredOp& op, Border border) {
  op.add_constexpr("H", op.images[0].height);
  op.add_constexpr("W", op.images[0].width);
  op.add_constexpr("OH", op.images[1].height);
  op.add_constexpr("OW", op.images[1].width);
  op.add_constexpr("C", op.images[0].channels);
  op.add_constexpr("BORDER", border == Border::kReflect101 ? 2 : 0);
}
}  // namespace
LoweredOp lower_warp(const GpuMat& src, const GpuMat& dst,
                     const std::array<double, 9>& m, Border border,
                     bool perspective) {
  auto op = prepare(src, dst, border);
  for (double v : m)
    if (!std::isfinite(v)) throw std::invalid_argument("non-finite matrix");
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5],
               g = m[6], h = m[7], i = m[8];
  std::array<double, 9> inverse = {e * i - f * h, c * h - b * i, b * f - c * e,
                                   f * g - d * i, a * i - c * g, c * d - a * f,
                                   d * h - e * g, b * g - a * h, a * e - b * d};
  const double det = a * inverse[0] + b * inverse[3] + c * inverse[6];
  if (det == 0 || !std::isfinite(det))
    throw std::invalid_argument("singular matrix");
  op.kernel = perspective ? "warp_perspective" : "warp_affine";
  // OpenCV's full-float interpolation consumes float32 coefficients; preserve
  // double coefficients for the table-based and float64 interpolation paths.
  const auto& image = op.images[0];
  const bool float_coordinates =
      (image.depth == Depth::k8U || image.depth == Depth::k16U ||
       image.depth == Depth::k32F) &&
      (image.channels == 1 || image.channels == 3 || image.channels == 4);
  for (int k = 0; k < 9; ++k) {
    if (float_coordinates)
      op.add_scalar(m_names[k], static_cast<float>(inverse[k] / det));
    else
      op.add_scalar(m_names[k], inverse[k] / det);
  }
  geometry(op, border);
  if (perspective) {
    // Match Python's arithmetic-domain predicates. Coefficients remain runtime
    // arguments; these flags only select eligible division implementations.
    bool normal_divisor = true;
    bool normal_linear = dst.width() <= (1 << 24) && dst.height() <= (1 << 24);
    for (double v : inverse) {
      const double magnitude = std::abs(v / det);
      normal_linear =
          normal_linear &&
          (magnitude == 0 || (magnitude >= 0x1p-32 && magnitude <= 0x1p16));
    }
    for (double x : {0.0, double(dst.width() - 1)})
      for (double y : {0.0, double(dst.height() - 1)}) {
        const double divisor =
            (inverse[6] / det) * x + (inverse[7] / det) * y + inverse[8] / det;
        normal_divisor = normal_divisor && divisor >= 0.25 && divisor <= 4.0;
        normal_linear = normal_linear && divisor >= 0.5 && divisor <= 2.0;
      }
    op.add_constexpr("NORMAL_DIVISOR", normal_divisor);
    op.add_constexpr("NORMAL_LINEAR", normal_linear);
  }
  return op;
}
LoweredOp lower_remap(const GpuMat& src, const GpuMat& dst, const GpuMat& x,
                      const GpuMat& y, Border border) {
  auto op = prepare(src, dst, border);
  for (const auto* map : {&x, &y}) {
    auto image = to_spec(*map, map == &x ? "map_x" : "map_y");
    require_dense(image);
    if (image.width != dst.width() || image.height != dst.height() ||
        image.channels != 1 || image.depth != Depth::k32F ||
        images_overlap(*map, dst))
      throw std::invalid_argument("invalid remap coordinates");
    op.add_image(image);
  }
  op.kernel = "remap";
  geometry(op, border);
  return op;
}
}  // namespace flagcv

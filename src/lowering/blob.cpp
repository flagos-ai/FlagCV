// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <flagcv/imgproc.hpp>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"
namespace flagcv {
namespace {
constexpr const char* s_names[] = {"s0", "s1", "s2"};
constexpr const char* m_names[] = {"m0", "m1", "m2"};
constexpr const char* v_names[] = {"v0", "v1", "v2"};
}  // namespace

LoweredOp lower_blob(const GpuMat& src, const GpuMat& dst,
                     const Image2BlobParams& p) {
  const auto s = to_spec(src, "src"), d = to_spec(dst, "dst");
  require_dense(s);
  require_dense(d);
  if (p.batch <= 0 || p.width <= 0 || p.height <= 0 || s.height % p.batch ||
      s.channels != 3 || d.channels != 1 || d.depth != Depth::k32F ||
      d.height != std::int64_t{p.batch} * 3 * p.height || d.width != p.width ||
      s.depth == Depth::k8S || s.depth == Depth::k32S ||
      s.depth == Depth::k16F ||
      s.row_stride * s.height > std::numeric_limits<int>::max() ||
      d.row_stride * d.height > std::numeric_limits<int>::max() ||
      images_overlap(src, dst))
    throw std::invalid_argument("unsupported blob layout or depth");
  const int h = s.height / p.batch;
  int rw = p.width, rh = p.height;
  if (p.letterbox) {
    const float ratio = std::min(float(p.width) / s.width, float(p.height) / h);
    rw = static_cast<int>(s.width * ratio);
    rh = static_cast<int>(h * ratio);
    if (rw < 1 || rh < 1) throw std::invalid_argument("empty letterbox image");
  }
  LoweredOp op;
  op.kernel = "blob_from_images_with_params";
  op.add_image(s);
  op.add_image(d);
  for (const auto& scalar : {p.scale, p.mean, p.value})
    for (double v : scalar)
      if (!std::isfinite(v))
        throw std::invalid_argument("non-finite blob parameter");
  for (int c = 0; c < 3; ++c) op.add_scalar(s_names[c], p.scale[c]);
  for (int c = 0; c < 3; ++c) op.add_scalar(m_names[c], p.mean[c]);
  for (int c = 0; c < 3; ++c)
    op.add_scalar(v_names[c], border_scalar(p.value[c], s.depth));
  op.add_constexpr("N", p.batch);
  op.add_constexpr("H", h);
  op.add_constexpr("W", s.width);
  op.add_constexpr("OH", p.height);
  op.add_constexpr("OW", p.width);
  op.add_constexpr("RH", rh);
  op.add_constexpr("RW", rw);
  op.add_constexpr("TOP", (p.height - rh) / 2);
  op.add_constexpr("LEFT", (p.width - rw) / 2);
  op.add_constexpr("SWAP", p.swap_rb);
  return op;
}
}  // namespace flagcv

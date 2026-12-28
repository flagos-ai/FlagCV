// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "src/lowering/helpers.hpp"
#include "src/lowering/scalar_bits.hpp"

namespace flagcv {
LoweredOp lower_blob(const GpuMat& src, const GpuMat& dst, const Image2BlobParams& params) {
  const auto input = to_spec(src, "src");
  const auto output = to_spec(dst, "dst");
  require_dense(input);
  require_dense(output);
  if (params.batch < 1 || params.batch > input.height || input.height % params.batch ||
      params.width < 1 || params.height < 1 || input.channels != 3 ||
      input.depth == Depth::k8S || input.depth == Depth::k32S || input.depth == Depth::k16F ||
      output.channels != 1 || output.depth != Depth::k32F || output.width != params.width ||
      std::int64_t{params.batch} * params.height > std::numeric_limits<int>::max() / 3 ||
      output.height != params.batch * params.height * 3 || images_overlap(src, dst) ||
      input.row_stride * input.height > std::numeric_limits<int>::max() ||
      output.row_stride * output.height > std::numeric_limits<int>::max())
    throw std::invalid_argument("invalid blob dimensions, type or layout");

  const int src_h = input.height / params.batch;
  int scaled_w = params.width, scaled_h = params.height;
  if (params.letterbox) {
    const auto ratio = std::min(static_cast<float>(params.width) / input.width,
                                static_cast<float>(params.height) / src_h);
    scaled_w = static_cast<int>(input.width * ratio);
    scaled_h = static_cast<int>(src_h * ratio);
    if (scaled_w < 1 || scaled_h < 1) throw std::invalid_argument("empty letterbox content");
  }
  LoweredOp op;
  op.kernel = "blob_from_images_with_params";
  op.images = {input, output};
  op.add_param("src_w", input.width);
  op.add_param("src_h", src_h);
  op.add_param("dst_w", params.width);
  op.add_param("dst_h", params.height);
  op.add_param("scaled_w", scaled_w);
  op.add_param("scaled_h", scaled_h);
  op.add_param("pad_left", (params.width - scaled_w) / 2);
  op.add_param("pad_top", (params.height - scaled_h) / 2);
  add_scalar_words(op, "x_lo", "x_hi", scalar_bits<std::uint64_t>(double(input.width) / scaled_w));
  add_scalar_words(op, "y_lo", "y_hi", scalar_bits<std::uint64_t>(double(src_h) / scaled_h));
  static constexpr const char* names[][3] = {{"s0","s1","s2"},{"m0","m1","m2"},{"v0","v1","v2"}};
  const std::array<const BorderValue*,3> values{&params.scale,&params.mean,&params.value};
  for (std::size_t group = 0; group < values.size(); ++group) {
    for (int c = 0; c < 3; ++c) {
      double value = (*values[group])[c];
      if (!std::isfinite(static_cast<float>(value))) throw std::invalid_argument("non-finite blob parameter");
      if (group == 2 && is_integer(input.depth)) {
        const int low = input.depth == Depth::k16S ? -32768 : 0;
        const int high = input.depth == Depth::k16S ? 32767 : input.depth == Depth::k16U ? 65535 : 255;
        value = std::clamp(cpu_round_i32(value), low, high);
      }
      op.add_fp32_param(names[group][c], static_cast<float>(value));
    }
  }
  op.add_constexpr("PLANES", 3 * params.batch);
  op.add_constexpr("SWAP", params.swap_rb);
  op.add_constexpr("HALF", input.width == 2LL * scaled_w && src_h == 2LL * scaled_h);
  op.add_param("plane_size", std::int64_t{params.width} * params.height);
  return op;
}
}  // namespace flagcv

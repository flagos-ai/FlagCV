// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "src/lowering/helpers.hpp"
#include "src/lowering/scalar_bits.hpp"

namespace flagcv {
LoweredOp lower_in_range(const GpuMat& src, const GpuMat& dst,
                         BorderValue lower, BorderValue upper) {
  const auto input = to_spec(src, "src");
  const auto output = to_spec(dst, "dst");
  require_mask(output, input);
  if (input.channels > 4 || input.depth == Depth::k16F || images_overlap(src, dst))
    throw std::invalid_argument("inRange requires 1-4 supported channels and disjoint input and output");

  LoweredOp op;
  op.kernel = "in_range";
  op.images = {input, output};
  op.add_param("width", input.width);
  op.add_param("height", input.height);
  op.add_param("src_stride", input.row_stride);
  op.add_param("dst_stride", output.row_stride);
  const int kind = is_integer(input.depth) ? 0 : input.depth == Depth::k32F ? 1 : 2;
  static constexpr const char* names[][2] = {
      {"lo0_a", "lo0_b"}, {"lo1_a", "lo1_b"}, {"lo2_a", "lo2_b"}, {"lo3_a", "lo3_b"},
      {"hi0_a", "hi0_b"}, {"hi1_a", "hi1_b"}, {"hi2_a", "hi2_b"}, {"hi3_a", "hi3_b"}};
  for (int i = 0; i < 8; ++i) {
    const double value = i < 4 ? lower[i] : upper[i - 4];
    if (!std::isfinite(value)) throw std::invalid_argument("inRange bounds must be finite");
    std::uint64_t bits;
    if (kind == 0) {
      const auto rounded = std::nearbyint(value);
      const auto bounded = static_cast<std::int64_t>(std::clamp(rounded, -2147483649.0, 2147483648.0));
      bits = scalar_bits<std::uint64_t>(bounded);
    } else if (kind == 1) {
      bits = scalar_bits<std::uint32_t>(static_cast<float>(value));
    } else {
      bits = scalar_bits<std::uint64_t>(value);
    }
    add_scalar_words(op, names[i][0], names[i][1], bits);
  }
  op.add_constexpr("CHANNELS", input.channels);
  op.add_constexpr("KIND", kind);
  return op;
}
}  // namespace flagcv

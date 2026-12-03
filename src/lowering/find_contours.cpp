// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"

namespace flagcv {
namespace {
struct ContourLayout {
  std::size_t labels, masks, metadata, total;
};

ContourLayout contour_layout(int width, int height) {
  const auto pixels = std::int64_t{width} * height;
  if (width < 1 || width > 4096 || height < 1 || pixels > (1 << 24))
    throw std::invalid_argument("contour image extent exceeds supported range");
  const auto groups = ((width + 31) / 32) * std::size_t(height);
  const auto metadata = std::size_t(4) * (pixels + 2);
  return {std::size_t(pixels), groups, metadata,
          (std::size_t(pixels) + groups + metadata) * sizeof(std::int32_t)};
}
}  // namespace

std::size_t contourWorkspaceSize(int width, int height) {
  return contour_layout(width, height).total;
}

std::vector<LoweredOp> lower_contours(const GpuMat& src, const Contours& dst,
                                     ContourWorkspace workspace, ContourMode mode) {
  const auto input = to_spec(src, "src");
  require_dense(input);
  if (input.depth != Depth::k8U || input.channels != 1 ||
      (mode != ContourMode::kExternal && mode != ContourMode::kTree))
    throw std::invalid_argument("findContours requires 8U C1 and external or tree retrieval");
  const auto layout = contour_layout(input.width, input.height);
  const auto start = reinterpret_cast<std::uintptr_t>(workspace.data);
  if (!start || start % 8 || workspace.bytes < layout.total ||
      layout.total > std::numeric_limits<std::uintptr_t>::max() - start)
    throw std::invalid_argument("invalid contour workspace");

  const auto capacity = 4 * std::int64_t{input.width} * input.height;
  const std::array<GpuMat, 4> output{dst.points, dst.offsets, dst.hierarchy, dst.counts};
  const std::array<std::int64_t, 4> sizes{2 * capacity, capacity + 1, 4 * capacity, 4};
  const char* names[] = {"points", "offsets", "hierarchy", "counts"};
  auto scratch = GpuMat(workspace.data, static_cast<int>(layout.total / sizeof(std::int32_t)),
                        1, Depth::k32S, 1);
  if (images_overlap(src, scratch)) throw std::invalid_argument("contour workspace overlaps input");

  auto view = [&](std::size_t word, std::size_t words, const char* name) {
    return to_spec(GpuMat(reinterpret_cast<void*>(start + word * sizeof(std::int32_t)),
                         static_cast<int>(words), 1, Depth::k32S, 1), name);
  };
  const auto labels = view(0, layout.labels, "labels");
  const auto masks = view(layout.labels, layout.masks, "masks");
  const auto meta = view(layout.labels + layout.masks, layout.metadata, "meta");

  LoweredOp candidates, trace;
  candidates.kernel = "contour_candidates";
  candidates.images = {input, labels, masks};
  trace.kernel = "contour_trace";
  trace.images = {labels, masks, meta};
  for (int i = 0; i < 4; ++i) {
    const auto spec = to_spec(output[i], names[i]);
    require_dense(spec);
    if (spec.depth != Depth::k32S || spec.row_stride * spec.height < sizes[i] ||
        images_overlap(src, output[i]) || images_overlap(scratch, output[i]))
      throw std::invalid_argument("invalid contour output or overlap");
    for (int j = 0; j < i; ++j)
      if (images_overlap(output[i], output[j])) throw std::invalid_argument("overlapping contour outputs");
    trace.add_image(spec);
  }
  for (auto* op : {&candidates, &trace}) {
    op->add_param("width", input.width);
    op->add_param("height", input.height);
  }
  const int groups = (input.width + 31) / 32;
  candidates.add_param("groups", groups);
  trace.add_constexpr("groups", groups);
  trace.add_constexpr("TREE", mode == ContourMode::kTree);
  int row_block = 1;
  while (row_block < input.width) row_block *= 2;
  trace.add_constexpr("ROW_BLOCK", row_block);
  return {std::move(candidates), std::move(trace)};
}
}  // namespace flagcv

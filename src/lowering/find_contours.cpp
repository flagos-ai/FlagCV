// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <flagcv/imgproc.hpp>
#include <limits>

#include "src/lowering/helpers.hpp"
#include "src/lowering/lowering.hpp"

namespace flagcv {
std::size_t contourWorkspaceSize(int width, int height) {
  const auto pixels = 1LL * width * height;
  // The scan kernels support at most three levels of 1024 entries.
  if (width <= 0 || height <= 0 || pixels > (1LL << 28))
    throw std::invalid_argument("unsupported contour extent");
  const auto m = 4 * pixels;
  auto aligned = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
  std::size_t total =
      13 * aligned(m * 4) + aligned((m + 1) * 4) + aligned(4) + aligned(m * 8);
  for (std::size_t bytes : {4, 8}) {
    std::size_t size = m;
    while (true) {
      const auto chunks = (size + 1023) / 1024;
      total += aligned(size * bytes) + aligned(chunks * bytes);
      if (chunks == 1) break;
      size = chunks;
    }
  }
  return total;
}
void validate_contours(const GpuMat& src, const Contours& dst, Workspace work,
                       ContourMode mode) {
  const auto s = to_spec(src, "src");
  require_dense(s);
  if (s.depth != Depth::k8U || s.channels != 1 ||
      (mode != ContourMode::kExternal && mode != ContourMode::kTree))
    throw std::invalid_argument("unsupported contour input or mode");
  const auto required = contourWorkspaceSize(s.width, s.height);
  if (!work.data || reinterpret_cast<std::uintptr_t>(work.data) % 8 ||
      work.bytes < required)
    throw std::invalid_argument("contour workspace too small or misaligned");
  const auto m = 4LL * s.width * s.height;
  std::array<GpuMat, 4> outputs = {dst.points, dst.offsets, dst.hierarchy,
                                   dst.counts};
  std::array<std::int64_t, 4> capacities = {m * 2, m + 1, m * 4, 4};
  const auto wb = reinterpret_cast<std::uintptr_t>(work.data);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto d = to_spec(outputs[i], "contour output");
    require_dense(d);
    if (d.depth != Depth::k32S || d.row_stride * d.height < capacities[i] ||
        images_overlap(src, outputs[i]))
      throw std::invalid_argument("invalid contour output buffer");
    for (std::size_t j = 0; j < i; ++j)
      if (images_overlap(outputs[i], outputs[j]))
        throw std::invalid_argument("overlapping contour outputs");
    auto begin = reinterpret_cast<std::uintptr_t>(outputs[i].data());
    if (begin < wb + required && wb < begin + d.row_stride * d.height * 4)
      throw std::invalid_argument("workspace overlaps contour output");
  }
  auto begin = reinterpret_cast<std::uintptr_t>(src.data());
  if (begin < wb + required && wb < begin + s.row_stride * s.height)
    throw std::invalid_argument("workspace overlaps contour input");
}
std::vector<LoweredLaunch> lower_contours(const GpuMat& src,
                                          const Contours& dst,
                                          Workspace workspace,
                                          ContourMode mode) {
  validate_contours(src, dst, workspace, mode);
  std::vector<LoweredLaunch> launches;
  const int h = src.height(), w = src.width(), m = 4 * h * w;
  std::size_t offset = 0;
  auto take = [&](int size, bool wide = false) {
    auto ptr = static_cast<char*>(workspace.data) + offset;
    offset += (std::size_t(size) * (wide ? 8 : 4) + 255) / 256 * 256;
    // Wide scan buffers contain packed int64 data; JIT entry points cast their
    // eight-byte pointer views to int64 before invoking the shared kernels.
    return GpuMat(ptr, size, 1, wide ? Depth::k64F : Depth::k32S, 1);
  };
  auto flags = take(m), following = take(m), originals = take(m),
       successor = take(m), predecessor = take(m);
  auto jump0 = take(m), jump1 = take(m), label0 = take(m), label1 = take(m);
  auto areas = take(m), lengths = take(m), parents = take(m), keep = take(m);
  auto heads = take(m + 1), constant = take(1), packed = take(m, true);
  using Stage = std::pair<GpuMat, GpuMat>;
  auto scan_storage = [&](bool wide) {
    std::vector<Stage> stages;
    int size = m;
    while (true) {
      int chunks = (size + 1023) / 1024;
      stages.emplace_back(take(size, wide), take(chunks, wide));
      if (chunks == 1) break;
      size = chunks;
    }
    return stages;
  };
  auto edges = scan_storage(false), roots_scan = scan_storage(true);
  using Operand = std::pair<const char*, GpuMat>;
  using Param = std::pair<const char*, std::int64_t>;
  auto run = [&](const char* stage, std::initializer_list<Operand> operands,
                 std::initializer_list<Param> params, int grid) {
    LoweredOp op;
    op.kernel = std::string("contour_") + stage;
    std::vector<void*> pointers;
    for (const auto& operand : operands) {
      op.add_image(to_spec(operand.second, operand.first));
      pointers.push_back(operand.second.data());
    }
    for (const auto& param : params)
      op.add_constexpr(param.first, param.second);
    op.add_constexpr("GRID", grid);
    launches.push_back({std::move(op), std::move(pointers)});
  };
  auto scan = [&](GpuMat values, GpuMat count,
                  const std::vector<Stage>& stages) {
    int divisor = 1;
    for (const auto& stage : stages) {
      run("scan_stage",
          {{"values", values},
           {"prefix", stage.first},
           {"totals", stage.second},
           {"count", count}},
          {{"DIV", divisor}}, std::min(256, stage.second.width()));
      values = stage.second;
      divisor *= 1024;
    }
    std::array<GpuMat, 4> out;
    for (int i = 0; i < 3; ++i)
      out[i] = stages[std::min(std::size_t(i), stages.size() - 1)].first;
    out[3] = stages.back().second;
    return out;
  };
  const int grid = std::min(256, (m + 255) / 256),
            levels = static_cast<int>(edges.size());
  int rounds = 0;
  for (int remaining = m - 1; remaining; remaining >>= 2) ++rounds;
  run("init_count", {{"count", constant}}, {{"M", m}}, 1);
  run("boundaries", {{"src", src}, {"flags", flags}, {"following", following}},
      {{"H", h}, {"W", w}}, (m + 255) / 256);
  auto p = scan(flags, constant, edges);
  auto count = p[3];
  run("pack",
      {{"flags", flags},
       {"rank", p[0]},
       {"p1", p[1]},
       {"p2", p[2]},
       {"originals", originals}},
      {{"M", m}, {"LEVELS", levels}, {"SCAN", 1024}}, (m + 255) / 256);
  run("links",
      {{"originals", originals},
       {"following", following},
       {"rank", p[0]},
       {"successor", successor},
       {"predecessor", predecessor},
       {"jump", jump0},
       {"labels", label0},
       {"areas", areas},
       {"lengths", lengths},
       {"count", count}},
      {}, grid);
  for (int i = 0; i < rounds; ++i) {
    run("jump_min",
        {{"jump_in", jump0},
         {"label_in", label0},
         {"jump_out", jump1},
         {"label_out", label1},
         {"count", count}},
        {{"FANOUT", 4}}, grid);
    std::swap(jump0, jump1);
    std::swap(label0, label1);
  }
  auto roots = label0;
  run("vertices",
      {{"originals", originals},
       {"successor", successor},
       {"predecessor", predecessor},
       {"roots", roots},
       {"keep", keep},
       {"lengths", lengths},
       {"areas", areas},
       {"count", count}},
      {{"W", w}}, grid);
  run("parents",
      {{"src", src},
       {"originals", originals},
       {"rank", p[0]},
       {"roots", roots},
       {"lengths", lengths},
       {"areas", areas},
       {"parents", parents},
       {"count", count}},
      {{"H", h}, {"W", w}}, 256);
  auto distance0 = label1, distance1 = flags;
  const bool external = mode == ContourMode::kExternal;
  run("prepare_output",
      {{"roots", roots},
       {"lengths", lengths},
       {"areas", areas},
       {"parents", parents},
       {"keep", keep},
       {"predecessor", predecessor},
       {"packed", packed},
       {"jump", jump0},
       {"distance", distance0},
       {"count", count}},
      {{"EXTERNAL", external}}, grid);
  auto q = scan(packed, count, roots_scan);
  for (int i = 0; i < rounds; ++i) {
    run("jump_sum",
        {{"jump_in", jump0},
         {"distance_in", distance0},
         {"jump_out", jump1},
         {"distance_out", distance1},
         {"count", count}},
        {{"FANOUT", 4}}, grid);
    std::swap(jump0, jump1);
    std::swap(distance0, distance1);
  }
  run("emit",
      {{"originals", originals},
       {"roots", roots},
       {"lengths", lengths},
       {"areas", areas},
       {"parents", parents},
       {"keep", keep},
       {"distance", distance0},
       {"prefix0", q[0]},
       {"prefix1", q[1]},
       {"prefix2", q[2]},
       {"total", q[3]},
       {"points", dst.points},
       {"offsets", dst.offsets},
       {"hierarchy", dst.hierarchy},
       {"child_heads", heads},
       {"counts", dst.counts},
       {"active_count", count}},
      {{"W", w}, {"EXTERNAL", external}, {"LEVELS", levels}, {"SCAN", 1024}},
      grid);
  run("siblings",
      {{"hierarchy", dst.hierarchy},
       {"child_heads", heads},
       {"heads", heads},
       {"counts", dst.counts}},
      {}, grid);
  run("finish_hierarchy",
      {{"hierarchy", dst.hierarchy},
       {"child_heads", heads},
       {"counts", dst.counts}},
      {}, grid);
  return launches;
}
}  // namespace flagcv

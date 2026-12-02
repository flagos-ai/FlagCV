// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// Compare contour vertices and hierarchy independently of contour numbering.

#pragma once
#include <algorithm>
#include <flagcv/imgproc.hpp>
#include <map>
#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flagcv_test {
struct ContourBuffers {
  cv::cuda::GpuMat points, offsets, hierarchy, counts, scratch;
  flagcv::Contours output;
  flagcv::Workspace workspace;

  ContourBuffers(int width, int height) {
    int m = 4 * width * height;
    cv::cuda::createContinuous(m, 2, CV_32S, points);
    cv::cuda::createContinuous(1, m + 1, CV_32S, offsets);
    cv::cuda::createContinuous(m, 4, CV_32S, hierarchy);
    cv::cuda::createContinuous(1, 4, CV_32S, counts);
    auto bytes = flagcv::contourWorkspaceSize(width, height);
    scratch.create(static_cast<int>((bytes + 4095) / 4096), 4096, CV_8U);
    auto view = [](const cv::cuda::GpuMat& image) {
      return flagcv::GpuMat(image.data, image.cols, image.rows,
                            flagcv::Depth::k32S, 1, image.step);
    };
    output = {view(points), view(offsets), view(hierarchy), view(counts)};
    workspace = {scratch.data, bytes};
  }
};
inline void compare_contour_data(
    const cv::Mat& actual_points, const cv::Mat& offsets,
    const cv::Mat& hierarchy,
    const std::vector<std::vector<cv::Point>>& expected,
    const std::vector<cv::Vec4i>& expected_hierarchy) {
  const int n = static_cast<int>(expected.size());
  if (hierarchy.rows != n || expected_hierarchy.size() != expected.size() ||
      offsets.total() != expected.size() + 1)
    throw std::runtime_error("invalid contour buffer sizes");
  using Curve = std::vector<std::pair<int, int>>;
  auto canonical = [](Curve curve) {
    if (curve.empty()) return curve;
    const auto first = *std::min_element(curve.begin(), curve.end());
    Curve best;
    for (std::size_t i = 0; i < curve.size(); ++i) {
      if (curve[i] != first) continue;
      Curve rotated = curve;
      std::rotate(rotated.begin(), rotated.begin() + i, rotated.end());
      if (best.empty() || rotated < best) best = std::move(rotated);
    }
    return best;
  };
  std::vector<Curve> a, b;
  if (offsets.at<int>(0) != 0 || offsets.at<int>(n) != actual_points.rows)
    throw std::runtime_error("invalid contour offsets");
  for (int c = 0; c < n; ++c) {
    int begin = offsets.at<int>(c), end = offsets.at<int>(c + 1);
    if (begin < 0 || end <= begin || end > actual_points.rows)
      throw std::runtime_error("invalid contour span");
    Curve curve;
    for (int i = begin; i < end; ++i)
      curve.emplace_back(actual_points.at<int>(i, 0),
                         actual_points.at<int>(i, 1));
    a.push_back(canonical(curve));
    for (int axis = 0; axis < 4; ++axis)
      if (hierarchy.at<int>(c, axis) < -1 || hierarchy.at<int>(c, axis) >= n)
        throw std::runtime_error("invalid contour hierarchy index");
  }
  std::vector<std::vector<int>> children(n + 1);
  for (int c = 0; c < n; ++c) {
    const int parent = hierarchy.at<int>(c, 3);
    children[parent + 1].push_back(c);
    for (int axis = 0; axis < 2; ++axis) {
      int sibling = hierarchy.at<int>(c, axis);
      if (sibling < -1 || sibling >= n ||
          (sibling >= 0 && (hierarchy.at<int>(sibling, 1 - axis) != c ||
                            hierarchy.at<int>(sibling, 3) != parent)))
        throw std::runtime_error("invalid contour sibling link");
    }
  }
  for (int parent = -1; parent < n; ++parent) {
    const auto& siblings = children[parent + 1];
    int head = -1, heads = 0;
    for (int c : siblings) {
      if (hierarchy.at<int>(c, 1) == -1) {
        head = c;
        ++heads;
      }
    }
    if (heads != (siblings.empty() ? 0 : 1) ||
        (parent >= 0 && hierarchy.at<int>(parent, 2) != head))
      throw std::runtime_error("invalid contour sibling head or child link");
    std::size_t visited = 0;
    for (int c = head; c != -1 && visited <= siblings.size();
         c = hierarchy.at<int>(c, 0))
      ++visited;
    if (visited != siblings.size())
      throw std::runtime_error("disconnected or cyclic contour sibling chain");
  }
  for (const auto& curve : expected) {
    Curve converted;
    for (auto point : curve) converted.emplace_back(point.x, point.y);
    b.push_back(canonical(converted));
  }
  std::map<Curve, int> expected_index;
  for (int c = 0; c < n; ++c) expected_index.emplace(b[c], c);
  std::vector<int> indexes(n), seen(n, 0);
  for (int c = 0; c < n; ++c) {
    auto it = expected_index.find(a[c]);
    if (it == expected_index.end() || seen[it->second]++)
      throw std::runtime_error("contour vertices differ");
    indexes[c] = it->second;
  }
  for (int c = 0; c < n; ++c) {
    int parent = hierarchy.at<int>(c, 3);
    if ((parent < 0 ? -1 : indexes[parent]) !=
        expected_hierarchy[indexes[c]][3])
      throw std::runtime_error("contour parent differs");
  }
}

inline void compare_contours(
    ContourBuffers& output, const std::vector<std::vector<cv::Point>>& expected,
    const std::vector<cv::Vec4i>& expected_hierarchy,
    cv::cuda::Stream& stream) {
  cv::Mat counts;
  output.counts.download(counts, stream);
  stream.waitForCompletion();
  int n = counts.at<int>(0), points = counts.at<int>(1);
  if (n != static_cast<int>(expected.size()) || points < 0 ||
      points > output.points.rows)
    throw std::runtime_error("invalid contour counts");
  cv::Mat actual_points, offsets, hierarchy;
  output.offsets.colRange(0, n + 1).download(offsets, stream);
  if (points) output.points.rowRange(0, points).download(actual_points, stream);
  if (n) output.hierarchy.rowRange(0, n).download(hierarchy, stream);
  stream.waitForCompletion();
  compare_contour_data(actual_points, offsets, hierarchy, expected,
                       expected_hierarchy);
}
}  // namespace flagcv_test

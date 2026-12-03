// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/core.hpp>
#include <flagcv/imgproc.hpp>

#include "src/runtime/runtime.hpp"

namespace flagcv {

void copyMakeBorder(const GpuMat& src,
                    const GpuMat& dst,
                    BorderExtents padding,
                    Border border,
                    const BorderValue& value,
                    const BorderParent* parent,
                    Stream stream) {
  copyMakeBorder(detail::currentHandle(), src, dst, padding, border, value, parent, stream);
}

void warpAffine(const GpuMat& src,
                const GpuMat& dst,
                const AffineMatrix& matrix,
                Interpolation interpolation,
                Border border,
                const BorderValue& border_value,
                bool inverse_map,
                Stream stream) {
  warpAffine(detail::currentHandle(), src, dst, matrix, interpolation, border, border_value, inverse_map, stream);
}

void warpPerspective(const GpuMat& src,
                     const GpuMat& dst,
                     const PerspectiveMatrix& matrix,
                     Interpolation interpolation,
                     Border border,
                     const BorderValue& border_value,
                     bool inverse_map,
                     Stream stream) {
  warpPerspective(detail::currentHandle(), src, dst, matrix, interpolation, border, border_value, inverse_map, stream);
}

void remap(const GpuMat& src,
           const GpuMat& dst,
           const GpuMat& map1,
           const GpuMat& map2,
           Interpolation interpolation,
           Border border,
           const BorderValue& border_value,
           bool relative_map,
           Stream stream) {
  remap(detail::currentHandle(), src, dst, map1, map2, interpolation, border, border_value, relative_map, stream);
}

void resize(const GpuMat& src,
            const GpuMat& dst,
            const ResizePlan& plan,
            DeviceWorkspace workspace,
            Stream stream) {
  resize(detail::currentHandle(), src, dst, plan, workspace, stream);
}

void resizeBatch(const GpuMat& src,
                 const GpuMat& dst,
                 int count,
                 std::int64_t src_batch_pitch,
                 std::int64_t dst_batch_pitch,
                 const ResizePlan& plan,
                 DeviceWorkspace workspace,
                 Stream stream) {
  resizeBatch(detail::currentHandle(), src, dst, count, src_batch_pitch, dst_batch_pitch, plan, workspace, stream);
}

void cvtColor(const GpuMat& src,
              const GpuMat& dst,
              int code,
              DeviceWorkspace workspace,
              Stream stream) {
  cvtColor(detail::currentHandle(), src, dst, code, workspace, stream);
}

double threshold(const GpuMat& src,
                 const GpuMat& dst,
                 double cutoff,
                 double maxval,
                 ThresholdMode mode,
                 bool dry_run,
                 Stream stream) {
  return threshold(detail::currentHandle(), src, dst, cutoff, maxval, mode, dry_run, stream);
}

void thresholdAuto(const GpuMat& src,
                   const GpuMat& dst,
                   double maxval,
                   ThresholdMode mode,
                   AutomaticThreshold method,
                   ThresholdScratch scratch,
                   bool dry_run,
                   Stream stream) {
  thresholdAuto(detail::currentHandle(), src, dst, maxval, mode, method, scratch, dry_run, stream);
}

double thresholdAutoHost(const GpuMat& src,
                         const GpuMat& dst,
                         double maxval,
                         ThresholdMode mode,
                         AutomaticThreshold method,
                         ThresholdScratch scratch,
                         bool dry_run,
                         Stream stream) {
  return thresholdAutoHost(detail::currentHandle(), src, dst, maxval, mode, method, scratch, dry_run, stream);
}

void GaussianBlur(const GpuMat& src,
                  const GpuMat& dst,
                  const GaussianPlan& plan,
                  DeviceWorkspace workspace,
                  Stream stream) {
  GaussianBlur(detail::currentHandle(), src, dst, plan, workspace, stream);
}

void GaussianBlur(const GpuMat& src,
                  const GpuMat& dst,
                  const GaussianPlan& plan,
                  DeviceWorkspace workspace,
                  const GpuMat& scratch,
                  Stream stream) {
  GaussianBlur(detail::currentHandle(), src, dst, plan, workspace, scratch, stream);
}

void filter2D(const GpuMat& src,
              const GpuMat& dst,
              const Filter2DPlan& plan,
              DeviceWorkspace workspace,
              Stream stream) {
  filter2D(detail::currentHandle(), src, dst, plan, workspace, stream);
}

void inRange(const GpuMat& src, BorderValue lower, BorderValue upper,
             const GpuMat& dst, Stream stream) {
  inRange(detail::currentHandle(), src, lower, upper, dst, stream);
}

void findContours(const GpuMat& src, const Contours& dst, ContourWorkspace workspace,
                  ContourMode mode, Stream stream) {
  findContours(detail::currentHandle(), src, dst, workspace, mode, stream);
}

void blobFromImagesWithParams(const GpuMat& images, const GpuMat& dst,
                              const Image2BlobParams& params, Stream stream) {
  blobFromImagesWithParams(detail::currentHandle(), images, dst, params, stream);
}

}  // namespace flagcv

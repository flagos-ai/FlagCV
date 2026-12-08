// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

// CUDA capability rejection classification and baseline-selection metadata.

#pragma once
#include <algorithm>
#include <cctype>
#include <opencv2/core.hpp>
#include <string>

namespace flagcv_baseline {
struct Selection {
  bool cuda;
  std::string reason;
  std::string detail;
  int error_code = 0;

  std::string json(const std::string& case_id) const {
    cv::FileStorage out("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                                cv::FileStorage::FORMAT_JSON);
    out << "case_id" << case_id << "backend" << (cuda ? "cuda" : "cpu")
        << "reason" << reason << "detail" << detail << "opencv_version"
        << CV_VERSION << "error_code" << error_code;
    auto result = out.releaseAndGetString();
    result.erase(std::remove(result.begin(), result.end(), '\n'), result.end());
    return result;
  }
};

inline std::string without_spaces(std::string value) {
  value.erase(std::remove_if(value.begin(), value.end(),
                             [](unsigned char c) { return std::isspace(c); }),
              value.end());
  return value;
}

// Recognize actual capability checks, not every OpenCV assertion failure.
// Paths are matched by suffix so installation/build directories do not matter.
// An unfamiliar error or a changed upstream check must fail visibly.
inline bool unsupported_cuda(const std::string& op,
                             const cv::Exception& error) {
  const auto from = [&](const std::string& suffix) {
    return error.file.size() >= suffix.size() &&
           error.file.compare(error.file.size() - suffix.size(), suffix.size(),
                              suffix) == 0;
  };
  const bool resize = op == "resize" && from("/cudawarping/src/resize.cpp");
  const bool warp = (op == "warp_affine" || op == "warp_perspective") &&
                    from("/cudawarping/src/warp.cpp");
  const bool remap = op == "remap" && from("/cudawarping/src/remap.cpp");
  const bool border = op == "copy_make_border" &&
                      from("/cudaarithm/src/cuda/copy_make_border.cu");
  const bool gaussian =
      op == "gaussian_blur" && from("/cudafilters/src/filtering.cpp");
  if (error.code == cv::Error::StsUnsupportedFormat) {
    return ((resize || border) &&
            error.err ==
                "Unsupported combination of source and destination types") ||
           (remap && error.err == "Unsupported input type");
  }
  if (error.code != cv::Error::StsAssert) return false;
  const auto check = without_spaces(error.err);
  if (op == "flip" && from("/cudaarithm/src/core.cpp"))
    return check ==
           "src.depth()==CV_8U||src.depth()==CV_16U||src.depth()==CV_32S||src."
           "depth()==CV_32F";
  if ((op == "add" || op == "subtract" || op == "multiply" ||
       op == "bitwise_and" || op == "bitwise_not") &&
      from("/cudaarithm/src/element_operations.cpp"))
    return check == "sdepth<=CV_64F&&ddepth<=CV_64F";
  if (resize || warp || remap) {
    const bool interpolation = check ==
                               "interpolation==INTER_NEAREST||interpolation=="
                               "INTER_LINEAR||interpolation==INTER_CUBIC";
    return check == "src.depth()<=CV_32F&&src.channels()<=4" || interpolation ||
           (resize && check ==
                          "interpolation==INTER_NEAREST||interpolation==INTER_"
                          "LINEAR||interpolation==INTER_CUBIC||interpolation=="
                          "INTER_AREA") ||
           (resize &&
            check ==
                "interpolation==INTER_NEAREST||interpolation==INTER_LINEAR||"
                "interpolation==INTER_CUBIC||interpolation==INTER_AREA||"
                "interpolation==INTER_LANCZOS4") ||
           (warp && check == "func!=0");
  }
  if (border) return check == "depth<=CV_32F&&cn<=4";
  if (gaussian)
    return check == "sdepth<=CV_64F&&cn<=4" || check == "rowFilter_!=0" ||
           check == "columnFilter_!=0" ||
           check ==
               "rowKernel_.empty()||(rowKernel_.cols>0&&rowKernel_.cols<=32)" ||
           check ==
               "columnKernel_.empty()||(columnKernel_.cols>0&&columnKernel_."
               "cols<=32)";
  return false;
}
}  // namespace flagcv_baseline

// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_case.hpp"

int main() {
  const int status = flagcv_test::for_each_image(
      "threshold", [](flagcv_test::ImageCase& item) {
        for (int mode : {cv::THRESH_BINARY, cv::THRESH_TRUNC}) {
          item.reference.threshold_mode = mode;
          for (const auto& values : {std::pair<double, double>{-0.5, 255.5},
                                     {0.5, 1.25},
                                     {127.9, 40000.0}}) {
            item.reference.threshold_value = values.first;
            item.reference.maxval = values.second;
            item.reference.run_cpu();
            item.run();
            item.check();
          }
        }
      });
  if (status) return status;
  try {
    flagcv::Handle handle;
    for (const std::string op :
         {"copy_make_border", "blob_from_images_with_params"}) {
      for (const std::string dtype :
           {"uint8", "uint16", "int16", "float32", "float64"}) {
        const std::string params =
            op == "copy_make_border"
                ? R"({"top":2,"bottom":2,"left":2,"right":2,"border":"constant",
                   "value":[2.5,1.75,-1.75,0]})"
                : R"({"batch":1,"dsize":[8,8],"padding":"letterbox","swap_rb":true,
                   "scale":[1,1,1,1],"mean":[0,0,0,0],"value":[2.5,1.75,-1.75,0]})";
        const std::string text =
            "{\"op\":\"" + op + "\",\"case_id\":\"scalars/" + op + "/" + dtype +
            "\",\"shape\":[4,8],\"channels\":3,\"dtype\":\"" + dtype +
            "\",\"params\":" + params + "}";
        flagcv_test::ImageCase item(text, handle);
        for (const auto& value : {cv::Scalar(2.5, 1.75, -1.75, 0),
                                  cv::Scalar(300, 70000, -40000, 0)}) {
          item.reference.value = value;
          item.reference.blob.borderValue = value;
          item.reference.run_cpu();
          item.run();
          item.check();
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

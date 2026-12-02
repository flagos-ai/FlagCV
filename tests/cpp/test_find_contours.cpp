// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "common/image_test.hpp"

int main() {
  if (flagcv_test::test_images("find_contours")) return 1;
  try {
    flagcv::Handle handle;
    flagcv_test::ImageCase item(R"({"op":"find_contours","case_id":"nested",
      "shape":[32,32],"channels":1,"dtype":"uint8",
      "params":{"mode":"tree","method":"simple"}})",
                                handle);
    for (int mode : {cv::RETR_EXTERNAL, cv::RETR_TREE}) {
      item.reference.contour_mode = mode;
      for (bool empty : {false, true}) {
        auto& image = item.reference.src;
        image.setTo(0);
        if (!empty) {
          image(cv::Rect(1, 1, 20, 20)).setTo(255);
          image(cv::Rect(4, 4, 14, 14)).setTo(0);
          image(cv::Rect(7, 7, 8, 8)).setTo(255);
          image(cv::Rect(25, 25, 4, 4)).setTo(255);
        }
        item.reference.run_cpu();
        item.source.upload(item.input, item.stream);
        item.run();
        item.check();
        if (!empty) {
          // Breaking a root sibling link must fail the same checker used by
          // correctness tests, even when all vertices remain correct.
          cv::Mat broken;
          item.contours->hierarchy.download(broken, item.stream);
          item.stream.waitForCompletion();
          for (int i = 0; i < static_cast<int>(item.reference.contours.size());
               ++i)
            if (broken.at<int>(i, 3) == -1)
              broken.at<int>(i, 0) = broken.at<int>(i, 1) = -1;
          item.contours->hierarchy.upload(broken, item.stream);
          bool rejected = false;
          try {
            item.check();
          } catch (const std::runtime_error&) {
            rejected = true;
          }
          if (!rejected) throw std::runtime_error("broken root chain accepted");
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

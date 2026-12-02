# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenCV C++ CPU references for image-operator Python signatures."""

import json
from reference.opencv_cpu import ImageReference


def reference(src, dst, case, *extra):
    import torch

    maps = extra if case["op"] == "remap" else ()
    with ImageReference(case, src, maps) as ref:
        ref.run()
        if case["op"] != "find_contours":
            dst.copy_(ref.output(dst))
        else:
            summary = json.loads(ref.lib.flagcv_reference_summary(ref.context))
            count, points = summary["contours"], summary["points"]
            host_points = torch.empty((points, 2), dtype=torch.int32)
            offsets = torch.empty(count + 1, dtype=torch.int32)
            hierarchy = torch.empty((count, 4), dtype=torch.int32)
            ref.check(
                ref.lib.flagcv_reference_copy_contours(
                    ref.context,
                    host_points.data_ptr(),
                    offsets.data_ptr(),
                    hierarchy.data_ptr(),
                    points,
                    count,
                )
            )
            dst.points[:points].copy_(host_points)
            dst.offsets[: count + 1].copy_(offsets)
            dst.hierarchy[:count].copy_(hierarchy)
            dst.counts.copy_(torch.tensor([count, points, 0, 0], dtype=torch.int32))
    return dst

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional in_range benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "in_range"
TIMING_CASES = tuple(
    item
    for shape in SHAPES
    for item in (
        case(
            OP_NAME, "bgr_box", shape, lower=[20, 40, 60, 0], upper=[180, 200, 220, 0]
        ),
        case(
            OP_NAME,
            "depth_interval",
            shape,
            "float32",
            1,
            lower=[0.25, 0, 0, 0],
            upper=[0.75, 0, 0, 0],
        ),
    )
)

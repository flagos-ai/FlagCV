# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional find_contours benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "find_contours"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        "uint8",
        1,
        mode=mode,
        method="simple",
        input_pattern=pattern,
    )
    for shape in SHAPES
    for profile, pattern, mode in (
        ("rectangles_external", "rectangles", "external"),
        ("nested_tree", "nested_rectangles", "tree"),
        ("textured_external", "thresholded_ramp", "external"),
    )
)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional cvt_color benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "cvt_color"
TIMING_CASES = tuple(
    item
    for shape in SHAPES
    for item in (
        *(
            case(OP_NAME, code.lower(), shape, code=code)
            for code in ("BGR2RGB", "BGR2GRAY", "BGR2HSV")
        ),
        case(OP_NAME, "bgr2gray_f32", shape, "float32", code="BGR2GRAY"),
    )
)

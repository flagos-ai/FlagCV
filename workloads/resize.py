# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional resize benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "resize"
TIMING_CASES = tuple(
    item
    for h, w in SHAPES
    for item in (
        case(
            OP_NAME,
            "linear_half",
            (h, w),
            dsize=[w // 2, h // 2],
            interpolation="linear",
        ),
        case(
            OP_NAME, "linear_model640", (h, w), dsize=[640, 640], interpolation="linear"
        ),
        case(
            OP_NAME, "area_half", (h, w), dsize=[w // 2, h // 2], interpolation="area"
        ),
        case(
            OP_NAME,
            "nearest_half",
            (h, w),
            channels=1,
            dsize=[w // 2, h // 2],
            interpolation="nearest",
        ),
        case(
            OP_NAME,
            "linear_half_f32",
            (h, w),
            "float32",
            1,
            dsize=[w // 2, h // 2],
            interpolation="linear",
        ),
    )
)

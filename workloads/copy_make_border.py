# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional copy_make_border benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "copy_make_border"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        dtype,
        channels,
        top=32,
        bottom=32,
        left=32,
        right=32,
        border=border,
        value=[114, 114, 114, 0],
    )
    for shape in SHAPES
    for profile, dtype, channels, border in (
        ("constant32", "uint8", 3, "constant"),
        ("reflect101_32", "uint8", 3, "reflect101"),
        ("constant32_f32", "float32", 1, "constant"),
    )
)

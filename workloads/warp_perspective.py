# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional warp_perspective benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "warp_perspective"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        dtype,
        channels,
        interpolation="linear",
        border="constant",
        value=[0] * 4,
        matrix=[1.0, 0.02, 5.0, -0.01, 1.0, 3.0, 0.03 / shape[1], 0.02 / shape[0], 1.0],
    )
    for shape in SHAPES
    for profile, dtype, channels in (
        ("perspective", "uint8", 3),
        ("perspective_f32", "float32", 1),
    )
)

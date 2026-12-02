# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional warp_affine benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "warp_affine"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        dtype,
        channels,
        angle_degrees=10.0,
        translate=[5.0, -3.0],
        interpolation="linear",
        border="constant",
        value=[0] * 4,
    )
    for shape in SHAPES
    for profile, dtype, channels in (
        ("rotate10", "uint8", 3),
        ("rotate10_f32", "float32", 1),
    )
)

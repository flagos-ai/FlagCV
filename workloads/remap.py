# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional remap benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "remap"
TIMING_CASES = tuple(
    case(
        OP_NAME,
        profile,
        shape,
        dtype,
        channels,
        interpolation="linear",
        border="reflect101",
        map_pattern="sinusoidal",
        value=[0] * 4,
    )
    for shape in SHAPES
    for profile, dtype, channels in (
        ("dense_warp", "uint8", 3),
        ("dense_warp_f32", "float32", 1),
    )
)

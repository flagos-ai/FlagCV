# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional threshold benchmark profiles.

The dtype-by-size acceptance cases are defined in image_cases.py."""

from ._image_workload_utils import SHAPES, case, case_id, describe, make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "threshold"
TIMING_CASES = tuple(
    case(OP_NAME, profile, shape, dtype, 1, mode=mode, thresh=thresh, maxval=maxval)
    for shape in SHAPES
    for profile, dtype, mode, thresh, maxval in (
        ("binary", "uint8", "binary", 127.0, 255.0),
        ("trunc", "uint8", "trunc", 127.0, 255.0),
        ("binary_f32", "float32", "binary", 0.5, 1.0),
    )
)

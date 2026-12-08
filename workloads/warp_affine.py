# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for warp_affine."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "warp_affine"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    return (
        case(
            OP_NAME,
            "rotate10",
            shape,
            dtype,
            angle_degrees=10.0,
            translate=[5.0, -3.0],
            interpolation="linear",
            border="constant",
            value=[0] * 4,
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

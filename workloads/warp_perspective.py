# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for warp_perspective."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "warp_perspective"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    h, w = shape
    return (
        case(
            OP_NAME,
            "perspective",
            shape,
            dtype,
            interpolation="linear",
            border="constant",
            value=[0] * 4,
            matrix=[1.0, 0.02, 5.0, -0.01, 1.0, 3.0, 0.03 / w, 0.02 / h, 1.0],
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

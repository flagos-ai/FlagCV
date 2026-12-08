# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for find_contours."""

from ._image_workload_utils import case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "find_contours"
DTYPES = ("uint8",)


def profiles(shape, dtype):
    return (
        case(
            OP_NAME,
            "rectangles_external",
            shape,
            dtype,
            1,
            mode="external",
            method="simple",
            input_pattern="rectangles",
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

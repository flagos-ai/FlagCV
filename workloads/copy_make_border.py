# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for copy_make_border."""

from ._image_workload_utils import DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "copy_make_border"
DTYPES = tuple(DEPTHS)


def profiles(shape, dtype):
    return (
        case(
            OP_NAME,
            "constant32",
            shape,
            dtype,
            top=32,
            bottom=32,
            left=32,
            right=32,
            border="constant",
            value=[114, 114, 114, 0],
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

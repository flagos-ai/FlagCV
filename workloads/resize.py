# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for resize."""

from ._image_workload_utils import (
    DEPTHS,
    COMMON_DEPTHS,
    case,
    case_id,
    describe,
    matrix,
)
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "resize"
DTYPES = tuple(DEPTHS)


def profiles(shape, dtype):
    h, w = shape
    linear = dtype in COMMON_DEPTHS
    mode = "linear" if linear else "nearest"
    return (
        case(
            OP_NAME,
            mode + "_half",
            shape,
            dtype,
            3 if linear else 1,
            dsize=[w // 2, h // 2],
            interpolation=mode,
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

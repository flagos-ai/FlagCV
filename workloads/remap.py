# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for remap."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "remap"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    return (
        case(
            OP_NAME,
            "dense_warp",
            shape,
            dtype,
            interpolation="linear",
            border="reflect101",
            map_pattern="sinusoidal",
            value=[0] * 4,
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

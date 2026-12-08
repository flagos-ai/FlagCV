# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for threshold."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "threshold"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    floating = dtype.startswith("float")
    return (
        case(
            OP_NAME,
            "binary",
            shape,
            dtype,
            1,
            mode="binary",
            thresh=0.5 if floating else 127.0,
            maxval=1.0 if floating else 255.0,
        ),
    )


TIMING_CASES = matrix(DTYPES, profiles)

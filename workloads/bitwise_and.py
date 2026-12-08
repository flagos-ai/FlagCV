# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for bitwise_and."""

from ._image_workload_utils import DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "bitwise_and"
DTYPES = tuple(DEPTHS)


def profiles(shape, dtype):
    return (case(OP_NAME, "array", shape, dtype, 1),)


TIMING_CASES = matrix(DTYPES, profiles)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for in_range."""

from ._image_workload_utils import DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "in_range"
DTYPES = tuple(d for d in DEPTHS if d != "float16")


def profiles(shape, dtype):
    floating = dtype.startswith("float")
    lower = [0.15, 0.25, 0.35, 0] if floating else [20, 40, 60, 0]
    upper = [0.8, 0.85, 0.9, 0] if floating else [180, 200, 220, 0]
    return (case(OP_NAME, "bgr_box", shape, dtype, lower=lower, upper=upper),)


TIMING_CASES = matrix(DTYPES, profiles)

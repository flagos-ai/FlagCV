# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for gaussian_blur."""

from ._image_workload_utils import COMMON_DEPTHS, case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "gaussian_blur"
DTYPES = COMMON_DEPTHS


def profiles(shape, dtype):
    return (case(OP_NAME, "k3", shape, dtype, ksize=3, sigma=0.8, border="reflect101"),)


TIMING_CASES = matrix(DTYPES, profiles)

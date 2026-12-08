# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared dtype-by-size acceptance workloads for cvt_color."""

from ._image_workload_utils import case, case_id, describe, matrix
from ._image_inputs import make_case_inputs as make_inputs

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "cvt_color"
DTYPES = ("uint8", "uint16", "float32")


def profiles(shape, dtype):
    return (case(OP_NAME, "bgr2gray", shape, dtype, code="BGR2GRAY"),)


TIMING_CASES = matrix(DTYPES, profiles)

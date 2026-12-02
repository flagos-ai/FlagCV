# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared acceptance workloads for bitwise_not."""

from .image_cases import cases
from ._image_inputs import make_case_inputs as make_inputs
from ._image_workload_utils import case_id, describe

__all__ = ["OP_NAME", "TIMING_CASES", "case_id", "describe", "make_inputs"]

OP_NAME = "bitwise_not"
TIMING_CASES = cases(OP_NAME)

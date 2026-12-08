# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate in_range against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.in_range
@pytest.mark.parametrize("case", cases("in_range"), ids=lambda case: case["case_id"])
def test_in_range(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

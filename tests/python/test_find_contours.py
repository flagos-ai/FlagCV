# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate find_contours against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.find_contours
@pytest.mark.parametrize(
    "case", cases("find_contours"), ids=lambda case: case["case_id"]
)
def test_find_contours(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate warp_perspective against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.warp_perspective
@pytest.mark.parametrize(
    "case", cases("warp_perspective"), ids=lambda case: case["case_id"]
)
def test_warp_perspective(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

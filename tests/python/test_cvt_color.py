# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate cvt_color against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.cvt_color
@pytest.mark.parametrize("case", cases("cvt_color"), ids=lambda case: case["case_id"])
def test_cvt_color(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

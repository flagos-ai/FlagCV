# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate gaussian_blur against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.gaussian_blur
@pytest.mark.parametrize(
    "case", cases("gaussian_blur"), ids=lambda case: case["case_id"]
)
def test_gaussian_blur(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

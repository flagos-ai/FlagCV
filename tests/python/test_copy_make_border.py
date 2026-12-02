# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate copy_make_border against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.copy_make_border
@pytest.mark.parametrize(
    "case", cases("copy_make_border"), ids=lambda case: case["case_id"]
)
def test_copy_make_border(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

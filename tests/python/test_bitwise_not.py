# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate bitwise_not against OpenCV CPU on the shared acceptance cases."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.bitwise_not
@pytest.mark.parametrize("case", cases("bitwise_not"), ids=lambda case: case["case_id"])
def test_bitwise_not(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

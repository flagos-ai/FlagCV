# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate blob_from_images_with_params against the OpenCV C++ CPU implementation."""

import pytest

from tests.python.common.image_correctness import check_image
from workloads.image_cases import cases


@pytest.mark.blob_from_images_with_params
@pytest.mark.parametrize(
    "case", cases("blob_from_images_with_params"), ids=lambda case: case["case_id"]
)
def test_blob_from_images_with_params(case, candidate, pytestconfig, native_reference):
    check_image(case, candidate, pytestconfig, native_reference)

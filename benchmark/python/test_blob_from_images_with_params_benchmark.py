# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark blob_from_images_with_params through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.blob_from_images_with_params
def test_blob_from_images_with_params_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "blob_from_images_with_params")

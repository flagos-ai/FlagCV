# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark gaussian_blur through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.gaussian_blur
def test_gaussian_blur_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "gaussian_blur")

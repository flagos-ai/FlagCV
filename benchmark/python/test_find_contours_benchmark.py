# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark find_contours through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.find_contours
def test_find_contours_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "find_contours")

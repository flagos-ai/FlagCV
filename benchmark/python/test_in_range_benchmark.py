# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark in_range through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.in_range
def test_in_range_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "in_range")

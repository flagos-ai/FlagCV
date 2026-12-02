# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark subtract through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.subtract
def test_subtract_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "subtract")

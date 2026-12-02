# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark multiply through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.multiply
def test_multiply_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "multiply")

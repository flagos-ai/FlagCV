# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark threshold through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.threshold
def test_threshold_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "threshold")

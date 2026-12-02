# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark cvt_color through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.cvt_color
def test_cvt_color_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "cvt_color")

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warp_perspective through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.warp_perspective
def test_warp_perspective_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "warp_perspective")

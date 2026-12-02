# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warp_affine through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.warp_affine
def test_warp_affine_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "warp_affine")

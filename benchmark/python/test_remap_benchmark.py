# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark remap through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.remap
def test_remap_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "remap")

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark resize through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.resize
def test_resize_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "resize")

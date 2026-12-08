# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark flip through the Python interface."""

import pytest

from benchmark.python.image import run_image


@pytest.mark.flip
def test_flip_benchmark(request, pytestconfig):
    run_image(request, pytestconfig, "flip")
